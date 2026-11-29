#!/usr/bin/env python3
"""Компактный рендер входа ролей (ADR-082 §3, DELTA ROLE-INPUT-COMPACT).

Единственный рендерер контура: данные (``build_role_sft.py``), эвал
(``eval_roles.py``) и фасад вызывают одну и ту же функцию — расхождение
рендера между обучением и инференсом (train/serve skew) недопустимо.

Контракт ``compact-v1``:

* в user-сообщении первый JSON-массив объектов ``{step, status, exit_code}``
  заменяется плоской таблицей: строка на шаг, поля через TAB, исходный
  порядок шагов сохраняется;
* ``exit_code: null`` рендерится как ``null``; TAB/переводы строк внутри
  значения поля заменяются пробелом, чтобы строка таблицы осталась плоской;
* при превышении ``max_chars`` таблица обрезается только по целым строкам,
  последняя строка — ``… (+N шагов не показано)``, где N — число скрытых
  шагов; остальной текст user-сообщения сохраняется как есть;
* system/assistant не трогаются; нет массива журнала — сообщение копируется
  без изменений;
* рендер побайтово детерминирован (только stdlib, без времени/среды).

Обратный разбор (тот же модуль — вторая реализация формата не заводится):

* ``find_journal`` — первый JSON-массив журнала в тексте (бывший приватный
  ``_find_journal``; его же вызывает рендер);
* ``iter_tables`` / ``find_table`` — таблица ``compact-v1`` в тексте:
  подряд идущие строки ровно с двумя TAB (ячейки без TAB/CR/LF — так их печатает
  ``_cell``), необязательно закрытые строкой обрезки ``… (+N шагов не показано)``;
  возвращают ``(начало, конец, шаги, скрытые шаги)``.  Разбор структурный:
  строка инструкции с двумя TAB тоже подходит под шаблон, поэтому смысл
  (словарь статусов, идентификатор шага) проверяет вызывающий код — оракул R9
  ``tools/role_oracle.py``;
* ``parse_table_row`` — одна строка → шаг ``{step, status, exit_code}``, где
  ``exit_code`` проходит обратное к ``_cell`` преобразование (``null`` → ``None``,
  каноническое целое → ``int``, ``True``/``False`` → ``bool``), а ``step``/``status``
  возвращаются как напечатано (строки).

Таблица узнаётся только целыми строками: если текст перед таблицей не кончается
переводом строки, первая строка журнала склеена с ним и как журнал не читается
(отказ, а не шаг с «хвостом инструкции» в идентификаторе).
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterator, Optional

#: Идентификатор рендера: пишется в отчёт эвала и карточку набора.
RENDER_ID = "compact-v1"

#: Потолок длины user-сообщения после рендера (p90 ≤ 1,2К символов, ADR-082 §3).
DEFAULT_MAX_CHARS = 1200

#: Поля шага журнала, который рендерится таблицей.
JOURNAL_FIELDS = ("step", "status", "exit_code")

#: Строка обрезки: N — число шагов, не показанных в таблице.
TRUNCATION_TEMPLATE = "… (+{hidden} шагов не показано)"

_TRUNCATION_RE = re.compile(r"… \(\+\d+ шагов не показано\)")

#: Строка таблицы: три ячейки через TAB; внутри ячеек нет TAB/CR/LF (``_cell``).
ROW_RE = re.compile(r"([^\t\r\n]*)\t([^\t\r\n]*)\t([^\t\r\n]*)")

#: Целое в канонической записи ``str(int)``: без ведущих нулей и знака ``+``.
_INT_CELL_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")

#: Строка обрезки целиком — сшита из ``TRUNCATION_TEMPLATE`` (единый источник
#: текста маркера); группа 1 — число скрытых шагов.
_HIDDEN_PLACEHOLDER = "hiddenstepscount"
TRUNCATION_LINE_RE = re.compile(
    re.escape(TRUNCATION_TEMPLATE.format(hidden=_HIDDEN_PLACEHOLDER)).replace(
        _HIDDEN_PLACEHOLDER, r"(\d+)"
    )
)


def _balanced_json_spans(text: str) -> list[tuple[int, int, Any]]:
    """Сбалансированные JSON-значения верхнего уровня: ``(начало, конец, value)``."""
    spans: list[tuple[int, int]] = []
    depth = 0
    start: Optional[int] = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            if depth == 0:
                start = index
            depth += 1
        elif char in "}]":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append((start, index + 1))
                    start = None
    values: list[tuple[int, int, Any]] = []
    for begin, end in spans:
        try:
            value = json.loads(text[begin:end])
        except json.JSONDecodeError:
            continue
        values.append((begin, end, value))
    return values


def _is_journal(value: Any) -> bool:
    """Массив объектов ровно с полями ``{step, status, exit_code}``."""
    if not isinstance(value, list) or not value:
        return False
    required = set(JOURNAL_FIELDS)
    return all(isinstance(item, dict) and set(item) == required for item in value)


def _cell(value: Any) -> str:
    """Значение поля таблицы: плоское, без TAB и переводов строк."""
    if value is None:
        return "null"
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _uncell(text: str) -> Any:
    """Обратное к ``_cell`` для скаляров журнала: ``None``/``bool``/``int``.

    Журнал построителя данных несёт ``exit_code`` только как ``int`` или
    ``None``; их печатная форма однозначна.  Прочее (неканоническое целое,
    строка) возвращается строкой как есть.
    """
    if text == "null":
        return None
    if text in ("True", "False"):
        return text == "True"
    if _INT_CELL_RE.fullmatch(text):
        return int(text)
    return text


def journal_rows(steps: list[dict[str, Any]]) -> list[str]:
    """Строки таблицы ``step<TAB>status<TAB>exit_code`` в исходном порядке."""
    return [
        "\t".join(_cell(step[field]) for field in JOURNAL_FIELDS)
        for step in steps
    ]


def find_journal(text: str) -> Optional[tuple[int, int, list[dict[str, Any]]]]:
    """Первый по тексту массив журнала: ``(начало, конец, шаги)``."""
    for begin, end, value in _balanced_json_spans(text):
        if _is_journal(value):
            return begin, end, value
    return None


#: Прежнее приватное имя (им пользуются ``teacher_think`` и ``build_role_data_v2``).
_find_journal = find_journal


def parse_table_row(line: str) -> Optional[dict[str, Any]]:
    """Строка таблицы → шаг ``{step, status, exit_code}``; не строка — ``None``."""
    match = ROW_RE.fullmatch(line)
    if match is None:
        return None
    step, status, exit_code = match.groups()
    return {"step": step, "status": status, "exit_code": _uncell(exit_code)}


def iter_tables(text: str) -> Iterator[tuple[int, int, list[dict[str, Any]], int]]:
    """Таблицы ``compact-v1`` в порядке следования: ``(начало, конец, шаги, скрытые)``.

    Таблица — подряд идущие строки ровно с тремя ячейками через TAB; строка
    обрезки сразу после них даёт число скрытых шагов (иначе оно 0).  Строка
    обрезки без строк таблицы — таблица, из которой не показано ничего
    (потолок меньше одной строки журнала).  ``конец`` — смещение за последней
    показанной строкой (строка обрезки в диапазон не входит).
    """
    rows: list[dict[str, Any]] = []
    run_start: Optional[int] = None
    run_end = 0
    offset = 0
    for line in text.split("\n"):
        start = offset
        offset = start + len(line) + 1
        body = line[:-1] if line.endswith("\r") else line
        row = parse_table_row(body)
        if row is not None:
            if run_start is None:
                run_start = start
            rows.append(row)
            run_end = start + len(body)
            continue
        truncation = TRUNCATION_LINE_RE.fullmatch(body)
        if truncation is not None:
            hidden = int(truncation.group(1))
            if rows:
                yield run_start, run_end, rows, hidden
            else:
                yield start, start + len(body), [], hidden
        elif rows:
            yield run_start, run_end, rows, 0
        rows = []
        run_start = None
    if rows:
        yield run_start, run_end, rows, 0


def find_table(text: str) -> Optional[tuple[int, int, list[dict[str, Any]], int]]:
    """Первая таблица ``compact-v1`` в тексте; нет — ``None``."""
    for table in iter_tables(text):
        return table
    return None


def render_user_text(text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Заменить первый журнал в тексте user-сообщения плоской таблицей."""
    found = find_journal(text)
    if found is None:
        return text
    begin, end, steps = found
    before, after = text[:begin], text[end:]
    rows = journal_rows(steps)
    plain = before + "\n".join(rows) + after
    if len(plain) <= max_chars:
        return plain
    total = len(rows)
    for kept in range(total - 1, -1, -1):
        suffix = TRUNCATION_TEMPLATE.format(hidden=total - kept)
        candidate = before + "\n".join(rows[:kept] + [suffix]) + after
        if len(candidate) <= max_chars:
            return candidate
    # Остальной текст сам не влезает в потолок: режется только таблица,
    # поэтому суффикс остаётся обязательным (потолок здесь недостижим).
    return before + TRUNCATION_TEMPLATE.format(hidden=total) + after


def is_truncated(content: str) -> bool:
    """Содержит ли отрендеренный текст строку обрезки таблицы."""
    return _TRUNCATION_RE.search(content) is not None


def render_compact(
    messages: list[dict[str, Any]], *, max_chars: int = DEFAULT_MAX_CHARS
) -> list[dict[str, Any]]:
    """Рендер ``compact-v1``: таблица журнала в user, остальные ходы как есть."""
    rendered: list[dict[str, Any]] = []
    for message in messages:
        copy = dict(message)
        if copy.get("role") == "user" and isinstance(copy.get("content"), str):
            copy["content"] = render_user_text(
                copy["content"], max_chars=max_chars
            )
        rendered.append(copy)
    return rendered
