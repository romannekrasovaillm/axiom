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
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

#: Идентификатор рендера: пишется в отчёт эвала и карточку набора.
RENDER_ID = "compact-v1"

#: Потолок длины user-сообщения после рендера (p90 ≤ 1,2К символов, ADR-082 §3).
DEFAULT_MAX_CHARS = 1200

#: Поля шага журнала, который рендерится таблицей.
JOURNAL_FIELDS = ("step", "status", "exit_code")

#: Строка обрезки: N — число шагов, не показанных в таблице.
TRUNCATION_TEMPLATE = "… (+{hidden} шагов не показано)"

_TRUNCATION_RE = re.compile(r"… \(\+\d+ шагов не показано\)")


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


def journal_rows(steps: list[dict[str, Any]]) -> list[str]:
    """Строки таблицы ``step<TAB>status<TAB>exit_code`` в исходном порядке."""
    return [
        "\t".join(_cell(step[field]) for field in JOURNAL_FIELDS)
        for step in steps
    ]


def _find_journal(text: str) -> Optional[tuple[int, int, list[dict[str, Any]]]]:
    """Первый по тексту массив журнала: ``(начало, конец, шаги)``."""
    for begin, end, value in _balanced_json_spans(text):
        if _is_journal(value):
            return begin, end, value
    return None


def render_user_text(text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Заменить первый журнал в тексте user-сообщения плоской таблицей."""
    found = _find_journal(text)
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
