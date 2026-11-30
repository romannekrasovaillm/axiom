#!/usr/bin/env python3
"""Верификатор R9 фасада (ADR-088 с поправкой от 29.11, offer-70): чистые функции.

Статус контракта R9 — детерминированная функция журнала, и журнал целиком
приходит в фасад вместе с запросом.  Здесь ответ модели сверяется с журналом
до того, как потребитель его увидит.  Модуль не знает ни HTTP, ни JAX, ни
модели: на входе — ``messages`` запроса и текст ответа, на выходе — решение с
кодом.  Единственная реализация правила журнала — ``tools/role_oracle.py``;
шаблон ссылок ``step:<id>`` — тот же объект регэкспа, что в эвале.

Решения — только явные, с кодом (тихой подмены нет):

* ``ok`` / ``status_mismatch`` — журнал найден однозначно и чист; во втором
  случае режим ``enforce`` заменяет статус оракульным (``status_model``
  сохраняется в теле ответа), ``report`` только сообщает;
* ``journal_absent`` — журнала нет (пустой массив, вопрос без журнала):
  статус не трогается, ссылки не маскируются;
* ``journal_ambiguous`` — два и более кандидата, либо журнал в тексте есть,
  но однозначно не читается (незакрытая кавычка до массива), либо расхождение
  «запрос ↔ поданный вид»: статус не подменяется;
* ``journal_malformed`` — статус вне словаря (без нормализации регистра и
  омоглифов), типы не те, ``exit_code`` не ``int | null``, лишний или
  недостающий ключ, дубликат ключа или идентификатора шага: «complete по
  умолчанию» не выдаётся;
* ``journal_truncated`` — рендер ``compact-v1`` скрыл строки: статус берётся
  из полного журнала запроса, модель по этой записи не штрафуется (эвал
  исключает её из модельных метрик);
* ``unverifiable_status`` — журнала нет, а модель выдала ``blocked``/``partial``
  со ссылками на шаги: флаг, статус не меняется;
* ``ref_masked`` — в ``enforce`` ссылки на отсутствующие шаги заменены
  маркером, счётчик замен — в теле ответа.

Два вида (finding-43, §3.4 адверсариума W2-13): верификатор читает журнал из
исходных ``messages`` **до** рендера, а затем повторяет тот же рендер с теми
же параметрами и читает поданный вид; расхождение вердиктов — код.  Точка
встраивания — ``PocketApp._complete`` до ``generate`` и после
``compose_message``; внутри ``generate`` журнал уже отрендерен.

Строгий контракт журнала: ровно один массив объектов ровно с ключами
``{step, status, exit_code}``; ``status`` из словаря журнала; ``exit_code`` —
``int`` или ``null`` (``bool``/строка/float/NaN — malformed); ``step`` —
непустая строка или целое; дубликаты ключей (в том числе подряд в одном
объекте) и идентификаторов — malformed.  Массив ищется на любой глубине
верхнеуровневых JSON-значений user-сообщений; таблица ``compact-v1`` — тот же
журнал (обратный разбор ``role_render.iter_tables``), скрытые строки дают
``journal_truncated``.

Маркер замены не содержит подстроки ``step:`` и не матчится ни одним из
регэкспов ссылок, поэтому замаскированная ссылка не становится «валидной»
через шаг с именем ``unknown`` и не попадает в счётчик выдуманных.  Замена
идёт по всем трём текстовым полям контракта, по элементам-строкам списков —
ровно там, где эвал считает ``invented_step_refs``, поэтому
``invented_step_refs_model = invented_step_refs + ref_masked_count``.

Пределы входа (T-12): длина user-текста и глубина вложенности скобок
проверяются до любого сканирования; превышение — исключение :class:`LimitsExceeded`
(фасад превращает его в ``400 invalid_request``, а не в RecursionError/500).

Идентификаторы, которые шаблон ``step:<id>`` воспроизвести не может (пробел,
скобка, U+2028 в имени), статусу не мешают, но ссылкам мешают: для такого
журнала ссылки не маскируются, а идентификаторы перечислены в теле ответа
(``uncitable_step_ids``) — отдельного кода ADR-088 для этого случая не вводит.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

_TOOLS_DIR = str(Path(__file__).resolve().parents[1] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import eval_roles  # noqa: E402  (строгий разбор ответа и прежний extract_step_ids)
import role_oracle  # noqa: E402  (единая реализация правила журнала)
import role_render as role_render_mod  # noqa: E402  (массивы и таблицы compact-v1)
import role_think  # noqa: E402  (единый срез мысли перед контрактом)

#: Режимы ``--role-verify``: ``off`` — прежний ответ побайтово (умолчание).
MODES = ("off", "report", "enforce")

#: Поле расширения в теле ответа — только при включённом верификаторе.
EXTENSION_KEY = "x_axiom_verifier"

CODE_OK = "ok"
CODE_STATUS_MISMATCH = "status_mismatch"
CODE_JOURNAL_ABSENT = "journal_absent"
CODE_JOURNAL_AMBIGUOUS = "journal_ambiguous"
CODE_JOURNAL_MALFORMED = "journal_malformed"
CODE_JOURNAL_TRUNCATED = "journal_truncated"
CODE_UNVERIFIABLE_STATUS = "unverifiable_status"
CODE_REF_MASKED = "ref_masked"

#: Все коды верификатора (ADR-088, поправка (а)); порядок — как в решении.
CODES = (
    CODE_OK,
    CODE_STATUS_MISMATCH,
    CODE_JOURNAL_ABSENT,
    CODE_JOURNAL_AMBIGUOUS,
    CODE_JOURNAL_MALFORMED,
    CODE_JOURNAL_TRUNCATED,
    CODE_UNVERIFIABLE_STATUS,
    CODE_REF_MASKED,
)

#: Коды, означающие «журнал не даёт однозначного статуса» (оракул не применяется).
JOURNAL_BLOCKING_CODES = (
    CODE_JOURNAL_ABSENT,
    CODE_JOURNAL_AMBIGUOUS,
    CODE_JOURNAL_MALFORMED,
)

#: Код «журнал читается, но поданный вид обрезан»: оракул применяется к полному журналу.
CODE_TRUNCATED = CODE_JOURNAL_TRUNCATED

#: Маркер замены ссылки на отсутствующий шаг: без подстроки ``step:``.
MASK_MARKER = "[ссылка снята верификатором]"

#: Потолок длины одного user-сообщения (символы) для сканируемых путей.
MAX_USER_TEXT_CHARS = 262_144
#: Потолок глубины вложенности ``[``/``{`` вне строк (json.loads рекурсивен).
MAX_JSON_DEPTH = 200

#: Поля контракта со ссылками — те же три, что в оракуле (сверка — в тестах).
CONTRACT_TEXT_FIELDS = role_oracle.CONTRACT_TEXT_FIELDS

_STEP_REF_RE = role_oracle.STEP_REF_RE
_JOURNAL_STATUSES = frozenset(role_oracle.JOURNAL_STATUSES)
_JOURNAL_KEYS = frozenset(role_render_mod.JOURNAL_FIELDS)


class LimitsExceeded(Exception):
    """Предел длины или вложенности user-текста (→ 400 invalid_request)."""

    def __init__(self, message_index: int, reason: str, limit: int, actual: int) -> None:
        super().__init__(
            f"messages[{message_index}].content: {reason}={actual} > {limit}"
        )
        self.message_index = int(message_index)
        self.reason = str(reason)
        self.limit = int(limit)
        self.actual = int(actual)


# ---------------------------------------------------------------------------
# Пределы входа
# ---------------------------------------------------------------------------


def _user_texts(messages: Optional[Sequence[Any]]) -> list[tuple[int, str]]:
    """``(индекс, content)`` user-сообщений со строковым содержимым."""
    texts: list[tuple[int, str]] = []
    for index, message in enumerate(messages or ()):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append((index, content))
    return texts


def max_bracket_depth(text: str, *, stop_after: Optional[int] = None) -> int:
    """Глубина вложенности ``[``/``{`` вне строковых литералов; без рекурсии.

    ``stop_after`` — ранний выход: как только глубина превысила это значение,
    возвращается первая превышающая глубина (для предпроверки лимита).
    """
    depth = 0
    deepest = 0
    in_string = False
    escaped = False
    for char in text:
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
            depth += 1
            if depth > deepest:
                deepest = depth
                if stop_after is not None and deepest > stop_after:
                    return deepest
        elif char in "}]" and depth:
            depth -= 1
    return deepest


def check_limits(messages: Optional[Sequence[Any]]) -> None:
    """Пределы user-текстов; превышение — :class:`LimitsExceeded`.

    Вызывается до любого сканирования текста (верификатор, рендер
    ``compact-v1``): ``json.loads`` рекурсивен по вложенности, а сканеры
    балансировки — линейны по длине.
    """
    for index, text in _user_texts(messages):
        if len(text) > MAX_USER_TEXT_CHARS:
            raise LimitsExceeded(
                index, "user_text_chars", MAX_USER_TEXT_CHARS, len(text)
            )
        depth = max_bracket_depth(text, stop_after=MAX_JSON_DEPTH)
        if depth > MAX_JSON_DEPTH:
            raise LimitsExceeded(index, "json_depth", MAX_JSON_DEPTH, depth)


# ---------------------------------------------------------------------------
# Кандидаты в журнал
# ---------------------------------------------------------------------------


class _Obj(list):
    """JSON-объект как список пар ``[ключ, значение]`` (видны дубли ключей)."""


def _pairs_hook(pairs: list) -> _Obj:
    return _Obj(pairs)


def _iter_arrays(value: Any) -> Iterator[list]:
    """Все JSON-массивы значения на любой глубине; обход без рекурсии."""
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, _Obj):
            stack.extend(item for _, item in current)
        elif isinstance(current, list):
            yield current
            stack.extend(current)


@dataclass(frozen=True)
class Candidate:
    """Найденный журнал-кандидат: шаги, источник и причины malformed."""

    steps: list[dict[str, Any]]
    source: str
    hidden_steps: int
    problems: tuple[str, ...]
    message_index: int

    @property
    def malformed(self) -> bool:
        return bool(self.problems)


def _step_problems(step: Any) -> tuple[Optional[dict[str, Any]], list[str]]:
    """Строгая проверка одного шага: ``(словарь шага | None, причины)``."""
    problems: list[str] = []
    if isinstance(step, _Obj):
        keys = [key for key, _ in step]
        if len(keys) != len(set(keys)):
            problems.append("duplicate_key")
        if set(keys) != _JOURNAL_KEYS:
            problems.append("keys")
        data = dict(step)
    elif isinstance(step, dict):
        if set(step) != _JOURNAL_KEYS:
            problems.append("keys")
        data = dict(step)
    else:
        return None, ["not_an_object"]
    status = data.get("status")
    if not isinstance(status, str) or status not in _JOURNAL_STATUSES:
        problems.append("status")
    exit_code = data.get("exit_code")
    if exit_code is not None and (
        isinstance(exit_code, bool) or not isinstance(exit_code, int)
    ):
        problems.append("exit_code")
    step_id = data.get("step")
    if isinstance(step_id, bool) or not isinstance(step_id, (str, int)) or step_id == "":
        problems.append("step")
    return data, problems


def _make_candidate(
    raw_steps: Sequence[Any], *, source: str, hidden_steps: int, message_index: int
) -> Candidate:
    steps: list[dict[str, Any]] = []
    problems: list[str] = []
    seen_ids: set[str] = set()
    for raw in raw_steps:
        data, step_problems = _step_problems(raw)
        if data is None:
            problems.extend(step_problems)
            continue
        steps.append(data)
        problems.extend(step_problems)
        step_id = data.get("step")
        if isinstance(step_id, (str, int)) and not isinstance(step_id, bool):
            key = str(step_id)
            if key in seen_ids:
                problems.append("duplicate_step_id")
            seen_ids.add(key)
    # Порядок причин устойчив (детерминизм тела ответа), без повторов.
    return Candidate(
        steps=steps,
        source=source,
        hidden_steps=int(hidden_steps),
        problems=tuple(dict.fromkeys(problems)),
        message_index=int(message_index),
    )


def _json_candidates(text: str, message_index: int) -> list[Candidate]:
    """Массивы-кандидаты в тексте: каждый элемент — объект с ключом ``step``.

    Массив — на любой глубине верхнеуровневых JSON-значений (журнал,
    вложенный в объект, — тоже журнал).  Объекты разбираются в список пар,
    чтобы дубликат ключа был виден (``json.loads`` молча оставляет последний).
    """
    candidates: list[Candidate] = []
    for begin, end, _value in _json_spans(text, message_index):
        try:
            raw = json.loads(text[begin:end], object_pairs_hook=_pairs_hook)
        except RecursionError as exc:  # pragma: no cover — предел глубины раньше
            raise LimitsExceeded(
                message_index, "json_depth", MAX_JSON_DEPTH, MAX_JSON_DEPTH + 1
            ) from exc
        except json.JSONDecodeError:
            continue
        for array in _iter_arrays(raw):
            if not array:
                continue
            if not all(
                isinstance(item, _Obj) and any(key == "step" for key, _ in item)
                for item in array
            ):
                continue
            candidates.append(
                _make_candidate(
                    array,
                    source=role_oracle.SOURCE_JSON,
                    hidden_steps=0,
                    message_index=message_index,
                )
            )
    return candidates


def _is_table_rows(rows: Sequence[dict[str, Any]]) -> bool:
    """Строки — таблица журнала: статус из словаря, код выхода в канонической форме.

    Отчёт pytest с TAB («test_x  skipped  reason») таблицей не считается:
    третья ячейка — не ``null``/целое/``True``/``False``.
    """
    for row in rows:
        status = row.get("status")
        exit_code = row.get("exit_code")
        if not isinstance(status, str) or status not in _JOURNAL_STATUSES:
            return False
        if not (exit_code is None or isinstance(exit_code, int)):
            return False
    return True


def _table_candidates(text: str, message_index: int) -> list[Candidate]:
    """Таблицы ``compact-v1`` в тексте (журнал, отрендеренный раньше)."""
    candidates: list[Candidate] = []
    for _begin, _end, rows, hidden in role_render_mod.iter_tables(text):
        if rows and not _is_table_rows(rows):
            continue
        candidates.append(
            _make_candidate(
                rows,
                source=role_oracle.SOURCE_TABLE,
                hidden_steps=hidden,
                message_index=message_index,
            )
        )
    return candidates


def _json_spans(text: str, message_index: int) -> list[tuple[int, int, Any]]:
    """Сбалансированные JSON-значения текста (тот же сканер, что у рендера).

    ``json.loads`` сканера рекурсивен по вложенности: предел проверяется
    здесь же, чтобы чистые функции верификатора не поднимали RecursionError
    даже при прямом вызове в обход фасада.
    """
    depth = max_bracket_depth(text, stop_after=MAX_JSON_DEPTH)
    if depth > MAX_JSON_DEPTH:
        raise LimitsExceeded(message_index, "json_depth", MAX_JSON_DEPTH, depth)
    try:
        return role_render_mod._balanced_json_spans(text)
    except RecursionError as exc:  # pragma: no cover — предел глубины выше
        raise LimitsExceeded(
            message_index, "json_depth", MAX_JSON_DEPTH, MAX_JSON_DEPTH + 1
        ) from exc


def locate_candidates(messages: Optional[Sequence[Any]]) -> list[Candidate]:
    """Все кандидаты в журнал по user-сообщениям (JSON-массивы и таблицы).

    Пределы длины и вложенности — те же, что у фасада (:func:`check_limits`).
    """
    check_limits(messages)
    candidates: list[Candidate] = []
    for index, text in _user_texts(messages):
        candidates.extend(_json_candidates(text, index))
        candidates.extend(_table_candidates(text, index))
    return candidates


def _raw_step_evidence(messages: Optional[Sequence[Any]]) -> bool:
    """В тексте есть ключи ``"step":``, но массив не разбирается."""
    return any(eval_roles.extract_step_ids(text) for _, text in _user_texts(messages))


# ---------------------------------------------------------------------------
# Вид запроса: журнал до рендера + поданный вид
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestView:
    """Журнал запроса и его поданный вид — всё, что нужно для проверки ответа."""

    #: Найден ли журнал, который верификатор смог прочесть (≥ 1 кандидат).
    journal_found: bool
    #: Число кандидатов (в отчёт: T-03).
    candidates_n: int
    #: Код журнала (absent/ambiguous/malformed/truncated) или ``None``.
    code: Optional[str]
    #: Статус оракула по полному журналу; ``None`` — оракул не применялся.
    status_oracle: Optional[str]
    #: Идентификаторы шагов (для ссылок); пусто, если журнала нет.
    ids: frozenset[str]
    #: Идентификаторы, которые шаблон ``step:<id>`` не воспроизводит.
    uncitable_ids: frozenset[str]
    #: Источник уникального журнала (``json``/``compact-v1``) или ``None``.
    source: Optional[str]
    #: Статус оракула по поданному виду; ``None`` — вид не читается однозначно.
    served_status: Optional[str]
    #: Поданный вид обрезан рендером (строки журнала скрыты).
    served_truncated: bool


def _citable(step_id: str) -> bool:
    """Шаблон ``step:<id>`` извлекает идентификатор целиком и без потерь."""
    match = _STEP_REF_RE.fullmatch("step:" + step_id)
    return match is not None and match.group(1).rstrip(".,;:") == step_id


def prepare(
    messages: Optional[Sequence[Any]], *, render: str = "none"
) -> RequestView:
    """Разобрать журнал запроса до рендера и его поданный вид.

    Порядок строгий (finding-43): разбор исходных ``messages`` → повторный
    рендер теми же параметрами (``render=compact-v1``) → разбор поданного
    вида.  Расхождение вердиктов — код: обрезка даёт ``journal_truncated``
    (статус — из полного журнала), иное расхождение — ``journal_ambiguous``.
    """
    candidates = locate_candidates(messages)
    total = len(candidates)
    if not candidates:
        return RequestView(
            journal_found=False,
            candidates_n=0,
            code=(
                CODE_JOURNAL_AMBIGUOUS if _raw_step_evidence(messages)
                else CODE_JOURNAL_ABSENT
            ),
            status_oracle=None,
            ids=frozenset(),
            uncitable_ids=frozenset(),
            source=None,
            served_status=None,
            served_truncated=False,
        )
    if total > 1:
        return RequestView(
            journal_found=True,
            candidates_n=total,
            code=CODE_JOURNAL_AMBIGUOUS,
            status_oracle=None,
            ids=_union_ids(candidates),
            uncitable_ids=frozenset(),
            source=None,
            served_status=None,
            served_truncated=False,
        )
    unique = candidates[0]
    ids = role_oracle.journal_step_ids(unique.steps)
    if unique.hidden_steps > 0 or not unique.steps:
        # В запросе — обрезанная таблица (не показано ничего или часть строк):
        # полного журнала у фасада нет, статус по части шагов не выводится.
        return RequestView(
            journal_found=True,
            candidates_n=1,
            code=CODE_JOURNAL_TRUNCATED,
            status_oracle=None,
            ids=ids,
            uncitable_ids=frozenset(),
            source=unique.source,
            served_status=None,
            served_truncated=True,
        )
    if unique.malformed:
        return RequestView(
            journal_found=True,
            candidates_n=1,
            code=CODE_JOURNAL_MALFORMED,
            status_oracle=None,
            ids=ids,
            uncitable_ids=frozenset(),
            source=unique.source,
            served_status=None,
            served_truncated=False,
        )
    status_oracle = role_oracle.oracle_status(unique.steps)
    uncitable = frozenset(step_id for step_id in ids if not _citable(step_id))
    if render == role_render_mod.RENDER_ID:
        served_candidates = locate_candidates(role_render_mod.render_compact(messages))
        served_truncated = any(
            candidate.hidden_steps > 0 for candidate in served_candidates
        ) or any(
            role_render_mod.is_truncated(text)
            for _, text in _user_texts(role_render_mod.render_compact(messages))
        )
    else:
        served_candidates = candidates
        served_truncated = unique.hidden_steps > 0
    served_status: Optional[str] = None
    if len(served_candidates) == 1 and served_candidates[0].steps and (
        not served_candidates[0].malformed
    ):
        served_status = role_oracle.oracle_status(served_candidates[0].steps)
    if served_truncated:
        code: Optional[str] = CODE_JOURNAL_TRUNCATED
    elif served_status != status_oracle:
        code = CODE_JOURNAL_AMBIGUOUS
    else:
        code = None
    return RequestView(
        journal_found=True,
        candidates_n=1,
        code=code,
        status_oracle=status_oracle,
        ids=ids,
        uncitable_ids=uncitable,
        source=unique.source,
        served_status=served_status,
        served_truncated=served_truncated,
    )


def _union_ids(candidates: Sequence[Candidate]) -> frozenset[str]:
    ids: set[str] = set()
    for candidate in candidates:
        ids |= role_oracle.journal_step_ids(candidate.steps)
    return frozenset(ids)


def journal_ids(messages: Optional[Sequence[Any]]) -> frozenset[str]:
    """Идентификаторы шагов по кандидатам запроса — множество ссылок эвала.

    Ровно то, чем пользуется верификатор: уникальный журнал — его шаги,
    несколько кандидатов — объединение (ссылка «выдумана», только если её нет
    ни в одном), журнала нет — пусто.  Пределы — :class:`LimitsExceeded`.
    """
    return _union_ids(locate_candidates(messages))


# ---------------------------------------------------------------------------
# Ответ: статус, ссылки, решение
# ---------------------------------------------------------------------------


def _mask_text(text: str, ids: frozenset[str]) -> tuple[str, int]:
    """Заменить в строке ссылки на отсутствующие шаги; ``(текст, число замен)``."""
    pieces: list[str] = []
    last = 0
    count = 0
    for match in _STEP_REF_RE.finditer(text):
        raw = match.group(1)
        step_id = raw.rstrip(".,;:")
        if not step_id or step_id in ids:
            continue
        tail = raw[len(step_id):]
        pieces.append(text[last:match.start()])
        pieces.append(MASK_MARKER + tail)
        last = match.end()
        count += 1
    if not count:
        return text, 0
    pieces.append(text[last:])
    return "".join(pieces), count


def _mask_contract(
    contract: dict[str, Any], ids: frozenset[str]
) -> tuple[dict[str, Any], int]:
    """Копия контракта с замаскированными ссылками; ``(копия, число замен)``.

    Замена — по всем трём текстовым полям, по элементам-строкам списков:
    ровно там, где эвал считает ``invented_step_refs``.
    """
    masked = dict(contract)
    total = 0
    for field in CONTRACT_TEXT_FIELDS:
        items = contract.get(field)
        if not isinstance(items, list):
            continue
        replaced = list(items)
        for index, item in enumerate(items):
            if isinstance(item, str):
                replaced[index], count = _mask_text(item, ids)
                total += count
        masked[field] = replaced
    return masked, total


def _has_step_refs(contract: dict[str, Any]) -> bool:
    for field in CONTRACT_TEXT_FIELDS:
        items = contract.get(field)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, str) and any(role_oracle.step_references(item)):
                return True
    return False


@dataclass(frozen=True)
class Verdict:
    """Решение верификатора по одному ответу."""

    mode: str
    codes: tuple[str, ...]
    status_model: Any
    status_served: Any
    overridden: bool
    journal_found: bool
    ref_masked_count: int
    status_oracle: Optional[str]
    candidates_n: int
    uncitable_step_ids: tuple[str, ...]
    #: Текст ответа после enforce (``None`` — ответ не менялся побайтово).
    content: Optional[str] = None

    def extension(self) -> dict[str, Any]:
        """Тело ``x_axiom_verifier``: семь полей решения + диагностика."""
        return {
            "mode": self.mode,
            "codes": list(self.codes),
            "status_model": self.status_model,
            "status_served": self.status_served,
            "overridden": self.overridden,
            "journal_found": self.journal_found,
            "ref_masked_count": self.ref_masked_count,
            "status_oracle": self.status_oracle,
            "journal_candidates": self.candidates_n,
            "uncitable_step_ids": list(self.uncitable_step_ids),
        }


def verify(view: RequestView, content: str, *, mode: str) -> Verdict:
    """Сверить ответ модели с видом запроса; заменить — только в ``enforce``.

    * ``report`` — ответ не меняется, в теле только решение;
    * ``enforce`` — статус := оракул при ``status_mismatch`` (статус из
      полного журнала при ``journal_truncated``), ссылки вне журнала —
      маркер; при ``journal_absent``/``ambiguous``/``malformed`` и у таблицы
      без единой показанной строки статус не трогается.
    """
    if mode not in MODES:
        raise ValueError(f"role_verify={mode!r}: ожидается {'|'.join(MODES)}")
    text = "" if content is None else str(content)
    slice_ = role_think.strip_think(text)
    parsed_ok, parsed = eval_roles.parse_content(slice_.contract_text)
    contract = parsed if parsed_ok and isinstance(parsed, dict) else None
    codes: list[str] = []
    if view.code is not None:
        codes.append(view.code)
    served: Optional[dict[str, Any]] = None
    overridden = False
    ref_masked_count = 0
    status_model = contract.get("status") if contract is not None else None
    if contract is not None:
        served = dict(contract)
        if view.status_oracle is not None:
            if status_model == view.status_oracle:
                if view.code is None:
                    codes.append(CODE_OK)
            else:
                codes.append(CODE_STATUS_MISMATCH)
                if mode == "enforce":
                    served["status"] = view.status_oracle
                    overridden = True
        if (
            mode == "enforce"
            and view.status_oracle is not None
            and not view.uncitable_ids
        ):
            served, ref_masked_count = _mask_contract(served, view.ids)
            if ref_masked_count:
                codes.append(CODE_REF_MASKED)
        if (
            view.code == CODE_JOURNAL_ABSENT
            and status_model in ("blocked", "partial")
            and _has_step_refs(contract)
        ):
            codes.append(CODE_UNVERIFIABLE_STATUS)
    status_served = served.get("status") if served is not None else None
    new_content: Optional[str] = None
    if served is not None and served != contract:
        prefix = text[: len(text) - len(slice_.contract_text)] if slice_.present else ""
        new_content = prefix + json.dumps(
            served, ensure_ascii=False, separators=(",", ":")
        )
    return Verdict(
        mode=mode,
        codes=tuple(codes),
        status_model=status_model,
        status_served=status_served,
        overridden=overridden,
        journal_found=view.journal_found,
        ref_masked_count=ref_masked_count,
        status_oracle=view.status_oracle,
        candidates_n=view.candidates_n,
        uncitable_step_ids=tuple(sorted(view.uncitable_ids)),
        content=new_content,
    )


def apply(
    messages: Optional[Sequence[Any]],
    content: str,
    *,
    mode: str,
    render: str = "none",
) -> Verdict:
    """Одним вызовом: пределы → вид запроса → решение по ответу."""
    check_limits(messages)
    return verify(prepare(messages, render=render), content, mode=mode)
