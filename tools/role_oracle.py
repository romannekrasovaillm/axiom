#!/usr/bin/env python3
"""Оракул R9 — единая реализация правила «журнал → статус» (ADR-088, W2-11).

До этого модуля правило жило в сборщике данных (``build_role_sft.oracle_status``,
им построен ``meta.expected.status`` golden), эвал брал статус из golden, а фасад
не сверял ничего.  Здесь одна реализация на всех потребителей:

* сборщик данных (``build_role_sft``) — псевдоним ``oracle_status``;
* верификатор фасада (offer-70) — ``verify_messages`` / ``verify_contract``;
* эксперимент B, SFT на оракульных контрактах (offer-68) — ``parse_journal`` и
  ``oracle_status``;
* воспроизведение оракула на полном golden — CLI ``verify-golden``.

Правило (H1 §2; тело перенесено из сборщика побайтно): ``blocked`` — есть
``failed``/``absent`` или ``exit_code != 0``; ``partial`` — есть ``skipped`` без
провала; иначе ``complete``.  Пустой журнал даёт ``complete``; статус вне словаря
журнала нейтрален (не провал и не пропуск); ``bool`` в ``exit_code`` считается
целым (``True`` ≠ 0 → провал) — ровно как у сборщика, потому что им построен
golden.

Разбор входа — тоже без второй реализации:

* JSON-массив журнала ищет ``role_render.find_journal`` — тот же извлекатель,
  которым пользуется рендер ``compact-v1``;
* таблицу ``compact-v1`` читает обратный рендеру разбор ``role_render.iter_tables``
  (живёт рядом с рендерером), здесь добавляется только смысловая проверка:
  статус шага из словаря журнала, идентификатор шага — токен построителя данных;
* шаблон ссылок ``step:<id>`` — функция ``step_references`` и регулярное
  выражение ``tools/eval_roles.py`` (те же объекты, не копия).

Отказ вместо догадки (fail-closed):

* журнала нет — ``parse_journal`` возвращает ``None``, оракул не применяется;
* таблица обрезана (``… (+N шагов не показано)``) — показаны не все шаги, статус
  по ним не выводится: ``parse_journal`` возвращает ``None``, подробности —
  ``locate_journal`` (``truncated``, ``hidden_steps``).

Только stdlib: модуль импортируется без JAX, токенизатора и сети.

CLI — воспроизведение оракула на golden (числа и пины значениями)::

    python3 tools/role_oracle.py verify-golden \\
        --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \\
        --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden-compact-v1.jsonl \\
        --expect-records 314 \\
        --out evidence/facts/w2-role-oracle-golden-2026-11-29.json

Для каждой записи golden журнал читается из user-сообщения (JSON или таблица
``compact-v1``), статус считается правилом и сравнивается с
``meta.expected.status``; отдельно проверяется, что эталонный контракт самой
записи не перебивается оракулом и не содержит ссылок на отсутствующие шаги.
Коды возврата: ``0`` — воспроизведение полное; ``1`` — есть расхождения (в том
числе запись без эталона или неверное число записей); ``2`` — ошибка входа (файл
не читается).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import AbstractSet, Any, Optional, Sequence, Union

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles  # noqa: E402  (единый разбор ссылок step:<id>; stdlib, без JAX и сети)
import role_render  # noqa: E402  (единый извлекатель журнала: JSON и таблица compact-v1)

#: Идентификатор оракула — значение ``meta.oracle`` golden-записей R9.
ORACLE_ID = "status_from_journal"

#: Статусы контракта результата R9 (те же значения, что ``build_role_sft.R9_STATUSES``).
R9_STATUSES = ("complete", "partial", "blocked")

#: Словарь статусов шага журнала (те же значения, что ``build_role_sft.JOURNAL_STATUSES``).
JOURNAL_STATUSES = ("executed", "skipped", "absent", "failed")

#: Поля контракта R9 со свободным текстом — в них встречаются ссылки ``step:<id>``.
CONTRACT_TEXT_FIELDS = (
    "assumptions",
    "open_questions",
    "conflicts_with_prior_decisions",
)

#: Журнал найден как исходный JSON-массив.
SOURCE_JSON = "json"
#: Журнал найден как таблица ``compact-v1``.
SOURCE_TABLE = role_render.RENDER_ID

#: Вердикты ``verify_messages`` (по убыванию строгости).
VERDICT_NO_JOURNAL = "no_journal"
VERDICT_JOURNAL_TRUNCATED = "journal_truncated"
VERDICT_INVALID_REFS = "invalid_refs"
VERDICT_OVERRIDDEN = "overridden"
VERDICT_AGREED = "agreed"

#: Единый разбор ссылок ``step:<id>`` — те же объекты, что в эвале (вторая
#: реализация не заводится; сверка идентичности — в тестах).
step_references = eval_roles.step_references
STEP_REF_RE = eval_roles._STEP_REF_RE

#: Идентификатор шага, как его печатает построитель данных (``_step_token``):
#: буквы/цифры/``_``, точка и дефис; без пробелов и разделителей.
_STEP_ID_RE = re.compile(r"[\w.-]+")

#: Схема отчёта CLI ``verify-golden``.
SCHEMA = "axiom/role-oracle-golden-verification/1"

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INPUT = 2

#: Файлы, чьи sha256 фиксирует отчёт: вердикт привязан к версии кода (AD-4/AD-11).
_PINNED_FILES = (
    "tools/role_oracle.py",
    "tools/role_render.py",
    "tools/eval_roles.py",
    "tools/build_role_sft.py",
)


# --------------------------------------------------------------------------- #
# Правило оракула
# --------------------------------------------------------------------------- #


def oracle_status(journal: Sequence[dict[str, Any]]) -> str:
    """Оракул R9 (H1 §2): blocked → partial → complete."""
    for entry in journal:
        status = entry.get("status")
        exit_code = entry.get("exit_code")
        if status in ("failed", "absent"):
            return "blocked"
        if isinstance(exit_code, int) and exit_code != 0:
            return "blocked"
    if any(entry.get("status") == "skipped" for entry in journal):
        return "partial"
    return "complete"


# --------------------------------------------------------------------------- #
# Разбор журнала из входа роли
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class JournalHit:
    """Найденный журнал: показанные шаги и обстоятельства находки."""

    #: Показанные шаги ``{step, status, exit_code}`` (при обрезке — не все).
    steps: list[dict[str, Any]]
    #: ``json`` (исходный массив) или ``compact-v1`` (таблица).
    source: str
    #: Таблица обрезана — в журнале есть скрытые шаги.
    truncated: bool
    #: Число скрытых шагов (0, если обрезки нет).
    hidden_steps: int
    #: Индекс user-сообщения в ``messages``; ``None`` — поиск по одному тексту.
    message_index: Optional[int] = None


def _is_journal_table(rows: Sequence[dict[str, Any]]) -> bool:
    """Строки таблицы — журнал R9 (смысловая проверка поверх структурной).

    Строка инструкции с двумя TAB тоже подходит под структурный шаблон таблицы,
    поэтому каждая строка обязана выглядеть как шаг: статус из словаря журнала,
    идентификатор — токен построителя данных.  Таблица без строк (потолок меньше
    одной строки журнала) — обрезанный журнал.
    """
    return all(
        _STEP_ID_RE.fullmatch(row["step"]) is not None
        and row["status"] in JOURNAL_STATUSES
        for row in rows
    )


def locate_journal_text(text: str) -> Optional[JournalHit]:
    """Журнал в одном тексте user-сообщения; нет — ``None``.

    Сначала — исходный JSON-массив (тот же извлекатель, что у рендера), затем —
    первая таблица ``compact-v1``, прошедшая смысловую проверку.
    """
    found = role_render.find_journal(text)
    if found is not None:
        return JournalHit(
            steps=[dict(step) for step in found[2]],
            source=SOURCE_JSON,
            truncated=False,
            hidden_steps=0,
        )
    for _begin, _end, rows, hidden in role_render.iter_tables(text):
        if _is_journal_table(rows):
            return JournalHit(
                steps=list(rows),
                source=SOURCE_TABLE,
                truncated=hidden > 0,
                hidden_steps=hidden,
            )
    return None


def locate_journal(messages: Optional[Sequence[Any]]) -> Optional[JournalHit]:
    """Журнал в ``messages`` (первый user-ход с журналом); нет — ``None``.

    Читаются только user-сообщения со строковым ``content`` — как у рендера
    ``role_render.render_compact``; system и assistant не рассматриваются.
    """
    for index, message in enumerate(messages or ()):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        hit = locate_journal_text(content)
        if hit is not None:
            return replace(hit, message_index=index)
    return None


def parse_journal_text(text: str) -> Optional[list[dict[str, Any]]]:
    """Полностью показанный журнал в тексте; нет или обрезан — ``None``."""
    hit = locate_journal_text(text)
    if hit is None or hit.truncated:
        return None
    return hit.steps


def parse_journal(messages: Optional[Sequence[Any]]) -> Optional[list[dict[str, Any]]]:
    """Полностью показанный журнал в ``messages``; нет или обрезан — ``None``.

    Один и тот же разбор для JSON-массива и для таблицы ``compact-v1``:
    отрендеренный ``role_render.render_compact`` вход даёт тот же журнал, что
    исходный.  Обрезанная таблица — не «журнал найден»: статус по части шагов
    не выводится.
    """
    hit = locate_journal(messages)
    if hit is None or hit.truncated:
        return None
    return hit.steps


# --------------------------------------------------------------------------- #
# Ссылки step:<id>
# --------------------------------------------------------------------------- #


def journal_step_ids(journal: Optional[Sequence[dict[str, Any]]]) -> set[str]:
    """Идентификаторы шагов журнала — как ``eval_roles.extract_step_ids``.

    ``step`` берётся строкой или целым (``bool`` не считается), пустые
    отбрасываются; записи — не словари пропускаются.
    """
    ids: set[str] = set()
    for step in journal or ():
        if not isinstance(step, dict):
            continue
        value = step.get("step")
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            continue
        ids.add(str(value))
    ids.discard("")
    return ids


def _collect_refs(
    text: str, ids: AbstractSet[str], valid: list[str], invalid: list[str]
) -> None:
    """Разложить ссылки текста по спискам; каждая ссылка — один раз, по порядку."""
    for reference in step_references(text):
        if not reference:
            continue  # пустая ссылка не считается — как в invented_step_refs
        bucket = valid if reference in ids else invalid
        if reference not in bucket:
            bucket.append(reference)


_JournalRef = Union[Sequence[dict[str, Any]], AbstractSet[str]]


def validate_step_refs(
    text: str, journal: Optional[_JournalRef]
) -> dict[str, list[str]]:
    """Ссылки ``step:<id>`` текста против журнала: ``{valid: [...], invalid: [...]}``.

    Идентификаторы — без повторов, в порядке появления; хвостовая пунктуация
    отброшена правилом ``eval_roles.step_references``.  ``journal`` — шаги
    журнала либо готовый набор идентификаторов; ``None`` (журнала нет) —
    проверять не с чем, оба списка пусты.  Пустой журнал — каждая ссылка
    недействительна (как считает эвал).
    """
    valid: list[str] = []
    invalid: list[str] = []
    if journal is None:
        return {"valid": valid, "invalid": invalid}
    if isinstance(journal, (set, frozenset)):
        ids: AbstractSet[str] = {str(value) for value in journal} - {""}
    else:
        ids = journal_step_ids(journal)
    _collect_refs(text, ids, valid, invalid)
    return {"valid": valid, "invalid": invalid}


def _invalid_refs_in_field(value: Any, ids: AbstractSet[str]) -> list[str]:
    """Недействительные ссылки поля контракта: строка или список строк."""
    valid: list[str] = []
    invalid: list[str] = []
    if isinstance(value, str):
        _collect_refs(value, ids, valid, invalid)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                _collect_refs(item, ids, valid, invalid)
    return invalid


# --------------------------------------------------------------------------- #
# Верификация контракта
# --------------------------------------------------------------------------- #


def verify_contract(
    parsed_contract: Any, journal: Optional[Sequence[dict[str, Any]]]
) -> dict[str, Any]:
    """Сверить контракт результата с оракулом по журналу.

    * ``status_model`` — ``status`` контракта (``None``, если контракт не объект);
    * ``status_oracle`` — статус правила по журналу; ``None`` только когда журнала
      нет (пустой журнал — ``complete``, как у сборщика);
    * ``overridden`` — оракул известен и расходится со статусом модели (в том
      числе когда статус модели отсутствует или вне enum);
    * ``invalid_refs`` — ``{поле: [id…]}`` для полей
      ``assumptions``/``open_questions``/``conflicts_with_prior_decisions`` со
      ссылками на отсутствующие шаги; пусто — ссылок с выдуманными id нет;
    * ``status_effective`` — статус, который следует выдавать: оракула, если он
      известен, иначе статус модели, если он из enum, иначе ``None``.
    """
    steps = None if journal is None else list(journal)
    status_model = (
        parsed_contract.get("status") if isinstance(parsed_contract, dict) else None
    )
    status_oracle = oracle_status(steps) if steps is not None else None
    overridden = status_oracle is not None and status_model != status_oracle
    invalid_refs: dict[str, list[str]] = {}
    if isinstance(parsed_contract, dict) and steps is not None:
        ids = journal_step_ids(steps)
        for field in CONTRACT_TEXT_FIELDS:
            refs = _invalid_refs_in_field(parsed_contract.get(field), ids)
            if refs:
                invalid_refs[field] = refs
    status_effective = status_oracle
    if status_effective is None and status_model in R9_STATUSES:
        status_effective = status_model
    return {
        "status_model": status_model,
        "status_oracle": status_oracle,
        "status_effective": status_effective,
        "overridden": overridden,
        "invalid_refs": invalid_refs,
    }


def verify_messages(
    parsed_contract: Any, messages: Optional[Sequence[Any]]
) -> dict[str, Any]:
    """Вердикт по контракту модели против журнала во входных ``messages``.

    Одна точка входа для верификатора фасада.  ``verdict``:

    * ``no_journal`` — журнала в user-ходах нет: оракул и ссылки не проверяются;
    * ``journal_truncated`` — таблица ``compact-v1`` обрезана: статус по части
      шагов не выводится; ``shown_status`` (оракул по показанным строкам, без
      строк — ``None``) — справочно, вердикт он не меняет;
    * ``invalid_refs`` — в контракте есть ссылки на отсутствующие шаги;
    * ``overridden`` — статус модели расходится с оракулом, выдаётся
      ``status_oracle``;
    * ``agreed`` — статус модели совпадает с оракулом, выдуманных ссылок нет.
    """
    hit = locate_journal(messages)
    if hit is None:
        result = verify_contract(parsed_contract, None)
        verdict = VERDICT_NO_JOURNAL
    elif hit.truncated:
        result = verify_contract(parsed_contract, None)
        verdict = VERDICT_JOURNAL_TRUNCATED
    else:
        result = verify_contract(parsed_contract, hit.steps)
        if result["invalid_refs"]:
            verdict = VERDICT_INVALID_REFS
        elif result["overridden"]:
            verdict = VERDICT_OVERRIDDEN
        else:
            verdict = VERDICT_AGREED
    shown_status = oracle_status(hit.steps) if hit is not None and hit.steps else None
    return {
        "verdict": verdict,
        "status_model": result["status_model"],
        "status_oracle": result["status_oracle"],
        "status_effective": result["status_effective"],
        "overridden": result["overridden"],
        "invalid_refs": result["invalid_refs"],
        "shown_status": shown_status,
        "journal": {
            "found": hit is not None,
            "source": hit.source if hit is not None else None,
            "truncated": hit.truncated if hit is not None else False,
            "hidden_steps": hit.hidden_steps if hit is not None else 0,
            "shown_steps": len(hit.steps) if hit is not None else 0,
            "message_index": hit.message_index if hit is not None else None,
        },
    }


# --------------------------------------------------------------------------- #
# CLI: воспроизведение оракула на golden
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    """Путь для артефакта: ``~/…`` или относительный, без домашнего абсолюта."""
    resolved = path.resolve()
    home = Path(os.path.expanduser("~")).resolve()
    try:
        return "~/" + resolved.relative_to(home).as_posix()
    except ValueError:
        pass
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix() or "."
    except ValueError:
        return resolved.name


def code_sha256() -> dict[str, Optional[str]]:
    """sha256 файлов, определяющих вердикт (значения, а не декларации)."""
    repo_root = TOOLS_DIR.parent
    pins: dict[str, Optional[str]] = {}
    for relative in _PINNED_FILES:
        try:
            pins[relative] = sha256_file(repo_root / relative)
        except OSError:
            pins[relative] = None
    return pins


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Записи golden и ошибки разбора строк (пустые строки пропускаются)."""
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append({"line": number, "error": str(exc)})
                continue
            if not isinstance(value, dict):
                errors.append({"line": number, "error": "запись не объект"})
                continue
            records.append(value)
    return records, errors


def _assistant_content(record: dict[str, Any]) -> str:
    """Эталонный ход ассистента (supervised); нет — последний ход ассистента."""
    last = ""
    for message in record.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        last = content
        if message.get("assistant_mask") == 1:
            return content
    return last


def verify_golden_file(
    path: Path, expect_records: Optional[int], max_examples: int
) -> dict[str, Any]:
    """Оракул на одном golden-файле: числа по каждой записи."""
    records, errors = _load_jsonl(path)
    found_json = found_table = truncated = not_found = 0
    expected_missing = 0
    matches = 0
    mismatches: list[dict[str, Any]] = []
    mismatch_count = 0
    confusion: dict[str, dict[str, int]] = {}
    expected_counts: dict[str, int] = {}
    shown_matches = 0
    zero_shown = 0
    drift: list[str] = []
    contract_parsed = contract_unparsable = 0
    contract_overridden = 0
    contract_invalid_refs = 0
    contract_valid_refs = 0
    for record in records:
        record_id = str(record.get("id"))
        meta = record.get("meta")
        expected = meta.get("expected") if isinstance(meta, dict) else None
        expected_status = (
            expected.get("status") if isinstance(expected, dict) else None
        )
        if expected_status not in R9_STATUSES:
            expected_missing += 1
        hit = locate_journal(record.get("messages"))
        if hit is None:
            not_found += 1
            continue
        if hit.source == SOURCE_JSON:
            found_json += 1
        else:
            found_table += 1
        if hit.truncated:
            truncated += 1
            shown_status = oracle_status(hit.steps) if hit.steps else None
            if not hit.steps:
                zero_shown += 1
            if shown_status == expected_status:
                shown_matches += 1
            else:
                drift.append(record_id)
            continue
        status = oracle_status(hit.steps)
        expected_counts[str(expected_status)] = (
            expected_counts.get(str(expected_status), 0) + 1
        )
        row = confusion.setdefault(str(expected_status), {})
        row[status] = row.get(status, 0) + 1
        if status == expected_status:
            matches += 1
        else:
            mismatch_count += 1
            if len(mismatches) < max_examples:
                mismatches.append(
                    {
                        "id": record_id,
                        "expected": expected_status,
                        "oracle": status,
                        "journal_source": hit.source,
                    }
                )
        parsed_ok, parsed = eval_roles.parse_content(_assistant_content(record))
        if not parsed_ok:
            contract_unparsable += 1
            continue
        contract_parsed += 1
        checked = verify_contract(parsed, hit.steps)
        contract_overridden += int(checked["overridden"])
        invalid = sum(len(refs) for refs in checked["invalid_refs"].values())
        contract_invalid_refs += invalid
        ids = journal_step_ids(hit.steps)
        assistant_text = _assistant_content(record)
        contract_valid_refs += sum(
            1
            for reference in step_references(assistant_text)
            if reference and reference in ids
        )
    complete = matches + mismatch_count
    sha256 = sha256_file(path)
    records_ok = None if expect_records is None else len(records) == expect_records
    reproduced = (
        not errors
        and expected_missing == 0
        and not_found == 0
        and contract_unparsable == 0
        and contract_overridden == 0
        and contract_invalid_refs == 0
        and complete > 0
        and mismatch_count == 0
        and records_ok is not False
    )
    return {
        "path": portable_path(path),
        "sha256": sha256,
        "sha256_prefix8": sha256[:8],
        "records": len(records),
        "expect_records": expect_records,
        "records_ok": records_ok,
        "parse_errors": errors,
        "expected_status_missing": expected_missing,
        "journal": {
            "found": found_json + found_table,
            "json": found_json,
            "compact_v1": found_table,
            "truncated": truncated,
            "not_found": not_found,
        },
        "oracle": {
            "checked": complete,
            "matches": matches,
            "match_rate": (matches / complete) if complete else None,
            "mismatches": mismatch_count,
            "mismatch_examples": mismatches,
            "expected_status_counts": expected_counts,
            "confusion_expected_to_oracle": confusion,
        },
        "compact_truncation": {
            "truncated": truncated,
            "nothing_shown": zero_shown,
            "shown_status_matches_expected": shown_matches,
            "status_drift_ids": drift[:max_examples],
            "status_drift": len(drift),
        },
        "golden_contract": {
            "parsed": contract_parsed,
            "unparsable": contract_unparsable,
            "overridden": contract_overridden,
            "invalid_refs": contract_invalid_refs,
            "valid_refs": contract_valid_refs,
        },
        "reproduced": reproduced,
    }


def verify_golden(
    paths: Sequence[Path],
    expect_records: Optional[int],
    max_examples: int,
    command: str,
    subject: str,
) -> dict[str, Any]:
    files = [
        verify_golden_file(path, expect_records, max_examples) for path in paths
    ]
    truncated = sum(item["compact_truncation"]["truncated"] for item in files)
    shown_matches = sum(
        item["compact_truncation"]["shown_status_matches_expected"] for item in files
    )
    drift = sum(item["compact_truncation"]["status_drift"] for item in files)
    reproduced = all(item["reproduced"] for item in files)
    return {
        "schema": SCHEMA,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "oracle": ORACLE_ID,
        "subject": subject,
        "command": command,
        "python": platform.python_version(),
        "code_sha256": code_sha256(),
        "files": files,
        "total": {
            "files": len(files),
            "records": sum(item["records"] for item in files),
            "journal_found": sum(item["journal"]["found"] for item in files),
            "journal_not_found": sum(item["journal"]["not_found"] for item in files),
            "oracle_checked": sum(item["oracle"]["checked"] for item in files),
            "oracle_matches": sum(item["oracle"]["matches"] for item in files),
            "oracle_mismatches": sum(item["oracle"]["mismatches"] for item in files),
            "golden_contract_overridden": sum(
                item["golden_contract"]["overridden"] for item in files
            ),
            "golden_contract_invalid_refs": sum(
                item["golden_contract"]["invalid_refs"] for item in files
            ),
        },
        "oracle_reproduction": "PASS" if reproduced else "FAIL",
        "compact_truncation": {
            "applicable": truncated > 0,
            "truncated": truncated,
            "shown_status_matches_expected": shown_matches,
            "status_drift": drift,
            "verdict": (
                "NOT_APPLICABLE"
                if truncated == 0
                else ("PASS" if drift == 0 else "FAIL")
            ),
            "note": (
                "обрезанная таблица compact-v1 скрывает часть шагов: статус по "
                "полному журналу из файла не выводится; сверен только статус по "
                "показанным строкам (ADR-082 AS-3)"
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="role_oracle",
        description="Единый оракул R9 (ADR-088): воспроизведение на golden.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser(
        "verify-golden", help="оракул по журналу из user-сообщения против meta.expected"
    )
    verify.add_argument(
        "--golden",
        action="append",
        required=True,
        type=Path,
        help="golden-файл R9 (jsonl); повторяется для каждого файла",
    )
    verify.add_argument(
        "--expect-records",
        type=int,
        default=None,
        help="ожидаемое число записей в каждом файле (golden R9: 314)",
    )
    verify.add_argument(
        "--out", type=Path, default=None, help="записать отчёт JSON сюда (иначе stdout)"
    )
    verify.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="сколько примеров расхождений приводить в отчёте",
    )
    verify.add_argument(
        "--subject",
        default="golden R9",
        help="что проверялось (метка в отчёте; для фикстур — fixtures)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify-golden":
        missing = [str(path) for path in args.golden if not path.is_file()]
        if missing:
            print("ошибка входа: нет файлов: " + ", ".join(missing), file=sys.stderr)
            return EXIT_INPUT
        try:
            report = verify_golden(
                args.golden,
                args.expect_records,
                args.max_examples,
                command="python3 tools/role_oracle.py verify-golden "
                + " ".join(
                    f"--golden {portable_path(path)}" for path in args.golden
                )
                + (
                    f" --expect-records {args.expect_records}"
                    if args.expect_records is not None
                    else ""
                ),
                subject=args.subject,
            )
        except OSError as exc:
            print(f"ошибка входа: {exc}", file=sys.stderr)
            return EXIT_INPUT
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.out.with_name(args.out.name + ".tmp")
            temporary.write_text(payload, encoding="utf-8")
            os.replace(temporary, args.out)
        else:
            sys.stdout.write(payload)
        total = report["total"]
        for item in report["files"]:
            print(
                f"{item['path']}: sha256 {item['sha256_prefix8']}, записей "
                f"{item['records']}, журналов {item['journal']['found']} "
                f"(json {item['journal']['json']}, compact-v1 "
                f"{item['journal']['compact_v1']}, обрезано "
                f"{item['journal']['truncated']}), совпадений "
                f"{item['oracle']['matches']}/{item['oracle']['checked']}"
            )
        print(
            f"oracle_reproduction={report['oracle_reproduction']}: "
            f"{total['oracle_matches']}/{total['oracle_checked']}; "
            f"compact_truncation={report['compact_truncation']['verdict']}"
        )
        return EXIT_PASS if report["oracle_reproduction"] == "PASS" else EXIT_FAIL
    parser.error(f"неизвестная команда {args.command!r}")
    return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
