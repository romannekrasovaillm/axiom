#!/usr/bin/env python3
"""Сборка двух SFT-наборов «мысль + контроль» из верифицированных записей.

Вход — jsonl, выпущенный ``tools/teacher_think.py`` (один или несколько
``--input``): записи контракта ``axiom/role-sft-v1`` с верхним ``think`` и
``meta.teacher.accepted=true``.  Выход — каталог (ADR-086 §6):

* ``train-control.jsonl`` — запись контракта; ``assistant.content`` —
  исходный ответ; для R9 — **заново собранный минимальный контракт**
  ``{"status": <оракул>, "assumptions": [], "open_questions": [],
  "conflicts_with_prior_decisions": []}`` (компактный JSON без пробелов после
  ``:`` и ``,``): исходные цели R9 несут шаблонные фразы с выдуманными
  ссылками (ADR-086 §2 п. 4 Context), поэтому контроль учится на механическом
  оракуле, а не на них;
* ``train-think.jsonl`` — та же запись, ``assistant.content`` =
  ``<think>\\n{мысль}\\n</think>\\n{контракт из control}`` (для R2 контракт —
  исходный ответ дословно);
* ``manifest.json`` — sha256/объём обоих файлов, записи по ролям и по статусу
  (R9) / по ``null``-ответам (R2), токены мысли p50/p95/max и токены полного
  хода p95 (``build_sft_mix.TokenizerV2`` через ``--tokenizer``), проверка
  ``golden ∩ train = 0`` по id, перечень выполненных проверок.

Порядок записей и ``id`` в обоих файлах совпадают; у обеих записей
``meta.think_source = {teacher_model, prompt_version}`` — провенанс мысли.
Сборка детерминирована: повторный прогон на тех же входах даёт побайтно те же
``train-think.jsonl``/``train-control.jsonl``/``manifest.json`` (в манифесте
нет времени сборки).

Записи без принятой мысли (``think`` пуст/отсутствует) в наборе не
появляются и считаются в ``skipped.missing_think``; записи чужих ролей —
в ``skipped.other_role``.  Верифицированная мысль повторно проверяется
механически (R2 — имя инструмента/признак отказа; R9 — вывод совпадает с
оракулом по журналу, ссылки на шаги реальны): расхождение — отказ сборки,
а не тихий пропуск.

``verify <каталог>`` пересчитывает sha256, сверяет id/порядок, отсутствие
пересечения с golden (по id из манифеста или из переданных ``--golden``),
закрытость ``<think>`` и совпадение хвоста think-записи с контрактом
контроля.  Порча одного байта — fail.

CLI::

    python3 tools/build_role_think_sft.py build \\
        --input evidence/teacher-think-r9/teacher-think.jsonl \\
        [--input evidence/teacher-think-r2/teacher-think.jsonl] \\
        --out data/datasets/roles-think-v1 \\
        [--golden data/r9-golden.jsonl] \\
        [--tokenizer ~/gb10-shared/datasets/axiom-pretrain-l3/tokenizer-v2/tokenizer.model] \\
        [--json]

    python3 tools/build_role_think_sft.py verify data/datasets/roles-think-v1 \\
        [--golden data/r9-golden.jsonl] [--json]

Код возврата: 0 — сборка/проверка успешна; 1 — ``verify`` нашёл расхождение;
2 — отказ входа.  GPU не нужен; ключей и внешних адресов нет.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import build_role_data_v2 as role_data_v2  # noqa: E402  (TokenCounter, portable-путь)
import eval_roles  # noqa: E402  (контракт записи, разбор JSON, r2_call)
import teacher_think  # noqa: E402  (журнал/оракул R9, проверки мысли, пути)

#: Схема манифеста набора «мысль + контроль».
MANIFEST_SCHEMA = "axiom-role-think-sft-manifest/1"
#: Схема отчёта проверки каталога.
VERIFY_SCHEMA = "axiom-role-think-verify/1"
BUILDER_NAME = "tools/build_role_think_sft.py"
BUILDER_VERSION = "axiom-role-think-sft/1"

THINK_FILE = "train-think.jsonl"
CONTROL_FILE = "train-control.jsonl"
MANIFEST_FILE = "manifest.json"

R9_STATUSES = ("complete", "partial", "blocked")
SUPPORTED_ROLES = ("r2", "r9")

#: Markers блока мысли в assistant-ходе.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
THINK_TURN_RE = re.compile(r"^<think>\n(.*?)\n</think>\n(.*)$", re.DOTALL)


class BuildError(RuntimeError):
    """Сборка/проверка невозможна: вход или инвариант нарушен."""


# ---------------------------------------------------------------------------
# Пути, хеши, JSONL
# ---------------------------------------------------------------------------


def portable_path(path: Path | str) -> str:
    return teacher_think.portable_path(path)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise BuildError(f"не читается {path}: {exc}") from exc


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    teacher_think.write_bytes_atomic(path, payload)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return eval_roles._read_jsonl(path)
    except eval_roles.InputError as exc:
        raise BuildError(str(exc)) from exc


def dump_jsonl(records: Sequence[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")


def nearest_rank(values: Sequence[float], quantile: float) -> Optional[int]:
    return teacher_think.nearest_rank(values, quantile)


def value_stats(values: Sequence[int], *, measure: Optional[str] = None) -> dict[str, Any]:
    ordered = sorted(int(value) for value in values)
    block: dict[str, Any] = {
        "p50": nearest_rank(ordered, 0.50),
        "p95": nearest_rank(ordered, 0.95),
        "max": ordered[-1] if ordered else None,
        "n": len(ordered),
    }
    if measure is not None:
        block["measure"] = measure
    return block


# ---------------------------------------------------------------------------
# Запись: assistant-ход, user-текст, провенанс
# ---------------------------------------------------------------------------


def assistant_message(record: dict[str, Any]) -> dict[str, Any]:
    for message in reversed(record.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message
    raise BuildError(f"{record.get('id')}: нет assistant-сообщения")


def user_text(record: dict[str, Any]) -> str:
    return teacher_think.record_user(record)


def split_think_turn(content: str) -> Optional[tuple[str, str]]:
    """``(мысль, контракт)`` из assistant-хода ``<think>…</think>`` или None."""
    if content.count(THINK_OPEN) != 1 or content.count(THINK_CLOSE) != 1:
        return None
    match = THINK_TURN_RE.match(content)
    if match is None:
        return None
    thought, contract = match.group(1), match.group(2)
    if not thought.strip():
        return None
    return thought, contract


# ---------------------------------------------------------------------------
# Вход: верифицированные записи (сверка с источником оракула)
# ---------------------------------------------------------------------------


def validate_verified_record(record: dict[str, Any], where: str) -> Optional[str]:
    """Проверить верифицированную запись; вернуть роль или None (пропуск).

    Отсутствие ``think``/``meta.teacher.accepted=true`` — не ошибка набора:
    запись учитель отверг, она честно считается в ``skipped``.  Мысль,
    помеченная принятой, обязана проходить механические правила роли —
    иначе вход повреждён и сборка останавливается.
    """
    try:
        eval_roles._validate_record(record, where)
    except eval_roles.InputError as exc:
        raise BuildError(str(exc)) from exc
    role = str(record.get("role", "")).lower()
    if role not in SUPPORTED_ROLES:
        return None
    think = record.get("think")
    if not isinstance(think, str) or not think.strip():
        return None
    meta = record.get("meta")
    teacher = meta.get("teacher") if isinstance(meta, dict) else None
    if not isinstance(teacher, dict):
        raise BuildError(
            f"{where}: think без meta.teacher — запись не проходила "
            "верификацию учителя"
        )
    if teacher.get("accepted") is not True:
        raise BuildError(
            f"{where}: think есть, но meta.teacher.accepted != true — "
            "повреждённая верификация"
        )
    model = teacher.get("model")
    prompt_version = teacher.get("prompt_version")
    if not isinstance(model, str) or not model:
        raise BuildError(f"{where}: meta.teacher.model пуст")
    if not isinstance(prompt_version, str) or not prompt_version:
        raise BuildError(f"{where}: meta.teacher.prompt_version пуст")
    assistant_message(record)
    if role == "r9":
        status = teacher_think.r9_oracle_status(user_text(record))
        if status is None:
            raise BuildError(f"{where}: в user-сообщении нет журнала R9")
        if not think.rstrip().endswith(f"Вывод: статус {status}."):
            raise BuildError(
                f"{where}: мысль R9 не завершается «Вывод: статус {status}.» "
                "(служебная строка не заменена или вывод расходится с оракулом)"
            )
    else:
        reason = teacher_think.r2_reject_reason(think, record)
        if reason is not None:
            raise BuildError(f"{where}: мысль R2 не прошла проверку: {reason}")
    return role


def load_inputs(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Прочитать и отфильтровать входы; дубли id запрещены."""
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise BuildError(f"вход не найден: {path}")
        sha = sha256_file(path)
        parsed = read_jsonl(path)
        for index, record in enumerate(parsed, start=1):
            where = f"{path}:{index}"
            role = validate_verified_record(record, where)
            if role is None:
                if str(record.get("role", "")).lower() not in SUPPORTED_ROLES:
                    skipped["other_role"] += 1
                else:
                    skipped["missing_think"] += 1
                continue
            record_id = str(record["id"])
            if record_id in seen:
                raise BuildError(
                    f"{where}: дубль id {record_id} (уже есть в {seen[record_id]})"
                )
            seen[record_id] = where
            records.append(record)
        inputs.append(
            {
                "path": portable_path(path),
                "sha256": sha,
                "records": len(parsed),
            }
        )
    if not records:
        raise BuildError(
            "ни одна запись не прошла верификацию учителя: собирать нечего"
        )
    return records, inputs, skipped


# ---------------------------------------------------------------------------
# Контракт контроля и think-запись
# ---------------------------------------------------------------------------


def build_pairs(
    records: Sequence[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    Counter[str],
    Counter[str],
]:
    """Собрать контроль/think пары, счётчики ролей и классов ответов."""
    think_records: list[dict[str, Any]] = []
    control_records: list[dict[str, Any]] = []
    think_texts: list[str] = []
    roles: Counter[str] = Counter()
    r9_statuses: Counter[str] = Counter()
    r2_calls = 0
    r2_null = 0
    for record in records:
        role = str(record["role"]).lower()
        control = json.loads(json.dumps(record, ensure_ascii=False))
        control.pop("think", None)
        meta = control["meta"]
        teacher = meta.get("teacher") or {}
        meta["think_source"] = {
            "teacher_model": str(teacher.get("model")),
            "prompt_version": str(teacher.get("prompt_version")),
        }
        assistant = assistant_message(control)
        if role == "r9":
            status = teacher_think.r9_oracle_status(user_text(control))
            if status is None:
                raise BuildError(f"{record['id']}: журнал R9 не найден")
            control_content = teacher_think.minimal_r9_contract(status)
            r9_statuses[status] += 1
        else:
            control_content = str(assistant.get("content", ""))
            parsed_ok, parsed = eval_roles.parse_content(control_content)
            if not parsed_ok or not eval_roles.valid_r2_call(parsed):
                raise BuildError(
                    f"{record['id']}: исходный ответ R2 не по $defs/r2_call"
                )
            if parsed is None:
                r2_null += 1
            else:
                r2_calls += 1
        assistant["content"] = control_content
        think_text = str(record["think"]).strip()
        think_record = json.loads(json.dumps(control, ensure_ascii=False))
        assistant_message(think_record)["content"] = (
            f"{THINK_OPEN}\n{think_text}\n{THINK_CLOSE}\n{control_content}"
        )
        control_records.append(control)
        think_records.append(think_record)
        think_texts.append(think_text)
        roles[role] += 1
    roles["r2_calls"] = r2_calls
    roles["r2_null"] = r2_null
    return think_records, control_records, think_texts, roles, r9_statuses


def pair_failures(
    think_records: Sequence[dict[str, Any]],
    control_records: Sequence[dict[str, Any]],
) -> list[str]:
    """Внутренние проверки пары до записи на диск (те же, что в verify)."""
    failures: list[str] = []
    if len(think_records) != len(control_records):
        failures.append("разное число записей think/control")
        return failures
    think_ids = [str(record.get("id")) for record in think_records]
    control_ids = [str(record.get("id")) for record in control_records]
    if think_ids != control_ids:
        failures.append("id/порядок think и control не совпадают")
    for think_record, control_record in zip(think_records, control_records):
        record_id = think_record.get("id")
        think_content = str(assistant_message(think_record).get("content", ""))
        control_content = str(assistant_message(control_record).get("content", ""))
        parsed = split_think_turn(think_content)
        if parsed is None:
            failures.append(f"{record_id}: незакрытый/пустой блок <think>")
            continue
        _thought, tail = parsed
        if tail != control_content:
            failures.append(
                f"{record_id}: хвост think-записи не равен контракту контроля"
            )
        if THINK_OPEN in control_content or THINK_CLOSE in control_content:
            failures.append(f"{record_id}: контроль содержит <think>-маркеры")
        if str(think_record.get("role", "")).lower() == "r9":
            status = teacher_think.r9_oracle_status(user_text(control_record))
            expected = (
                teacher_think.minimal_r9_contract(status)
                if status is not None
                else None
            )
            if expected is None or control_content != expected:
                failures.append(
                    f"{record_id}: контроль R9 не равен минимальному контракту "
                    "оракула"
                )
    return failures


# ---------------------------------------------------------------------------
# Golden: проверка пересечения по id
# ---------------------------------------------------------------------------


def read_golden_ids(paths: Sequence[Path]) -> tuple[set[str], list[dict[str, Any]]]:
    ids: set[str] = set()
    inputs: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise BuildError(f"golden не найден: {path}")
        sha = sha256_file(path)
        records = read_jsonl(path)
        for index, record in enumerate(records, start=1):
            record_id = record.get("id") if isinstance(record, dict) else None
            if not isinstance(record_id, str) or not record_id:
                raise BuildError(f"{path}:{index}: golden-запись без id")
            ids.add(record_id)
        inputs.append(
            {
                "path": portable_path(path),
                "sha256": sha,
                "records": len(records),
            }
        )
    return ids, inputs


# ---------------------------------------------------------------------------
# Токены: тот же stdlib-парсер, что у build_role_data_v2/build_sft_mix
# ---------------------------------------------------------------------------


def make_counter(tokenizer: Optional[str]) -> role_data_v2.TokenCounter:
    try:
        return role_data_v2.TokenCounter(tokenizer)
    except role_data_v2.BuildError as exc:
        raise BuildError(str(exc)) from exc


def count_think_tokens(counter: role_data_v2.TokenCounter, text: str) -> int:
    if counter.tokenizer is not None:
        return len(counter.tokenizer.encode(text))
    return math.ceil(len(text) / 4)


# ---------------------------------------------------------------------------
# Сборка
# ---------------------------------------------------------------------------


def build(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    input_paths = [Path(os.path.expanduser(value)) for value in args.input]
    records, inputs, skipped = load_inputs(input_paths)

    train_ids = {str(record["id"]) for record in records}
    golden_paths = [Path(os.path.expanduser(value)) for value in (args.golden or [])]
    if golden_paths:
        golden_ids, golden_inputs = read_golden_ids(golden_paths)
        overlap = train_ids & golden_ids
        if overlap:
            raise BuildError(
                "golden ∩ train != 0 по id: "
                f"{sorted(overlap)[:5]} ({len(overlap)} записей) — утечка "
                "eval-набора в обучение запрещена (AD-12)"
            )
        golden_block = {
            "inputs": golden_inputs,
            "ids": sorted(golden_ids),
            "overlap_by_id": 0,
            "status": "clean",
        }
    else:
        golden_block = {
            "inputs": [],
            "ids": [],
            "overlap_by_id": None,
            "status": "not_checked",
            "note": "golden не передан: пересечение по id не проверялось",
        }

    think_records, control_records, think_texts, roles, r9_statuses = build_pairs(
        records
    )
    failures = pair_failures(think_records, control_records)
    if failures:
        raise BuildError("; ".join(failures[:10]))

    counter = make_counter(args.tokenizer)
    think_token_lengths = [count_think_tokens(counter, text) for text in think_texts]
    turn_think = [counter.length(record) for record in think_records]
    turn_control = [counter.length(record) for record in control_records]

    out_dir = Path(os.path.expanduser(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)
    think_path = out_dir / THINK_FILE
    control_path = out_dir / CONTROL_FILE
    think_bytes = dump_jsonl(think_records)
    control_bytes = dump_jsonl(control_records)
    write_bytes_atomic(think_path, think_bytes)
    write_bytes_atomic(control_path, control_bytes)
    outputs = {
        "train_think": {
            "path": THINK_FILE,
            "sha256": sha256_bytes(think_bytes),
            "bytes": len(think_bytes),
            "records": len(think_records),
        },
        "train_control": {
            "path": CONTROL_FILE,
            "sha256": sha256_bytes(control_bytes),
            "bytes": len(control_bytes),
            "records": len(control_records),
        },
    }

    total = len(records)
    r2_total = roles.get("r2", 0)
    r2_null = roles.get("r2_null", 0)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "builder": {"name": BUILDER_NAME, "version": BUILDER_VERSION},
        "inputs": inputs,
        "tokenizer": {
            "path": portable_path(counter.path) if counter.path else None,
            "sha256": counter.sha256,
            "measure": counter.measure,
        },
        "outputs": outputs,
        "records": {"total": total},
        "records_by_role": {
            "r2": r2_total,
            "r9": roles.get("r9", 0),
        },
        "r9_status_counts": {
            status: r9_statuses.get(status, 0) for status in R9_STATUSES
        },
        "r2_null": {
            "null": r2_null,
            "calls": roles.get("r2_calls", 0),
            "null_share": round(r2_null / r2_total, 6) if r2_total else None,
        },
        "think_chars": value_stats([len(text) for text in think_texts]),
        "think_tokens": value_stats(
            think_token_lengths,
            measure=(
                "stdlib TokenizerV2.encode(think)"
                if counter.tokenizer is not None
                else "len/4 proxy (токенизатор не задан)"
            ),
        ),
        "turn_tokens": {
            "think": value_stats(turn_think, measure=counter.measure),
            "control": value_stats(turn_control, measure=counter.measure),
        },
        "skipped": {
            "missing_think": skipped.get("missing_think", 0),
            "other_role": skipped.get("other_role", 0),
        },
        "golden": golden_block,
        "checks": {
            "ids_and_order_match": True,
            "think_blocks_closed": True,
            "think_tail_equals_control": True,
            "control_no_think_markers": True,
            "r9_control_minimal_contract": True,
            "r2_control_valid_call": True,
            "golden_overlap_by_id": (
                0 if golden_block["status"] == "clean" else None
            ),
        },
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    ).encode("utf-8")
    write_bytes_atomic(out_dir / MANIFEST_FILE, manifest_bytes)
    return manifest, 0


# ---------------------------------------------------------------------------
# Проверка каталога
# ---------------------------------------------------------------------------


def _check(name: str, ok: Optional[bool], details: Any = None) -> dict[str, Any]:
    return {"name": name, "ok": ok, "details": details}


def _load_output(
    root: Path,
    manifest: dict[str, Any],
    key: str,
    default_name: str,
    checks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    entry = (manifest.get("outputs") or {}).get(key) or {}
    path = root / str(entry.get("path") or default_name)
    if not path.is_file():
        checks.append(_check(f"outputs.{key}.exists", False, str(entry.get("path"))))
        return []
    data = path.read_bytes()
    checks.append(
        _check(
            f"outputs.{key}.sha256",
            sha256_bytes(data) == entry.get("sha256"),
            sha256_bytes(data),
        )
    )
    checks.append(
        _check(
            f"outputs.{key}.bytes",
            len(data) == entry.get("bytes"),
            len(data),
        )
    )
    try:
        records = eval_roles._read_jsonl(path)
    except eval_roles.InputError as exc:
        checks.append(_check(f"outputs.{key}.parse", False, str(exc)))
        return []
    checks.append(
        _check(
            f"outputs.{key}.records",
            len(records) == entry.get("records"),
            len(records),
        )
    )
    return records


def verify(
    root: Path, golden_paths: Sequence[Path]
) -> tuple[dict[str, Any], int]:
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        raise BuildError(f"{manifest_path}: манифест не найден")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"{manifest_path}: не JSON: {exc}") from exc
    checks: list[dict[str, Any]] = []
    checks.append(
        _check(
            "manifest.schema",
            manifest.get("schema") == MANIFEST_SCHEMA,
            manifest.get("schema"),
        )
    )
    think_records = _load_output(root, manifest, "train_think", THINK_FILE, checks)
    control_records = _load_output(
        root, manifest, "train_control", CONTROL_FILE, checks
    )

    think_ids = [str(record.get("id")) for record in think_records]
    control_ids = [str(record.get("id")) for record in control_records]
    checks.append(
        _check(
            "ids_and_order_match",
            think_ids == control_ids,
            {"think": len(think_ids), "control": len(control_ids)},
        )
    )
    checks.append(
        _check(
            "ids_unique",
            len(set(think_ids)) == len(think_ids),
            len(think_ids),
        )
    )

    unclosed: list[str] = []
    tail_mismatch: list[str] = []
    control_markers: list[str] = []
    r9_contract_bad: list[str] = []
    r2_call_bad: list[str] = []
    think_source_bad: list[str] = []
    for think_record, control_record in zip(think_records, control_records):
        record_id = str(think_record.get("id"))
        think_content = str(assistant_message(think_record).get("content", ""))
        control_content = str(assistant_message(control_record).get("content", ""))
        parsed = split_think_turn(think_content)
        if parsed is None:
            unclosed.append(record_id)
        else:
            _thought, tail = parsed
            if tail != control_content:
                tail_mismatch.append(record_id)
        if THINK_OPEN in control_content or THINK_CLOSE in control_content:
            control_markers.append(record_id)
        if str(control_record.get("role", "")).lower() == "r9":
            status = teacher_think.r9_oracle_status(user_text(control_record))
            expected = (
                teacher_think.minimal_r9_contract(status)
                if status is not None
                else None
            )
            if expected is None or control_content != expected:
                r9_contract_bad.append(record_id)
            parsed_think = split_think_turn(think_content)
            if parsed_think is not None and status is not None:
                if not parsed_think[0].rstrip().endswith(
                    f"Вывод: статус {status}."
                ):
                    r9_contract_bad.append(record_id)
        else:
            parsed_ok, parsed = eval_roles.parse_content(control_content)
            if not parsed_ok or not eval_roles.valid_r2_call(parsed):
                r2_call_bad.append(record_id)
        for record in (think_record, control_record):
            meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
            source = meta.get("think_source")
            if not (
                isinstance(source, dict)
                and isinstance(source.get("teacher_model"), str)
                and isinstance(source.get("prompt_version"), str)
            ):
                think_source_bad.append(record_id)
                break

    checks.append(_check("think_blocks_closed", not unclosed, unclosed[:5]))
    checks.append(
        _check("think_tail_equals_control", not tail_mismatch, tail_mismatch[:5])
    )
    checks.append(
        _check("control_no_think_markers", not control_markers, control_markers[:5])
    )
    checks.append(
        _check("r9_control_minimal_contract", not r9_contract_bad, r9_contract_bad[:5])
    )
    checks.append(_check("r2_control_valid_call", not r2_call_bad, r2_call_bad[:5]))
    checks.append(
        _check("meta.think_source", not think_source_bad, think_source_bad[:5])
    )

    golden_block = manifest.get("golden") or {}
    declared_ids = set(golden_block.get("ids") or [])
    declared_clean = golden_block.get("status") == "clean"
    golden_source = "manifest" if declared_clean else "none"
    check_ids = declared_ids
    if golden_paths:
        provided_ids, _inputs = read_golden_ids(golden_paths)
        check_ids = provided_ids
        golden_source = "args"
        if declared_clean:
            checks.append(
                _check(
                    "golden.ids.match",
                    declared_ids == provided_ids,
                    {
                        "manifest": len(declared_ids),
                        "provided": len(provided_ids),
                    },
                )
            )
    if check_ids or declared_clean:
        overlap = set(think_ids) & check_ids
        checks.append(
            _check(
                "golden.overlap_by_id",
                not overlap,
                sorted(overlap)[:5] if overlap else 0,
            )
        )
        if declared_clean:
            checks.append(
                _check(
                    "golden.manifest_overlap_by_id",
                    golden_block.get("overlap_by_id") == 0,
                    golden_block.get("overlap_by_id"),
                )
            )
    else:
        checks.append(
            _check(
                "golden.overlap_by_id",
                None,
                "not_checked: golden не передан и не записан в манифесте",
            )
        )

    unmeasured = [check["name"] for check in checks if check["ok"] is None]
    failed = [check["name"] for check in checks if check["ok"] is False]
    report = {
        "schema": VERIFY_SCHEMA,
        "root": portable_path(root),
        "status": "fail" if failed else "ok",
        "golden_source": golden_source,
        "counts": {
            "train_think": len(think_records),
            "train_control": len(control_records),
        },
        "failed": failed,
        "unmeasured": unmeasured,
        "checks": checks,
    }
    return report, (1 if failed else 0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Сборка пары SFT-наборов «мысль + контроль» из верифицированных "
            "записей teacher_think.py и проверка каталога (ADR-086)"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser_cmd = subparsers.add_parser("build", help="собрать каталог")
    build_parser_cmd.add_argument(
        "--input",
        action="append",
        required=True,
        help="верифицированный jsonl teacher_think.py (повторяемый)",
    )
    build_parser_cmd.add_argument("--out", required=True, help="каталог выхода")
    build_parser_cmd.add_argument(
        "--golden",
        action="append",
        default=None,
        help="golden jsonl для проверки пересечения по id (повторяемый)",
    )
    build_parser_cmd.add_argument(
        "--tokenizer",
        default=None,
        help="tokenizers-json/v1 (stdlib-парсер build_sft_mix.TokenizerV2)",
    )
    build_parser_cmd.add_argument("--json", action="store_true")

    verify_cmd = subparsers.add_parser("verify", help="проверить каталог")
    verify_cmd.add_argument("root", help="каталог сборки")
    verify_cmd.add_argument(
        "--golden",
        action="append",
        default=None,
        help="golden jsonl для независимой проверки пересечения (повторяемый)",
    )
    verify_cmd.add_argument("--json", action="store_true")
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "build":
            manifest, code = build(args)
            if args.json:
                print(json.dumps(manifest, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[build-role-think-sft] каталог собран: "
                    f"think={manifest['outputs']['train_think']['records']} "
                    f"control={manifest['outputs']['train_control']['records']} "
                    f"r2={manifest['records_by_role']['r2']} "
                    f"r9={manifest['records_by_role']['r9']} "
                    f"golden={manifest['golden']['status']}"
                )
            return code
        report, code = verify(
            Path(os.path.expanduser(args.root)),
            [Path(os.path.expanduser(value)) for value in (args.golden or [])],
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            for check in report["checks"]:
                mark = "ok" if check["ok"] else ("n/a" if check["ok"] is None else "FAIL")
                print(f"[verify] {mark:4s} {check['name']} {check['details']}")
            print(f"[verify] status={report['status']}")
        return code
    except (
        BuildError,
        teacher_think.TeacherError,
        eval_roles.InputError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"[build-role-think-sft] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
