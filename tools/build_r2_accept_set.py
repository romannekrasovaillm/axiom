#!/usr/bin/env python3
"""Стратифицированный набор приёмки R2 из golden (offer-72, ADR-089 п. 6).

Состав набора:

* **все позитивы golden** (в ``r2-mined-v2`` — 596): сравниваются полным
  вызовом (``name`` и ``arguments``), поэтому набор не режется;
* **детерминированная выборка ``null``** — не менее ``--min-null`` (150) по
  ``sha256(seed|id|replica_sha256)``;
* ``golden_refusal`` **отдельным файлом**: синтетические отказы не попадают
  в набор приёмки (AD-12: обучающий/синтетический сплит не смешивается с
  golden), но сохраняются для отдельного прогона.

Каждая запись получает класс **в карточке**:

* ``mode_tool`` — пять схем MCP режима (ADR-070 п. 6, ADR-089 п. 3):
  ``spine_lint``, ``fitness_check``, ``adr_new``, ``mode_status``,
  ``kb_search``;
* ``file_harness`` — файловые инструменты обвязки: ``read_file``,
  ``write_file``, ``edit_file``, ``grep``, ``glob``;
* ``other`` — остальные позитивы; ``null`` — записи-отказы (не позитивы).

Списки классов — один источник: ``tools/eval_roles.py`` (``r2_tool_class``).
Карточка выписывает списки и адрес источника; ``evaluate_r2`` печатает
точность по классам и ``underpowered`` при ``positives_n < 150`` (AS-6).

``--verify`` сверяет sha256/счётчики/классы с карточкой; при заданном
``--golden`` набор пересобирается в памяти и сравнивается побайтно.  Порча
одного байта даёт FAIL (код 1).

CLI::

    python3 tools/build_r2_accept_set.py \\
        --golden ~/gb10-shared/datasets/r2-mined-v2/golden.jsonl \\
        --refusal ~/gb10-shared/datasets/r2-mined-v2/golden_refusal.jsonl \\
        --out .../accept.jsonl --out-refusal .../accept-refusal.jsonl \\
        --card .../accept-card.json --seed 1337 --min-null 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles as roles  # noqa: E402  (единый список классов R2)
from select_r2_sft import (  # noqa: E402  (общий ввод-вывод и оценка)
    SelectionError,
    _canonical_line,
    _read_bytes,
    _read_jsonl,
    _sha256_bytes,
    _write_bytes_atomic,
    estimate_tokens,
)

CARD_SCHEMA = "axiom-r2-accept-set-card/1"
DEFAULT_MIN_NULL = 150


# ---------------------------------------------------------------------------
# Записи
# ---------------------------------------------------------------------------


def _meta(record: dict[str, Any]) -> dict[str, Any]:
    meta = record.get("meta")
    if not isinstance(meta, dict):
        raise SelectionError(f"запись {record.get('id')!r}: meta не объект")
    return meta


def _record_id(record: dict[str, Any]) -> str:
    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id:
        raise SelectionError("запись без строкового id")
    return record_id


def _expected(record: dict[str, Any]) -> Any:
    meta = _meta(record)
    if "expected" not in meta:
        raise SelectionError(
            f"запись {record.get('id')!r}: нет meta.expected (оракул R2)"
        )
    expected = meta.get("expected")
    if not roles.valid_r2_call(expected):
        raise SelectionError(
            f"запись {record.get('id')!r}: meta.expected не по $defs/r2_call"
        )
    return expected


def _replica_key(record: dict[str, Any]) -> str:
    value = _meta(record).get("replica_sha256")
    if isinstance(value, str) and value:
        return value
    return f"id:{_record_id(record)}"


def _tie_key(seed: int, record: dict[str, Any]) -> str:
    return _sha256_bytes(
        f"{seed}|{_record_id(record)}|{_replica_key(record)}".encode("utf-8")
    )


def _load_role_file(path: Path, *, split: str) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    if not records:
        raise SelectionError(f"{path}: нет записей ({split})")
    seen: set[str] = set()
    for index, record in enumerate(records, start=1):
        role = record.get("role")
        if str(role).upper() != "R2":
            raise SelectionError(
                f"{path}:{index}: role={role!r}, ожидается R2"
            )
        record_id = _record_id(record)
        if record_id in seen:
            raise SelectionError(f"{path}:{index}: дубль id {record_id}")
        seen.add(record_id)
        expected = _expected(record)
        if split == "golden_refusal" and expected is not None:
            raise SelectionError(
                f"{path}:{index}: golden_refusal обязан быть null-записями"
            )
    return records


def _class_rank(tool_class: str) -> int:
    return {"mode_tool": 0, "file_harness": 1, "other": 2}[tool_class]


def _classify(record: dict[str, Any]) -> tuple[str, Optional[str], int]:
    expected = _expected(record)
    if expected is None:
        return "null", None, 0
    name = expected.get("name")
    tool_class = roles.r2_tool_class(name)
    return tool_class, str(name), _class_rank(tool_class)


def build_accept_set(
    golden: list[dict[str, Any]],
    refusal: list[dict[str, Any]],
    *,
    seed: int,
    min_null: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Собрать набор; вернуть (accept, refusal_out, сводка без created_at)."""
    if min_null < 0:
        raise SelectionError("--min-null не может быть отрицательным")

    golden_ids = {_record_id(record) for record in golden}
    for record in refusal:
        if _record_id(record) in golden_ids:
            raise SelectionError(
                f"golden_refusal содержит id golden: {_record_id(record)}"
            )

    positives: list[dict[str, Any]] = []
    nulls: list[dict[str, Any]] = []
    for record in golden:
        expected = _expected(record)
        (positives if expected is not None else nulls).append(record)

    positives.sort(
        # Позитивы входят все; их порядок не зависит от seed, чтобы seed
        # управлял только выборкой null (детерминизм набора по смыслу).
        key=lambda record: (_classify(record)[2], _tie_key(0, record))
    )
    nulls.sort(key=lambda record: _tie_key(seed, record))
    null_selected = nulls[: min(min_null, len(nulls))]

    accept = positives + null_selected
    class_counts = {
        "mode_tool": 0,
        "file_harness": 0,
        "other": 0,
        "null": 0,
    }
    records_card: list[dict[str, Any]] = []
    for record in accept:
        tool_class, name, _ = _classify(record)
        class_counts[tool_class] += 1
        records_card.append(
            {
                "id": _record_id(record),
                "kind": "positive" if name is not None else "null",
                # Класс каждой записи — из трёх объявленных; null-записи
                # попадают в catch-all ``other`` и различаются по ``kind``.
                "class": tool_class if name is not None else "other",
                "positive_class": tool_class if name is not None else None,
                "expected_name": name,
                "tokens": estimate_tokens(record),
            }
        )

    positives_by_class = {
        name: sum(
            1
            for record in positives
            if _classify(record)[0] == name
        )
        for name in ("mode_tool", "file_harness", "other")
    }
    summary = {
        "seed": int(seed),
        "min_null": int(min_null),
        "class_source": roles.R2_CLASS_SOURCE,
        "class_lists": {
            "mode_tool": list(roles.R2_MODE_TOOL_SCHEMAS),
            "file_harness": list(roles.R2_FILE_HARNESS_TOOLS),
        },
        "class_enum": ["mode_tool", "file_harness", "other"],
        "null_class_note": (
            "null-записи несут class=other (catch-all) и kind=null; "
            "сводка classes считает только позитивы, null учтён в null_in_accept"
        ),
        "golden_counts": {
            "records": len(golden),
            "positives": len(positives),
            "null": len(nulls),
        },
        "selection": {
            "order": (
                "all positives (mode_tool, file_harness, other), then "
                "null sample sha256(seed|id|replica_sha256)"
            ),
            "positives_included": len(positives),
            "null_pool": len(nulls),
            "null_requested": int(min_null),
            "null_selected": len(null_selected),
            "null_shortfall": bool(len(nulls) < min_null),
        },
        "classes": {
            name: {
                "positives_n": positives_by_class[name],
                "records_in_accept": class_counts[name],
            }
            for name in ("mode_tool", "file_harness", "other")
        },
        "null_in_accept": class_counts["null"],
        "records": records_card,
        "gates": {
            "all_positives_included": bool(len(positives) > 0),
            "null_min_met": bool(len(null_selected) >= min_null),
            "golden_refusal_separate": True,
            "golden_refusal_disjoint_by_id": True,
        },
    }
    return accept, refusal, summary


# ---------------------------------------------------------------------------
# Верификация
# ---------------------------------------------------------------------------


def verify(
    *,
    golden_path: Optional[Path],
    refusal_path: Optional[Path],
    out_path: Path,
    out_refusal_path: Path,
    card_path: Path,
) -> list[str]:
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return [f"карточка не читается: {exc}"]
    except json.JSONDecodeError as exc:
        return [f"карточка не JSON: {exc}"]
    if not isinstance(card, dict) or card.get("schema") != CARD_SCHEMA:
        return [f"карточка не схемы {CARD_SCHEMA}"]

    problems: list[str] = []
    accept_data = _read_bytes(out_path)
    refusal_data = _read_bytes(out_refusal_path)
    for key, data, path in (
        ("accept", accept_data, out_path),
        ("refusal", refusal_data, out_refusal_path),
    ):
        block = card.get(key)
        if not isinstance(block, dict):
            problems.append(f"карточка без {key}")
            continue
        if block.get("sha256") != _sha256_bytes(data):
            problems.append(
                f"sha256 {key} {_sha256_bytes(data)} != карточки "
                f"{block.get('sha256')}"
            )
        if block.get("bytes") != len(data):
            problems.append(
                f"размер {key} {len(data)} != карточки {block.get('bytes')}"
            )
    try:
        accept = _read_jsonl(out_path)
        refusal = _read_jsonl(out_refusal_path)
    except SelectionError as exc:
        return problems + [str(exc)]

    if card.get("accept", {}).get("records") != len(accept):
        problems.append(
            f"записей набора {len(accept)} != карточки "
            f"{card.get('accept', {}).get('records')}"
        )
    if card.get("refusal", {}).get("records") != len(refusal):
        problems.append(
            f"записей golden_refusal {len(refusal)} != карточки "
            f"{card.get('refusal', {}).get('records')}"
        )

    accept_ids = {_record_id(record) for record in accept}
    refusal_ids = {_record_id(record) for record in refusal}
    overlap = accept_ids & refusal_ids
    if overlap:
        problems.append(
            f"id пересекаются между набором и golden_refusal: "
            f"{sorted(overlap)[:5]}"
        )

    positive_classes = {"mode_tool": 0, "file_harness": 0, "other": 0}
    null_n = 0
    actual_records: list[dict[str, Any]] = []
    for record in accept:
        tool_class, name, _ = _classify(record)
        actual_records.append(
            {
                "id": _record_id(record),
                "kind": "positive" if name is not None else "null",
                "class": tool_class if name is not None else "other",
                "positive_class": tool_class if name is not None else None,
                "expected_name": name,
                "tokens": estimate_tokens(record),
            }
        )
        if name is None:
            null_n += 1
        else:
            positive_classes[tool_class] += 1
    for name, count in positive_classes.items():
        expected_count = card.get("classes", {}).get(name, {}).get(
            "positives_n"
        )
        if expected_count != count:
            problems.append(
                f"класс {name}: positives_n {count} != карточки "
                f"{expected_count}"
            )
    if card.get("null_in_accept") != null_n:
        problems.append(
            f"null в наборе {null_n} != карточки {card.get('null_in_accept')}"
        )
    if card.get("records") != actual_records:
        problems.append(
            "класс/kind записей в карточке не совпадает с фактическим набором"
        )

    if golden_path is not None:
        try:
            golden = _load_role_file(golden_path, split="golden")
            refusal_input = (
                _load_role_file(refusal_path, split="golden_refusal")
                if refusal_path is not None
                else []
            )
            reselected, rerefusal, _ = build_accept_set(
                golden,
                refusal_input,
                seed=int(card["seed"]),
                min_null=int(card["min_null"]),
            )
        except (KeyError, TypeError, ValueError, SelectionError) as exc:
            problems.append(f"повторная сборка не выполнена: {exc}")
        else:
            expected_accept = (
                "\n".join(_canonical_line(record) for record in reselected)
                + "\n"
            ).encode("utf-8")
            expected_refusal = (
                (
                    "\n".join(
                        _canonical_line(record) for record in rerefusal
                    )
                    + "\n"
                ).encode("utf-8")
                if rerefusal
                else b""
            )
            if expected_accept != accept_data:
                problems.append(
                    "набор не совпадает с повторной сборкой (детерминизм)"
                )
            if expected_refusal != refusal_data:
                problems.append(
                    "golden_refusal не совпадает с повторным копированием"
                )
    return problems


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Стратифицированный набор приёмки R2 (offer-72)"
    )
    parser.add_argument("--golden", default=None, help="golden.jsonl роли R2")
    parser.add_argument(
        "--refusal", default=None, help="golden_refusal.jsonl (отдельный сплит)"
    )
    parser.add_argument("--out", required=True, help="набор приёмки JSONL")
    parser.add_argument(
        "--out-refusal", required=True, help="golden_refusal отдельным файлом"
    )
    parser.add_argument("--card", required=True, help="карточка набора (JSON)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--min-null", type=int, default=DEFAULT_MIN_NULL, help="минимум null"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="только проверить набор против карточки (порча байта — FAIL)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out).expanduser()
    out_refusal_path = Path(args.out_refusal).expanduser()
    card_path = Path(args.card).expanduser()
    try:
        if args.verify:
            problems = verify(
                golden_path=(
                    Path(args.golden).expanduser() if args.golden else None
                ),
                refusal_path=(
                    Path(args.refusal).expanduser() if args.refusal else None
                ),
                out_path=out_path,
                out_refusal_path=out_refusal_path,
                card_path=card_path,
            )
            if problems:
                for problem in problems:
                    sys.stdout.write(
                        f"build_r2_accept_set: verify FAIL: {problem}\n"
                    )
                return 1
            sys.stdout.write(
                "build_r2_accept_set: verify OK "
                f"accept={len(_read_jsonl(out_path))} "
                f"refusal={len(_read_jsonl(out_refusal_path))}\n"
            )
            return 0

        if not args.golden:
            raise SelectionError("--golden обязателен (кроме режима --verify)")
        golden_path = Path(args.golden).expanduser()
        golden_data = _read_bytes(golden_path)
        golden = _load_role_file(golden_path, split="golden")
        refusal_path = (
            Path(args.refusal).expanduser() if args.refusal else None
        )
        refusal_input = (
            _load_role_file(refusal_path, split="golden_refusal")
            if refusal_path is not None
            else []
        )
        accept, refusal_out, summary = build_accept_set(
            golden,
            refusal_input,
            seed=int(args.seed),
            min_null=int(args.min_null),
        )
        accept_data = (
            "\n".join(_canonical_line(record) for record in accept) + "\n"
        ).encode("utf-8")
        refusal_data = (
            (
                "\n".join(
                    _canonical_line(record) for record in refusal_out
                )
                + "\n"
            ).encode("utf-8")
            if refusal_out
            else b""
        )
        _write_bytes_atomic(out_path, accept_data)
        _write_bytes_atomic(out_refusal_path, refusal_data)
        card = {
            "schema": CARD_SCHEMA,
            "created_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "tool": "build_r2_accept_set",
            "golden": {
                "path": str(golden_path),
                "sha256": _sha256_bytes(golden_data),
                "bytes": len(golden_data),
                "records": len(golden),
            },
            "accept": {
                "path": str(out_path),
                "sha256": _sha256_bytes(accept_data),
                "bytes": len(accept_data),
                "records": len(accept),
            },
            "refusal": {
                "provided": refusal_path is not None,
                "input_path": str(refusal_path) if refusal_path else None,
                "input_sha256": (
                    _sha256_bytes(_read_bytes(refusal_path))
                    if refusal_path is not None
                    else None
                ),
                "path": str(out_refusal_path),
                "sha256": _sha256_bytes(refusal_data),
                "bytes": len(refusal_data),
                "records": len(refusal_out),
            },
            **summary,
        }
        card_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = card_path.with_name(card_path.name + ".tmp")
        tmp.write_text(
            json.dumps(card, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, card_path)
        sys.stdout.write(
            "build_r2_accept_set: "
            f"accept={len(accept)} positives={summary['selection']['positives_included']} "
            f"null={summary['selection']['null_selected']} "
            f"refusal={len(refusal_out)} "
            f"classes mode_tool={summary['classes']['mode_tool']['positives_n']} "
            f"file_harness={summary['classes']['file_harness']['positives_n']} "
            f"other={summary['classes']['other']['positives_n']} "
            f"sha256={_sha256_bytes(accept_data)}\n"
        )
        return 0
    except SelectionError as exc:
        sys.stderr.write(f"build_r2_accept_set: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
