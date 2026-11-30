#!/usr/bin/env python3
"""Детерминированный отбор R2-SFT из ``r2-mined-v2`` под бюджет токенов.

Задача W3-3 (offer-72, ADR-089 п. 3): из ``train.jsonl`` выбрать не более
``--budget-tokens`` (ADR-071: 8M для R2).  Порядок отбора:

1. дедуп по ``meta.replica_sha256`` (одна реплика — одна запись; при
   отсутствии признака ключом служит ``id``, это считается в карточке);
2. сначала **все позитивы** — режимные инструменты первыми, затем файловый
   харнесс, затем прочие; внутри класса — детерминированный порядок
   ``sha256(seed|id|replica_sha256)``;
3. затем ``null`` в том же детерминированном порядке до исчерпания бюджета.

Оценка токенов — конвенция репозитория ``len(content)/4`` (как
``tools/collect_role_datasets.py``): сумма длин ``content`` всех сообщений
записи, делённая на 4.  Это прокси, а не токенизатор; карточка это фиксирует.

``--verify`` перечитывает карточку и выход: сверяет sha256, размер, число
записей и сумму токенов.  Порча одного байта выхода даёт FAIL (код 1), а не
молчаливый PASS.  Если задан ``--input``, отбор повторяется в памяти и
сравнивается с выходом побайтно — это проверка детерминизма.

CLI::

    python3 tools/select_r2_sft.py \\
        --input ~/gb10-shared/datasets/r2-mined-v2/train.jsonl \\
        --budget-tokens 8000000 --seed 1337 \\
        --out .../train-selected.jsonl --card .../train-selected-card.json

    python3 tools/select_r2_sft.py --verify \\
        --input .../train.jsonl --out .../train-selected.jsonl \\
        --card .../train-selected-card.json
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

CARD_SCHEMA = "axiom-r2-sft-selection-card/1"
CHARS_PER_TOKEN = 4
TOKEN_MEASURE = (
    "len(content)/4: сумма len(content) по messages, деление на 4 "
    "(конвенция tools/collect_role_datasets.py)"
)
DEDUP_KEY = (
    "meta.replica_sha256; при отсутствии признака — id "
    "(счётчик missing_replica_sha256 в карточке)"
)


class SelectionError(RuntimeError):
    """Ошибка входа/отбора: код выхода 2, без частичного результата."""


# ---------------------------------------------------------------------------
# Ввод-вывод
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SelectionError(f"не читается {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = _read_bytes(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SelectionError(f"{path}: не UTF-8: {exc}") from exc
    records: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SelectionError(f"{path}:{number}: не JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise SelectionError(f"{path}:{number}: запись не объект")
        records.append(record)
    return records


def _canonical_line(record: dict[str, Any]) -> str:
    return json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> bytes:
    lines = [_canonical_line(record) for record in records]
    data = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    _write_bytes_atomic(path, data)
    return data


def _write_card(path: Path, card: dict[str, Any]) -> None:
    data = (
        json.dumps(card, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    _write_bytes_atomic(path, data)


# ---------------------------------------------------------------------------
# Записи и оценка
# ---------------------------------------------------------------------------


def estimate_tokens(record: dict[str, Any]) -> int:
    """Оценка токенов записи по конвенции ``len(content)/4``."""
    chars = 0
    messages = record.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                chars += len(content)
    return max(0, int(round(chars / CHARS_PER_TOKEN)))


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
            f"запись {record.get('id')!r}: meta.expected не по $defs/r2_call "
            "(null | {name, arguments})"
        )
    return expected


def _replica_key(record: dict[str, Any]) -> tuple[str, bool]:
    """Ключ дедупа и признак «replica_sha256 отсутствует»."""
    meta = _meta(record)
    value = meta.get("replica_sha256")
    if isinstance(value, str) and value:
        return value, False
    return f"id:{_record_id(record)}", True


def _tie_key(seed: int, record: dict[str, Any], replica: str) -> str:
    return _sha256_bytes(
        f"{seed}|{_record_id(record)}|{replica}".encode("utf-8")
    )


def _load_input(path: Path) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    if not records:
        raise SelectionError(f"{path}: нет записей")
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        role = record.get("role")
        if str(role).upper() != "R2":
            raise SelectionError(
                f"{path}:{index}: role={role!r}, ожидается R2 "
                "(в отбор R2-SFT попадают только записи роли R2)"
            )
        record_id = _record_id(record)
        if record_id in seen_ids:
            raise SelectionError(f"{path}:{index}: дубль id {record_id}")
        seen_ids.add(record_id)
        _expected(record)  # валидация оракула
    return records


# ---------------------------------------------------------------------------
# Отбор
# ---------------------------------------------------------------------------


def select(
    records: list[dict[str, Any]],
    *,
    budget_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Детерминированный отбор; возвращает записи и карточку (без created_at)."""
    if budget_tokens <= 0:
        raise SelectionError("--budget-tokens должен быть > 0")

    duplicates = 0
    missing_replica = 0
    kept: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def dedup_preference(record: dict[str, Any]) -> tuple[int, int, str]:
        """При равном replica_sha256 позитив важнее null, затем класс."""
        expected = _expected(record)
        replica, _ = _replica_key(record)
        tie = _tie_key(seed, record, replica)
        if expected is None:
            return (1, 0, tie)
        name = expected.get("name") if isinstance(expected, dict) else None
        rank = {"mode_tool": 0, "file_harness": 1, "other": 2}[
            roles.r2_tool_class(name)
        ]
        return (0, rank, tie)

    for record in sorted(records, key=dedup_preference):
        replica, missing = _replica_key(record)
        missing_replica += int(missing)
        if replica in seen_keys:
            duplicates += 1
            continue
        seen_keys.add(replica)
        kept.append(record)

    positives: list[dict[str, Any]] = []
    nulls: list[dict[str, Any]] = []
    for record in kept:
        expected = _expected(record)
        target = positives if expected is not None else nulls
        target.append(record)

    def positive_sort_key(record: dict[str, Any]) -> tuple[int, str]:
        expected = _expected(record)
        name = expected.get("name") if isinstance(expected, dict) else None
        rank = {
            "mode_tool": 0,
            "file_harness": 1,
            "other": 2,
        }[roles.r2_tool_class(name)]
        return rank, _tie_key(seed, record, _replica_key(record)[0])

    def null_sort_key(record: dict[str, Any]) -> str:
        return _tie_key(seed, record, _replica_key(record)[0])

    positives.sort(key=positive_sort_key)
    nulls.sort(key=null_sort_key)

    selected: list[dict[str, Any]] = []
    used = 0
    positives_dropped = 0
    positives_tokens = 0
    class_totals: dict[str, int] = {
        "mode_tool": 0,
        "file_harness": 0,
        "other": 0,
    }
    for record in positives:
        expected = _expected(record)
        name = expected.get("name") if isinstance(expected, dict) else None
        class_name = roles.r2_tool_class(name)
        class_totals[class_name] += 1
        tokens = estimate_tokens(record)
        if used + tokens <= budget_tokens:
            selected.append(record)
            used += tokens
            positives_tokens += tokens
        else:
            positives_dropped += 1

    null_selected = 0
    null_tokens = 0
    null_skipped = 0
    for record in nulls:
        tokens = estimate_tokens(record)
        if used + tokens <= budget_tokens:
            selected.append(record)
            used += tokens
            null_tokens += tokens
            null_selected += 1
        else:
            null_skipped += 1

    class_selected: dict[str, dict[str, int]] = {
        class_name: {"positives_selected": 0, "tokens": 0}
        for class_name in class_totals
    }
    for record in selected:
        expected = _expected(record)
        if expected is None:
            continue
        name = expected.get("name") if isinstance(expected, dict) else None
        class_name = roles.r2_tool_class(name)
        class_selected[class_name]["positives_selected"] += 1
        class_selected[class_name]["tokens"] += estimate_tokens(record)

    positives_total = len(positives)
    null_total = len(nulls)
    summary = {
        "dedup": {
            "key": DEDUP_KEY,
            "prefer": (
                "позитив важнее null; внутри — mode_tool, file_harness, "
                "other; затем sha256(seed|id|replica_sha256)"
            ),
            "duplicates_dropped": duplicates,
            "missing_replica_sha256": missing_replica,
            "records_after_dedup": len(kept),
        },
        "selection": {
            "order": (
                "positives first (mode_tool, file_harness, other), "
                "then null; within class sha256(seed|id|replica_sha256)"
            ),
            "positives_total": positives_total,
            "positives_selected": positives_total - positives_dropped,
            "positives_dropped_by_budget": positives_dropped,
            "null_total": null_total,
            "null_selected": null_selected,
            "null_skipped_by_budget": null_skipped,
            "budget_shortfall": bool(
                positives_dropped or null_skipped
            ),
        },
        "tokens": {
            "selected": used,
            "positives": positives_tokens,
            "null": null_tokens,
            "budget": budget_tokens,
            "within_budget": bool(used <= budget_tokens),
        },
        "classes": {
            class_name: {
                "positives_total": class_totals[class_name],
                "positives_selected": class_selected[class_name][
                    "positives_selected"
                ],
                "tokens_selected": class_selected[class_name]["tokens"],
            }
            for class_name in class_totals
        },
        "gates": {
            "budget_ok": bool(used <= budget_tokens),
            "positives_all_selected": bool(positives_dropped == 0),
        },
    }
    return selected, summary


# ---------------------------------------------------------------------------
# Верификация
# ---------------------------------------------------------------------------


def verify(
    *,
    input_path: Optional[Path],
    out_path: Path,
    card_path: Path,
) -> list[str]:
    """Сверка выхода с карточкой; пустой список — OK."""
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return [f"карточка не читается: {exc}"]
    except json.JSONDecodeError as exc:
        return [f"карточка не JSON: {exc}"]
    if not isinstance(card, dict) or card.get("schema") != CARD_SCHEMA:
        return [f"карточка не схемы {CARD_SCHEMA}"]

    problems: list[str] = []
    data = _read_bytes(out_path)
    expected_output = card.get("output")
    if not isinstance(expected_output, dict):
        return ["карточка без output"]
    actual_sha = _sha256_bytes(data)
    if expected_output.get("sha256") != actual_sha:
        problems.append(
            f"sha256 выхода {actual_sha} != карточки "
            f"{expected_output.get('sha256')}"
        )
    if expected_output.get("bytes") != len(data):
        problems.append(
            f"размер выхода {len(data)} != карточки "
            f"{expected_output.get('bytes')}"
        )
    try:
        records = _read_jsonl(out_path)
    except SelectionError as exc:
        return problems + [str(exc)]

    if expected_output.get("records") != len(records):
        problems.append(
            f"записей {len(records)} != карточки "
            f"{expected_output.get('records')}"
        )
    tokens = sum(estimate_tokens(record) for record in records)
    card_tokens = card.get("tokens", {}).get("selected")
    if card_tokens != tokens:
        problems.append(f"токенов {tokens} != карточки {card_tokens}")
    budget = card.get("tokens", {}).get("budget")
    if isinstance(budget, int) and tokens > budget:
        problems.append(f"токенов {tokens} больше бюджета {budget}")

    if input_path is not None:
        try:
            input_records = _load_input(input_path)
            reselected, _ = select(
                input_records,
                budget_tokens=int(card["tokens"]["budget"]),
                seed=int(card["seed"]),
            )
        except (KeyError, TypeError, ValueError, SelectionError) as exc:
            problems.append(f"повторный отбор не выполнен: {exc}")
        else:
            expected_bytes = (
                "\n".join(_canonical_line(record) for record in reselected)
                + "\n"
            ).encode("utf-8")
            if expected_bytes != data:
                problems.append(
                    "выход не совпадает с повторным отбором (детерминизм)"
                )
    return problems


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Детерминированный отбор R2-SFT под бюджет токенов (offer-72)"
    )
    parser.add_argument("--input", default=None, help="train.jsonl (роль R2)")
    parser.add_argument(
        "--budget-tokens", type=int, default=8_000_000, help="бюджет токенов"
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", required=True, help="выходной JSONL")
    parser.add_argument("--card", required=True, help="карточка отбора (JSON)")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="только проверить выход против карточки (порча байта — FAIL)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out).expanduser()
    card_path = Path(args.card).expanduser()
    try:
        if args.verify:
            input_path = Path(args.input).expanduser() if args.input else None
            problems = verify(
                input_path=input_path,
                out_path=out_path,
                card_path=card_path,
            )
            if problems:
                for problem in problems:
                    sys.stdout.write(f"select_r2_sft: verify FAIL: {problem}\n")
                return 1
            sys.stdout.write(
                f"select_r2_sft: verify OK records={len(_read_jsonl(out_path))} "
                f"sha256={_sha256_bytes(_read_bytes(out_path))}\n"
            )
            return 0

        if not args.input:
            raise SelectionError("--input обязателен (кроме режима --verify)")
        input_path = Path(args.input).expanduser()
        input_data = _read_bytes(input_path)
        input_sha = _sha256_bytes(input_data)
        records = _load_input(input_path)
        selected, summary = select(
            records,
            budget_tokens=int(args.budget_tokens),
            seed=int(args.seed),
        )
        if not selected:
            raise SelectionError(
                "отбор пуст: бюджет меньше первой записи или нет записей"
            )
        output_data = _write_jsonl(out_path, selected)
        output_sha = _sha256_bytes(output_data)
        card = {
            "schema": CARD_SCHEMA,
            "created_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "tool": "select_r2_sft",
            "seed": int(args.seed),
            "budget_tokens": int(args.budget_tokens),
            "token_measure": TOKEN_MEASURE,
            "class_source": roles.R2_CLASS_SOURCE,
            "class_lists": {
                "mode_tool": list(roles.R2_MODE_TOOL_SCHEMAS),
                "file_harness": list(roles.R2_FILE_HARNESS_TOOLS),
            },
            "input": {
                "path": str(input_path),
                "sha256": input_sha,
                "bytes": len(input_data),
                "records": len(records),
            },
            "output": {
                "path": str(out_path),
                "sha256": output_sha,
                "bytes": len(output_data),
                "records": len(selected),
            },
            **summary,
        }
        _write_card(card_path, card)
        tokens = card["tokens"]
        selection = card["selection"]
        classes = card["classes"]
        sys.stdout.write(
            "select_r2_sft: "
            f"records={len(selected)} tokens={tokens['selected']}"
            f"/{tokens['budget']} "
            f"positives={selection['positives_selected']}"
            f"/{selection['positives_total']} "
            f"null={selection['null_selected']} "
            f"dedup_dropped={card['dedup']['duplicates_dropped']} "
            f"sha256={output_sha}\n"
        )
        sys.stdout.write(
            "select_r2_sft: classes "
            + " ".join(
                f"{name}={classes[name]['positives_selected']}"
                f"/{classes[name]['positives_total']}"
                f"({classes[name]['tokens_selected']}t)"
                for name in ("mode_tool", "file_harness", "other")
            )
            + "\n"
        )
        return 0
    except SelectionError as exc:
        sys.stderr.write(f"select_r2_sft: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
