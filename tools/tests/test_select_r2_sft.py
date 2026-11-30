"""Тесты детерминированного отбора R2-SFT (offer-72, W3-3).

Проверяется: бюджет токенов по ``len/4``, приоритет позитивов над null,
порядок классов (режимные инструменты первыми), дедуп по
``meta.replica_sha256``, побайтовая детерминированность двух прогонов и
``--verify`` с падением на порче одного байта.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import select_r2_sft  # noqa: E402


def _record(
    index: int,
    expected: dict[str, Any] | None,
    *,
    replica: str | None = None,
    user_text: str = "р" * 200,
) -> dict[str, Any]:
    content = (
        json.dumps(expected, ensure_ascii=False, sort_keys=True)
        if expected is not None
        else "null"
    )
    meta: dict[str, Any] = {
        "source": "test",
        "role_contract": "axiom/role-sft-v1",
        "split": "train",
        "expected": expected,
    }
    if replica is not None:
        meta["replica_sha256"] = replica
    return {
        "id": f"r2-{index:012x}",
        "role": "R2",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": content},
        ],
        "meta": meta,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True)
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )


def _run(
    tmp: Path,
    records: list[dict[str, Any]],
    *,
    budget: int = 8_000_000,
    seed: int = 1337,
    out_name: str = "selected.jsonl",
    card_name: str = "card.json",
) -> tuple[int, Path, Path]:
    input_path = tmp / "train.jsonl"
    _write_jsonl(input_path, records)
    out_path = tmp / out_name
    card_path = tmp / card_name
    code = select_r2_sft.main(
        [
            "--input", str(input_path),
            "--budget-tokens", str(budget),
            "--seed", str(seed),
            "--out", str(out_path),
            "--card", str(card_path),
        ]
    )
    return code, out_path, card_path


def test_selection_two_runs_are_byte_identical(tmp_path: Path) -> None:
    records = [
        _record(i, {"name": "read_file", "arguments": {"path": "x"}})
        for i in range(5)
    ] + [_record(100 + i, None) for i in range(20)]
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    code_a, out_a, card_a = _run(first, records)
    code_b, out_b, card_b = _run(second, records)
    assert code_a == 0 and code_b == 0
    assert out_a.read_bytes() == out_b.read_bytes()
    left = json.loads(card_a.read_text(encoding="utf-8"))
    right = json.loads(card_b.read_text(encoding="utf-8"))
    left.pop("created_at")
    right.pop("created_at")
    # Пути к каталогам разные — сравниваем содержательные поля.
    left["input"].pop("path")
    right["input"].pop("path")
    left["output"].pop("path")
    right["output"].pop("path")
    assert left == right


def test_selection_budget_and_positive_priority(tmp_path: Path) -> None:
    positives = [
        _record(
            index,
            {"name": "spine_lint", "arguments": {"path": "."}},
        )
        for index in range(180)
    ]
    nulls = [_record(1000 + index, None) for index in range(20)]
    code, _, _ = _run(tmp_path, positives + nulls, budget=10_000_000)
    assert code == 0
    selected, summary = select_r2_sft.select(
        positives + nulls, budget_tokens=10_000_000, seed=1337
    )
    assert summary["selection"]["positives_selected"] == 180
    first_tokens = sum(
        select_r2_sft.estimate_tokens(record) for record in selected[:3]
    )
    subset, sub_summary = select_r2_sft.select(
        positives + nulls, budget_tokens=first_tokens, seed=1337
    )
    assert [record["id"] for record in subset] == [
        record["id"] for record in selected[:3]
    ]
    assert sub_summary["tokens"]["selected"] <= first_tokens
    assert sub_summary["selection"]["positives_selected"] == 3
    assert sub_summary["selection"]["null_selected"] == 0


def test_selection_orders_mode_tools_first(tmp_path: Path) -> None:
    records = [
        _record(0, {"name": "read_file", "arguments": {"path": "x"}}),
        _record(1, {"name": "web_fetch", "arguments": {"url": "https://x"}}),
        _record(2, {"name": "spine_lint", "arguments": {"path": "."}}),
        _record(3, {"name": "mode_status", "arguments": {"mode": "design"}}),
        _record(4, {"name": "edit_file", "arguments": {"path": "x"}}),
        _record(5, {"name": "fitness_check", "arguments": {"path": "."}}),
        _record(6, None),
        _record(7, None),
    ]
    selected, summary = select_r2_sft.select(
        records, budget_tokens=10_000_000, seed=1337
    )
    names = [
        record["meta"]["expected"]["name"]
        if record["meta"]["expected"] is not None
        else None
        for record in selected
    ]
    mode_tools = {
        "spine_lint",
        "mode_status",
        "fitness_check",
    }
    assert names[:3] and set(names[:3]) <= mode_tools
    assert set(names[3:5]) == {"edit_file", "read_file"}
    assert names[5] == "web_fetch"
    assert names[6:] == [None, None]
    assert summary["classes"]["mode_tool"]["positives_selected"] == 3
    assert summary["classes"]["file_harness"]["positives_selected"] == 2
    assert summary["classes"]["other"]["positives_selected"] == 1


def test_selection_dedups_by_replica_sha256(tmp_path: Path) -> None:
    records = [
        _record(0, {"name": "read_file", "arguments": {"path": "x"}}, replica="same"),
        _record(1, {"name": "read_file", "arguments": {"path": "y"}}, replica="same"),
        _record(2, None, replica="unique-a"),
        _record(3, None),
    ]
    selected, summary = select_r2_sft.select(
        records, budget_tokens=10_000_000, seed=1337
    )
    assert summary["dedup"]["duplicates_dropped"] == 1
    assert summary["dedup"]["missing_replica_sha256"] == 1
    assert len(selected) == 3
    kept = {record["id"] for record in selected}
    assert len(kept & {"r2-000000000000", "r2-000000000001"}) == 1
    assert {"r2-000000000002", "r2-000000000003"} <= kept


def test_selection_dedup_prefers_positive_over_null() -> None:
    records = [
        _record(0, None, replica="same"),
        _record(1, {"name": "read_file", "arguments": {"path": "x"}}, replica="same"),
    ]
    selected, summary = select_r2_sft.select(
        records, budget_tokens=10_000_000, seed=1337
    )
    assert summary["dedup"]["duplicates_dropped"] == 1
    assert [record["id"] for record in selected] == ["r2-000000000001"]
    assert summary["selection"]["positives_selected"] == 1


def test_verify_ok_and_corrupted_byte_fails(tmp_path: Path) -> None:
    records = [
        _record(i, {"name": "read_file", "arguments": {"path": "x"}})
        for i in range(5)
    ] + [_record(100 + i, None) for i in range(10)]
    code, out_path, card_path = _run(tmp_path, records)
    assert code == 0
    ok = select_r2_sft.main(
        [
            "--verify",
            "--input", str(tmp_path / "train.jsonl"),
            "--out", str(out_path),
            "--card", str(card_path),
        ]
    )
    assert ok == 0
    data = bytearray(out_path.read_bytes())
    data[len(data) // 2] ^= 0x01
    out_path.write_bytes(bytes(data))
    failed = select_r2_sft.main(
        [
            "--verify",
            "--input", str(tmp_path / "train.jsonl"),
            "--out", str(out_path),
            "--card", str(card_path),
        ]
    )
    assert failed == 1


def test_card_counts_tokens_and_budget(tmp_path: Path) -> None:
    records = [
        _record(i, {"name": "read_file", "arguments": {"path": "x"}})
        for i in range(4)
    ] + [_record(100 + i, None) for i in range(4)]
    code, out_path, card_path = _run(
        tmp_path, records, budget=sum(select_r2_sft.estimate_tokens(r) for r in records)
    )
    assert code == 0
    card = json.loads(card_path.read_text(encoding="utf-8"))
    written = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert card["output"]["records"] == len(written)
    assert card["tokens"]["selected"] == sum(
        select_r2_sft.estimate_tokens(record) for record in written
    )
    assert card["tokens"]["within_budget"] is True
    assert card["gates"]["budget_ok"] is True
    assert card["input"]["records"] == len(records)
