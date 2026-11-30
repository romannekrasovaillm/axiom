"""Тесты стратифицированного набора приёмки R2 (offer-72, W3-3).

Проверяется: все позитивы golden входят в набор, null-выборка детерминирована
по seed и не меньше 150, ``golden_refusal`` живёт отдельным файлом и не
пересекается по id, классы ``mode_tool``/``file_harness``/``other`` выписаны в
карточку с адресом источника, два прогона байт-идентичны (кроме ``created_at``),
``--verify`` падает на порче одного байта.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_r2_accept_set  # noqa: E402


def _record(
    index: int,
    expected: dict[str, Any] | None,
    *,
    replica: str | None = None,
    split: str = "golden",
) -> dict[str, Any]:
    content = (
        json.dumps(expected, ensure_ascii=False, sort_keys=True)
        if expected is not None
        else "null"
    )
    meta: dict[str, Any] = {
        "source": "test",
        "role_contract": "axiom/role-sft-v1",
        "split": split,
        "expected": expected,
    }
    if replica is not None:
        meta["replica_sha256"] = replica
    if expected is None and split == "golden":
        meta["notes"] = "real_refusal"
    if split == "golden_refusal":
        meta["synthetic"] = True
        meta["notes"] = "golden_refusal"
    return {
        "id": f"r2-{index:012x}",
        "role": "R2",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "р" * 80},
            {"role": "assistant", "content": content},
        ],
        "meta": meta,
    }


def _golden() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    index = 0
    for name, arguments in (
        ("spine_lint", {"path": "."}),
        ("fitness_check", {"path": "."}),
        ("adr_new", {"title": "x"}),
    ):
        records.append(
            _record(index, {"name": name, "arguments": arguments})
        )
        index += 1
    for name, arguments in (
        ("read_file", {"path": "x"}),
        ("write_file", {"path": "x", "content": "y"}),
        ("edit_file", {"path": "x", "old_string": "a", "new_string": "b"}),
        ("grep", {"pattern": "x", "path": "."}),
        ("glob", {"pattern": "*.py"}),
        ("web_fetch", {"url": "https://x"}),
        ("tool_search", {"query": "q"}),
    ):
        records.append(
            _record(index, {"name": name, "arguments": arguments})
        )
        index += 1
    for _ in range(160):
        records.append(_record(index, None))
        index += 1
    return records


def _refusal() -> list[dict[str, Any]]:
    return [
        _record(9000 + index, None, split="golden_refusal")
        for index in range(5)
    ]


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
    golden: list[dict[str, Any]],
    refusal: list[dict[str, Any]],
    *,
    seed: int = 1337,
    out_name: str = "accept.jsonl",
    refusal_name: str = "accept-refusal.jsonl",
    card_name: str = "card.json",
) -> tuple[int, Path, Path, Path]:
    golden_path = tmp / "golden.jsonl"
    refusal_path = tmp / "golden_refusal.jsonl"
    _write_jsonl(golden_path, golden)
    _write_jsonl(refusal_path, refusal)
    out_path = tmp / out_name
    refusal_out = tmp / refusal_name
    card_path = tmp / card_name
    code = build_r2_accept_set.main(
        [
            "--golden", str(golden_path),
            "--refusal", str(refusal_path),
            "--out", str(out_path),
            "--out-refusal", str(refusal_out),
            "--card", str(card_path),
            "--seed", str(seed),
            "--min-null", "150",
        ]
    )
    return code, out_path, refusal_out, card_path


def test_accept_set_all_positives_plus_150_null(tmp_path: Path) -> None:
    code, out_path, refusal_out, card_path = _run(
        tmp_path, _golden(), _refusal()
    )
    assert code == 0
    accept = [json.loads(line) for line in out_path.read_text().splitlines()]
    refusal = [
        json.loads(line) for line in refusal_out.read_text().splitlines()
    ]
    assert len(accept) == 160  # 10 позитивов + 150 null
    assert len(refusal) == 5
    positives = [
        record for record in accept if record["meta"]["expected"] is not None
    ]
    assert len(positives) == 10
    accept_ids = {record["id"] for record in accept}
    assert not accept_ids & {record["id"] for record in refusal}
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["selection"]["positives_included"] == 10
    assert card["selection"]["null_selected"] == 150
    assert card["null_in_accept"] == 150
    assert card["classes"]["mode_tool"]["positives_n"] == 3
    assert card["classes"]["file_harness"]["positives_n"] == 5
    assert card["classes"]["other"]["positives_n"] == 2
    assert card["refusal"]["records"] == 5
    assert card["gates"]["golden_refusal_separate"] is True
    assert card["class_lists"]["mode_tool"] == [
        "spine_lint",
        "fitness_check",
        "adr_new",
        "mode_status",
        "kb_search",
    ]
    assert "ADR-070" in card["class_source"]
    assert "ADR-089" in card["class_source"]
    assert card["records"][0]["class"] == "mode_tool"
    for entry in card["records"]:
        assert entry["class"] in {"mode_tool", "file_harness", "other"}
        if entry["kind"] == "null":
            assert entry["positive_class"] is None
        else:
            assert entry["positive_class"] == entry["class"]


def test_accept_set_two_runs_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    golden = _golden()
    refusal = _refusal()
    code_a, out_a, refusal_a, card_a = _run(first, golden, refusal)
    code_b, out_b, refusal_b, card_b = _run(second, golden, refusal)
    assert code_a == 0 and code_b == 0
    assert out_a.read_bytes() == out_b.read_bytes()
    assert refusal_a.read_bytes() == refusal_b.read_bytes()
    left = json.loads(card_a.read_text(encoding="utf-8"))
    right = json.loads(card_b.read_text(encoding="utf-8"))
    left.pop("created_at")
    right.pop("created_at")
    for side in (left, right):
        side["golden"].pop("path")
        side["accept"].pop("path")
        side["refusal"].pop("path")
        side["refusal"].pop("input_path")
    assert left == right


def test_accept_set_seed_changes_null_sample_only(tmp_path: Path) -> None:
    golden = _golden()
    refusal = _refusal()
    code_a, out_a, _, _ = _run(
        tmp_path, golden, refusal, seed=1337, out_name="a.jsonl",
        refusal_name="a-refusal.jsonl", card_name="a-card.json",
    )
    code_b, out_b, _, _ = _run(
        tmp_path, golden, refusal, seed=2024, out_name="b.jsonl",
        refusal_name="b-refusal.jsonl", card_name="b-card.json",
    )
    assert code_a == 0 and code_b == 0
    left = [json.loads(line) for line in out_a.read_text().splitlines()]
    right = [json.loads(line) for line in out_b.read_text().splitlines()]
    left_pos = [r["id"] for r in left if r["meta"]["expected"] is not None]
    right_pos = [r["id"] for r in right if r["meta"]["expected"] is not None]
    left_null = [r["id"] for r in left if r["meta"]["expected"] is None]
    right_null = [r["id"] for r in right if r["meta"]["expected"] is None]
    assert left_pos == right_pos
    assert left_null != right_null


def test_accept_set_verify_ok_and_corruption_fails(tmp_path: Path) -> None:
    code, out_path, refusal_out, card_path = _run(
        tmp_path, _golden(), _refusal()
    )
    assert code == 0
    ok = build_r2_accept_set.main(
        [
            "--verify",
            "--golden", str(tmp_path / "golden.jsonl"),
            "--refusal", str(tmp_path / "golden_refusal.jsonl"),
            "--out", str(out_path),
            "--out-refusal", str(refusal_out),
            "--card", str(card_path),
        ]
    )
    assert ok == 0
    data = bytearray(out_path.read_bytes())
    data[len(data) // 2] ^= 0x01
    out_path.write_bytes(bytes(data))
    failed = build_r2_accept_set.main(
        [
            "--verify",
            "--golden", str(tmp_path / "golden.jsonl"),
            "--refusal", str(tmp_path / "golden_refusal.jsonl"),
            "--out", str(out_path),
            "--out-refusal", str(refusal_out),
            "--card", str(card_path),
        ]
    )
    assert failed == 1


def test_accept_set_refusal_id_collision_is_input_error(tmp_path: Path) -> None:
    golden = _golden()
    refusal = [_record(0, None, split="golden_refusal")]
    code, _, _, _ = _run(tmp_path, golden, refusal)
    assert code == 2


def test_accept_set_refusal_must_be_null_records(tmp_path: Path) -> None:
    golden = _golden()
    refusal = [
        _record(
            9000,
            {"name": "read_file", "arguments": {"path": "x"}},
            split="golden_refusal",
        )
    ]
    code, _, _, _ = _run(tmp_path, golden, refusal)
    assert code == 2
