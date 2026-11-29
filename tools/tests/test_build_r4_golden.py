"""Тесты сборщика golden R4 v2 (W2-4, 29.11.2026).

Проверяется то, что заявлено в отчёте ``docs/reviews/W2-R4-GOLDEN-2026-11-29.ru.md``:

* запись строится из реальной строки артефакта: ``quote`` — дословная подстрока,
  ``line`` — её номер, ``source_id`` — реальный идентификатор;
* каждая запись проходит ``eval_roles.evaluate_r4`` (coverage, id_match,
  quote_substring, comment_len_ok, line_exists) и валидатор
  ``build_role_sft.validate_record``;
* ``finding_id`` пересчитывается из ``sha256(rule|file|line|quote)[:12]``;
* дедуп по ``(source_id, quote)`` и уникальность ``id``;
* два прогона с одним seed дают побайтно те же jsonl/ids и карточку без
  ``created_at``;
* порча 1 байта → ``verify`` exit 2 и имя файла в сообщении;
* AD-12: ``--check-train-ids`` даёт 0 на чистом train и exit 2 на пересечении;
* карточка несёт sha256 источников, распределение по типам и не содержит
  абсолютных домашних путей.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_r4_golden as golden  # noqa: E402
import build_role_sft as role_sft  # noqa: E402
import eval_roles  # noqa: E402


FIXTURE_FILES = {
    "evidence/facts/fact.json": json.dumps(
        {
            "schema": "test-fact/1",
            "status": "PASS",
            "metrics": {"json_valid": 0.95, "records": 150, "errors": 0},
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    "evidence/facts/S-001.jsonl": (
        '{"fact":"overlap_count","value":0,"unit":"count","sensor":"S-001",'
        '"status":"ok","ts":"2026-11-29T00:00:00+03:00"}\n'
        '{"fact":"overlap_count","value":0,"unit":"count","sensor":"S-001",'
        '"status":"ok","ts":"2026-11-29T00:00:00+03:00"}\n'
        '{"fact":"holdout_sha256","value":"abc123","unit":"sha256","sensor":"S-016",'
        '"status":"ok","ts":"2026-11-29T00:00:01+03:00"}\n'
    ),
    "evidence/runs/run.json": json.dumps(
        {
            "schema": "test-run/1",
            "step": "step-000001",
            "result": {"loss": 1.25, "status": "done", "tokens_seen": 4096},
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    "docs/reviews/review.md": (
        "# Тест\n\n"
        "- Статус: PASS при n = 150, решение ADR-080 (C-001).\n"
        "- Провал: FAIL на n = 12, порог 0,95 (S-016).\n"
        "\n"
        "| Метрика | Факт | Вердикт |\n"
        "|---|---|---|\n"
        "| json_valid | 0,95 | PASS (ADR-080) |\n"
    ),
    "model/AD-1-test.md": (
        "---\n"
        "id: AD-1\n"
        "status: ADOPTED\n"
        "---\n\n"
        "- **Rule**: порог 0.95 при verified_by C-001 (ADR-080).\n"
    ),
}


def make_fixture(root: Path) -> Path:
    for rel, content in FIXTURE_FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def build(root: Path, *, target: int = 10, seed: int = 1337):
    result = golden.build_dataset(root, seed=seed, target=target)
    return result


def test_records_are_mechanical_and_pass_validators(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    result = build(root, target=10)
    assert result.records, "ни одной записи не собрано"
    assert set(result.card["source_types"]) == {
        "facts_json",
        "runs_json",
        "reviews_md",
        "model_md",
        "facts_jsonl",
    }
    assert all(result.card["source_types"].values())
    assert result.card["self_check"]["metrics"]["passed"] is True
    for name in ("coverage", "id_match", "quote_substring", "comment_len_ok", "line_exists"):
        assert result.card["self_check"]["metrics"][name] == 1.0

    for record in result.records:
        assert role_sft.validate_record(record) == []
        item = record["meta"]["expected"][0]
        assert item["quote"] in (root / item["file"]).read_text(encoding="utf-8").splitlines()[item["line"] - 1]
        assert item["file"] in item["ru_comment"] and str(item["line"]) in item["ru_comment"]
        assert 1 <= len(item["ru_comment"]) <= 200
        expected_id = "F-" + hashlib.sha256(
            f"{record['meta']['rule']}|{item['file']}|{item['line']}|{item['quote']}".encode("utf-8")
        ).hexdigest()[:12]
        assert item["finding_id"] == expected_id
        sample = {
            "id": record["id"],
            "user_text": record["messages"][1]["content"],
            "expected": record["meta"]["expected"],
            "content": record["messages"][2]["content"],
        }
        metrics = eval_roles.evaluate_r4([sample])
        assert metrics["passed"] is True
        assert metrics["schema_valid"] == 1.0


def test_dedup_by_source_id_and_quote(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    result = build(root, target=10)
    keys = [(record["meta"]["source_id"], record["meta"]["expected"][0]["quote"]) for record in result.records]
    assert len(keys) == len(set(keys))
    assert len({record["id"] for record in result.records}) == len(result.records)
    # В S-001 две одинаковые строки — запись должна остаться одна.
    facts = [record for record in result.records if record["meta"]["source_type"] == "facts_jsonl"]
    overlap = [record for record in facts if record["meta"]["source_id"] == "S-001.overlap_count"]
    assert len(overlap) == 1


def test_source_composition_and_card(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    result = build(root, target=10)
    card = result.card
    assert card["n"] == len(result.records)
    assert sum(card["source_types"].values()) == card["n"]
    assert sum(source["records"] for source in card["sources"]) == card["n"]
    for source in card["sources"]:
        path = root / source["path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    assert card["policy"]["synthetic_in_golden"] is False
    assert card["policy"]["llm_used"] is False
    assert card["ad12"]["status"] == "pending_stand"
    assert "check-train-ids" in card["ad12"]["command"]


def test_write_outputs_verify_and_determinism(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    golden_path = root / "out/golden-v2.jsonl"
    card_path = root / "out/card.json"
    ids_path = root / "out/ids.txt"

    first = build(root, target=10)
    golden.write_outputs(root, first, golden_path=golden_path, card_path=card_path, ids_path=ids_path)
    first_golden = golden_path.read_bytes()
    first_ids = ids_path.read_bytes()
    first_card = json.loads(card_path.read_text(encoding="utf-8"))
    first_card.pop("created_at")
    code, messages = golden.verify(card_path, golden_path, ids_path)
    assert code == 0, messages

    second = build(root, target=10)
    golden.write_outputs(root, second, golden_path=golden_path, card_path=card_path, ids_path=ids_path)
    assert golden_path.read_bytes() == first_golden
    assert ids_path.read_bytes() == first_ids
    second_card = json.loads(card_path.read_text(encoding="utf-8"))
    second_card.pop("created_at")
    assert second_card == first_card


def test_golden_is_loadable_by_eval_roles(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    golden_path = root / "out/golden-v2.jsonl"
    card_path = root / "out/card.json"
    ids_path = root / "out/ids.txt"
    result = build(root, target=10)
    golden.write_outputs(
        root, result,
        golden_path=golden_path, card_path=card_path, ids_path=ids_path,
    )
    selected = eval_roles.load_golden(golden_path, ["r4"], 200)
    assert len(selected["r4"]) == len(result.records)
    for record in selected["r4"]:
        assert record["role"] == "R4"
        assert record["meta"]["expected"]


def test_verify_negative_corrupt_byte(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    golden_path = root / "out/golden-v2.jsonl"
    card_path = root / "out/card.json"
    ids_path = root / "out/ids.txt"
    golden.write_outputs(
        root, build(root, target=10),
        golden_path=golden_path, card_path=card_path, ids_path=ids_path,
    )
    data = bytearray(golden_path.read_bytes())
    data[len(data) // 2] ^= 0x01
    golden_path.write_bytes(bytes(data))
    code, messages = golden.verify(card_path, golden_path, ids_path)
    assert code == 2
    assert any("golden-v2.jsonl" in message for message in messages)


def test_check_train_ids_clean_and_leak(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    golden_path = root / "out/golden-v2.jsonl"
    card_path = root / "out/card.json"
    ids_path = root / "out/ids.txt"
    golden.write_outputs(
        root, build(root, target=10),
        golden_path=golden_path, card_path=card_path, ids_path=ids_path,
    )
    record_ids = [line for line in ids_path.read_text(encoding="utf-8").splitlines() if line]
    clean = root / "train-clean.jsonl"
    clean.write_text('{"id":"r4-000000000000"}\n', encoding="utf-8")
    code, report = golden.check_train_ids(golden_path, clean)
    assert code == 0
    assert report["intersection"] == 0

    leak = root / "train-leak.jsonl"
    leak.write_text(json.dumps({"id": record_ids[0]}) + "\n", encoding="utf-8")
    code, report = golden.check_train_ids(golden_path, leak)
    assert code == 2
    assert report["intersection"] == 1

    code, report = golden.check_train_ids(
        golden_path, clean, expect_train_sha256="0" * 64
    )
    assert code == 2
    assert report["status"] == "pin_mismatch"


def test_card_has_no_absolute_home_paths(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    golden_path = root / "out/golden-v2.jsonl"
    card_path = root / "out/card.json"
    ids_path = root / "out/ids.txt"
    golden.write_outputs(
        root, build(root, target=10),
        golden_path=golden_path, card_path=card_path, ids_path=ids_path,
    )
    text = card_path.read_text(encoding="utf-8")
    assert not golden.ABSOLUTE_HOME_RE.search(text)


def test_target_below_fixture_capacity_is_honest(tmp_path: Path) -> None:
    root = make_fixture(tmp_path / "repo")
    result = build(root, target=100)
    assert result.card["n"] == len(result.records)
    assert result.card["n"] < 100
    assert result.card["min_acceptance_n"] == 150
    assert result.card["self_check"]["records_passed"] == result.card["n"]
