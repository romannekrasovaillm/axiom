"""Тесты сборщика ролевых данных v2 (ADR-082 §3/§6, ADR-080).

Проверяется то, что заявлено в отчёте ``DATA-V2-2026-11-28.ru.md``:

* фильтр выдуманных ``step:``-ссылок удаляет только train и не трогает golden;
* дедуп по входу оставляет одну запись и считает удалённые;
* golden копируется побайтно;
* повторная сборка с тем же seed даёт те же train/golden и карточку без
  ``created_at``;
* порча 1 байта в train → ``verify`` exit 1 (стража не декоративна);
* ``seq_len`` режет не запись, а исключает её целиком (без середины записи).

Токенизатор в тестах не нужен: ``TokenCounter(None)`` использует честную
прокси-меру ``len/4``, а ``--verify`` её принимает по полю ``measure``.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_data_v2 as v2  # noqa: E402


def _expected(status: str, step: str) -> dict:
    return {
        "status": status,
        "assumptions": [
            f"источник evidence/fixture.json; шаг step:{step} учтён по журналу"
        ],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }


def _record(
    record_id: str,
    status: str,
    step: str,
    visible: list[str],
    *,
    split: str = "train",
) -> dict:
    user = "Ниже журнал шагов прогона (JSON-массив {step,status,exit_code}).\n" + "\n".join(
        f"{item}\texecuted\t0" for item in visible
    )
    answer = json.dumps(
        _expected(status, step), ensure_ascii=False, separators=(",", ":")
    )
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Ты — роль R9."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": {
            "source": "evidence/fixture.json",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": split,
            "expected": _expected(status, step),
        },
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


@pytest.fixture()
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    valid = _record("r9-000000000001", "complete", "pinned-1", ["pinned-1"])
    invented = _record("r9-000000000002", "blocked", "pinned-2", ["pinned-1"])
    duplicate = _record("r9-000000000003", "complete", "pinned-1", ["pinned-1"])
    golden = _record(
        "r9-000000000009", "blocked", "pinned-9", ["pinned-9"], split="golden"
    )
    train_path = tmp_path / "train-v1.jsonl"
    golden_path = tmp_path / "golden-v1.jsonl"
    _write_jsonl(train_path, [valid, invented, duplicate])
    _write_jsonl(golden_path, [golden])
    return train_path, golden_path


def _build(train: Path, golden: Path, out: Path, **overrides) -> dict:
    options = dict(
        train_input=train,
        golden_input=golden,
        out_dir=out,
        snapshot_id="roles-v2-test",
        seq_len=100_000,
        seed=1337,
        tokenizer_path=None,
        input_card_path=None,
        source_note="fixture",
        input_reconstructed=True,
        force=False,
    )
    options.update(overrides)
    return v2.build_snapshot(**options)


def test_filters_invented_refs_and_duplicates(inputs, tmp_path):
    train, golden = inputs
    report = _build(train, golden, tmp_path / "snap")
    assert report["train"]["records"] == 1
    assert report["golden"]["records"] == 1
    assert report["filters"]["dropped_invented_step_refs"] == 1
    assert report["filters"]["dropped_duplicates_by_input"] == 1
    assert report["filters"]["dropped_over_seq_len"] == 0
    # golden побайтно тот же
    assert (tmp_path / "snap/r9/golden.jsonl").read_bytes() == golden.read_bytes()
    card = json.loads((tmp_path / "snap/r9/card.json").read_text(encoding="utf-8"))
    assert card["counts"]["train"] == 1
    assert card["counts"]["filters"]["dropped_invented_step_refs"] == 1
    assert card["provenance"]["input_reconstructed"] is True


def test_second_build_is_deterministic(inputs, tmp_path):
    train, golden = inputs
    first = _build(train, golden, tmp_path / "a")
    second = _build(train, golden, tmp_path / "b")
    assert first["train"]["sha256"] == second["train"]["sha256"]
    assert first["golden"]["sha256"] == second["golden"]["sha256"]
    card_a = json.loads((tmp_path / "a/r9/card.json").read_text(encoding="utf-8"))
    card_b = json.loads((tmp_path / "b/r9/card.json").read_text(encoding="utf-8"))
    card_a.pop("created_at")
    card_b.pop("created_at")
    assert card_a == card_b


def test_verify_catches_one_byte_corruption(inputs, tmp_path):
    train, golden = inputs
    _build(train, golden, tmp_path / "snap")
    assert v2.verify_snapshot(tmp_path / "snap")["status"] == "ok"

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    for item in (tmp_path / "snap").rglob("*"):
        target = corrupt / item.relative_to(tmp_path / "snap")
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.write_bytes(item.read_bytes())
    path = corrupt / "r9/train-compact-v2.jsonl"
    payload = bytearray(path.read_bytes())
    index = len(payload) // 2
    while payload[index] in (0x0A, 0x0D):
        index += 1
    payload[index] ^= 0x01
    path.write_bytes(payload)

    report = v2.verify_snapshot(corrupt)
    assert report["status"] == "fail"
    failed = {check["name"] for check in report["checks"] if not check["ok"]}
    assert "outputs.train.sha256" in failed


def test_seg_len_drops_whole_record_without_middle_cut(inputs, tmp_path):
    train, golden = inputs
    report = _build(train, golden, tmp_path / "snap", seq_len=1)
    assert report["train"]["records"] == 0
    assert report["filters"]["dropped_over_seq_len"] >= 1
    assert (tmp_path / "snap/r9/train-compact-v2.jsonl").read_text(encoding="utf-8") == ""
    card = json.loads((tmp_path / "snap/r9/card.json").read_text(encoding="utf-8"))
    assert card["seq_len"]["truncation_policy"].startswith("drop")
    # golden не затронут даже при seq_len=1 (в обучение он не идёт)
    assert (tmp_path / "snap/r9/golden.jsonl").read_bytes() == golden.read_bytes()


def test_train_only_when_golden_not_mounted(inputs, tmp_path):
    """Если golden не смонтирован, снапшот не выдумывает его и честно это пишет."""
    train, _golden = inputs
    report = _build(train, None, tmp_path / "snap")
    assert report["status"] == "train_only_golden_not_mounted"
    assert report["golden"] is None
    assert report["overlap"]["status"] == "not_measured"
    assert not (tmp_path / "snap/r9/golden.jsonl").exists()
    card = json.loads((tmp_path / "snap/r9/card.json").read_text(encoding="utf-8"))
    assert card["input"]["golden"]["status"] == "not_mounted"
    assert card["counts"]["golden"] is None
    assert card["status"] == "train_only_golden_not_mounted"
    verified = v2.verify_snapshot(tmp_path / "snap")
    assert verified["status"] == "ok"
    assert verified["golden"] == "not_mounted"
