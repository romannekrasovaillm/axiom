"""Тесты сборщика SFT на оракульных контрактах R9 (ADR-086 п. 6, offer-74).

Проверяется то, что заявлено в отчёте ``W3-SFT-V3-ORACLE-FIX``:

* цель — минимальный контракт компактного JSON (пустые списки) со статусом
  оракула, а не шаблонный текст golden;
* system/user побайтно совпадают с раскладкой v2d (``build_role_sft`` /
  ``role_render``), рендер идемпотентен;
* ``golden ∩ train = 0`` по id, дубликаты запрещены;
* манифест пиннует входы/выходы, ``ids.json`` — машинный список;
* два прогона build дают побайтово те же файлы;
* ``verify`` падает на порче одного байта в ids/манифесте/train/golden/карточке
  и на подмене цели с обновлённым sha (статус сверяется с журналом, а не только
  с хешем);
* карточка печатает долю пустых списков (ADR-088 поправка (ж)).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_r9_oracle_sft as oracle_sft  # noqa: E402
import build_role_sft  # noqa: E402
import role_render  # noqa: E402


# --------------------------------------------------------------------------- #
# Фикстуры
# --------------------------------------------------------------------------- #


def _journal(status: str) -> list[dict]:
    if status == "complete":
        return [
            {"step": "s1", "status": "executed", "exit_code": 0},
            {"step": "s2", "status": "executed", "exit_code": 0},
        ]
    if status == "partial":
        return [
            {"step": "s1", "status": "executed", "exit_code": 0},
            {"step": "s2", "status": "skipped", "exit_code": None},
        ]
    return [
        {"step": "s1", "status": "executed", "exit_code": 0},
        {"step": "s2", "status": "failed", "exit_code": 2},
    ]


def _expected(status: str) -> dict:
    return {
        "status": status,
        "assumptions": [f"источник evidence/fixture.json; шаг step:s1 учтён по журналу"],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }


def make_record(
    record_id: str,
    status: str = "complete",
    *,
    split: str = "train",
    system: str | None = None,
    user: str | None = None,
    expected: dict | None = None,
    assistant: str | None = None,
    mask: int = 1,
) -> dict:
    journal = _journal(status)
    if user is None:
        user = (
            build_role_sft.R9_INSTRUCTION
            + "\n"
            + json.dumps(journal, ensure_ascii=False, separators=(",", ":"))
        )
    payload = expected if expected is not None else _expected(status)
    if assistant is None:
        assistant = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": system or build_role_sft.SYSTEM_R9},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant, "assistant_mask": mask},
        ],
        "meta": {
            "source": f"evidence/{record_id}.json",
            "oracle": "status_from_journal",
            "role_contract": build_role_sft.ROLE_CONTRACT,
            "split": split,
            "expected": payload,
        },
    }


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _id(index: int) -> str:
    return "r9-" + f"{index:012x}"


def build(
    tmp_path: Path,
    train_records: list[dict],
    golden_records: list[dict] | None = None,
    *,
    render: str = "compact-v1",
    use_input: bool = False,
) -> Path:
    out = tmp_path / "out"
    train_path = write_jsonl(tmp_path / "train-in.jsonl", train_records)
    args = ["build", "--out", str(out), "--render", render]
    if use_input:
        args += ["--input", str(train_path)]
    else:
        args += ["--train-input", str(train_path)]
    if golden_records is not None:
        golden_path = write_jsonl(tmp_path / "golden-in.jsonl", golden_records)
        args += ["--golden", str(golden_path)]
    code = oracle_sft.main(args)
    assert code == 0
    return out


def verify(root: Path) -> dict:
    return oracle_sft.verify_dataset(root)


def load(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def _repin(root: Path) -> None:
    """Пересчитать все хеши манифеста/карточки — имитация подмены с обновлением sha."""
    manifest = load(root, "manifest.json")
    for key, name in (
        ("train", "train.jsonl"),
        ("golden", "golden.jsonl"),
        ("card", "card.json"),
        ("ids", "ids.json"),
    ):
        data = (root / name).read_bytes()
        manifest["outputs"][key]["sha256"] = oracle_sft.sha256_bytes(data)
        manifest["outputs"][key]["bytes"] = len(data)
    card = load(root, "card.json")
    train_bytes = (root / "train.jsonl").read_bytes()
    golden_bytes = (root / "golden.jsonl").read_bytes()
    card["sha256"] = oracle_sft.sha256_bytes(train_bytes)
    card["combined_sha256"] = oracle_sft.combined_sha256(train_bytes, golden_bytes)
    (root / "card.json").write_bytes(oracle_sft.dump_json(card, indent=1))
    card_data = (root / "card.json").read_bytes()
    manifest["outputs"]["card"]["sha256"] = oracle_sft.sha256_bytes(card_data)
    manifest["outputs"]["card"]["bytes"] = len(card_data)
    (root / "manifest.json").write_bytes(oracle_sft.dump_json(manifest, indent=1))


def _replace_records(root: Path, name: str, records: list[dict]) -> None:
    (root / name).write_bytes(oracle_sft.dump_jsonl(records))


# --------------------------------------------------------------------------- #
# Сборка: раскладка, цель, карточка
# --------------------------------------------------------------------------- #


def test_build_writes_all_outputs(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), "blocked", split="golden")])
    for name in ("train.jsonl", "golden.jsonl", "ids.json", "card.json", "manifest.json"):
        assert (out / name).is_file(), name
    manifest = load(out, "manifest.json")
    assert manifest["schema"] == oracle_sft.MANIFEST_SCHEMA
    assert manifest["outputs"]["train"]["records"] == 1
    assert manifest["outputs"]["golden"]["records"] == 1


def test_build_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = write_jsonl(tmp_path / "train-in.jsonl", [make_record(_id(1))])
    out = tmp_path / "out"
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(out), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == oracle_sft.MANIFEST_SCHEMA
    assert payload["targets"]["empty_lists_share"] == 1.0


@pytest.mark.parametrize("status", ["complete", "partial", "blocked"])
def test_target_is_minimal_and_compact(tmp_path: Path, status: str) -> None:
    out = build(tmp_path, [make_record(_id(1), status)])
    record = read_jsonl(out / "train.jsonl")[0]
    assistant = record["messages"][2]["content"]
    parsed = json.loads(assistant)
    assert parsed == {
        "status": status,
        "assumptions": [],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }
    # Компактный JSON: без пробелов после : и , и без переводов строк.
    assert assistant == json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    assert " " not in assistant
    assert "\n" not in assistant
    assert record["meta"]["expected"] == parsed
    assert record["meta"]["oracle_target"]["minimal"] is True


def test_card_empty_lists_share_and_status_stats(tmp_path: Path) -> None:
    train = [make_record(_id(1), "complete"), make_record(_id(2), "blocked")]
    golden = [make_record(_id(3), "partial", split="golden")]
    out = build(tmp_path, train, golden)
    card = load(out, "card.json")
    assert card["empty_lists_share"] == 1.0
    assert card["targets"]["train"]["empty_lists"]["share"] == 1.0
    assert card["targets"]["train"]["empty_lists"]["records"] == 2
    assert card["targets"]["train"]["status_counts"] == {
        "complete": 1,
        "partial": 0,
        "blocked": 1,
    }
    assert card["targets"]["golden"]["status_counts"]["partial"] == 1
    # majority-база: complete 0.5 при двух записях (максимум из классов).
    assert card["targets"]["train"]["majority_baseline"]["share"] == 0.5
    assert card["grounding"]["measurable"] is False


def test_render_compact_identical_to_role_render(tmp_path: Path) -> None:
    record = make_record(_id(1))
    out = build(tmp_path, [record])
    built = read_jsonl(out / "train.jsonl")[0]
    expected_messages = role_render.render_compact(record["messages"], max_chars=1200)
    assert built["messages"][1] == expected_messages[1]
    # Префикс инструкции не изменён рендером.
    assert built["messages"][1]["content"].startswith(build_role_sft.R9_INSTRUCTION)


def test_render_none_keeps_json_user(tmp_path: Path) -> None:
    record = make_record(_id(1))
    out = build(tmp_path, [record], render="none")
    built = read_jsonl(out / "train.jsonl")[0]
    assert built["messages"][1]["content"] == record["messages"][1]["content"]


def test_prefix_identical_to_build_role_sft(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    built = read_jsonl(out / "train.jsonl")[0]
    assert built["messages"][0]["content"] == build_role_sft.SYSTEM_R9
    assert built["messages"][1]["content"].startswith(build_role_sft.R9_INSTRUCTION)


def test_golden_train_disjoint(tmp_path: Path) -> None:
    train = [make_record(_id(1)), make_record(_id(2))]
    golden = [make_record(_id(3), split="golden"), make_record(_id(4), "blocked", split="golden")]
    out = build(tmp_path, train, golden)
    train_ids = {record["id"] for record in read_jsonl(out / "train.jsonl")}
    golden_ids = {record["id"] for record in read_jsonl(out / "golden.jsonl")}
    assert not (train_ids & golden_ids)
    manifest = load(out, "manifest.json")
    assert manifest["golden"]["overlap_by_id"] == 0


def test_manifest_pins_outputs(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), split="golden")])
    manifest = load(out, "manifest.json")
    for key, name in (("train", "train.jsonl"), ("golden", "golden.jsonl"), ("ids", "ids.json"), ("card", "card.json")):
        data = (out / name).read_bytes()
        assert manifest["outputs"][key]["sha256"] == oracle_sft.sha256_bytes(data)
        assert manifest["outputs"][key]["bytes"] == len(data)


def test_manifest_pins_inputs(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    manifest = load(out, "manifest.json")
    assert manifest["inputs"]
    entry = manifest["inputs"][0]
    assert entry["sha256"] == oracle_sft.sha256_file(tmp_path / "train-in.jsonl")
    assert entry["records"] == 1


def test_ids_file_sorted(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(3)), make_record(_id(1))], [make_record(_id(2), split="golden")])
    ids = load(out, "ids.json")
    assert ids["train"] == sorted(ids["train"])
    assert ids["golden"] == sorted(ids["golden"])
    assert ids["overlap"] == []


def test_build_deterministic(tmp_path: Path) -> None:
    records_a = [make_record(_id(1)), make_record(_id(2), "partial")]
    records_b = [make_record(_id(3), split="golden")]
    out_a = build(tmp_path / "a", records_a, records_b)
    out_b = build(tmp_path / "b", records_a, records_b)
    for name in ("train.jsonl", "golden.jsonl", "ids.json", "card.json", "manifest.json"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_build_rejects_non_r9(tmp_path: Path) -> None:
    record = make_record(_id(1))
    record["role"] = "R4"
    train = write_jsonl(tmp_path / "train-in.jsonl", [record])
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(tmp_path / "out")])
    assert code == 2


def test_build_rejects_duplicate_id(tmp_path: Path) -> None:
    train = write_jsonl(
        tmp_path / "train-in.jsonl",
        [make_record(_id(1)), make_record(_id(1), "blocked")],
    )
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(tmp_path / "out")])
    assert code == 2


def test_build_rejects_missing_journal(tmp_path: Path) -> None:
    record = make_record(_id(1), user=build_role_sft.R9_INSTRUCTION + "\nнет журнала")
    train = write_jsonl(tmp_path / "train-in.jsonl", [record])
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(tmp_path / "out")])
    assert code == 2


def test_build_rejects_bad_system(tmp_path: Path) -> None:
    record = make_record(_id(1), system="другой system")
    train = write_jsonl(tmp_path / "train-in.jsonl", [record])
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(tmp_path / "out")])
    assert code == 2


def test_build_rejects_overlap(tmp_path: Path) -> None:
    same = make_record(_id(1))
    train = write_jsonl(tmp_path / "train-in.jsonl", [same])
    golden = write_jsonl(tmp_path / "golden-in.jsonl", [make_record(_id(1), split="golden")])
    code = oracle_sft.main(
        ["build", "--train-input", str(train), "--golden", str(golden), "--out", str(tmp_path / "out")]
    )
    assert code == 2


def test_build_auto_routes_split(tmp_path: Path) -> None:
    records = [
        make_record(_id(1), split="train"),
        make_record(_id(2), "blocked", split="golden"),
    ]
    out = build(tmp_path, records, use_input=True)
    assert len(read_jsonl(out / "train.jsonl")) == 1
    assert len(read_jsonl(out / "golden.jsonl")) == 1
    assert load(out, "manifest.json")["golden"]["auto_route"] is True


def test_build_requires_train(tmp_path: Path) -> None:
    train = write_jsonl(tmp_path / "train-in.jsonl", [])
    code = oracle_sft.main(["build", "--train-input", str(train), "--out", str(tmp_path / "out")])
    assert code == 2


# --------------------------------------------------------------------------- #
# Проверка: PASS и порча
# --------------------------------------------------------------------------- #


def test_verify_pass(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), split="golden")])
    report = verify(out)
    assert report["verdict"] == "PASS", report["failures"]


class TestVerifyCorruption:
    def test_missing_manifest_fails(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        report = verify(empty)
        assert report["verdict"] == "FAIL"
        assert "manifest.exists" in report["failures"]
        assert oracle_sft.main(["verify", str(empty)]) == 1

        missing = tmp_path / "missing"
        report = verify(missing)
        assert report["verdict"] == "FAIL"
        assert "root.exists" in report["failures"]


    def test_one_byte_in_ids_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))])
        path = out / "ids.json"
        data = bytearray(path.read_bytes())
        data[5] ^= 0x01
        path.write_bytes(bytes(data))
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert any(name.startswith("outputs.ids") or name == "ids.train" for name in report["failures"])


    def test_one_byte_in_manifest_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))])
        manifest = load(out, "manifest.json")
        sha = manifest["outputs"]["train"]["sha256"]
        manifest["outputs"]["train"]["sha256"] = ("0" if sha[0] != "0" else "1") + sha[1:]
        (out / "manifest.json").write_bytes(oracle_sft.dump_json(manifest, indent=1))
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert "outputs.train.sha256" in report["failures"]


    def test_one_byte_in_train_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))])
        path = out / "train.jsonl"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert any(name.startswith("outputs.train") for name in report["failures"])


    def test_one_byte_in_golden_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), split="golden")])
        path = out / "golden.jsonl"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert any(name.startswith("outputs.golden") for name in report["failures"])


    def test_one_byte_in_card_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))])
        path = out / "card.json"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert any(name.startswith("outputs.card") for name in report["failures"])


    def test_tampered_target_with_refreshed_sha_fails(self, tmp_path: Path) -> None:
        out = build(tmp_path, [make_record(_id(1))])
        records = read_jsonl(out / "train.jsonl")
        expected = dict(records[0]["meta"]["expected"])
        expected["status"] = "blocked"
        records[0]["messages"][2]["content"] = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
        records[0]["meta"]["expected"] = expected
        _replace_records(out, "train.jsonl", records)
        _repin(out)
        report = verify(out)
        assert report["verdict"] == "FAIL"
        assert "records.train[1]" in report["failures"]


def test_tampered_expected_only_fails(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    records = read_jsonl(out / "train.jsonl")
    records[0]["meta"]["expected"]["status"] = "blocked"
    _replace_records(out, "train.jsonl", records)
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "records.train[1]" in report["failures"]


def test_verify_detects_nonminimal_lists(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    records = read_jsonl(out / "train.jsonl")
    records[0]["meta"]["expected"]["assumptions"] = ["непусто"]
    records[0]["messages"][2]["content"] = json.dumps(
        records[0]["meta"]["expected"], ensure_ascii=False, separators=(",", ":")
    )
    _replace_records(out, "train.jsonl", records)
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "records.train[1]" in report["failures"]


def test_verify_detects_bad_prefix(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    records = read_jsonl(out / "train.jsonl")
    records[0]["messages"][0]["content"] = "чужой system"
    _replace_records(out, "train.jsonl", records)
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "records.train[1]" in report["failures"]


def test_verify_detects_duplicate_id(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1)), make_record(_id(2))])
    records = read_jsonl(out / "train.jsonl")
    records[1]["id"] = records[0]["id"]
    _replace_records(out, "train.jsonl", records)
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "records.unique.train" in report["failures"]


def test_verify_detects_golden_overlap(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), split="golden")])
    golden = read_jsonl(out / "golden.jsonl")
    golden[0]["id"] = read_jsonl(out / "train.jsonl")[0]["id"]
    _replace_records(out, "golden.jsonl", golden)
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "golden.overlap_by_id" in report["failures"]


def test_verify_detects_ids_mismatch(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    ids = load(out, "ids.json")
    ids["train"] = []
    (out / "ids.json").write_bytes(oracle_sft.dump_json(ids, indent=1))
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "ids.train" in report["failures"]


def test_verify_detects_missing_output(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))], [make_record(_id(2), split="golden")])
    (out / "golden.jsonl").unlink()
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "outputs.golden.exists" in report["failures"]


def test_verify_detects_bad_empty_share(tmp_path: Path) -> None:
    out = build(tmp_path, [make_record(_id(1))])
    card = load(out, "card.json")
    card["empty_lists_share"] = 0.0
    (out / "card.json").write_bytes(oracle_sft.dump_json(card, indent=1))
    _repin(out)
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "card.empty_lists_share" in report["failures"]


class TestCliAndEndToEnd:
    def test_cli_build_then_verify_then_tamper(self, tmp_path: Path) -> None:
        train = write_jsonl(tmp_path / "train-in.jsonl", [make_record(_id(1))])
        out = tmp_path / "out"
        assert oracle_sft.main(["build", "--train-input", str(train), "--out", str(out)]) == 0
        assert oracle_sft.main(["verify", str(out)]) == 0
        path = out / "train.jsonl"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        assert oracle_sft.main(["verify", str(out)]) == 1


    def test_end_to_end_from_real_generator(self, tmp_path: Path) -> None:
        journals = [
            build_role_sft.Journal(source="evidence/a.json", steps=tuple(_journal("complete"))),
            build_role_sft.Journal(source="evidence/b.json", steps=tuple(_journal("blocked"))),
            build_role_sft.Journal(source="evidence/c.json", steps=tuple(_journal("partial"))),
        ]
        records, _duplicates = build_role_sft.generate_r9_records(journals, count=6, seed=1337)
        records, _demoted = build_role_sft.assign_splits(records, seed=1337, golden_frac=0.5)
        train = [record for record in records if record["meta"]["split"] == "train"]
        golden = [record for record in records if record["meta"]["split"] == "golden"]
        out = build(tmp_path, train, golden)
        assert verify(out)["verdict"] == "PASS"
        assert len(read_jsonl(out / "train.jsonl")) == len(train)


def test_verify_input_sha(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    train = write_jsonl(out / "in.jsonl", [make_record(_id(1))])
    assert oracle_sft.main(["build", "--train-input", str(train), "--out", str(out)]) == 0
    manifest = load(out, "manifest.json")
    manifest["inputs"][0]["sha256"] = "0" * 64
    (out / "manifest.json").write_bytes(oracle_sft.dump_json(manifest, indent=1))
    report = verify(out)
    assert report["verdict"] == "FAIL"
    assert "inputs[1].sha256" in report["failures"]
