"""Билдер: схема, редакция секретов, дедуп, однотокенность метки, soft_target, noul, сплиты по family."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from data.builder import BuildConfig, BuildError, build_decision_dataset, redact_text
from slm.tokenizer import load_tokenizer, train_bpe

OPTION_IDS = ["fast", "manual", "reject"]
LABEL_MAP = {
    "version": "labels-v1",
    "tokens": {"fast": "A", "manual": "B", "reject": "C"},
    "canonical_form": "bare",
}


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    root = tmp_path_factory.mktemp("tok")
    corpus = root / "corpus.txt"
    corpus.write_text(
        ("архитектура решение политика модель скоринг калибровка маршрут документ " * 100),
        encoding="utf-8",
    )
    out = root / "tokenizer.json"
    train_bpe([corpus], 300, out, max_chars=20000)
    return load_tokenizer(out)


def make_example(example_id: str, family_id: str, *, label_id="fast", kind="choice", soft=None, extra_text=""):
    options = [
        {"id": "fast", "label": "A", "description": "Быстрый"},
        {"id": "manual", "label": "B", "description": "Ручной"},
        {"id": "reject", "label": "C", "description": "Отказ"},
    ]
    answer = {"type": kind}
    if kind == "choice":
        answer["label_id"] = label_id
        answer["soft_target"] = soft or {"fast": 0.7, "manual": 0.2, "reject": 0.1}
    else:
        answer["label_id"] = None
        answer["noul"] = True
    return {
        "schema_version": "1.0",
        "example_id": example_id,
        "family_id": family_id,
        "split": "train",
        "state": {"text": f"Документ {example_id} требует маршрутизации. {extra_text}", "features": {"amount": 10}},
        "question": {"type": "choice", "text": "Куда маршрутизировать документ?", "options": options},
        "answer": answer,
        "provenance": {"source": "synthetic", "annotator_agreement": 0.8},
    }


def build(tokenizer, tmp_path, examples, label_map=LABEL_MAP):
    return build_decision_dataset(
        examples,
        tokenizer=tokenizer,
        config=BuildConfig(out_dir=tmp_path / "out", label_map=label_map),
    )


def test_build_validates_schema_and_writes_shards(tokenizer, tmp_path):
    examples = [make_example(f"ex{i:03d}", f"fam-{i % 6}") for i in range(18)]
    result = build(tokenizer, tmp_path, examples)
    schema = json.loads((Path(__file__).resolve().parents[3] / "specs" / "decision-example.schema.json").read_text())
    assert result.rejected == []
    assert result.manifest["rejected_examples"] == 0
    for shard in result.shards:
        for line in Path(shard["path"]).read_text(encoding="utf-8").splitlines():
            jsonschema.validate(json.loads(line), schema)
    assert sum(result.counts_by_split.values()) == 18
    assert all(count >= 1 for count in result.counts_by_split.values())


def test_splits_do_not_share_families(tokenizer, tmp_path):
    examples = [make_example(f"ex{i:03d}", f"fam-{i}") for i in range(24)]
    result = build(tokenizer, tmp_path, examples)
    families = {}
    for example in result.examples:
        families.setdefault(example["family_id"], set()).add(example["split"])
    assert all(len(splits) == 1 for splits in families.values())
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_secret_redaction(tokenizer, tmp_path):
    assert "ivan@example.com" not in redact_text("mail ivan@example.com")
    examples = [make_example(f"ex{i:03d}", f"fam-{i}") for i in range(6)]
    examples[0]["state"]["text"] += " email ivan@example.com api_key=abcdef1234567890"
    result = build(tokenizer, tmp_path, examples)
    stored = [e for e in result.examples if e["example_id"] == "ex000"][0]
    assert "ivan@example.com" not in stored["state"]["text"]
    assert "abcdef1234567890" not in stored["state"]["text"]


def test_duplicate_rejected(tokenizer, tmp_path):
    base = make_example("ex000", "fam-0")
    duplicate = json.loads(json.dumps(base))
    duplicate["example_id"] = "ex000-copy"
    duplicate["family_id"] = "fam-0"
    examples = [base, duplicate] + [make_example(f"ex{i:03d}", f"fam-{i}") for i in range(1, 6)]
    result = build(tokenizer, tmp_path, examples)
    assert result.rejected_counts.get("duplicate") == 1


def test_soft_target_normalized(tokenizer, tmp_path):
    examples = [make_example(f"ex{i:03d}", f"fam-{i}", soft={"fast": 1.4, "manual": 0.4, "reject": 0.2}) for i in range(6)]
    result = build(tokenizer, tmp_path, examples)
    assert result.rejected == []
    for example in result.examples:
        total = sum(example["answer"]["soft_target"].values())
        assert abs(total - 1.0) <= 1e-6


def test_noul_has_no_label(tokenizer, tmp_path):
    examples = [make_example(f"ex{i:03d}", f"fam-{i}") for i in range(5)] + [make_example("noul-1", "fam-noul", kind="noul")]
    result = build(tokenizer, tmp_path, examples)
    noul = [e for e in result.examples if e["answer"]["type"] == "noul"][0]
    assert noul["answer"]["label_id"] is None
    assert noul["answer"]["noul"] is True


def test_multitoken_label_rejected(tokenizer, tmp_path):
    label_map = {
        "version": "labels-bad",
        "tokens": {"fast": "LONG_LABEL_TOKEN", "manual": "B", "reject": "C"},
        "canonical_form": "bare",
    }
    examples = [make_example(f"ex{i:03d}", f"fam-{i}", label_id="manual") for i in range(6)]
    examples += [make_example(f"fx{i:03d}", f"fam-x{i}") for i in range(6)]
    result = build(tokenizer, tmp_path, examples, label_map=label_map)
    assert result.rejected_counts.get("label_not_single_token", 0) >= 1
    assert result.manifest["rejected_examples"] >= 1


def test_schema_invalid_example_rejected(tokenizer, tmp_path):
    examples = [make_example(f"ex{i:03d}", f"fam-{i}") for i in range(5)]
    broken = make_example("broken", "fam-broken")
    broken["question"]["text"] = "x"  # minLength=5
    examples.append(broken)
    result = build(tokenizer, tmp_path, examples)
    assert result.rejected_counts.get("schema_invalid") == 1


def test_empty_dataset_fails(tokenizer, tmp_path):
    with pytest.raises(BuildError):
        build(tokenizer, tmp_path, [])
