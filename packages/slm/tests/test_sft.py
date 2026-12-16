"""Ролевой SFT: маска ответа, бюджет промпта, NaN-гард, манифест и реестр."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from slm.config import ConfigError, load_sft_config
from slm.sft import (
    encode_example,
    load_examples,
    think_selected,
)
from slm.sft import prompt_ids_within_budget

ROOT = Path(__file__).resolve().parents[3]

TINY_MODEL = """
model_id: tiny-sft
class: skeleton
family_version: 1
role: decision
arch:
  type: decoder_only
  d_model: 32
  n_layers: 1
  n_heads: 2
  head_dim: 16
  n_kv_heads: 1
  ffn_hidden: 64
  ffn_activation: swiglu
  norm: rmsnorm
  norm_eps: 1.0e-5
  pos_emb: rope
  rope_theta: 10000.0
  tie_embeddings: true
  bias: false
  max_seq_len: 64
  dropout: 0.0
  dtype: bfloat16
tokenizer:
  source: own-bpe
  vocab_size: 300
init:
  track: scratch
stability:
  qk_norm: false
budget:
  expected_params: 18816
  min: 0
  max: 60000000
  tolerance_pct: 2.0
"""


class CharTokenizer:
    """Мини-токенизатор для чистых тестов: 1 символ = 1 токен (без torch)."""

    def get_vocab_size(self) -> int:
        return 256

    def encode(self, text: str, add_special_tokens: bool = False):
        class _Enc:
            ids = [ord(ch) for ch in text]

        return _Enc()

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(i)) for i in ids)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# чистые тесты (без torch)
# ---------------------------------------------------------------------------


def test_prompt_budget_shrinks_file_block_and_keeps_format_suffix() -> None:
    tok = CharTokenizer()
    lines = "\n".join(f"{index:4d}→- Binds: AD-{index:03d} и CMP-01" for index in range(1, 41))
    prompt = (
        "Инструмент spine_lint вернул: {}\n\n"
        "Файл (нумерация строк):\n"
        f"{lines}\n\n"
        "Формат ответа — строго JSON-массив находок."
    )
    budget = 220
    first = prompt_ids_within_budget(prompt, tok, budget)
    second = prompt_ids_within_budget(prompt, tok, budget)
    assert len(first) <= budget
    assert first == second, "ужатие блока обязано быть детерминированным"
    text = tok.decode(first)
    assert "Формат ответа" in text, "хвост формата ответа не выбрасывается"
    assert "Файл (нумерация строк):" in text
    assert len(lines) > len(text), "строки блока действительно ужаты"


def test_prompt_without_file_block_keeps_tail_within_budget() -> None:
    tok = CharTokenizer()
    prompt = "а" * 200 + "ХВОСТ-ФОРМАТА"
    ids = prompt_ids_within_budget(prompt, tok, 20)
    assert len(ids) <= 20
    assert tok.decode(ids).endswith("ХВОСТ-ФОРМАТА")


def test_encode_example_masks_prompt_and_scores_only_answer() -> None:
    tok = CharTokenizer()
    row = {"id": "e1", "role": "r2_call", "prompt": "дай инструмент", "target": '{"name":"x"}'}
    encoded = encode_example(
        row,
        tok,
        seq_len=200,
        prompt_budget_tokens=100,
        prompt_template="### User\n{prompt}\n### Assistant\n",
        target_suffix="\n\n",
        think_mix=0.0,
    )
    prompt_tokens = encoded["prompt_tokens"]
    target_tokens = encoded["target_tokens"]
    assert prompt_tokens > 0 and target_tokens > 0
    assert len(encoded["ids"]) == prompt_tokens + target_tokens
    assert all(label == -100 for label in encoded["labels"][:prompt_tokens])
    expected_target = tok.encode(row["target"] + "\n\n", add_special_tokens=False).ids
    assert encoded["labels"][prompt_tokens:] == expected_target
    prompt_text = tok.decode(encoded["ids"][:prompt_tokens])
    assert prompt_text.startswith("### User\n")
    assert prompt_text.endswith("\n### Assistant\n")


def test_encode_example_never_drops_answer_when_prompt_is_long() -> None:
    tok = CharTokenizer()
    row = {"id": "long", "prompt": "ж" * 500, "target": "ответ-целиком"}
    encoded = encode_example(
        row,
        tok,
        seq_len=40,
        prompt_budget_tokens=32,
        prompt_template="### User\n{prompt}\n### Assistant\n",
        target_suffix="\n\n",
        think_mix=0.0,
    )
    assert encoded["prompt_tokens"] <= 32
    assert encoded["target_tokens"] >= 1
    assert len(encoded["ids"]) <= 40
    assert any(label != -100 for label in encoded["labels"]), "в батче есть позиция для CE"
    assert encoded["target_truncated"] is True
    assert tok.decode(encoded["ids"][: encoded["prompt_tokens"]]).endswith("\n### Assistant\n")


def test_encode_example_rejects_prompt_that_consumes_all_context() -> None:
    tok = CharTokenizer()
    row = {"prompt": "x", "target": "y"}
    with pytest.raises(ConfigError):
        encode_example(
            row,
            tok,
            seq_len=10,
            prompt_budget_tokens=10,
            prompt_template="### User\n{prompt}\n### Assistant\n",
            target_suffix="\n\n",
            think_mix=0.0,
        )


def test_think_mix_is_deterministic_by_id() -> None:
    row = {"id": "abc", "prompt": "p", "target": "t", "thought": "шаг"}
    assert think_selected(row, 0.0) is False
    assert think_selected(row, 1.0) is True
    picks = {think_selected(row, 0.5) for _ in range(5)}
    assert len(picks) == 1
    assert think_selected({"id": "no-thought", "prompt": "p", "target": "t"}, 1.0) is False


def test_load_examples_validates_rows(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps({"id": "a", "prompt": "p", "target": "t"}) + "\n", encoding="utf-8")
    rows, files = load_examples([good])
    assert len(rows) == 1 and files[0]["rows"] == 1 and files[0]["sha256"] == _sha(good)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prompt": "p"}) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_examples([bad])


def _valid_sft_yaml(tmp_path: Path) -> dict:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    data_file = tmp_path / "train.jsonl"
    data_file.write_text("{}\n", encoding="utf-8")
    return {
        "run_id": "sft-test",
        "model_config": "configs/model/archspine-role-32m.yaml",
        "seed": 1337,
        "license": "synthetic",
        "init_from": None,
        "data": {
            "manifest": str(manifest),
            "mix_id": "mix-v1",
            "tokenizer": "tokenizer.json",
            "train_files": [str(data_file)],
            "val_files": [],
            "val_share": 0.1,
            "seq_len": 128,
            "prompt_budget_tokens": 96,
            "pad_token_id": 0,
            "prompt_template": "### User\n{prompt}\n### Assistant\n",
            "target_suffix": "\n\n",
            "think_mix": 0.0,
        },
        "optimizer": {
            "name": "adamw",
            "lr": 3e-4,
            "betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "schedule": "cosine",
            "warmup_ratio": 0.03,
            "eps": 1e-8,
            "decay_ratio": 0.1,
        },
        "loss": {
            "z_loss": 0.0,
            "label_smoothing": 0.0,
            "soft_targets": {"enabled": False, "temperature": 1.0, "path": None},
        },
        "batching": {"micro_batch": 2, "grad_accum": 1, "precision": "float32"},
        "runtime": {"device": "cpu", "deterministic": True},
        "training": {"epochs": 1, "max_steps": 2},
        "checkpoint": {"every_n_steps": 1, "keep_last": 2, "out_dir": str(tmp_path / "out")},
    }


def test_sft_config_loader_rejects_missing_or_invalid_fields(tmp_path: Path) -> None:
    raw = _valid_sft_yaml(tmp_path)
    path = tmp_path / "sft.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = load_sft_config(path)
    assert cfg.seq_len == 128 and cfg.prompt_budget_tokens == 96

    broken = copy.deepcopy(raw)
    del broken["optimizer"]["lr"]
    path.write_text(yaml.safe_dump(broken, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_sft_config(path)

    broken = copy.deepcopy(raw)
    broken["data"]["prompt_budget_tokens"] = 200
    path.write_text(yaml.safe_dump(broken, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_sft_config(path)

    broken = copy.deepcopy(raw)
    broken["loss"]["soft_targets"]["enabled"] = True
    broken["loss"]["soft_targets"]["path"] = str(tmp_path / "soft.jsonl")
    path.write_text(yaml.safe_dump(broken, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_sft_config(path)


def test_repo_role_sft_config_is_valid() -> None:
    cfg = load_sft_config(ROOT / "configs" / "train" / "archspine-role-sft.yaml")
    assert cfg.model_config_path == "configs/model/archspine-role-32m.yaml"
    assert cfg.seq_len > cfg.prompt_budget_tokens
    assert cfg.think_mix == 0.0


# ---------------------------------------------------------------------------
# torch-тесты: обучение на крошечной модели
# ---------------------------------------------------------------------------


def _require_torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    return torch


def _write_fixture(tmp_path: Path, run_name: str, *, max_steps: int = 2) -> Path:
    from slm.tokenizer import train_bpe

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "архитектура инвариант решение политика модель скоринг калибровка отчёт "
        "дай инструмент ответ null проверь статус сессии формат JSON. " * 80,
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    train_bpe([corpus], 300, tokenizer_path, max_chars=5000)
    manifest = tmp_path / "corpus.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "corpus_id": "tiny-corpus",
                "version": 1,
                "provenance": {"source": "synthetic", "license": "synthetic"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    model_path = tmp_path / "model.yaml"
    model_path.write_text(TINY_MODEL, encoding="utf-8")
    data_file = tmp_path / "train.jsonl"
    rows = [
        {
            "id": f"e{i}",
            "role": "r2_call",
            "prompt": f"Наблюдение {i}: дай инструмент для проверки",
            "target": '{"name":"spine_lint","arguments":{"path":"."}}',
        }
        for i in range(4)
    ]
    data_file.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / f"artifacts/{run_name}"
    config = {
        "run_id": run_name,
        "model_config": str(model_path),
        "seed": 5,
        "license": "synthetic",
        "init_from": None,
        "data": {
            "manifest": str(manifest),
            "mix_id": "test-mix-v1",
            "tokenizer": str(tokenizer_path),
            "train_files": [str(data_file)],
            "val_files": [],
            "val_share": 0.25,
            "seq_len": 64,
            "prompt_budget_tokens": 48,
            "pad_token_id": 0,
            "prompt_template": "### User\n{prompt}\n### Assistant\n",
            "target_suffix": "\n\n",
            "think_mix": 0.0,
        },
        "optimizer": {
            "name": "adamw",
            "lr": 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "schedule": "cosine",
            "warmup_ratio": 0.1,
            "eps": 1e-8,
            "decay_ratio": 0.1,
        },
        "loss": {
            "z_loss": 0.0,
            "label_smoothing": 0.0,
            "soft_targets": {"enabled": False, "temperature": 1.0, "path": None},
        },
        "batching": {"micro_batch": 2, "grad_accum": 1, "precision": "float32"},
        "runtime": {"device": "cpu", "deterministic": True},
        "training": {"epochs": 1, "max_steps": max_steps},
        "checkpoint": {"every_n_steps": 1, "keep_last": 2, "out_dir": str(out_dir)},
    }
    cfg_path = tmp_path / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_sft_run_manifest_registry_and_determinism(tmp_path: Path) -> None:
    _require_torch()
    from slm.sft import run_sft

    first = run_sft(_write_fixture(tmp_path, "run-a"))
    out_dir = tmp_path / "artifacts" / "run-a"
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for field in (
        "weights_sha256",
        "config_sha256",
        "tokenizer_sha256",
        "data_manifest_sha256",
        "data_mix_id",
        "checkpoint_date",
    ):
        assert manifest[field], f"манифест без поля {field}"
    checkpoint = Path(manifest["checkpoint"])
    assert _sha(checkpoint / "weights.pt") == manifest["weights_sha256"]
    assert _sha(checkpoint / "config.yaml") == manifest["config_sha256"]
    assert _sha(checkpoint / "tokenizer" / "tokenizer.json") == manifest["tokenizer_sha256"]
    assert manifest["build_stack"] == "pytorch"
    assert manifest["stage"] == "sft"
    assert (out_dir.parent / "tiny-sft" / "current.yaml").is_file()
    assert first["status"] == "ok"
    assert manifest["metrics"]["steps"] == 2
    assert manifest["metrics"]["optimizer_steps"] == 2
    assert manifest["metrics"]["steps_skipped_nonfinite"] == 0
    assert manifest["metrics"]["val_examples"] >= 1
    assert manifest["metrics"]["final_train_loss"] is not None
    assert len(manifest["metrics"]["loss_curve"]) == 2
    assert (out_dir / "sft_report.json").is_file()

    second = run_sft(_write_fixture(tmp_path, "run-b"))
    assert first["weights_sha256"] == second["weights_sha256"]
    assert first["metrics"]["loss_curve"] == second["metrics"]["loss_curve"]


def test_sft_init_from_and_nonfinite_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = _require_torch()
    from slm import sft
    from slm.sft import run_sft

    base_cfg = _write_fixture(tmp_path, "base-run", max_steps=1)
    base_report = run_sft(base_cfg)
    base_out = tmp_path / "artifacts" / "base-run"
    base_manifest = json.loads((base_out / "manifest.json").read_text(encoding="utf-8"))

    raw = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    raw["run_id"] = "init-run"
    raw["init_from"] = base_manifest["checkpoint"]
    raw["checkpoint"]["out_dir"] = str(tmp_path / "artifacts" / "init-run")
    raw["training"]["max_steps"] = 1
    init_cfg = tmp_path / "init.yaml"
    init_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    init_report = run_sft(init_cfg)
    init_manifest = json.loads((tmp_path / "artifacts" / "init-run" / "manifest.json").read_text(encoding="utf-8"))
    assert init_manifest["base"]["track"] == "continue_pretrain"
    assert init_manifest["base"]["init_from"] == base_manifest["checkpoint"]
    assert init_report["weights_sha256"] != base_report["weights_sha256"]

    original = sft.masked_ce_loss
    calls = {"n": 0}

    def flaky_loss(*args, **kwargs):
        calls["n"] += 1
        value = original(*args, **kwargs)
        if calls["n"] == 1 and value is not None:
            return value * float("nan")
        return value

    monkeypatch.setattr(sft, "masked_ce_loss", flaky_loss)
    nan_cfg = _write_fixture(tmp_path, "nan-run", max_steps=2)
    nan_report = run_sft(nan_cfg)
    nan_manifest = json.loads((tmp_path / "artifacts" / "nan-run" / "manifest.json").read_text(encoding="utf-8"))
    assert nan_manifest["metrics"]["steps_skipped_nonfinite"] == 1
    assert nan_manifest["metrics"]["optimizer_steps"] == 1
    assert nan_manifest["metrics"]["loss_curve"][0]["skipped_nonfinite"] is True
    assert nan_manifest["metrics"]["nonfinite_events"][0]["kind"] == "nonfinite_loss"
    assert nan_report["status"] == "ok"
    checkpoint = Path(nan_manifest["checkpoint"])
    weights = torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    assert all(bool(torch.isfinite(tensor).all()) for tensor in weights.values())
