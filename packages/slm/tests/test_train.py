"""Обучение по конфигу: seed, чекпойнты keep_last, manifest с sha256, build_stack (AD-7/AD-8/AD-17)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from slm.train import run_pretrain

TINY_MODEL = """
model_id: tiny-skeleton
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
  z_loss_weight: 0.0
  adamw_eps: 1.0e-8
budget:
  expected_params: 18816
  min: 0
  max: 60000000
  tolerance_pct: 2.0
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture(tmp_path: Path, run_name: str) -> Path:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(exist_ok=True)
    text = (
        "архитектура инвариант решение политика модель скоринг калибровка отчёт "
        "маршрут документ счёт оператор проверка риск отказ эскалация аудит конверт "
    ) * 200
    shard = corpus_dir / "shard-0000.jsonl"
    shard.write_text(json.dumps({"text": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = corpus_dir / "corpus.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "corpus_id": "tiny-corpus",
                "version": 1,
                "created": "2026-12-10",
                "provenance": {"source": "synthetic", "license": "synthetic", "snapshot_date": "2026-12-10"},
                "redaction": {"secrets": True, "personal_data": True, "policy": "test"},
                "dedup": {"method": "normalized_sha256", "doc_overlap_train_val": 0},
                "shards": [{"path": str(shard), "sha256": _sha(shard)}],
                "splits": {"train": [0], "val": []},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    model_path = tmp_path / "model.yaml"
    model_path.write_text(TINY_MODEL, encoding="utf-8")
    out_dir = tmp_path / f"artifacts/{run_name}"
    train_cfg = {
        "run_id": run_name,
        "model_config": str(model_path),
        "seed": 7,
        "training": {"epochs": 1, "max_steps": 2},
        "data": {
            "manifest": str(manifest),
            "tokenizer_train_tokens": 5000,
            "max_tokens": 100000,
            "seq_len": 16,
            "val_share": 0.2,
        },
        "optimizer": {
            "name": "adamw",
            "lr": 1.0e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "eps": 1.0e-8,
            "schedule": "cosine",
            "warmup_ratio": 0.1,
            "decay_ratio": 0.1,
        },
        "loss": {
            "z_loss": 0.0,
            "label_smoothing": 0.0,
            "soft_targets": {"enabled": False, "temperature": 1.0, "path": None},
        },
        "batching": {"micro_batch": 2, "grad_accum": 1, "precision": "float32"},
        "runtime": {"device": "cpu", "attention": "sdpa", "gradient_checkpointing": False, "deterministic": True},
        "checkpoint": {"every_n_steps": 1, "keep_last": 1, "out_dir": str(out_dir)},
        "eval": {"every_n_steps": 1, "suite": ["loss_val"], "report": str(tmp_path / "eval.json")},
    }
    cfg_path = tmp_path / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(train_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_pretrain_manifest_and_checkpoints(tmp_path):
    cfg = _write_fixture(tmp_path, "run-a")
    report = run_pretrain(cfg)
    out_dir = Path(yaml.safe_load(cfg.read_text())["checkpoint"]["out_dir"])
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["build_stack"] == "pytorch"
    assert manifest["seed"] == 7
    for field in ("weights_sha256", "config_sha256", "tokenizer_sha256", "data_manifest_sha256"):
        assert manifest[field]
    checkpoint = Path(manifest["checkpoint"])
    assert _sha(checkpoint / "weights.pt") == manifest["weights_sha256"]
    assert _sha(checkpoint / "config.yaml") == manifest["config_sha256"]
    assert _sha(checkpoint / "tokenizer" / "tokenizer.json") == manifest["tokenizer_sha256"]
    assert manifest["base"]["license"]
    checkpoints = sorted(out_dir.glob("checkpoint-*"))
    assert len(checkpoints) == 1, "keep_last=1"
    assert (out_dir.parent / "tiny-skeleton" / "current.yaml").is_file()
    assert report["status"] == "ok"
    assert manifest["metrics"]["steps"] == 2
    assert manifest["metrics"]["grad_norm_p95"] is not None
    assert manifest["metrics"]["max_abs_logit"] >= 0.0
    assert manifest["metrics"]["optimizer"] == "adamw"
    assert manifest["metrics"]["lr_schedule"] == "cosine"


def test_pretrain_is_deterministic(tmp_path):
    first = run_pretrain(_write_fixture(tmp_path, "run-a"))
    second = run_pretrain(_write_fixture(tmp_path, "run-b"))
    assert first["weights_sha256"] == second["weights_sha256"]
    assert first["tokenizer_sha256"] == second["tokenizer_sha256"]
    # off == baseline: выключенные тумблеры не меняют ни кривую loss, ни веса.
    assert first["metrics"]["loss_curve"] == second["metrics"]["loss_curve"]
    assert first["metrics"]["val_loss"] == second["metrics"]["val_loss"]
    assert first["metrics"]["grad_norm_p95"] == second["metrics"]["grad_norm_p95"]
    assert first["metrics"]["max_abs_logit"] == second["metrics"]["max_abs_logit"]
