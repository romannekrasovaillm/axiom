"""Сквозной walking skeleton: конфиг → модель → скоринг → конверт → аудит → отчёт.

Тест поднимает собственный маленький артефакт (train по конфигу), грузит его
через реестр и прогоняет production-путь jev + отчёты evals. Без сети.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from eval.metrics import latency_summary
from eval.reports import (
    arch_specialist_report,
    decision_training_report,
    determinism_report,
    nfr_report,
    tokenizer_report,
    write_report,
)
from jev.audit import AuditLog, IdempotencyStore
from jev.calibration import calibrate_choice
from jev.envelope import validate_envelope
from jev.guard import load_policy
from jev.scoring import Option, choice_loss, score_options
from jev.service import DecisionService, EmbeddedBackend
from slm.config import load_model_config
from slm.model import build_model, model_param_stats
from slm.registry import resolve_current
from slm.tokenizer import load_tokenizer, tokens_per_char, train_bpe
from slm.train import run_pretrain

ROOT = Path(__file__).resolve().parents[1]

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
  max_seq_len: 1024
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    root = tmp_path_factory.mktemp("walk")
    corpus = root / "corpus.jsonl"
    text = (
        "архитектура инвариант решение политика модель скоринг калибровка отчёт "
        "маршрут документ счёт оператор проверка риск отказ эскалация аудит конверт "
    ) * 120
    corpus.write_text(json.dumps({"text": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = root / "corpus.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "corpus_id": "walk-corpus",
                "version": 1,
                "created": "2026-12-10",
                "provenance": {"source": "synthetic", "license": "synthetic", "snapshot_date": "2026-12-10"},
                "redaction": {"secrets": True, "personal_data": True, "policy": "test"},
                "dedup": {"method": "normalized_sha256", "doc_overlap_train_val": 0},
                "shards": [{"path": str(corpus), "sha256": _sha(corpus)}],
                "splits": {"train": [0], "val": []},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    model_path = root / "model.yaml"
    model_path.write_text(TINY_MODEL, encoding="utf-8")
    out_dir = root / "artifacts" / "tiny-skeleton"
    config = {
        "run_id": "walk-train",
        "model_config": str(model_path),
        "seed": 11,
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
            "eps": 1.0e-8,
            "lr": 1.0e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "schedule": "cosine",
            "decay_ratio": 1.0,
            "warmup_ratio": 0.1,
        },
        "loss": {
            "z_loss": 0.0,
            "label_smoothing": 0.0,
            "soft_targets": {"enabled": False, "temperature": 1.0, "path": None},
        },
        "batching": {"micro_batch": 2, "grad_accum": 1, "precision": "float32"},
        "runtime": {"device": "cpu", "attention": "sdpa", "gradient_checkpointing": False, "deterministic": True},
        "checkpoint": {"every_n_steps": 1, "keep_last": 1, "out_dir": str(out_dir)},
        "eval": {"every_n_steps": 1, "suite": ["loss_val"], "report": str(root / "eval.json")},
    }
    cfg = root / "train.yaml"
    cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = run_pretrain(cfg)
    return {"root": root, "artifacts": root / "artifacts", "out_dir": out_dir, "report": report}


@pytest.fixture(scope="module")
def backend(artifact):
    return EmbeddedBackend.from_artifact(artifact["artifacts"], "tiny-skeleton")


@pytest.fixture(scope="module")
def test_policy():
    policy = copy.deepcopy(load_policy())
    # Для сквозного теста пороги не должны блокировать необученную skeleton-модель.
    policy["decision_types"]["docs.route"]["thresholds"] = {
        "confidence": 0.0,
        "noul": 0.99,
        "temperature": 1.0,
    }
    return policy


OPTIONS = [Option("fast", "A", "Быстрый"), Option("manual", "B", "Ручной"), Option("reject", "C", "Отказ")]
STATE = {"kind": "invoice", "amount": "1250.00"}
QUESTION = "Куда маршрутизировать документ?"


def test_artifact_manifest_and_registry(artifact):
    out_dir = artifact["out_dir"]
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = Path(manifest["checkpoint"])
    assert manifest["build_stack"] == "pytorch"
    assert _sha(checkpoint / "weights.pt") == manifest["weights_sha256"]
    assert _sha(checkpoint / "config.yaml") == manifest["config_sha256"]
    assert _sha(checkpoint / "tokenizer" / "tokenizer.json") == manifest["tokenizer_sha256"]
    assert manifest["data_manifest_sha256"]
    current = resolve_current(artifact["artifacts"], "tiny-skeleton")
    assert (current / "weights.pt").is_file()


def test_end_to_end_scoring_envelope_audit(artifact, backend, test_policy, tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    service = DecisionService(
        policy=test_policy,
        backend=backend,
        audit_log=audit,
        idempotency_store=IdempotencyStore(tmp_path / "idem.jsonl"),
    )
    envelope = service.decide(
        decision_type="docs.route",
        state=STATE,
        question=QUESTION,
        options=OPTIONS,
        mode="shadow",
        trace_id="walking-trace-0001",
    )
    validate_envelope(envelope)
    assert envelope["status"] == "ok", envelope
    assert envelope["decision"] in {"fast", "manual", "reject"}
    assert abs(sum(envelope["probabilities"].values()) - 1.0) <= 1e-6
    assert audit.verify()["valid"]
    record = audit.records()[0]
    assert record["decision_id"] == envelope["decision_id"]
    assert "state" not in record and "state_digest" in record
    # повтор с Idempotency-Key не порождает вторую запись и второй вызов модели
    first = service.decide(
        decision_type="docs.route",
        state=STATE,
        question=QUESTION,
        options=OPTIONS,
        mode="shadow",
        idempotency_key="walk-key-0001",
        trace_id="walking-trace-0002",
    )
    for _ in range(5):
        repeat = service.decide(
            decision_type="docs.route",
            state=STATE,
            question=QUESTION,
            options=OPTIONS,
            mode="shadow",
            idempotency_key="walk-key-0001",
            trace_id="walking-trace-0003",
        )
        assert repeat["decision_id"] == first["decision_id"]
    assert len(audit.records()) == 2


def test_v12_and_batch_invariance_on_real_artifact(backend):
    loss = choice_loss(
        STATE, QUESTION, OPTIONS, 0,
        model=backend.model, tokenizer=backend.tokenizer, temperature=1.0, device=backend.device,
    )
    serving = score_options(
        STATE, QUESTION, OPTIONS,
        model=backend.model, tokenizer=backend.tokenizer, temperature=1.0, device=backend.device,
    )
    serving_ce = -torch.log(serving.probabilities[0].clamp_min(1e-30))
    assert abs(float(loss) - float(serving_ce)) <= 1e-5
    single = score_options(
        STATE, QUESTION, OPTIONS,
        model=backend.model, tokenizer=backend.tokenizer, temperature=1.0, device=backend.device, batch_size=1,
    )
    assert torch.allclose(serving.probabilities, single.probabilities, atol=1e-5)


def test_determinism_repeats(backend):
    reference = score_options(
        STATE, QUESTION, OPTIONS, model=backend.model, tokenizer=backend.tokenizer, temperature=1.0
    ).probs_list()
    mismatches = 0
    for _ in range(10):
        other = score_options(
            STATE, QUESTION, OPTIONS, model=backend.model, tokenizer=backend.tokenizer, temperature=1.0
        ).probs_list()
        mismatches += sum(1 for a, b in zip(reference, other, strict=True) if abs(a - b) > 1e-7)
    assert mismatches == 0


def test_train_eval_noul_head_lives_on_backend_device(artifact, backend, tmp_path):
    run_eval_path = ROOT / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_script", run_eval_path)
    assert spec is not None and spec.loader is not None
    run_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_eval)
    model_spec = load_model_config(Path(artifact["root"]) / "model.yaml")
    info = run_eval.train_eval_noul_head(backend, model_spec, SimpleNamespace(seed=11), tmp_path)
    assert info["head"].proj.weight.device == torch.device(backend.device)

    previous = backend.noul_head
    backend.noul_head = info["head"]
    try:
        result = score_options(
            STATE,
            QUESTION,
            OPTIONS,
            model=backend.model,
            tokenizer=backend.tokenizer,
            temperature=1.0,
            device=backend.device,
        )
        probability = backend.noul(STATE, QUESTION, result, 1.0, 1.0)
    finally:
        backend.noul_head = previous
    assert 0.0 <= probability <= 1.0


def test_reports_written_with_required_fields(artifact, backend, test_policy, tmp_path):
    tokenizer = load_tokenizer(Path(artifact["report"]["manifest"]).parent / "tokenizer" / "tokenizer.json")
    report_dir = tmp_path / "evals"
    train_manifest = json.loads((artifact["out_dir"] / "manifest.json").read_text(encoding="utf-8"))
    tpc = tokens_per_char(tokenizer, "архитектура инвариант решение политика")
    write_report(
        report_dir / "tokenizer-report.json",
        tokenizer_report(
            tokens_per_char=tpc,
            tokens_per_char_gap_pct=None,
            vocab_size=tokenizer.get_vocab_size(),
            source="own-bpe",
            extra={"reference_tokenizer": None, "gap_reason": "эталон не задан в тесте"},
        ),
    )
    write_report(
        report_dir / "determinism-report.json",
        determinism_report(mismatch_rate_pct=0.0, runs=10, uv_lock_sha256="0" * 64),
    )
    scores = torch.randn(40, 3)
    labels = torch.randint(0, 3, (40,))
    calibration = calibrate_choice(
        scores, labels, split="calib", noul_threshold=0.35, confidence_threshold=0.8
    )
    write_report(
        report_dir / "decision-training-report.json",
        decision_training_report(
            curves={"loss": [row["loss"] for row in train_manifest["metrics"]["loss_curve"]]},
            ece=calibration.ece,
            brier=calibration.brier,
            reliability=calibration.reliability,
            macro_f1=0.5,
            thresholds={"confidence": 0.8, "noul": 0.35, "temperature": calibration.temperature},
            noul={"precision": 0.9, "recall": 0.8},
            skew_ce_delta=0.0,
        ),
    )
    audit = AuditLog(tmp_path / "audit.jsonl")
    service = DecisionService(policy=test_policy, backend=backend, audit_log=audit)
    latencies = []
    started = time.perf_counter()
    for i in range(10):
        t0 = time.perf_counter()
        service.decide(
            decision_type="docs.route",
            state=STATE,
            question=QUESTION,
            options=OPTIONS,
            mode="shadow",
            trace_id=f"latency-trace-{i:04d}",
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - started
    summary = latency_summary(latencies)
    write_report(
        report_dir / "nfr-report.json",
        nfr_report(
            decision_latency_p95_ms=summary["p95"],
            decision_latency_p99_ms=summary["p99"],
            decisions_per_sec=10 / elapsed,
            guard_overhead_pct=0.5,
            peak_vram_gb=0.0,
            free_disk_gb=10.0,
            lock_coverage_pct=100.0,
            cmp_latency_p95_ms=summary["p95"],
        ),
    )
    write_report(
        report_dir / "arch-specialist-report.json",
        arch_specialist_report(
            invalid_rate=0.0,
            validators={"schema": 6},
            latency_ms={"p95": 5.0},
            v6_response_sha_match=100.0,
        ),
    )
    for name in (
        "tokenizer-report.json",
        "determinism-report.json",
        "decision-training-report.json",
        "nfr-report.json",
        "arch-specialist-report.json",
    ):
        assert (report_dir / name).is_file()


def test_ad1_budget_all_model_configs():
    for path in sorted((ROOT / "configs" / "model").glob("*.yaml")):
        spec = load_model_config(path)
        with torch.device("meta"):
            model = build_model(spec)
        stats = model_param_stats(spec, model)
        assert stats.delta_pct <= spec.tolerance_pct, path
        assert stats.formula == spec.expected_params, path


def test_monorepo_boundaries():
    for path in (ROOT / "packages").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "research." not in text and "from research" not in text, path
        assert "import research" not in text, path
    copies = [p for p in (ROOT / "packages").rglob("*.schema.json")]
    assert copies == [], "схемы живут только в specs/** (AD-18)"


def test_fitness_constraints_pass():
    from mcp_server.validators import evaluate_constraints

    result = evaluate_constraints("CONSTRAINTS.yaml")
    assert result["verdict"] == "pass", result["findings"][:5]
    assert result["rules_checked"] >= 50
