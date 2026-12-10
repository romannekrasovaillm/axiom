"""Отчёты: обязательные поля evals/README.md §2 и отказ при пропуске поля."""
from __future__ import annotations

import json

import pytest

from eval.metrics import latency_summary, percentile
from eval.reports import (
    ReportError,
    arch_specialist_report,
    decision_training_report,
    determinism_report,
    nfr_report,
    tokenizer_gap_pct,
    tokenizer_report,
    write_report,
)


def test_percentiles():
    values = list(range(1, 101))
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    summary = latency_summary(values)
    assert summary["n"] == 100
    assert summary["p95"] >= summary["p50"]


def test_all_required_reports_have_fields(tmp_path):
    nfr = nfr_report(
        decision_latency_p95_ms=1.0,
        decision_latency_p99_ms=2.0,
        decisions_per_sec=10.0,
        guard_overhead_pct=0.5,
        peak_vram_gb=0.0,
        free_disk_gb=50.0,
        lock_coverage_pct=100.0,
        cmp_latency_p95_ms=3.0,
    )
    write_report(tmp_path / "nfr-report.json", nfr)
    det = determinism_report(mismatch_rate_pct=0.0, runs=10, uv_lock_sha256="a" * 64)
    write_report(tmp_path / "determinism-report.json", det)
    tok = tokenizer_report(tokens_per_char=0.1, tokens_per_char_gap_pct=90.0, vocab_size=16384, source="own-bpe")
    write_report(tmp_path / "tokenizer-report.json", tok)
    train = decision_training_report(
        curves={"loss": [1.0, 0.9]},
        ece=0.01,
        brier=0.1,
        reliability=[],
        macro_f1=0.8,
        thresholds={"confidence": 0.8, "noul": 0.35, "temperature": 1.0},
        noul={"precision": 0.9, "recall": 0.8},
        skew_ce_delta=0.0,
    )
    write_report(tmp_path / "decision-training-report.json", train)
    arch = arch_specialist_report(
        invalid_rate=0.0,
        validators={"schema": 6},
        latency_ms={"p95": 10.0},
        v6_response_sha_match=100.0,
    )
    write_report(tmp_path / "arch-specialist-report.json", arch)
    for name in (
        "nfr-report.json",
        "determinism-report.json",
        "tokenizer-report.json",
        "decision-training-report.json",
        "arch-specialist-report.json",
    ):
        data = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        assert data["generated_at"]


def test_missing_required_field_rejected(tmp_path):
    with pytest.raises(ReportError):
        write_report(tmp_path / "nfr-report.json", {"decision_latency_p95_ms": 1.0})


def test_tokenizer_gap_is_relative_to_reference():
    assert tokenizer_gap_pct(0.09, 0.10) == pytest.approx(10.0)
    assert tokenizer_gap_pct(0.11, 0.10) == pytest.approx(10.0)
    assert tokenizer_gap_pct(0.09, None) is None
    assert tokenizer_gap_pct(0.09, 0.0) is None
    report = tokenizer_report(
        tokens_per_char=0.09,
        tokens_per_char_gap_pct=None,
        vocab_size=100,
        source="own-bpe",
        extra={"reference_tokenizer": None, "gap_reason": "эталона нет"},
    )
    assert report["tokens_per_char_gap_pct"] is None
    assert report["reference_tokenizer"] is None


def test_nfr_without_successful_decisions_does_not_report_fail_safe_latency(tmp_path):
    nfr = nfr_report(
        decision_latency_p95_ms=None,
        decision_latency_p99_ms=None,
        decisions_per_sec=None,
        guard_overhead_pct=None,
        peak_vram_gb=0.0,
        free_disk_gb=50.0,
        lock_coverage_pct=100.0,
        cmp_latency_p95_ms=3.0,
        model_latency_p95_ms=None,
        fail_safe_latency_p95_ms=12.5,
        extra={"statuses": {"unavailable": 80}},
    )
    assert nfr["decision_latency_p95_ms"] is None
    assert nfr["decision_latency_p99_ms"] is None
    assert nfr["decisions_per_sec"] is None
    assert nfr["model_latency_p95_ms"] is None
    assert nfr["fail_safe_latency_p95_ms"] == 12.5
    assert nfr["statuses"] == {"unavailable": 80}
    write_report(tmp_path / "nfr-report.json", nfr)
