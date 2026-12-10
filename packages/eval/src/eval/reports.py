"""Отчёты evals/*.json строго по evals/README.md §2.

Отчёт без обязательного поля — не PASS, а пробел: `require_fields` падает.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

REQUIRED = {
    "nfr-report.json": [
        "decision_latency_p95_ms",
        "decision_latency_p99_ms",
        "decisions_per_sec",
        "model_latency_p95_ms",
        "fail_safe_latency_p95_ms",
        "guard_overhead_pct",
        "peak_vram_gb",
        "free_disk_gb",
        "lock_coverage_pct",
        "cmp_latency_p95_ms",
    ],
    "determinism-report.json": ["mismatch_rate_pct", "runs", "stack"],
    "tokenizer-report.json": ["tokens_per_char", "tokens_per_char_gap_pct", "vocab_size", "source"],
    "decision-training-report.json": ["curves", "ece", "brier"],
    "decision-quality.json": [
        "macro_f1",
        "ece",
        "schema_valid_rate",
        "guard_violations",
        "failsafe_pass",
        "abstain_precision",
        "abstain_recall",
        "reliability",
        "thresholds",
    ],
    "arch-specialist-report.json": ["invalid_rate", "validators", "latency_ms", "v6_response_sha_match"],
}


class ReportError(ValueError):
    pass


def require_fields(report: dict, filename: str) -> None:
    missing = [field for field in REQUIRED.get(filename, []) if field not in report]
    if missing:
        raise ReportError(f"{filename}: отсутствуют обязательные поля {missing}")


def write_report(path: str | Path, report: dict) -> dict:
    out = Path(path)
    filename = out.name
    require_fields(report, filename)
    report.setdefault("generated_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    report.setdefault("platform", {"python": platform.python_version(), "system": platform.platform()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _round_optional(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def nfr_report(
    *,
    decision_latency_p95_ms: float | None,
    decision_latency_p99_ms: float | None,
    decisions_per_sec: float | None,
    guard_overhead_pct: float | None,
    peak_vram_gb: float,
    free_disk_gb: float,
    lock_coverage_pct: float,
    cmp_latency_p95_ms: float,
    model_latency_p95_ms: float | None = None,
    fail_safe_latency_p95_ms: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict:
    report = {
        "report": "nfr",
        "decision_latency_p95_ms": _round_optional(decision_latency_p95_ms, 3),
        "decision_latency_p99_ms": _round_optional(decision_latency_p99_ms, 3),
        "decisions_per_sec": _round_optional(decisions_per_sec, 3),
        "model_latency_p95_ms": _round_optional(model_latency_p95_ms, 3),
        "fail_safe_latency_p95_ms": _round_optional(fail_safe_latency_p95_ms, 3),
        "guard_overhead_pct": _round_optional(guard_overhead_pct, 4),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "free_disk_gb": round(free_disk_gb, 3),
        "lock_coverage_pct": round(lock_coverage_pct, 2),
        "cmp_latency_p95_ms": round(cmp_latency_p95_ms, 3),
    }
    report.update(extra or {})
    return report


def determinism_report(*, mismatch_rate_pct: float, runs: int, uv_lock_sha256: str, extra=None) -> dict:
    report = {
        "report": "determinism",
        "mismatch_rate_pct": round(mismatch_rate_pct, 6),
        "runs": int(runs),
        "stack": {"uv_lock_sha256": uv_lock_sha256},
    }
    report.update(extra or {})
    return report


def tokenizer_gap_pct(tokens_per_char: float, reference_tokens_per_char: float | None) -> float | None:
    """Относительное расхождение с эталонным словарём; без эталона — None.

    `tokens_per_char_gap_pct` — не «1 − токенов_на_символ»: значение 1 − tpc
    измеряет сжатие относительно char-level, а не расхождение словарей (ADR-002 AS-2).
    """
    if reference_tokens_per_char is None or reference_tokens_per_char <= 0:
        return None
    return abs(tokens_per_char - reference_tokens_per_char) / reference_tokens_per_char * 100.0


def tokenizer_report(
    *,
    tokens_per_char: float,
    tokens_per_char_gap_pct: float | None,
    vocab_size: int,
    source: str,
    extra=None,
) -> dict:
    report = {
        "report": "tokenizer",
        "tokens_per_char": round(tokens_per_char, 6),
        "tokens_per_char_gap_pct": _round_optional(tokens_per_char_gap_pct, 6),
        "vocab_size": int(vocab_size),
        "source": source,
    }
    report.update(extra or {})
    return report


def decision_training_report(
    *,
    curves: dict,
    ece: float,
    brier: float,
    reliability: list[dict],
    macro_f1: float,
    thresholds: dict,
    noul: dict,
    skew_ce_delta: float,
    extra=None,
) -> dict:
    report = {
        "report": "decision-training",
        "curves": curves,
        "ece": round(ece, 6),
        "brier": round(brier, 6),
        "reliability": reliability,
        "macro_f1": round(macro_f1, 6),
        "thresholds": thresholds,
        "noul": noul,
        "skew_ce_delta": skew_ce_delta,
    }
    report.update(extra or {})
    return report


def arch_specialist_report(
    *,
    invalid_rate: float,
    validators: dict,
    latency_ms: dict,
    v6_response_sha_match: float,
    extra=None,
) -> dict:
    report = {
        "report": "arch-specialist",
        "invalid_rate": round(invalid_rate, 6),
        "validators": validators,
        "latency_ms": latency_ms,
        "v6_response_sha_match": round(v6_response_sha_match, 6),
    }
    report.update(extra or {})
    return report
