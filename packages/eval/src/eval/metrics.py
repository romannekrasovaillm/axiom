"""Метрики отчётов: перцентили, пропускная способность, покрытие локом."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q вне [0,100]")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def latency_summary(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "mean": round(sum(values) / len(values), 3),
    }


def throughput(count: int, elapsed_sec: float) -> float:
    return count / elapsed_sec if elapsed_sec > 0 else 0.0


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lock_coverage_pct(imported_modules: Iterable[str], lock_text: str) -> float:
    names = [m.split(".")[0] for m in imported_modules if m]
    if not names:
        return 100.0
    covered = sum(1 for name in names if name.lower() in lock_text.lower())
    return 100.0 * covered / len(names)
