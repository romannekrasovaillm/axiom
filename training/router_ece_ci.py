#!/usr/bin/env python3
"""Доверительные интервалы метрик калибровки роутера (L13, IMPROVEMENT-STUDY-20261218).

Зачем: `router_temperature.json` даёт точечные ECE при n=39 (dev) и n=47 (holdout) и честно
пишет «при n<=50 доверительные границы широкие». Этот скрипт границы считает, а не умалчивает
(библиотека Ариадны: `llm-pretrain/small-llm-eval-hygiene` — «число примеров и CI рядом с
баллом»; `pokeeai/pokee-five-seed-analysis` — mean/std/95% CI, не объявлять победителя при
перекрывающихся CI). Метод: перцентильный bootstrap (ресемплинг строк, B=5000, фиксированный
seed), ECE — равномерные 10 бинов ровно как в `scripts/router_calibrate.py::ece_reliability`.

Выход: `training/results/router_ece_ci.json` — для `noul_probability` и `confidence`, до и после
температурной калибровки (T берётся из `router_temperature.json`), на dev и holdout:
точка, 95% CI, вердикт против цели ECE<=0.05 (NFR-Q2) и грубая оценка n для полуширины <= 0.01.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DEV = REPO / "training/results/router_calibration.json"
DEFAULT_HOLD = REPO / "training/results/router_calibration_holdout.json"
DEFAULT_TEMP = REPO / "training/results/router_temperature.json"
DEFAULT_OUT = REPO / "training/results/router_ece_ci.json"
ECE_TARGET = 0.05  # NFR-Q2
N_BINS = 10
BOOT = 5000
SEED = 1337
EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def ece(probs: list[float], labels: list[int], n_bins: int = N_BINS) -> float:
    """Равномерные бины по вероятности — как в scripts/router_calibrate.ece_reliability."""
    n = len(probs)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        mp = sum(probs[i] for i in idx) / len(idx)
        my = sum(labels[i] for i in idx) / len(idx)
        total += len(idx) / n * abs(mp - my)
    return total


def brier(probs: list[float], labels: list[int]) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / n


def accuracy(probs: list[float], labels: list[int], th: float = 0.5) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    return sum(int((p >= th) == bool(y)) for p, y in zip(probs, labels)) / n


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def bootstrap_ci(
    probs: list[float],
    labels: list[int],
    metric,
    n_boot: int | None = None,
    seed: int = SEED,
) -> dict:
    """Перцентильный bootstrap: ресемплинг пар (p, y) с возвращением."""
    if n_boot is None:
        n_boot = BOOT
    n = len(probs)
    point = round(metric(probs, labels), 6)
    if n == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "n_boot": n_boot}
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        samples.append(metric([probs[i] for i in idx], [labels[i] for i in idx]))
    samples.sort()
    return {
        "point": point,
        "ci_low": round(percentile(samples, 0.025), 6),
        "ci_high": round(percentile(samples, 0.975), 6),
        "n": n,
        "n_boot": n_boot,
    }


def verdict_vs_target(ci: dict, target: float = ECE_TARGET) -> str:
    """Что можно утверждать о цели по этому n."""
    if ci["ci_high"] <= target:
        return "pass"  # весь 95% CI ниже цели
    if ci["ci_low"] > target:
        return "fail"  # весь 95% CI выше цели
    return "undecided"  # CI накрывает цель — на этом n ни приговор, ни оправдание


def n_for_halfwidth(ci: dict, target_halfwidth: float = 0.01) -> int | None:
    """Грубая оценка n, чтобы полуширина CI стала <= target_halfwidth (масштаб 1/sqrt(n))."""
    n = ci.get("n") or 0
    if n == 0:
        return None
    half = (ci["ci_high"] - ci["ci_low"]) / 2.0
    if half <= 0:
        return n
    return int(math.ceil(n * (half / target_halfwidth) ** 2))


def apply_t(probs: list[float], t: float) -> list[float]:
    return [sigmoid(logit(p) / t) for p in probs]


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("rows") or []


def _labels_noul(rows: list[dict]) -> tuple[list[float], list[int]]:
    return (
        [float(r["noul_probability"]) for r in rows],
        [1 if r.get("expected_abstain") else 0 for r in rows],
    )


def _labels_conf(rows: list[dict]) -> tuple[list[float], list[int]]:
    return (
        [float(r["confidence"]) for r in rows],
        [1 if r.get("ok") else 0 for r in rows],
    )


def _block(probs: list[float], labels: list[int]) -> dict:
    ece_ci = bootstrap_ci(probs, labels, ece)
    ece_ci["verdict_vs_target"] = verdict_vs_target(ece_ci)
    ece_ci["n_for_halfwidth_0.01"] = n_for_halfwidth(ece_ci)
    return {
        "ece": ece_ci,
        "brier": bootstrap_ci(probs, labels, brier),
        "accuracy": bootstrap_ci(probs, labels, accuracy),
    }


def build_report(dev_path: Path, hold_path: Path, temp_path: Path) -> dict:
    temps: dict = {}
    if temp_path.exists():
        try:
            temps = json.loads(temp_path.read_text(encoding="utf-8")).get("targets") or {}
        except (OSError, json.JSONDecodeError):
            temps = {}
    out: dict = {
        "schema": "router-ece-ci/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "method": {
            "bootstrap": "percentile, resample rows with replacement",
            "n_boot": BOOT,
            "seed": SEED,
            "ece_bins": N_BINS,
            "ece_target": ECE_TARGET,
        },
        "slices": {},
    }
    for name, path in (("dev", dev_path), ("holdout", hold_path)):
        rows = _rows(path)
        if not rows:
            out["slices"][name] = {"n": 0, "note": "нет строк"}
            continue
        slice_out: dict = {"n": len(rows), "source": str(path)}
        for target, loader in (("noul", _labels_noul), ("confidence", _labels_conf)):
            probs, labels = loader(rows)
            t = float((temps.get(target) or {}).get("T") or 1.0)
            slice_out[target] = {
                "before": _block(probs, labels),
                "after_T": _block(apply_t(probs, t), labels),
                "T": t,
            }
        out["slices"][name] = slice_out
    return out


def main(argv=None) -> int:
    global BOOT
    ap = argparse.ArgumentParser(description="Bootstrap CI для ECE/Brier/accuracy калибровки роутера")
    ap.add_argument("--dev", default=str(DEFAULT_DEV))
    ap.add_argument("--holdout", default=str(DEFAULT_HOLD))
    ap.add_argument("--temp", default=str(DEFAULT_TEMP))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args(argv)

    BOOT = a.boot
    report = build_report(Path(a.dev), Path(a.holdout), Path(a.temp))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for name in ("dev", "holdout"):
        s = report["slices"].get(name) or {}
        if not s.get("n"):
            continue
        for target in ("noul", "confidence"):
            for stage in ("before", "after_T"):
                e = s[target][stage]["ece"]
                print(
                    f"{name:8} {target:11} {stage:8} ECE={e['point']:.4f} "
                    f"CI95=[{e['ci_low']:.4f}; {e['ci_high']:.4f}] "
                    f"vs {ECE_TARGET}: {e['verdict_vs_target']} "
                    f"(n={e['n']}, n~{e['n_for_halfwidth_0.01']} для полуширины 0.01)"
                )
    print(f"→ {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
