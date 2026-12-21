#!/usr/bin/env python3
"""Температурная калибровка уверенности роутера (L13, IMPROVEMENT-STUDY-20261218).

Читает строки dev-калибровки (training/results/router_calibration.json) и holdout
(training/results/router_calibration_holdout.json), подбирает температуру T в логитной шкале
    p_T = sigmoid(logit(p) / T)
по минимуму NLL на dev отдельно для noul_probability (P(abstain)) и confidence (P(ok)),
и показывает ECE до/после на dev и holdout. T подбирается ТОЛЬКО на dev; holdout — контроль.

Best practice: temperature scaling — однопараметрическая калибровка, не меняет порядок
вероятностей (argmax), поэтому точность не страдает; при n<=50 доверительные границы широкие
(в отчёте не выдумываются — только точечные числа + явное предупреждение).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
try:  # та же метрика ECE, что и в калибровочном отчёте роутера
    from router_calibrate import ece_reliability  # type: ignore
except Exception:  # pragma: no cover — автономный фолбэк
    ece_reliability = None

DEFAULT_DEV = REPO / "training/results/router_calibration.json"
DEFAULT_HOLD = REPO / "training/results/router_calibration_holdout.json"
DEFAULT_OUT = REPO / "training/results/router_temperature.json"
EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def nll(probs: list[float], labels: list[int]) -> float:
    s = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        s += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return s / max(len(probs), 1)


def _ece(probs: list[float], labels: list[int]) -> float:
    if ece_reliability is None:
        # равномерные 10 бинов, как в router_calibrate.ece_reliability
        n = len(probs)
        ece = 0.0
        for b in range(10):
            lo, hi = b / 10, (b + 1) / 10
            idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == 9 and p == 1.0)]
            if not idx:
                continue
            mp = sum(probs[i] for i in idx) / len(idx)
            my = sum(labels[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(mp - my)
        return round(ece, 4)
    return ece_reliability(probs, labels)[0]


def fit_temperature(probs: list[float], labels: list[int]) -> tuple[float, float]:
    """Подбор T по минимуму NLL на dev (log-сетка, затем локальное уточнение)."""
    zs = [logit(p) for p in probs]
    best_t, best_nll = 1.0, nll(probs, labels)
    t = 0.05
    while t <= 50.0:
        cur = [sigmoid(z / t) for z in zs]
        v = nll(cur, labels)
        if v < best_nll:
            best_nll, best_t = v, t
        t *= 1.08
    # локальное уточнение вокруг лучшего T
    for step in (0.04, 0.02, 0.01):
        for cand in (best_t * (1 - step), best_t * (1 + step)):
            if cand <= 0.01:
                continue
            cur = [sigmoid(z / cand) for z in zs]
            v = nll(cur, labels)
            if v < best_nll:
                best_nll, best_t = v, cand
    return round(best_t, 4), round(best_nll, 6)


def apply_t(probs: list[float], t: float) -> list[float]:
    return [sigmoid(logit(p) / t) for p in probs]


def _rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")).get("rows") or []


def _block(probs: list[float], labels: list[int], t: float) -> dict:
    scaled = apply_t(probs, t)
    return {
        "n": len(probs),
        "ece_before": _ece(probs, labels),
        "ece_after": _ece(scaled, labels),
        "nll_before": round(nll(probs, labels), 6),
        "nll_after": round(nll(scaled, labels), 6),
    }


def _labels_noul(rows: list[dict]) -> tuple[list[float], list[int]]:
    return ([float(r["noul_probability"]) for r in rows],
            [1 if r.get("expected_abstain") else 0 for r in rows])


def _labels_conf(rows: list[dict]) -> tuple[list[float], list[int]]:
    return ([float(r["confidence"]) for r in rows],
            [1 if r.get("ok") else 0 for r in rows])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Температурная калибровка роутера (L13)")
    ap.add_argument("--dev", default=str(DEFAULT_DEV))
    ap.add_argument("--holdout", default=str(DEFAULT_HOLD))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    dev_rows = _rows(Path(a.dev))
    hold_rows = _rows(Path(a.holdout)) if Path(a.holdout).exists() else []
    if not dev_rows:
        print("нет dev-строк калибровки", file=sys.stderr)
        return 2

    result = {
        "schema": "router-temperature/v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dev": str(Path(a.dev).relative_to(REPO)) if Path(a.dev).is_relative_to(REPO) else a.dev,
        "holdout": str(Path(a.holdout).relative_to(REPO)) if Path(a.holdout).is_relative_to(REPO) else a.holdout,
        "targets": {},
        "warning": "n<=50: точечные оценки; доверительные интервалы для ECE не считались",
    }
    for name, fn in (("noul", _labels_noul), ("confidence", _labels_conf)):
        pd, yd = fn(dev_rows)
        t, _ = fit_temperature(pd, yd)
        block = {"T": t, "dev": _block(pd, yd, t)}
        if hold_rows:
            ph, yh = fn(hold_rows)
            block["holdout"] = _block(ph, yh, t)
        result["targets"][name] = block
        print(f"{name:10s} T={t:<7} dev ECE {block['dev']['ece_before']} → {block['dev']['ece_after']}",
              end="")
        if "holdout" in block:
            print(f" · holdout ECE {block['holdout']['ece_before']} → {block['holdout']['ece_after']}")
        else:
            print()

    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("→", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
