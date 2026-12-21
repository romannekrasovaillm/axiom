#!/usr/bin/env python3
"""L2a: порог θ_noul по вероятности null как гейт abstain (офлайн, без переобучения).

Свипает θ по noul_probability строк калибровки (dev) и выбирает θ* максимизацией индекса Юдена
(recall + specificity − 1); holdout — контроль без подгонки. Правило выбора θ — единственное
и объявлено здесь: никакой ручной подстройки по holdout.

Внимание: строк мало (dev n=39, holdout n=47) — точечная оценка, не приговор; решение о смене
θ_noul в проде принимает владелец (ADR-021 prev).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DEV = REPO / "training/results/router_calibration.json"
DEFAULT_HOLD = REPO / "training/results/router_calibration_holdout.json"
DEFAULT_OUT = REPO / "training/results/router_noul_threshold.json"
GRID = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75]


def confusion(rows: list[dict], th: float) -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        pred = float(r["noul_probability"]) >= th
        truth = bool(r.get("expected_abstain"))
        tp += int(pred and truth)
        fp += int(pred and not truth)
        fn += int((not pred) and truth)
        tn += int((not pred) and not truth)
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "theta": th, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": round(rec, 4), "specificity": round(spec, 4), "precision": round(prec, 4),
        "f1": round(f1, 4), "youden_j": round(rec + spec - 1, 4),
        "balanced_accuracy": round((rec + spec) / 2, 4),
    }


def pick(rows: list[dict]) -> dict:
    return max((confusion(rows, th) for th in GRID), key=lambda c: (c["youden_j"], -c["fp"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="L2a: свип θ_noul по вероятности null")
    ap.add_argument("--dev", default=str(DEFAULT_DEV))
    ap.add_argument("--holdout", default=str(DEFAULT_HOLD))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    dev = json.loads(Path(a.dev).read_text(encoding="utf-8"))["rows"]
    hold = json.loads(Path(a.holdout).read_text(encoding="utf-8"))["rows"] if Path(a.holdout).exists() else []
    best = pick(dev)
    out = {
        "schema": "router-noul-threshold/v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": "θ* = argmax Youden J on dev (recall + specificity - 1), tie-break -fp",
        "dev_n": len(dev),
        "holdout_n": len(hold),
        "grid": GRID,
        "dev_sweep": [confusion(dev, th) for th in GRID],
        "theta_star": best["theta"],
        "dev_at_theta_star": best,
        "dev_at_0.25": confusion(dev, 0.25),
        "holdout_at_theta_star": confusion(hold, best["theta"]) if hold else None,
        "holdout_at_0.25": confusion(hold, 0.25) if hold else None,
        "note": "малая выборка (n=39/47); смена θ_noul в проде — решение владельца",
    }
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"θ* = {best['theta']} (dev recall {best['recall']}, fp {best['fp']})")
    if hold:
        h = out["holdout_at_theta_star"]
        h25 = out["holdout_at_0.25"]
        print(f"holdout @θ*: recall {h['recall']} fp {h['fp']} · @0.25: recall {h25['recall']} fp {h25['fp']}")
    print("→", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
