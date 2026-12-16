#!/usr/bin/env python3
"""Независимая проверка adversarial-пересчёта E1 re-eval (offer-2).

Читает evals/e1-val-reeval.json, пересчитывает парные 2σ по 33 сегментам
и проверяет выводы/дефекты из reports/swarm/reeval-e1-adversarial.md.
Только stdlib; ничего не пишет и не меняет.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "evals" / "e1-val-reeval.json"


def paired_stats(a: list[float], b: list[float]) -> dict:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean = sum(diffs) / n
    std = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    se = std / math.sqrt(n)
    base_mean = sum(b) / n
    delta_pct = 100.0 * mean / base_mean
    sigma_pct = 100.0 * se / base_mean
    lo, hi = delta_pct - 2 * sigma_pct, delta_pct + 2 * sigma_pct
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "se": se,
        "delta_pct": delta_pct,
        "sigma_pct": sigma_pct,
        "two_sigma_pct": 2 * sigma_pct,
        "lo": lo,
        "hi": hi,
        "crosses_zero": lo <= 0.0 <= hi,
        "z": abs(mean) / se,
        "segments_better": sum(1 for d in diffs if d < 0),
    }


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    points = report["points"]
    base_name = report["baseline"]
    segs = {name: p["segment_losses"] for name, p in points.items()}
    base = segs[base_name]

    # 1. Все точки: совпадение с JSON, 2σ не пересекает 0, порог 2 % не достигнут.
    per_point = {}
    for name, point in points.items():
        if name == base_name:
            continue
        s = paired_stats(segs[name], base)
        per_point[name] = s
        reported = report["comparisons"][name]
        assert round(s["delta_pct"], 3) == reported["delta_pct"], (name, s["delta_pct"], reported)
        assert round(s["sigma_pct"], 3) == reported["std_err_pct"], (name, s["sigma_pct"], reported)
        assert (s["lo"] <= 0.0 <= s["hi"]) is False, (name, s["lo"], s["hi"])
        assert s["z"] > 2.0, (name, s["z"])
        assert s["delta_pct"] > -2.0, (name, s["delta_pct"])
        assert s["lo"] > -2.0, (name, s["lo"])
        assert s["n"] == 33, (name, s["n"])

    best = min(per_point, key=lambda k: per_point[k]["delta_pct"])
    assert best == "cosine-adamw-qknorm-zloss", best
    b = per_point[best]
    assert abs(b["delta_pct"] - (-0.4133)) < 0.0001
    assert abs(b["sigma_pct"] - 0.0389) < 0.0001
    assert abs(b["two_sigma_pct"] - 0.0779) < 0.0001
    assert abs(b["lo"] - (-0.4911)) < 0.0001
    assert abs(b["hi"] - (-0.3354)) < 0.0001
    assert b["segments_better"] == 32
    assert abs(b["z"] - 10.61) < 0.01
    # До порога -2 %: >1.5 п.п. от края 2σ-интервала.
    assert b["lo"] - (-2.0) > 1.5

    # 2. Граничные пары ранжирования.
    def pair(a: str, c: str) -> dict:
        return paired_stats(segs[a], segs[c])

    p = pair("cosine-adamw-qknorm-zloss", "cosine-adamw-qknorm")
    assert abs(p["delta_pct"] - (-0.1881)) < 0.0001
    assert abs(p["two_sigma_pct"] - 0.0703) < 0.0001
    assert abs(p["z"] - 5.36) < 0.01 and not p["crosses_zero"]

    p = pair("cosine-adamw-qknorm-zloss", "wsd-adamw-lr6e-4")
    assert abs(p["delta_pct"] - (-0.1026)) < 0.0001
    assert abs(p["two_sigma_pct"] - 0.0708) < 0.0001
    assert abs(p["z"] - 2.90) < 0.01 and not p["crosses_zero"]

    p = pair("cosine-adamw-qknorm", "wsd-adamw-lr6e-4")
    assert abs(p["delta_pct"] - 0.0857) < 0.0001
    assert abs(p["two_sigma_pct"] - 0.0851) < 0.0001
    assert abs(p["z"] - 2.01) < 0.01
    # Граница: интервал не пересекает 0, но зазор < 0.001 п.п.
    assert not p["crosses_zero"] and p["lo"] < 0.001

    p = pair("muon-lr6e-4", "wsd-adamw-lr1.2e-3")
    assert abs(p["delta_pct"] - (-0.0866)) < 0.0001
    assert abs(p["two_sigma_pct"] - 0.1362) < 0.0001
    assert p["crosses_zero"], p

    # 3. Дефект единиц: segment_losses ~511×val_loss_full (per-sequence sum).
    base_mean_seg = sum(base) / len(base)
    ratio = base_mean_seg / points[base_name]["val_loss_full"]
    assert 510.0 < ratio < 512.0, ratio
    delta_loss = report["comparisons"]["cosine-adamw-qknorm"]["delta_loss"]
    assert abs(delta_loss / 511.0 - (-0.0105755)) < 1e-6
    full_delta = points["cosine-adamw-qknorm"]["val_loss_full"] - points[base_name]["val_loss_full"]
    assert abs(full_delta - (-0.010323)) < 1e-6
    # Расхождение delta_loss/511 с val_loss_full из-за равновесного усреднения сегментов.
    assert abs(delta_loss / 511.0 - full_delta) > 1e-4

    # 4. Дефект разбиения: 1494/32 даёт 33 сегмента, последний 22 против 46.
    n_items = report["val_sequences"]
    segments = report["segments"]
    step = max(1, n_items // 32)
    bounds = [(s, min(s + step, n_items)) for s in range(0, n_items, step)]
    assert len(bounds) == segments == 33
    assert [h - l for l, h in bounds][:2] == [46, 46]
    assert bounds[-1][1] - bounds[-1][0] == 22
    weights = [h - l for l, h in bounds]
    assert sum(weights) == n_items == 1494

    # 5. Взвешивание 46/22 не переворачивает выводы (qknorm vs wsd остаётся >2σ).
    def weighted_pair(a: str, c: str) -> tuple[float, float, float]:
        diffs = [x - y for x, y in zip(segs[a], segs[c])]
        w = weights
        W = sum(w)
        mean = sum(wi * di for wi, di in zip(w, diffs)) / W
        s2 = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
        se = (s2 * sum(wi * wi for wi in w) / (W * W)) ** 0.5
        base_w = sum(wi * bi for wi, bi in zip(w, segs[c])) / W
        delta_pct = 100.0 * mean / base_w
        two_sigma_pct = 200.0 * se / base_w
        z = abs(mean) / se
        return delta_pct, two_sigma_pct, z

    dp, ts, z = weighted_pair("cosine-adamw-qknorm", "wsd-adamw-lr6e-4")
    assert 0.089 < dp < 0.091 and 0.085 < ts < 0.086 and 2.10 < z < 2.12, (dp, ts, z)
    assert dp - ts > 0.0
    dp, ts, z = weighted_pair("cosine-adamw-qknorm-zloss", "wsd-adamw-lr6e-4")
    assert 2.8 < z < 2.95 and dp < 0.0 and dp + ts < 0.0, (dp, ts, z)
    dp, ts, z = weighted_pair("muon-lr6e-4", "wsd-adamw-lr1.2e-3")
    assert z < 2.0 and dp - ts < 0.0 < dp + ts, (dp, ts, z)

    print(
        "OK: 7 точек пересчитаны; REJECTED устойчив (лучшая %s: %.4f%% ± %.4f%% [%.4f; %.4f], "
        "до -2%% %.2f п.п.); ранжирование: z=2.01 у qknorm/wsd; дефект масштаба %.2f×; "
        "сегментов %d, веса хвоста 22/46."
        % (
            best,
            b["delta_pct"],
            b["two_sigma_pct"],
            b["lo"],
            b["hi"],
            b["lo"] - (-2.0),
            ratio,
            segments,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
