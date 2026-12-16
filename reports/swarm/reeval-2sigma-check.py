#!/usr/bin/env python3
"""Независимый пересчёт парной разницы и 2σ по сегментам (offer-2).

Читает evals/e1-val-reeval.json и evals/ablation-e1-v1.json, пересчитывает
статистику с нуля (не импортируя scripts/reeval_val.py) и проверяет:
  * delta_pct / std_err_pct / significant_2sigma / segments_better совпадают
    с записанными в json с точностью округления;
  * ни у одной из 7 точек 2σ-интервал разницы с baseline не пересекает ноль;
  * лучшая точка полного val-среза всё ещё далеко от порога 2 % -> REJECTED;
  * масштаб segment_losses: средневзвешенное по длине сегментов / 511
    совпадает с val_loss_full (скрытый множитель seq_len-1).

Запуск: python3 reports/swarm/reeval-2sigma-check.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REEVAL = ROOT / "evals" / "e1-val-reeval.json"
GRID = ROOT / "evals" / "ablation-e1-v1.json"
T_CRIT_975_DF32 = 2.036933  # t_{0.975, 32}, n=33 сегмента


def paired_stats(point: list[float], base: list[float]) -> dict:
    assert len(point) == len(base) == 33
    diffs = [s - b for s, b in zip(point, base)]
    n = len(diffs)
    mean = sum(diffs) / n
    std = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    se = std / math.sqrt(n)
    base_mean = sum(base) / n
    delta_pct = 100.0 * mean / base_mean
    sigma_pct = 100.0 * se / base_mean
    return {
        "mean": mean,
        "std": std,
        "se": se,
        "delta_pct": delta_pct,
        "sigma_pct": sigma_pct,
        "two_sigma_pct": 2.0 * sigma_pct,
        "lo_2s": delta_pct - 2.0 * sigma_pct,
        "hi_2s": delta_pct + 2.0 * sigma_pct,
        "lo_t": delta_pct - T_CRIT_975_DF32 * sigma_pct,
        "hi_t": delta_pct + T_CRIT_975_DF32 * sigma_pct,
        "t": delta_pct / sigma_pct,
        "crosses_zero_2s": abs(delta_pct) <= 2.0 * sigma_pct,
        "crosses_zero_t": abs(delta_pct) <= T_CRIT_975_DF32 * sigma_pct,
        "segments_better": sum(1 for d in diffs if d < 0),
    }


def main() -> int:
    reeval = json.loads(REEVAL.read_text(encoding="utf-8"))
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    base_name = reeval["baseline"]
    base = reeval["points"][base_name]["segment_losses"]
    assert len(base) == reeval["segments"] == 33

    print(f"reeval sha256: {hashlib.sha256(REEVAL.read_bytes()).hexdigest()}")
    print(f"grid   sha256: {hashlib.sha256(GRID.read_bytes()).hexdigest()}")
    print(f"baseline: {base_name}  n_segments={len(base)}")

    # 1) Масштаб сегментов: 32 сегмента по 46 последовательностей + хвост 22 = 1494.
    val_seq = reeval["val_sequences"]
    step = val_seq // 32
    lengths = [min(step, val_seq - s) for s in range(0, val_seq, step)]
    lengths = [x for x in lengths if x > 0]
    assert len(lengths) == len(base) == 33 and sum(lengths) == val_seq == 1494
    weighted = sum(v * L for v, L in zip(base, lengths)) / sum(lengths)
    full = reeval["points"][base_name]["val_loss_full"]
    scale = (sum(base) / len(base)) / full
    print(
        f"scale: weighted segment mean / val_loss_full = {weighted / full:.6f} "
        f"(scale ~{scale:.3f} = seq_len-1 = 511)"
    )
    assert abs(weighted / full - 511) / 511 < 1e-6, "веса сегментов не дают множитель 511"
    assert abs(weighted / 511 - full) < 1e-6, "segment_losses не кратны 511*val_loss"

    # 2) Пересчёт всех точек vs baseline и сверка с json.
    print(
        "\nточка | Δ% | σ% | 2σ% | 2σ-интервал | пересекает 0? | t | better/33"
    )
    best = None
    reported = reeval["comparisons"]
    assert set(reported) == set(reeval["points"]) - {base_name}
    for name, point in reeval["points"].items():
        if name == base_name:
            continue
        st = paired_stats(point["segment_losses"], base)
        rep = reported[name]
        assert rep["segments"] == len(base) == 33
        assert abs(st["delta_pct"] - rep["delta_pct"]) <= 0.0005 + 1e-12, (
            name,
            st["delta_pct"],
            rep["delta_pct"],
        )
        assert abs(st["sigma_pct"] - rep["std_err_pct"]) <= 0.0005 + 1e-12, (
            name,
            st["sigma_pct"],
            rep["std_err_pct"],
        )
        assert abs(round(st["mean"], 6) - rep["delta_loss"]) < 1e-9
        assert st["segments_better"] == rep["segments_better"]
        assert st["crosses_zero_2s"] is False
        assert rep["significant_2sigma"] is True
        assert abs(st["delta_pct"]) > 2 * st["sigma_pct"]
        assert st["crosses_zero_t"] is False
        if best is None or st["delta_pct"] < best[1]["delta_pct"]:
            best = (name, st)
        print(
            f"{name:28s} | {st['delta_pct']:+.4f} | {st['sigma_pct']:.4f} | "
            f"{st['two_sigma_pct']:.4f} | [{st['lo_2s']:+.4f}, {st['hi_2s']:+.4f}] | "
            f"нет | {st['t']:+.2f} | {st['segments_better']}"
        )

    assert best is not None
    name, st = best
    assert st["delta_pct"] <= -0.30 and st["delta_pct"] > -2.0
    print(
        f"\nлучшая точка полного val: {name} Δ={st['delta_pct']:+.4f}% "
        f"±2σ {st['two_sigma_pct']:.4f}% (верхняя граница {st['hi_2s']:+.4f}%)"
    )
    margin_sigma = (st["delta_pct"] - (-2.0)) / st["sigma_pct"]
    print(f"зазор до порога -2%: {margin_sigma:.1f}σ (SE={st['sigma_pct']:.4f}%)")
    assert margin_sigma > 30

    # 3) Ранжирование: попарные разницы топ-3 на полном срезе.
    top = sorted(
        ((n, paired_stats(p["segment_losses"], base)) for n, p in reeval["points"].items()
         if n != base_name),
        key=lambda kv: kv[1]["delta_pct"],
    )[:3]
    print("\nтоп-3 попарно (2σ):")
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            st = paired_stats(
                reeval["points"][a[0]]["segment_losses"],
                reeval["points"][b[0]]["segment_losses"],
            )
            print(
                f"{a[0]} - {b[0]}: Δ={st['delta_pct']:+.4f}% 2σ={st['two_sigma_pct']:.4f}% "
                f"crosses2s={st['crosses_zero_2s']} crosses_t={st['crosses_zero_t']}"
            )

    # 4) Вердикт сетки на 4 последовательностях и его воспроизведение на полном срезе.
    verdict = grid["analysis"]["verdict"]
    assert verdict.startswith("E1 REJECTED")
    base4 = next(r for r in grid["results"] if r["point"] == base_name)["val_loss"]
    deltas4 = {
        r["point"]: round(100.0 * (r["val_loss"] - base4) / base4, 3)
        for r in grid["results"]
        if r.get("status") == "ok"
    }
    best4 = min(deltas4, key=lambda k: deltas4[k])
    assert deltas4[best4] > -2.0
    assert grid["analysis"]["best"]["point"] == best4
    assert grid["analysis"]["best"]["delta_val_pct"] == deltas4[best4]
    print(f"\n4-seq best: {best4} {deltas4[best4]:+.3f}% -> threshold -2% не достигнут -> {verdict[:11]}")
    print("\nOK: все проверки пройдены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
