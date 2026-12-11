"""Переоценка val: арифметика сегментов и парная разница (без обучения)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "scripts" / "reeval_val.py"
    spec = importlib.util.spec_from_file_location("reeval_val", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_bounds_covers_all_items_without_gaps() -> None:
    reeval = _module()
    bounds = reeval.split_bounds(100, 32)
    assert bounds[0][0] == 0
    assert bounds[-1][1] == 100
    for (_, high), (low, _) in zip(bounds, bounds[1:]):
        assert high == low
    assert sum(high - low for low, high in bounds) == 100


def test_reduce_segments_handles_batch_spanning_two_segments() -> None:
    reeval = _module()
    bounds = [(0, 2), (2, 4)]
    batches = [
        (0, 2, 2.0, 2),       # целиком в первом сегменте
        (2, 4, 6.0, 2),       # целиком во втором
        (1, 3, 4.0, 2),       # пополам: по 2.0 в каждый сегмент
    ]
    segments = reeval.reduce_segments(batches, bounds)
    # батч (1, 3) даёт по 2.0 в каждый сегмент (средний loss 2.0, по одному токену)
    assert segments[0] == round((2.0 + 2.0) / 3, 6)
    assert segments[1] == round((6.0 + 2.0) / 3, 6)


def test_compare_detects_uniform_gain_and_calls_noise_noise() -> None:
    reeval = _module()
    base = [4.70, 4.72, 4.68, 4.71]
    assert reeval.compare(base, base)["significant_2sigma"] is False
    assert reeval.compare(base, base)["delta_loss"] == 0.0

    better = [4.65, 4.67, 4.63, 4.66]
    gain = reeval.compare(better, base)
    assert gain["delta_pct"] < -0.5
    assert gain["significant_2sigma"] is True
    assert gain["segments_better"] == 4

    noisy = [4.79, 4.61, 4.73, 4.66]
    mixed = reeval.compare(noisy, base)
    assert mixed["significant_2sigma"] is False
