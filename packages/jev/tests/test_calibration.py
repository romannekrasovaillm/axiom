"""NFR-009/AD-5: ECE/Brier/reliability, temperature на calib, запрет калибровки на train."""
from __future__ import annotations

import pytest
import torch

from jev.calibration import (
    CalibrationError,
    apply_isotonic,
    calibrate_choice,
    ece,
    fit_isotonic,
    fit_temperature,
    macro_f1,
    reliability_curve,
)


def test_ece_perfectly_calibrated_is_zero():
    probs = [0.8] * 100 + [0.2] * 100
    correct = [True] * 80 + [False] * 20 + [True] * 20 + [False] * 80
    assert ece(probs, correct, n_bins=10) <= 0.02


def test_ece_detects_overconfidence():
    probs = [0.99] * 100
    correct = [True] * 50 + [False] * 50
    assert ece(probs, correct, n_bins=10) >= 0.4


def test_temperature_fit_reduces_nll():
    torch.manual_seed(0)
    scores = torch.randn(300, 3) * 3.0
    labels = scores.argmax(dim=-1)
    labels[::7] = torch.randint(0, 3, labels[::7].shape)
    tau = fit_temperature(scores, labels)
    import torch.nn.functional as F

    before = F.cross_entropy(scores, labels).item()
    after = F.cross_entropy(scores / tau, labels).item()
    assert after <= before + 1e-6


def test_calibration_only_on_calib_split():
    scores = torch.randn(20, 3)
    labels = torch.randint(0, 3, (20,))
    with pytest.raises(CalibrationError):
        calibrate_choice(
            scores,
            labels,
            split="train",
            noul_threshold=0.35,
            confidence_threshold=0.8,
        )


def test_calibration_artifact_reliability_curve():
    scores = torch.randn(120, 3) * 2
    labels = scores.argmax(-1)
    artifact = calibrate_choice(
        scores,
        labels,
        split="calib",
        noul_threshold=0.35,
        confidence_threshold=0.8,
    )
    assert artifact.split == "calib"
    assert artifact.calibration_id
    assert 0 <= artifact.ece <= 1
    assert len(artifact.reliability) == 10
    assert all("confidence" in row for row in reliability_curve([0.9], [True]))


def test_macro_f1():
    assert macro_f1(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert macro_f1(["a", "a", "a"], ["a", "b", "b"]) < 0.6


def test_isotonic_monotone():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    targets = [1.0, 0.0, 1.0, 0.0, 1.0]
    points = fit_isotonic(values, targets)
    ys = [apply_isotonic(points, v) for v in values]
    assert ys == sorted(ys)
    assert all(0.0 <= y <= 1.0 for y in ys)
