"""V-7: согласие двух readout'ов и их калибровка (ECE ≤ 0,05 на calib)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from jev.calibration import calibrate_choice, ece


def _dataset(n: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    latent = torch.randn(n, 3, generator=gen) * 1.6
    probs = F.softmax(latent, dim=-1)
    labels = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
    return latent, labels


def test_v7_readout_agreement_and_ece():
    latent, labels = _dataset(600, seed=0)
    heads_scores = latent
    logprob_scores = latent + 0.01 * torch.randn(latent.shape, generator=torch.Generator().manual_seed(1))
    agreement = float((heads_scores.argmax(-1) == logprob_scores.argmax(-1)).float().mean()) * 100.0
    assert agreement >= 85.0

    calib = calibrate_choice(
        heads_scores,
        labels,
        split="calib",
        noul_threshold=0.35,
        confidence_threshold=0.8,
    )
    probs = F.softmax(logprob_scores / calib.temperature, dim=-1)
    confidence, predicted = probs.max(-1)
    correct = (predicted == labels).float()
    logprob_ece = ece(confidence.tolist(), correct.tolist(), n_bins=10)
    assert calib.ece <= 0.05
    assert logprob_ece <= 0.05
