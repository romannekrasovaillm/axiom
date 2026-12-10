"""V-10: noul-канал ловит вопросы вне каталога (precision/recall на OOD)."""
from __future__ import annotations

import pytest
import torch

from jev.heads import NoulHead, noul_metrics, train_noul_head

D_MODEL = 8
EXTRA = 5


def _dataset(n: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n, D_MODEL, generator=gen) * 0.1
    catalog = torch.zeros(n, EXTRA)
    catalog[:, 4] = (torch.rand(n, generator=gen) < 0.5).float()
    # метка noul: вопрос вне каталога (catalog_match=0) либо низкая max-p
    max_p = torch.rand(n, generator=gen) * 0.5 + 0.3
    catalog[:, 0] = max_p
    labels = ((catalog[:, 4] < 0.5) | (max_p < 0.45)).float()
    features = torch.cat([hidden, catalog], dim=-1)
    return features, labels


def test_noul_head_learns_ood_channel():
    train_x, train_y = _dataset(400, seed=1)
    head = NoulHead(D_MODEL, EXTRA)
    train_noul_head(head, train_x, train_y, epochs=120, lr=0.1, seed=0)
    with torch.no_grad():
        probs = torch.sigmoid(head(train_x)).tolist()
    metrics = noul_metrics(probs, [bool(y) for y in train_y.tolist()], threshold=0.5)
    assert metrics["precision"] >= 0.8
    assert metrics["recall"] >= 0.7

    ood_x, ood_y = _dataset(100, seed=2)
    with torch.no_grad():
        ood_probs = torch.sigmoid(head(ood_x)).tolist()
    ood_metrics = noul_metrics(ood_probs, [bool(y) for y in ood_y.tolist()], threshold=0.5)
    assert ood_metrics["precision"] >= 0.8
    assert ood_metrics["recall"] >= 0.7


def test_noul_head_rejects_features_on_other_device():
    head = NoulHead(D_MODEL, EXTRA)
    head.to("cuda" if torch.cuda.is_available() else "meta")
    with pytest.raises(RuntimeError, match="одном устройстве"):
        head(torch.zeros(2, D_MODEL), torch.zeros(2, EXTRA))
