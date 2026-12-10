"""Головы DEC: choice (через единый readout), noul (бинарная), score (регрессия).

choice не добавляет параметров: она читается score_options (ADR-003, AD-16).
noul и score — линейные головы над последним скрытым состоянием; их обучение
вынесено в отдельные функции с явными гиперпараметрами (никаких скрытых дефолтов).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .scoring import (
    Option,
    ScoreResult,
    entropy,
    margin,
    normalize_text,
    score_options,
    serialize_state,
)


class ChoiceHead:
    """choice-голова без собственных параметров: единый readout score_options (AD-16)."""

    head_type = "conditional_loglik"

    def __call__(self, state, question, options, *, model, tokenizer, temperature: float, **kwargs) -> ScoreResult:
        return score_options(
            state, question, options, model=model, tokenizer=tokenizer, temperature=temperature, **kwargs
        )

    def score(self, state, question, options, *, model, tokenizer, temperature: float, **kwargs) -> ScoreResult:
        return self(state, question, options, model=model, tokenizer=tokenizer, temperature=temperature, **kwargs)


class NoulHead(nn.Module):
    """Бинарная голова «ни один из перечисленных» (pool=last_token)."""

    def __init__(self, d_model: int, extra_dim: int = 0) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model + extra_dim, 1)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def _require_same_device(self, tensor: torch.Tensor, what: str) -> None:
        head_device = self.proj.weight.device
        if tensor.device != head_device:
            raise RuntimeError(
                f"NoulHead: {what} на {tensor.device}, параметры головы на {head_device}; "
                "голова и признаки обязаны быть на одном устройстве"
            )

    def forward(self, hidden_last: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        self._require_same_device(hidden_last, "признаки")
        if extra is not None and extra.numel():
            self._require_same_device(extra, "доп. признаки")
            hidden_last = torch.cat([hidden_last, extra], dim=-1)
        return self.proj(hidden_last).squeeze(-1)


class ScoreHead(nn.Module):
    """Регрессия score: sigmoid × range (значение + уверенность из остаточной дисперсии)."""

    def __init__(self, d_model: int, value_range: tuple[float, float] = (0.0, 100.0)) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 1)
        self.lo, self.hi = value_range

    def forward(self, hidden_last: torch.Tensor) -> torch.Tensor:
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.proj(hidden_last).squeeze(-1))


@dataclass
class NoulFeatures:
    hidden_last: torch.Tensor
    extra: torch.Tensor

    def vector(self) -> torch.Tensor:
        if self.extra.numel():
            return torch.cat([self.hidden_last, self.extra], dim=-1)
        return self.hidden_last


NOUL_EXTRA_DIM = 5


def choice_features(result: ScoreResult, catalog_match: float = 1.0) -> torch.Tensor:
    """Признаки noul-головы: max p, margin, entropy, max score + членство в каталоге.

    catalog_match — детерминированный признак платформы (§11.6: вопрос вне каталога
    должен уходить в abstain). Модель учится на нём, но вероятностью управляет голова.
    """
    probs = result.probabilities
    return torch.tensor(
        [
            float(probs.max()),
            margin(probs),
            entropy(probs),
            float(result.scores.max()),
            float(catalog_match),
        ],
        dtype=torch.float32,
        device=probs.device,
    )


@torch.no_grad()
def noul_features(
    *,
    model,
    tokenizer,
    state,
    question: str,
    result: ScoreResult | None = None,
    catalog_match: float = 1.0,
    device: str | torch.device | None = None,
) -> NoulFeatures:
    prompt = f"{serialize_state(state)}\n{normalize_text(question)}\nОТВЕТ:"
    ids = list(tokenizer.encode(prompt).ids)
    if not ids:
        raise ValueError("prompt для noul-головы пуст")
    if device is None:
        device = next(model.parameters()).device
    batch = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(batch, dtype=torch.bool)
    hidden = model.forward_hidden(batch, attention_mask=mask)
    last = hidden[:, -1, :].float()
    if result is None:
        extra = torch.zeros(last.shape[0], NOUL_EXTRA_DIM, device=last.device)
    else:
        extra = choice_features(result, catalog_match).unsqueeze(0)
    return NoulFeatures(hidden_last=last, extra=extra)


@torch.no_grad()
def noul_probability(
    *,
    model,
    tokenizer,
    state,
    question: str,
    head: NoulHead,
    result: ScoreResult | None = None,
    catalog_match: float = 1.0,
    temperature: float = 1.0,
    device: str | torch.device | None = None,
) -> float:
    features = noul_features(
        model=model,
        tokenizer=tokenizer,
        state=state,
        question=question,
        result=result,
        catalog_match=catalog_match,
        device=device,
    )
    logit = head(features.hidden_last, features.extra)
    # temperature на логите noul не меняет знак, но меняет масштаб уверенности.
    return float(torch.sigmoid(logit / float(temperature)).item())


@torch.no_grad()
def score_value(*, model, tokenizer, state, question: str, head: ScoreHead, device=None) -> float:
    features = noul_features(model=model, tokenizer=tokenizer, state=state, question=question, device=device)
    return float(head(features.hidden_last).item())


def train_noul_head(
    head: NoulHead,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    seed: int = 0,
    batch_size: int | None = None,
) -> dict:
    """Обучить noul-голову на готовых признаках (train-сплит), вернуть кривую и метрики."""
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    n = features.shape[0]
    bs = n if not batch_size else min(batch_size, n)
    curve: list[dict] = []
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            logits = head(features[idx])
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        curve.append({"epoch": epoch + 1, "loss": round(total / n, 6)})
    with torch.no_grad():
        probs = torch.sigmoid(head(features))
        pred = (probs >= 0.5).float()
        accuracy = float((pred == labels).float().mean())
    return {"curve": curve, "train_accuracy": accuracy, "n": n}


def noul_metrics(probabilities: list[float], labels: list[bool], threshold: float) -> dict:
    """Precision/recall канала abstain на OOD-срезе (NFR-Q3)."""
    tp = fp = fn = tn = 0
    for p, y in zip(probabilities, labels, strict=True):
        pred = p >= threshold
        if pred and y:
            tp += 1
        elif pred and not y:
            fp += 1
        elif not pred and y:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / max(1, len(labels))
    return {
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": threshold,
    }
