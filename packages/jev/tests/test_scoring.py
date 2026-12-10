"""V-12: один readout для лосса и сервинга; batch-invariance 1e-5; temperature; позиция ответа."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from jev.scoring import (
    Option,
    canonical_prefix,
    choice_loss,
    renormalize_scores,
    score_options,
)


class CharTokenizer:
    """Детерминированный побайтовый токенизатор для тестов (без артефакта)."""

    def encode(self, text: str):
        return SimpleNamespace(ids=[1 + (ord(ch) % 255) for ch in text])

    def token_to_id(self, token: str):
        return 0 if token == "<pad>" else None


class DummyLM(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 16) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, d)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.out(self.embed(input_ids))


@pytest.fixture(scope="module")
def model():
    return DummyLM().eval()


@pytest.fixture(scope="module")
def tokenizer():
    return CharTokenizer()


OPTIONS = [Option(id="fast", label="A", description="Быстрый маршрут"), Option(id="manual", label="B", description="Ручная проверка"), Option(id="reject", label="C", description="Отказ")]
STATE = {"kind": "invoice", "amount": 10}
QUESTION = "Куда маршрутизировать документ?"


def test_v12_train_serve_skew_le_1e5(model, tokenizer):
    for target in range(len(OPTIONS)):
        loss = choice_loss(
            STATE, QUESTION, OPTIONS, target, model=model, tokenizer=tokenizer, temperature=1.0
        )
        serving = score_options(
            STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=1.0
        )
        serving_ce = -torch.log(serving.probabilities[target].clamp_min(1e-30))
        assert abs(float(loss) - float(serving_ce)) <= 1e-5


def test_batch_invariance_le_1e5(model, tokenizer):
    batched = score_options(STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=1.0)
    single = score_options(
        STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=1.0, batch_size=1
    )
    assert torch.allclose(batched.scores, single.scores, atol=1e-5)
    assert torch.allclose(batched.probabilities, single.probabilities, atol=1e-5)


def test_model_forward_batch_invariance_le_1e5(model):
    ids = torch.randint(1, 200, (4, 12))
    with torch.no_grad():
        batched = model(ids)
        per_row = torch.cat([model(ids[i : i + 1]) for i in range(4)], dim=0)
    assert torch.allclose(batched, per_row, atol=1e-5)


def test_temperature_applied_after_renormalization(model, tokenizer):
    result = score_options(STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=2.0)
    expected = torch.softmax(result.scores / 2.0, dim=-1)
    assert torch.allclose(result.probabilities, expected, atol=1e-6)
    assert abs(float(result.probabilities.sum()) - 1.0) <= 1e-6
    with pytest.raises(ValueError):
        renormalize_scores(result.scores, 0.0)


def test_answer_position_is_explicit(model, tokenizer):
    result = score_options(STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=1.0)
    prefix_len = len(tokenizer.encode(canonical_prefix(STATE, QUESTION)).ids)
    # позиции ответа идут сразу после канонического префикса и не сворачиваются к -1
    assert result.answer_positions[0][0] == prefix_len
    assert result.answer_positions[0] == list(
        range(prefix_len, prefix_len + len(result.answer_token_ids[0]))
    )
    assert len(result.answer_positions) == len(OPTIONS)


def test_option_order_permutes_probabilities(model, tokenizer):
    straight = score_options(STATE, QUESTION, OPTIONS, model=model, tokenizer=tokenizer, temperature=1.0)
    reversed_result = score_options(
        STATE, QUESTION, list(reversed(OPTIONS)), model=model, tokenizer=tokenizer, temperature=1.0
    )
    mapping = dict(zip(reversed_result.option_ids, reversed_result.probs_list(), strict=True))
    for option_id, probability in straight.to_probabilities_dict().items():
        assert abs(mapping[option_id] - probability) <= 1e-5
