"""Единственная функция чтения вероятностей: score_options(state, question, options).

AD-16 / ADR-009 D8:
- позиция ответа задаётся явно (индексы токенов ответа), а не logits[:, -1];
- softmax ренормализуется по множеству кандидатов;
- температура применяется к ренормализованным логитам (длина-нормированным log-prob);
- и обучение (choice_loss), и сервинг используют этот модуль — второй путь чтения запрещён (AD-18).

Каноническая сериализация candidate: `<state>\\n<question> :: <option.id> | <description>`
(decision-model.md §2). Префикс и ответ токенизируются отдельно, поэтому позиция
ответа известна точно и не зависит от границ BPE на стыке строк.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F


class ScoringError(ValueError):
    pass


@dataclass(frozen=True)
class Option:
    id: str
    label: str = ""
    description: str | None = None

    @classmethod
    def coerce(cls, value: Any) -> "Option":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(id=value, label=value)
        if isinstance(value, dict):
            return cls(
                id=str(value["id"]),
                label=str(value.get("label", "")),
                description=value.get("description"),
            )
        raise ScoringError(f"опция не распознана: {value!r}")


@dataclass
class ScoreResult:
    option_ids: list[str]
    scores: torch.Tensor  # [N] средний log p по токенам ответа, до temperature
    probabilities: torch.Tensor  # [N] softmax(scores / temperature)
    answer_positions: list[list[int]]  # явные позиции токенов ответа в каждой последовательности
    answer_token_ids: list[list[int]]
    prompts: list[str]
    temperature: float

    def probs_list(self) -> list[float]:
        return [float(p) for p in self.probabilities.tolist()]

    def to_probabilities_dict(self) -> dict[str, float]:
        return dict(zip(self.option_ids, self.probs_list(), strict=True))


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).strip()


def serialize_state(state: Any) -> str:
    """Детерминированное представление state для скоринга (NFC, без секретов — их режет билдер)."""
    if isinstance(state, str):
        return normalize_text(state)
    import json

    return json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_prefix(state: Any, question: str) -> str:
    return f"{serialize_state(state)}\n{normalize_text(question)} :: "


def canonical_answer(option: Option) -> str:
    description = option.description if option.description is not None else option.label
    return f"{option.id} | {normalize_text(description)}"


def build_option_prompt(state: Any, question: str, option: Option) -> str:
    return canonical_prefix(state, question) + canonical_answer(option)


def renormalize_scores(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """THE renormalization: softmax по множеству меток после temperature."""
    if temperature <= 0:
        raise ScoringError("temperature обязана быть > 0")
    if scores.dim() != 1 or scores.numel() == 0:
        raise ScoringError("scores ожидается непустой вектор [N]")
    if not torch.isfinite(scores).all():
        raise ScoringError("scores содержат NaN/Inf")
    return F.softmax(scores / float(temperature), dim=-1)


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


@torch.no_grad()
def score_options(
    state: Any,
    question: str,
    options: Sequence[Any],
    *,
    model: torch.nn.Module,
    tokenizer,
    temperature: float,
    length_norm: bool = True,
    device: str | torch.device | None = None,
    batch_size: int | None = None,
) -> ScoreResult:
    """Скоринг кандидатов единым readout'ом (обучение и сервинг).

    Возвращает длинно-нормированные log-prob (scores) и их softmax по кандидатам
    с temperature. Позиция ответа — явные индексы после канонического префикса.
    batch_size позволяет проверить инвариант «батч 1 ≡ батч N» (допуск 1e-5).
    """
    opts = [Option.coerce(o) for o in options]
    if len(opts) < 2:
        raise ScoringError("нужно минимум 2 кандидата")
    if len(opts) > 32:
        raise ScoringError("не более 32 кандидатов (serving_contract.max_choices)")
    question = normalize_text(question)
    if not question:
        raise ScoringError("пустой вопрос")
    prefix_ids = _encode(tokenizer, canonical_prefix(state, question))
    if not prefix_ids:
        raise ScoringError("префикс токенизировался в пустую последовательность")

    answer_ids: list[list[int]] = []
    prompts: list[str] = []
    for opt in opts:
        answer_text = canonical_answer(opt)
        ids = _encode(tokenizer, answer_text)
        if not ids:
            raise ScoringError(f"ответ опции {opt.id!r} токенизировался в пустоту")
        answer_ids.append(ids)
        prompts.append(canonical_prefix(state, question) + answer_text)

    answer_positions = [list(range(len(prefix_ids), len(prefix_ids) + len(ids))) for ids in answer_ids]
    if device is None:
        device = next(model.parameters()).device
    pad_id = tokenizer.token_to_id("<pad>") if tokenizer.token_to_id("<pad>") is not None else 0

    def _score_rows(row_indices: list[int]) -> torch.Tensor:
        max_len = max(len(prefix_ids) + len(answer_ids[r]) for r in row_indices)
        batch = torch.full((len(row_indices), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(row_indices), max_len), dtype=torch.bool)
        row_idx: list[int] = []
        pos_idx: list[int] = []
        tok_idx: list[int] = []
        for local, row in enumerate(row_indices):
            seq = prefix_ids + answer_ids[row]
            batch[local, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[local, : len(seq)] = True
            for position, tok in zip(answer_positions[row], answer_ids[row], strict=True):
                # logits[p] предсказывает токен p+1: первый токен ответа предсказывается
                # последней позицией префикса. Это и есть явная позиция ответа.
                row_idx.append(local)
                pos_idx.append(position - 1)
                tok_idx.append(tok)
        logits = model(batch.to(device), attention_mask=mask.to(device))
        log_probs = F.log_softmax(logits.float(), dim=-1)
        gathered = log_probs[
            torch.tensor(row_idx, device=device),
            torch.tensor(pos_idx, device=device),
            torch.tensor(tok_idx, device=device),
        ]
        chunks = []
        offset = 0
        for row in row_indices:
            count = len(answer_ids[row])
            chunk = gathered[offset : offset + count]
            chunks.append(chunk.mean() if length_norm else chunk.sum())
            offset += count
        return torch.stack(chunks)

    if batch_size is None or batch_size >= len(opts):
        scores = _score_rows(list(range(len(opts))))
    else:
        if batch_size < 1:
            raise ScoringError("batch_size обязан быть >= 1")
        parts = [
            _score_rows(list(range(start, min(start + batch_size, len(opts)))))
            for start in range(0, len(opts), batch_size)
        ]
        scores = torch.cat(parts)
    scores = scores.to(torch.float32)
    probabilities = renormalize_scores(scores, temperature)
    return ScoreResult(
        option_ids=[o.id for o in opts],
        scores=scores,
        probabilities=probabilities,
        answer_positions=answer_positions,
        answer_token_ids=answer_ids,
        prompts=prompts,
        temperature=float(temperature),
    )


def choice_loss(
    state: Any,
    question: str,
    options: Sequence[Any],
    target_index: int,
    *,
    model: torch.nn.Module,
    tokenizer,
    temperature: float,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Обучение точит ту же вероятность, что и сервинг: CE по renormalize_scores.

    V-12 проверяет, что |choice_loss − (−log p_serve[target])| ≤ 1e-5.
    """
    result = score_options(
        state,
        question,
        options,
        model=model,
        tokenizer=tokenizer,
        temperature=temperature,
        device=device,
    )
    if not 0 <= target_index < len(result.option_ids):
        raise ScoringError("target_index вне диапазона кандидатов")
    return -torch.log(result.probabilities[target_index].clamp_min(1e-30))


def entropy(probabilities: torch.Tensor) -> float:
    p = probabilities.clamp_min(1e-12)
    return float(-(p * p.log()).sum())


def margin(probabilities: torch.Tensor) -> float:
    if probabilities.numel() < 2:
        return float(probabilities.max()) if probabilities.numel() else 0.0
    top2 = torch.topk(probabilities, 2).values
    return float(top2[0] - top2[1])


def top1(probabilities: torch.Tensor) -> tuple[int, float]:
    idx = int(torch.argmax(probabilities))
    return idx, float(probabilities[idx])


def score_summary(result: ScoreResult) -> dict:
    idx, conf = top1(result.probabilities)
    return {
        "decision": result.option_ids[idx],
        "confidence": conf,
        "margin": margin(result.probabilities),
        "probabilities": result.to_probabilities_dict(),
        "entropy": entropy(result.probabilities),
    }


def flatten_options(criteria: Iterable[dict] | dict) -> list[Option]:
    """Кандидаты из systemone `criteria` (словарь id→описание) или списка."""
    if isinstance(criteria, dict):
        return [Option(id=str(k), label=str(v or ""), description=v) for k, v in criteria.items()]
    return [Option.coerce(item) for item in criteria]
