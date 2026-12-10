"""Decoder-only LM строго по configs/model/*.yaml (AD-1, AD-9).

Архитектура: pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, bias=false.
Модель собирается только из ModelSpec; никаких архитектурных дефолтов в коде.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
import torch.nn.functional as F
import yaml

from .config import ConfigError, ModelSpec, estimate_params


@dataclass
class ModelParams:
    total: int
    formula: int
    delta_pct: float


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x_norm = x.float() * torch.rsqrt(variance + self.eps)
        return (x_norm * self.weight.float()).to(x.dtype)


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2:
        raise ValueError("head_dim обязан быть чётным для RoPE")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D]
    return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


def causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    z_loss: float = 0.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """CE следующего токена + опциональные z-loss и label smoothing (E1).

    При ``z_loss == 0`` и ``label_smoothing == 0`` вызов повторяет прежний
    baseline один-в-один: та же форма, тот же ``F.cross_entropy`` без лишних
    аргументов, поэтому выключенные тумблеры не меняют ни одного бита.
    """
    flat_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    flat_targets = input_ids[:, 1:].reshape(-1)
    if label_smoothing > 0.0:
        loss = F.cross_entropy(flat_logits, flat_targets, label_smoothing=float(label_smoothing))
    else:
        loss = F.cross_entropy(flat_logits, flat_targets)
    if z_loss > 0.0:
        # Aux на logsumexp(logits)^2: удерживает логиты от роста, не меняя
        # относительные вероятности токенов.
        log_z = torch.logsumexp(flat_logits.float(), dim=-1)
        loss = loss + float(z_loss) * log_z.pow(2).mean().to(loss.dtype)
    return loss


@dataclass(frozen=True)
class OptionSoftTarget:
    """Распределение по опциям, приведённое к однотокенным меткам label_map."""

    option_ids: tuple[str, ...]
    label_token_ids: tuple[int, ...]
    probs: tuple[float, ...]


def _normalize_probs(values: Iterable[float], total: float) -> tuple[float, ...]:
    probs = tuple(float(v) / total for v in values)
    return probs


def soft_target_from_example(example: dict[str, Any], tokenizer) -> OptionSoftTarget:
    """Собрать soft target из примера decision-датасета.

    Формат — ``specs/decision-example.schema.json``: ``question.options``,
    ``answer.soft_target`` (option.id → вероятность) и ``label_map.tokens``
    (option.id → метка в канонической форме). Каждая метка обязана быть
    ровно одним токеном (AD-9/ADR-009 D4).
    """
    from .tokenizer import canonical_label

    question = example.get("question")
    answer = example.get("answer")
    label_map = example.get("label_map")
    if not isinstance(question, dict) or not isinstance(answer, dict):
        raise ConfigError("soft target: в примере нет question/answer")
    if answer.get("type") != "choice":
        raise ConfigError("soft target: поддерживаются только answer.type=choice")
    options = question.get("options")
    if not isinstance(options, list) or not options:
        raise ConfigError("soft target: question.options пуст")
    if not isinstance(label_map, dict) or not isinstance(label_map.get("tokens"), dict):
        raise ConfigError("soft target: label_map.tokens обязателен (decision-example.schema.json)")
    canonical_form = str(label_map.get("canonical_form", "bare"))
    raw_soft = answer.get("soft_target")
    if not isinstance(raw_soft, dict):
        raise ConfigError("soft target: answer.soft_target обязателен")

    option_ids: list[str] = []
    token_ids: list[int] = []
    probs: list[float] = []
    for option in options:
        if not isinstance(option, dict) or "id" not in option:
            raise ConfigError("soft target: option без id")
        option_id = str(option["id"])
        label = label_map["tokens"].get(option_id)
        if not isinstance(label, str) or not label:
            raise ConfigError(f"soft target: в label_map нет метки для опции '{option_id}'")
        encoded = tokenizer.encode(canonical_label(label, canonical_form)).ids
        if len(encoded) != 1:
            raise ConfigError(
                f"soft target: метка '{label}' для '{option_id}' не однотокенная "
                f"({len(encoded)} токенов, canonical_form={canonical_form})"
            )
        option_ids.append(option_id)
        token_ids.append(int(encoded[0]))
        probs.append(float(raw_soft.get(option_id, 0.0)))
    if any(p < 0 for p in probs):
        raise ConfigError("soft target: отрицательная вероятность")
    total = sum(probs)
    if total <= 0:
        raise ConfigError("soft target: сумма вероятностей <= 0")
    return OptionSoftTarget(
        option_ids=tuple(option_ids),
        label_token_ids=tuple(token_ids),
        probs=_normalize_probs(probs, total),
    )


def soft_target_kl_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor | Iterable[float],
    label_token_ids: torch.Tensor | Iterable[int],
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL(target || student) только по логитам меток опций.

    ``logits``: ``[..., V]`` — логиты модели; ``label_token_ids``: ``[K]``;
    ``target_probs``: ``[K]``. Температура смягчает и цель, и студента, как в
    дистилляции; при ``T == 1`` это обычный KL по распределению опций.
    """
    if temperature <= 0:
        raise ConfigError("soft target: temperature обязана быть > 0")
    if isinstance(label_token_ids, torch.Tensor):
        ids = label_token_ids.to(device=logits.device, dtype=torch.long)
    else:
        ids = torch.as_tensor(tuple(label_token_ids), dtype=torch.long, device=logits.device)
    if isinstance(target_probs, torch.Tensor):
        target = target_probs.to(device=logits.device, dtype=torch.float32)
    else:
        target = torch.as_tensor(tuple(target_probs), dtype=torch.float32, device=logits.device)
    if ids.numel() < 2:
        raise ConfigError("soft target: нужно минимум две опции")
    target = target / target.sum()
    option_logits = logits.index_select(-1, ids)
    if temperature != 1.0:
        option_logits = option_logits / float(temperature)
        target = target.pow(1.0 / float(temperature))
        target = target / target.sum()
    log_student = F.log_softmax(option_logits.float(), dim=-1)
    log_target = torch.log(target.clamp_min(torch.finfo(target.dtype).tiny))
    return (target * (log_target - log_student)).sum(dim=-1).mean()


def option_soft_target_kl_loss(
    logits: torch.Tensor, target: OptionSoftTarget, *, temperature: float = 1.0
) -> torch.Tensor:
    """KL по soft target, собранному из примера decision-датасета."""
    return soft_target_kl_loss(
        logits,
        target.probs,
        target.label_token_ids,
        temperature=temperature,
    )


def soft_target_kl_loss_from_example(
    logits: torch.Tensor,
    example: dict[str, Any],
    tokenizer,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Удобная обёртка: example из specs/decision-example.schema.json → KL."""
    return option_soft_target_kl_loss(
        logits,
        soft_target_from_example(example, tokenizer),
        temperature=temperature,
    )


def _read_example_file(file: Path) -> list[dict[str, Any]]:
    raw = file.read_text(encoding="utf-8")
    if file.suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw)
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
            return [row for row in payload["examples"] if isinstance(row, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("shards"), list):
            rows: list[dict[str, Any]] = []
            for shard in payload["shards"]:
                shard_path = Path(str(shard["path"]))
                if not shard_path.is_absolute():
                    shard_path = file.parent / shard_path
                rows.extend(_read_example_file(shard_path))
            return rows
        raise ConfigError(f"soft targets: {file} — ожидался список примеров или shards")
    if file.suffix == ".json":
        payload = json.loads(raw)
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
            return [row for row in payload["examples"] if isinstance(row, dict)]
        raise ConfigError(f"soft targets: {file} — ожидался список примеров")
    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ConfigError(f"soft targets: {file} — строка не объект")
        rows.append(row)
    return rows


def load_soft_target_examples(path: str | Path) -> list[dict[str, Any]]:
    """Прочитать decision-примеры для soft targets (JSONL/JSON/YAML/каталог).

    Принимается как готовый JSONL, так и манифест ``{"examples": [...]}`` или
    манифест с ``shards`` (пути резолвятся относительно манифеста). Так runner
    может ссылаться на собранный decision-датасет, а не на отдельный файл.
    """
    target = Path(path)
    if not target.exists():
        raise ConfigError(f"soft targets: путь не найден: {target}")
    files: list[Path]
    if target.is_dir():
        files = sorted(target.glob("*.jsonl"))
    else:
        files = [target]
    examples: list[dict[str, Any]] = []
    for file in files:
        examples.extend(_read_example_file(file))
    if not examples:
        raise ConfigError(f"soft targets: {target} не содержит примеров")
    return examples


class Attention(nn.Module):
    """Multi-head attention с GQA. Один путь — явное causal-маскирование."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.n_heads = spec.n_heads
        self.n_kv_heads = spec.n_kv_heads
        self.head_dim = spec.head_dim
        self.n_rep = spec.n_rep
        self.q_proj = nn.Linear(spec.d_model, spec.q_dim, bias=False)
        self.k_proj = nn.Linear(spec.d_model, spec.kv_dim, bias=False)
        self.v_proj = nn.Linear(spec.d_model, spec.kv_dim, bias=False)
        self.o_proj = nn.Linear(spec.q_dim, spec.d_model, bias=False)
        self.dropout = spec.dropout
        # E1: RMSNorm по head_dim на q и k ДО RoPE. При выключенном тумблере
        # модулей нет, поэтому state_dict и forward побитово совпадают с baseline.
        self.qk_norm = spec.qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(spec.head_dim, spec.norm_eps)
            self.k_norm = RMSNorm(spec.head_dim, spec.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos[:seq_len], sin[:seq_len])
        k = apply_rope(k, cos[:seq_len], sin[:seq_len])
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
        if attention_mask is not None:
            key_pad = attention_mask[:, None, None, :].to(torch.bool)
            scores = scores.masked_fill(~key_pad, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.dropout:
            attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.gate = nn.Linear(spec.d_model, spec.ffn_hidden, bias=False)
        self.up = nn.Linear(spec.d_model, spec.ffn_hidden, bias=False)
        self.down = nn.Linear(spec.ffn_hidden, spec.d_model, bias=False)
        self.dropout = spec.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate(x)) * self.up(x)
        if self.dropout:
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.down(h)


class Block(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.norm1 = RMSNorm(spec.d_model, spec.norm_eps)
        self.attn = Attention(spec)
        self.norm2 = RMSNorm(spec.d_model, spec.norm_eps)
        self.mlp = SwiGLU(spec)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attention_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderOnlyLM(nn.Module):
    """Decoder-only модель с tied embeddings; возвращает logits [B,T,V]."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.embed_tokens = nn.Embedding(spec.vocab_size, spec.d_model)
        self.layers = nn.ModuleList([Block(spec) for _ in range(spec.n_layers)])
        self.norm = RMSNorm(spec.d_model, spec.norm_eps)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        if spec.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        cos, sin = build_rope_cache(spec.max_seq_len, spec.head_dim, spec.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_hidden(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids ожидается [B, T]")
        if input_ids.shape[1] > self.spec.max_seq_len:
            raise ValueError(
                f"seq_len={input_ids.shape[1]} превышает max_seq_len={self.spec.max_seq_len}"
            )
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, attention_mask)
        return self.norm(x)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.forward_hidden(input_ids, attention_mask)
        return self.lm_head(hidden)

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        seed: int = 0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy при temperature=0; иначе seeded sampling (детерминированный)."""
        generator = torch.Generator(device=input_ids.device).manual_seed(seed)
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(out[:, -self.spec.max_seq_len :])[:, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            out = torch.cat([out, next_id], dim=1)
            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break
        return out


def build_model(spec: ModelSpec) -> DecoderOnlyLM:
    return DecoderOnlyLM(spec)


def model_param_stats(spec: ModelSpec, model: nn.Module | None = None) -> ModelParams:
    if model is None:
        model = build_model(spec)
    total = sum(p.numel() for p in model.parameters())
    formula = estimate_params(spec)
    delta = abs(total - spec.expected_params) / spec.expected_params * 100.0
    return ModelParams(total=total, formula=formula, delta_pct=delta)


def assert_param_budget(spec: ModelSpec, model: nn.Module | None = None) -> ModelParams:
    stats = model_param_stats(spec, model)
    if stats.delta_pct > spec.tolerance_pct:
        raise AssertionError(
            f"{spec.model_id}: фактических параметров {stats.total}, ожидалось "
            f"{spec.expected_params} (расхождение {stats.delta_pct:.4f}% > {spec.tolerance_pct}%)"
        )
    if spec.model_class == "family":
        if not (200_000_000 <= stats.total <= 500_000_000):
            raise AssertionError(
                f"{spec.model_id}: {stats.total} вне полосы family [200M; 500M] (AD-1)"
            )
    return stats
