"""Decoder-only LM строго по configs/model/*.yaml (AD-1, AD-9).

Архитектура: pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, bias=false.
Модель собирается только из ModelSpec; никаких архитектурных дефолтов в коде.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .config import ModelSpec, estimate_params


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
