"""Загрузка и валидация конфигов модели/обучения (AD-1, AD-8).

Единственный вход обучения — YAML (AD-8). Код ниже не подставляет собственных
значений гиперпараметров: отсутствие обязательного поля — ошибка конфигурации.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Конфиг не соответствует контракту конфигов."""


@dataclass(frozen=True)
class ModelSpec:
    """Плоское представление arch-блока model-конфига."""

    model_id: str
    model_class: str
    family_version: int
    role: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    ffn_hidden: int
    ffn_activation: str
    norm: str
    norm_eps: float
    pos_emb: str
    rope_theta: float
    tie_embeddings: bool
    bias: bool
    max_seq_len: int
    dropout: float
    dtype: str
    expected_params: int
    tolerance_pct: float
    train_hints: dict[str, Any]

    @property
    def d_head(self) -> int:
        return self.head_dim

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        if self.n_heads % self.n_kv_heads:
            raise ConfigError(
                f"n_heads={self.n_heads} не делится на n_kv_heads={self.n_kv_heads}"
            )
        return self.n_heads // self.n_kv_heads


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"конфиг не найден: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"ожидался YAML-объект: {path}")
    return data


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"в {where} отсутствует обязательное поле '{key}'")
    return mapping[key]


def load_model_config(path: str | Path) -> ModelSpec:
    """Собрать ModelSpec строго из model-конфига. Лишних дефолтов нет."""
    raw = read_yaml(path)
    where = str(path)
    arch = _require(raw, "arch", where)
    tok = _require(raw, "tokenizer", where)
    budget = _require(raw, "budget", where)

    if _require(arch, "type", where + "/arch") != "decoder_only":
        raise ConfigError("walking skeleton поддерживает только decoder_only")
    if _require(arch, "norm", where + "/arch") != "rmsnorm":
        raise ConfigError("поддерживается только pre-RMSNorm (norm: rmsnorm)")
    if _require(arch, "pos_emb", where + "/arch") != "rope":
        raise ConfigError("поддерживается только RoPE (pos_emb: rope)")
    if _require(arch, "ffn_activation", where + "/arch") != "swiglu":
        raise ConfigError("поддерживается только SwiGLU")
    if int(_require(tok, "vocab_size", where + "/tokenizer")) <= 0:
        raise ConfigError("tokenizer.vocab_size обязан быть > 0")

    bias = bool(_require(arch, "bias", where + "/arch"))
    if bias:
        raise ConfigError("bias обязан быть false (бюджет и предсказуемость формы)")
    if not bool(_require(arch, "tie_embeddings", where + "/arch")):
        raise ConfigError("tie_embeddings обязан быть true")

    spec = ModelSpec(
        model_id=str(_require(raw, "model_id", where)),
        model_class=str(_require(raw, "class", where)),
        family_version=int(_require(raw, "family_version", where)),
        role=str(_require(raw, "role", where)),
        vocab_size=int(tok["vocab_size"]),
        d_model=int(_require(arch, "d_model", where + "/arch")),
        n_layers=int(_require(arch, "n_layers", where + "/arch")),
        n_heads=int(_require(arch, "n_heads", where + "/arch")),
        head_dim=int(_require(arch, "head_dim", where + "/arch")),
        n_kv_heads=int(_require(arch, "n_kv_heads", where + "/arch")),
        ffn_hidden=int(_require(arch, "ffn_hidden", where + "/arch")),
        ffn_activation=str(arch["ffn_activation"]),
        norm=str(arch["norm"]),
        norm_eps=float(_require(arch, "norm_eps", where + "/arch")),
        pos_emb=str(arch["pos_emb"]),
        rope_theta=float(_require(arch, "rope_theta", where + "/arch")),
        tie_embeddings=True,
        bias=False,
        max_seq_len=int(_require(arch, "max_seq_len", where + "/arch")),
        dropout=float(_require(arch, "dropout", where + "/arch")),
        dtype=str(_require(arch, "dtype", where + "/arch")),
        expected_params=int(_require(budget, "expected_params", where + "/budget")),
        tolerance_pct=float(_require(budget, "tolerance_pct", where + "/budget")),
        train_hints=dict(raw.get("train_hints") or {}),
    )
    if spec.q_dim != spec.d_model:
        raise ConfigError(
            f"q_dim={spec.q_dim} (n_heads*head_dim) обязан совпадать с d_model={spec.d_model}"
        )
    if spec.max_seq_len <= 0:
        raise ConfigError("max_seq_len обязан быть > 0")
    return spec


def estimate_params(spec: ModelSpec) -> int:
    """Бюджетная формула из конфигов: V*d + L*(2d^2 + 2*d*d_kv + 3*d*h).

    Не включает веса RMSNorm (2*d на слой + d финальный) — они проверяются
    фактическим подсчётом модуля с допуском budget.tolerance_pct.
    """
    d, kv, h, layers, vocab = (
        spec.d_model,
        spec.kv_dim,
        spec.ffn_hidden,
        spec.n_layers,
        spec.vocab_size,
    )
    return vocab * d + layers * (2 * d * d + 2 * d * kv + 3 * d * h)


@dataclass(frozen=True)
class TrainConfig:
    run_id: str
    model_config_path: str
    seed: int
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"в train-конфиге отсутствует секция '{name}'")
        return value

    def value(self, section: str, key: str) -> Any:
        return _require(self.section(section), key, f"{section}")


def load_train_config(path: str | Path) -> TrainConfig:
    raw = read_yaml(path)
    where = str(path)
    data = _require(raw, "data", where)
    _require(data, "manifest", where + "/data")
    train = TrainConfig(
        run_id=str(_require(raw, "run_id", where)),
        model_config_path=str(_require(raw, "model_config", where)),
        seed=int(_require(raw, "seed", where)),
        raw=raw,
    )
    # AD-8: обязательные гиперпараметры не имеют дефолтов в коде.
    for section, keys in {
        "optimizer": ("name", "lr", "betas", "weight_decay", "grad_clip", "schedule", "warmup_ratio"),
        "batching": ("micro_batch", "grad_accum", "precision"),
        "checkpoint": ("keep_last", "out_dir"),
        "data": ("manifest", "seq_len", "max_tokens", "val_share"),
    }.items():
        Sec = train.section(section)
        for key in keys:
            _require(Sec, key, f"{where}/{section}")
    return train
