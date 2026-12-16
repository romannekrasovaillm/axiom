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
    qk_norm: bool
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


def _as_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} обязан быть bool, получено {type(value).__name__}")
    return value


def _as_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} обязан быть числом, получено {type(value).__name__}")
    return float(value)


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

    # Абляция E1 (ADR-012 D2): тумблер QK-Norm живёт в model-конфиге и обязан
    # быть задан явно. Поддерживаем оба исторических места, но не подставляем
    # значение по умолчанию: отсутствие поля — ConfigError (AD-8).
    stability = raw.get("stability")
    if isinstance(stability, dict) and "qk_norm" in stability:
        qk_norm = _as_bool(stability["qk_norm"], where + "/stability.qk_norm")
    elif "qk_norm" in arch:
        qk_norm = _as_bool(arch["qk_norm"], where + "/arch.qk_norm")
    else:
        raise ConfigError(
            f"в {where} отсутствует обязательное поле 'stability.qk_norm' (тумблер E1)"
        )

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
        qk_norm=qk_norm,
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
class OptimizerConfig:
    """Оптимизатор и расписание (E1, ADR-012 D2). Все значения — из YAML."""

    name: str
    lr: float
    betas: tuple[float, float]
    weight_decay: float
    grad_clip: float
    schedule: str
    warmup_ratio: float
    eps: float
    decay_ratio: float


@dataclass(frozen=True)
class SoftTargetsConfig:
    enabled: bool
    temperature: float
    path: str | None


@dataclass(frozen=True)
class LossConfig:
    z_loss: float
    label_smoothing: float
    soft_targets: SoftTargetsConfig


def parse_optimizer(section: dict[str, Any], where: str = "optimizer") -> OptimizerConfig:
    name = str(_require(section, "name", where))
    if name not in {"adamw", "muon"}:
        raise ConfigError(f"{where}.name: неизвестный оптимизатор '{name}'")
    schedule = str(_require(section, "schedule", where))
    if schedule not in {"cosine", "wsd"}:
        raise ConfigError(f"{where}.schedule: поддерживаются только cosine|wsd, получено '{schedule}'")
    betas_raw = _require(section, "betas", where)
    if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
        raise ConfigError(f"{where}.betas обязан быть списком из двух чисел")
    betas = (_as_float(betas_raw[0], where + ".betas[0]"), _as_float(betas_raw[1], where + ".betas[1]"))
    eps = _as_float(_require(section, "eps", where), where + ".eps")
    if eps <= 0:
        raise ConfigError(f"{where}.eps обязан быть > 0")
    decay_ratio = _as_float(_require(section, "decay_ratio", where), where + ".decay_ratio")
    if not 0.0 < decay_ratio <= 1.0:
        raise ConfigError(f"{where}.decay_ratio обязан лежать в (0; 1]")
    warmup_ratio = _as_float(_require(section, "warmup_ratio", where), where + ".warmup_ratio")
    if not 0.0 <= warmup_ratio < 1.0:
        raise ConfigError(f"{where}.warmup_ratio обязан лежать в [0; 1)")
    return OptimizerConfig(
        name=name,
        lr=_as_float(_require(section, "lr", where), where + ".lr"),
        betas=betas,
        weight_decay=_as_float(_require(section, "weight_decay", where), where + ".weight_decay"),
        grad_clip=_as_float(_require(section, "grad_clip", where), where + ".grad_clip"),
        schedule=schedule,
        warmup_ratio=warmup_ratio,
        eps=eps,
        decay_ratio=decay_ratio,
    )


def parse_loss(section: dict[str, Any], where: str = "loss") -> LossConfig:
    z_loss = _as_float(_require(section, "z_loss", where), where + ".z_loss")
    if z_loss < 0:
        raise ConfigError(f"{where}.z_loss обязан быть >= 0")
    label_smoothing = _as_float(
        _require(section, "label_smoothing", where), where + ".label_smoothing"
    )
    if not 0.0 <= label_smoothing < 1.0:
        raise ConfigError(f"{where}.label_smoothing обязан лежать в [0; 1)")
    raw_soft = _require(section, "soft_targets", where)
    if not isinstance(raw_soft, dict):
        raise ConfigError(f"{where}.soft_targets обязан быть объектом")
    soft_where = where + ".soft_targets"
    enabled = _as_bool(_require(raw_soft, "enabled", soft_where), soft_where + ".enabled")
    temperature = _as_float(
        _require(raw_soft, "temperature", soft_where), soft_where + ".temperature"
    )
    if temperature <= 0:
        raise ConfigError(f"{soft_where}.temperature обязан быть > 0")
    path_value = _require(raw_soft, "path", soft_where)
    if path_value is not None and not isinstance(path_value, str):
        raise ConfigError(f"{soft_where}.path обязан быть строкой или null")
    if enabled and not path_value:
        raise ConfigError(f"{soft_where}.path обязателен при enabled: true")
    # ADR-012 / spec decision-model §5.1: soft targets и label smoothing нельзя
    # сочетать — сглаживание разрушает dark knowledge.
    if enabled and label_smoothing > 0.0:
        raise ConfigError(
            f"{where}: label_smoothing > 0 несовместим с soft_targets.enabled=true "
            "(ADR-012, arXiv:1906.02629)"
        )
    return LossConfig(
        z_loss=z_loss,
        label_smoothing=label_smoothing,
        soft_targets=SoftTargetsConfig(enabled=enabled, temperature=temperature, path=path_value),
    )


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

    @property
    def optimizer(self) -> OptimizerConfig:
        return parse_optimizer(self.section("optimizer"), "optimizer")

    @property
    def loss(self) -> LossConfig:
        return parse_loss(self.section("loss"), "loss")


@dataclass(frozen=True)
class SftConfig:
    """Параметры ролевого SFT (АрхСпайн): всё из YAML, дефолтов в коде нет (AD-8)."""

    run_id: str
    model_config_path: str
    seed: int
    tokenizer_path: str
    base_license: str
    data_manifest: str
    mix_id: str
    train_files: tuple[str, ...]
    val_files: tuple[str, ...]
    val_share: float
    seq_len: int
    prompt_budget_tokens: int
    pad_token_id: int
    prompt_template: str
    target_suffix: str
    think_mix: float
    init_from: str | None
    optimizer: OptimizerConfig
    loss: LossConfig
    micro_batch: int
    grad_accum: int
    precision: str
    epochs: int
    max_steps: int
    every_n_steps: int
    keep_last: int
    out_dir: str
    device: str
    deterministic: bool


def _require_str(mapping: dict[str, Any], key: str, where: str) -> str:
    value = _require(mapping, key, where)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}.{key} обязан быть непустой строкой")
    return value


def _require_int(mapping: dict[str, Any], key: str, where: str) -> int:
    value = _require(mapping, key, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}.{key} обязан быть целым числом")
    return value


def _require_str_list(mapping: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = _require(mapping, key, where)
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConfigError(f"{where}.{key} обязан быть списком непустых строк")
    return tuple(value)


def load_sft_config(path: str | Path) -> SftConfig:
    """Загрузить и провалидировать конфиг ролевого SFT (AD-8: без дефолтов)."""
    raw = read_yaml(path)
    where = str(path)
    data = _require(raw, "data", where)
    if not isinstance(data, dict):
        raise ConfigError(f"{where}/data обязан быть объектом")
    optimizer = parse_optimizer(_require(raw, "optimizer", where), "optimizer")
    loss = parse_loss(_require(raw, "loss", where), "loss")
    if loss.soft_targets.enabled:
        raise ConfigError("SFT: soft_targets.enabled=true не поддерживается (ролевой SFT — masked CE)")
    batching = _require(raw, "batching", where)
    runtime = _require(raw, "runtime", where)
    checkpoint = _require(raw, "checkpoint", where)
    training = _require(raw, "training", where)
    for section, name in (
        (batching, "batching"),
        (runtime, "runtime"),
        (checkpoint, "checkpoint"),
        (training, "training"),
    ):
        if not isinstance(section, dict):
            raise ConfigError(f"{where}/{name} обязан быть объектом")

    prompt_template = _require_str(data, "prompt_template", where + "/data")
    if prompt_template.count("{prompt}") != 1:
        raise ConfigError(f"{where}/data.prompt_template обязан содержать ровно один {{prompt}}")
    seq_len = _require_int(data, "seq_len", where + "/data")
    if seq_len < 2:
        raise ConfigError(f"{where}/data.seq_len обязан быть >= 2")
    prompt_budget = _require_int(data, "prompt_budget_tokens", where + "/data")
    if not 1 <= prompt_budget < seq_len:
        raise ConfigError(
            f"{where}/data.prompt_budget_tokens обязан быть в [1; seq_len) (seq_len={seq_len})"
        )
    pad_token_id = _require_int(data, "pad_token_id", where + "/data")
    if pad_token_id < 0:
        raise ConfigError(f"{where}/data.pad_token_id обязан быть >= 0")
    val_share = _as_float(_require(data, "val_share", where + "/data"), where + "/data.val_share")
    if not 0.0 <= val_share < 1.0:
        raise ConfigError(f"{where}/data.val_share обязан лежать в [0; 1)")
    think_mix = _as_float(_require(data, "think_mix", where + "/data"), where + "/data.think_mix")
    if not 0.0 <= think_mix <= 1.0:
        raise ConfigError(f"{where}/data.think_mix обязан лежать в [0; 1]")
    train_files = _require_str_list(data, "train_files", where + "/data")
    if not train_files:
        raise ConfigError(f"{where}/data.train_files обязан быть непустым")
    val_files = _require_str_list(data, "val_files", where + "/data")
    target_suffix = _require(data, "target_suffix", where + "/data")
    if not isinstance(target_suffix, str):
        raise ConfigError(f"{where}/data.target_suffix обязан быть строкой")

    precision = _require_str(batching, "precision", where + "/batching")
    if precision not in {"float32", "bfloat16"}:
        raise ConfigError(f"{where}/batching.precision: поддерживаются float32|bfloat16")
    micro_batch = _require_int(batching, "micro_batch", where + "/batching")
    grad_accum = _require_int(batching, "grad_accum", where + "/batching")
    if micro_batch < 1 or grad_accum < 1:
        raise ConfigError(f"{where}/batching: micro_batch и grad_accum обязаны быть >= 1")
    deterministic = _as_bool(_require(runtime, "deterministic", where + "/runtime"), where + "/runtime.deterministic")
    device = _require_str(runtime, "device", where + "/runtime")
    every_n_steps = _require_int(checkpoint, "every_n_steps", where + "/checkpoint")
    if every_n_steps < 1:
        raise ConfigError(f"{where}/checkpoint.every_n_steps обязан быть >= 1")
    keep_last = _require_int(checkpoint, "keep_last", where + "/checkpoint")
    if keep_last < 0:
        raise ConfigError(f"{where}/checkpoint.keep_last обязан быть >= 0")
    epochs = _require_int(training, "epochs", where + "/training")
    max_steps = _require_int(training, "max_steps", where + "/training")
    if epochs < 1 or max_steps < 1:
        raise ConfigError(f"{where}/training: epochs и max_steps обязаны быть >= 1")
    init_from = raw.get("init_from")
    if init_from is not None and (not isinstance(init_from, str) or not init_from.strip()):
        raise ConfigError(f"{where}.init_from обязан быть строкой или null")

    return SftConfig(
        run_id=_require_str(raw, "run_id", where),
        model_config_path=_require_str(raw, "model_config", where),
        seed=_require_int(raw, "seed", where),
        tokenizer_path=_require_str(data, "tokenizer", where + "/data"),
        base_license=_require_str(raw, "license", where),
        data_manifest=_require_str(data, "manifest", where + "/data"),
        mix_id=_require_str(data, "mix_id", where + "/data"),
        train_files=train_files,
        val_files=val_files,
        val_share=val_share,
        seq_len=seq_len,
        prompt_budget_tokens=prompt_budget,
        pad_token_id=pad_token_id,
        prompt_template=prompt_template,
        target_suffix=target_suffix,
        think_mix=think_mix,
        init_from=init_from,
        optimizer=optimizer,
        loss=loss,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        precision=precision,
        epochs=epochs,
        max_steps=max_steps,
        every_n_steps=every_n_steps,
        keep_last=keep_last,
        out_dir=_require_str(checkpoint, "out_dir", where + "/checkpoint"),
        device=device,
        deterministic=deterministic,
    )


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
        "optimizer": (
            "name",
            "lr",
            "betas",
            "weight_decay",
            "grad_clip",
            "schedule",
            "warmup_ratio",
            "eps",
            "decay_ratio",
        ),
        "loss": ("z_loss", "label_smoothing", "soft_targets"),
        "batching": ("micro_batch", "grad_accum", "precision"),
        "checkpoint": ("keep_last", "out_dir"),
        "data": ("manifest", "seq_len", "max_tokens", "val_share"),
    }.items():
        Sec = train.section(section)
        for key in keys:
            _require(Sec, key, f"{where}/{section}")
    # Разбор с валидацией значений (а не только наличия ключей) — на загрузке.
    train.optimizer
    train.loss
    return train
