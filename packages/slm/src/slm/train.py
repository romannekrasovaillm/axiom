"""Pretrain walking-skeleton модели по train-конфигу (AD-8, AD-17).

Все гиперпараметры читаются из configs/train/*.yaml и configs/model/*.yaml.
Манифест артефакта: weights/config/tokenizer/data sha256 + build_stack=pytorch (AD-7/AD-17).
Данные вне git; проверяются sha256 шардов из data-манифеста.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .config import (
    ConfigError,
    LossConfig,
    OptimizerConfig,
    load_model_config,
    load_train_config,
    read_yaml,
    sha256_bytes,
    sha256_file,
)
from .model import build_model, causal_lm_loss, load_soft_target_examples, model_param_stats
from .registry import publish_version, set_current
from .tokenizer import load_tokenizer, train_bpe


@dataclass
class PackedData:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    data_manifest_path: str
    data_manifest_sha256: str
    shard_sha256: list[dict]
    corpus_tokens: int = 0
    truncated_at_max_tokens: bool = False


# Размер куска при потоковом чтении корпуса: 4M символов ≈ 400k токенов,
# пик памяти на кусок — единицы десятков МБ.
CHUNK_CHARS = 4_000_000


def _iter_shard_chunks(path: Path, chunk_chars: int = CHUNK_CHARS):
    """Потоково отдаёт текст шарда кусками ~chunk_chars символов.

    Раньше файл читался целиком и весь корпус склеивался в одну строку: корпус
    100M токенов (≈600 МБ текста + список id на Python) не помещался в память —
    блокер E1-2 в research/jev-jax/ABLATIONS.md (rc=137).
    """
    if path.name.endswith(".gz"):
        handle = gzip.open(path, "rt", encoding="utf-8")
    else:
        handle = path.open("r", encoding="utf-8")
    with handle:
        if ".jsonl" in path.name:
            buffer: list[str] = []
            size = 0
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                if not isinstance(text, str) or not text:
                    raise ConfigError(f"{path}: JSONL-запись без поля text")
                buffer.append(text)
                size += len(text)
                if len(text) >= chunk_chars:
                    # Одна запись длиннее куска: отдаём её срезами, иначе пик памяти
                    # снова равен размеру записи.
                    if buffer[:-1]:
                        yield "\n".join(buffer[:-1])
                    buffer, size = [], 0
                    for start in range(0, len(text), chunk_chars):
                        yield text[start : start + chunk_chars]
                    continue
                if size >= chunk_chars:
                    # Внутри куска записи склеиваются "\n" — так же, как раньше при
                    # склейке всего корпуса: поток токенов не меняется.
                    yield "\n".join(buffer)
                    buffer, size = [], 0
            if buffer:
                yield "\n".join(buffer)
            return
        while True:
            chunk = handle.read(chunk_chars)
            if not chunk:
                return
            yield chunk


def _load_corpus_shards(manifest_path: str | Path) -> tuple[list[dict], dict]:
    """Проверить манифест и sha256 шардов, не читая корпус в память."""
    manifest = read_yaml(manifest_path)
    for key in ("corpus_id", "version", "provenance", "redaction", "dedup", "shards", "splits"):
        if key not in manifest:
            raise ConfigError(f"{manifest_path}: манифест без обязательного поля '{key}' (data/README.md)")
    for key in ("source", "license"):
        if key not in manifest["provenance"]:
            raise ConfigError(f"{manifest_path}: provenance.{key} обязателен (AD-7)")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ConfigError(f"{manifest_path}: нет списка shards")
    checked: list[dict] = []
    for shard in shards:
        path = Path(shard["path"])
        if not path.is_file():
            raise ConfigError(f"шард данных не найден (данные вне git): {path}")
        actual = sha256_file(path)
        if actual != shard["sha256"]:
            raise ConfigError(f"sha256 шарда не совпал: {path}: {actual} != {shard['sha256']}")
        checked.append({"path": str(path), "sha256": actual, "bytes": path.stat().st_size})
    return checked, manifest


def _encode_corpus(
    tokenizer, shards: list[dict], max_tokens: int
) -> tuple[np.ndarray, bool]:
    """Закодировать корпус кусками в int32-массив; max_tokens — жёсткий потолок токенов.

    Потолок из data.max_tokens раньше был объявлен в конфиге, но кодом не применялся.
    """
    pieces: list[np.ndarray] = []
    total = 0
    truncated = False
    for shard in shards:
        for chunk in _iter_shard_chunks(Path(shard["path"])):
            ids = np.asarray(tokenizer.encode(chunk).ids, dtype=np.int32)
            if max_tokens and total + ids.size > max_tokens:
                ids = ids[: max_tokens - total]
                truncated = True
            if ids.size:
                pieces.append(ids)
                total += int(ids.size)
            if truncated:
                break
        if truncated:
            break
    if not pieces:
        raise ConfigError("корпус пуст: ни одного токена после кодирования")
    ids = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    return ids, truncated


def _pack(ids: np.ndarray, seq_len: int) -> torch.Tensor:
    usable = (len(ids) // seq_len) * seq_len
    if usable == 0:
        raise ConfigError(f"корпуса не хватает на один пример seq_len={seq_len}")
    return torch.from_numpy(np.ascontiguousarray(ids[:usable], dtype=np.int64)).view(-1, seq_len)


def prepare_data(train_cfg, model_spec) -> PackedData:
    data_cfg = train_cfg.section("data")
    checked, _manifest = _load_corpus_shards(data_cfg["manifest"])
    tokens_budget = int(data_cfg["tokenizer_train_tokens"])
    artifact_dir = Path(train_cfg.value("checkpoint", "out_dir"))
    tok_path = artifact_dir / "tokenizer" / "tokenizer.json"
    if tok_path.is_file():
        tokenizer = load_tokenizer(tok_path)
    else:
        train_bpe(
            [s["path"] for s in checked],
            model_spec.vocab_size,
            tok_path,
            max_chars=tokens_budget,
        )
        tokenizer = load_tokenizer(tok_path)
    if tokenizer.get_vocab_size() != model_spec.vocab_size:
        raise ConfigError(
            f"словарь {tokenizer.get_vocab_size()} != tokenizer.vocab_size={model_spec.vocab_size} (AD-9)"
        )
    max_tokens = int(data_cfg["max_tokens"])
    ids, truncated = _encode_corpus(tokenizer, checked, max_tokens)
    seq_len = int(data_cfg["seq_len"])
    val_share = float(data_cfg["val_share"])
    split_at = int(len(ids) * (1.0 - val_share))
    train_ids = ids[:split_at]
    val_ids = ids[split_at:]
    if val_ids.size == 0:
        val_ids = ids[-seq_len:]
    return PackedData(
        train_ids=_pack(train_ids, seq_len),
        val_ids=_pack(val_ids, seq_len),
        data_manifest_path=str(data_cfg["manifest"]),
        data_manifest_sha256=sha256_file(data_cfg["manifest"]),
        shard_sha256=checked,
        corpus_tokens=int(ids.size),
        truncated_at_max_tokens=truncated,
    )


def _lr_at(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float,
    schedule: str,
    decay_ratio: float = 0.1,
) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "cosine":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "linear":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * (1.0 - progress)
    if schedule == "wsd":
        # WSD: warmup → stable → экспоненциальный decay до 0.1*peak.
        # decay_ratio — доля шагов в хвосте, отведённая на decay.
        decay_steps = max(1, int(round(total_steps * decay_ratio)))
        decay_start = max(warmup, total_steps - decay_steps)
        if step < decay_start:
            return base_lr
        progress = min(1.0, (step + 1 - decay_start) / max(1, total_steps - decay_start))
        return base_lr * (0.1**progress)
    raise ConfigError(f"неизвестное расписание: {schedule}")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _newton_schulz_orthogonalize(matrix: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Ортогонализация импульса итерацией Ньютона–Шульца (Muon)."""
    original_dtype = matrix.dtype
    x = matrix.to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.t()
        update = b * gram + c * (gram @ gram)
        x = a * x + update @ x
    if transposed:
        x = x.t()
    return x.to(original_dtype)


class Muon(torch.optim.Optimizer):
    """Muon для 2D-матриц: ортогонализация импульса + scale 0.2*max(m,n).

    AdamW-параметры (embed/head, 1D-нормы) остаются в отдельном AdamW; этот
    класс трогает только переданные ему матрицы.
    """

    def __init__(
        self,
        params,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        ns_steps: int = 5,
    ) -> None:
        if lr < 0:
            raise ValueError("lr обязан быть >= 0")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                grad = parameter.grad
                if grad.ndim != 2:
                    raise ValueError("Muon принимает только 2D-параметры")
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buffer = state["momentum_buffer"]
                buffer.mul_(momentum).add_(grad.to(buffer.dtype))
                update = _newton_schulz_orthogonalize(buffer, steps=ns_steps)
                # Muon scale: 0.2*max(m,n) выравнивает масштаб обновления.
                update = update * (0.2 * max(parameter.shape))
                if weight_decay:
                    parameter.mul_(1.0 - lr * weight_decay)
                parameter.add_(update.to(parameter.dtype), alpha=-lr)
        return loss


class HybridOptimizer:
    """Muon для attention/ffn-матриц + AdamW для embed/head/норм."""

    def __init__(self, muon: Muon, adamw: torch.optim.AdamW) -> None:
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self) -> list[dict]:
        return list(self.muon.param_groups) + list(self.adamw.param_groups)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = self.adamw.step(closure)
        muon_loss = self.muon.step(closure)
        return loss if loss is not None else muon_loss

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])


def build_optimizer(model: torch.nn.Module, config: OptimizerConfig):
    """Собрать оптимизатор по конфигу. Для adamw — прежний AdamW один-в-один."""
    if config.name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
            eps=config.eps,
        )
    if config.name == "muon":
        excluded = {
            id(model.embed_tokens.weight),
            id(model.lm_head.weight),
        }
        muon_params: list[torch.nn.Parameter] = []
        adamw_params: list[torch.nn.Parameter] = []
        for name, parameter in model.named_parameters():
            if parameter.ndim == 2 and id(parameter) not in excluded:
                muon_params.append(parameter)
            else:
                adamw_params.append(parameter)
        if not muon_params:
            raise ConfigError("muon: в модели нет 2D-матриц attention/ffn")
        muon = Muon(
            muon_params,
            lr=config.lr,
            momentum=config.betas[0],
            weight_decay=config.weight_decay,
        )
        adamw = torch.optim.AdamW(
            adamw_params,
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
            eps=config.eps,
        )
        return HybridOptimizer(muon, adamw)
    raise ConfigError(f"неизвестный оптимизатор: {config.name}")


def _save_checkpoint(
    out_dir: Path,
    step: int,
    model,
    model_spec,
    model_config_path: str,
    keep_last: int,
    tokenizer_path: Path,
) -> Path:
    ckpt = out_dir / f"checkpoint-{step:06d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt / "weights.pt")
    (ckpt / "config.yaml").write_text(Path(model_config_path).read_text(encoding="utf-8"), encoding="utf-8")
    tokenizer_dir = ckpt / "tokenizer"
    tokenizer_dir.mkdir(exist_ok=True)
    (tokenizer_dir / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
    checkpoints = sorted(p for p in out_dir.glob("checkpoint-*") if p.is_dir())
    for old in checkpoints[:-keep_last] if keep_last > 0 else []:
        import shutil

        shutil.rmtree(old)
    return ckpt


def _write_manifest(
    out_dir: Path,
    train_cfg,
    model_spec,
    checkpoint: Path,
    tokenizer_path: Path,
    data: PackedData,
    metrics: dict,
    model_config_path: str,
    effective_device: str,
    effective_precision: str,
) -> dict:
    weights_sha = sha256_file(checkpoint / "weights.pt")
    config_sha = sha256_file(model_config_path)
    tokenizer_sha = sha256_file(tokenizer_path)
    manifest = {
        "artifact_schema_version": "1.0",
        "run_id": train_cfg.run_id,
        "model_id": model_spec.model_id,
        "model_class": model_spec.model_class,
        "build_stack": "pytorch",
        "base": {
            "track": "scratch",
            "license": "synthetic corpus, generated for walking skeleton; no external base weights",
        },
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
        "data_manifest_sha256": data.data_manifest_sha256,
        "data_shards": data.shard_sha256,
        "train_config_sha256": sha256_file(Path(train_cfg.raw.get("_path", ""))) if train_cfg.raw.get("_path") else None,
        "checkpoint": str(checkpoint),
        "expected_params": model_spec.expected_params,
        "actual_params": metrics["actual_params"],
        "param_delta_pct": metrics["param_delta_pct"],
        "seed": train_cfg.seed,
        "build": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": effective_device,
            "precision": effective_precision,
        },
        "metrics": metrics,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def run_pretrain(config_path: str | Path) -> dict:
    train_cfg = load_train_config(config_path)
    train_cfg.raw["_path"] = str(config_path)
    model_spec = load_model_config(train_cfg.model_config_path)
    data = prepare_data(train_cfg, model_spec)

    seed = train_cfg.seed
    torch.manual_seed(seed)
    deterministic = bool(train_cfg.section("runtime").get("deterministic", False))
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    requested_device = str(train_cfg.value("runtime", "device"))
    if requested_device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    else:
        device = requested_device
    model = build_model(model_spec).to(device)
    stats = model_param_stats(model_spec, model)
    if stats.delta_pct > model_spec.tolerance_pct:
        raise AssertionError(
            f"AD-1: фактических параметров {stats.total} против {model_spec.expected_params} "
            f"({stats.delta_pct:.4f}% > {model_spec.tolerance_pct}%)"
        )

    optimizer_cfg: OptimizerConfig = train_cfg.optimizer
    loss_cfg: LossConfig = train_cfg.loss
    batching = train_cfg.section("batching")
    checkpoint_cfg = train_cfg.section("checkpoint")
    runtime = train_cfg.section("runtime")
    training = train_cfg.section("training")
    epochs = int(training["epochs"])
    max_steps = int(training["max_steps"])
    micro_batch = int(batching["micro_batch"])
    grad_accum = int(batching["grad_accum"])
    requested_precision = str(batching["precision"])
    if device == "cuda" and requested_precision == "bfloat16":
        precision = "bfloat16"
    else:
        precision = "float32"
    # Soft targets — отдельная цель decision-датасета (E3). На pretrain-корпусе
    # её применяет runner через model.option_soft_target_kl_loss; здесь только
    # проверяем, что включённый тумблер указывает на читаемый датасет.
    soft_target_examples: list[dict] | None = None
    if loss_cfg.soft_targets.enabled:
        soft_target_examples = load_soft_target_examples(str(loss_cfg.soft_targets.path))
    optimizer = build_optimizer(model, optimizer_cfg)
    out_dir = Path(checkpoint_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer" / "tokenizer.json"

    n_examples = data.train_ids.shape[0]
    steps_per_epoch = max(1, n_examples // (micro_batch * grad_accum))
    total_steps = min(max_steps, steps_per_epoch * epochs)
    every_n_steps = int(checkpoint_cfg["every_n_steps"])
    keep_last = int(checkpoint_cfg["keep_last"])
    gen = torch.Generator().manual_seed(seed)
    step_losses: list[dict] = []
    val_losses: list[dict] = []
    grad_norms: list[float] = []
    max_abs_logit_train = 0.0
    max_abs_logit_val = 0.0
    tokens_seen = 0
    started = time.time()
    final_checkpoint: Path | None = None
    global_step = 0

    for epoch in range(epochs):
        order = torch.randperm(n_examples, generator=gen)
        for batch_start in range(0, n_examples, micro_batch * grad_accum):
            if global_step >= total_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            idx = order[batch_start : batch_start + micro_batch * grad_accum]
            for chunk_start in range(0, len(idx), micro_batch):
                batch_idx = idx[chunk_start : chunk_start + micro_batch]
                batch = data.train_ids[batch_idx].to(device)
                lr = _lr_at(
                    global_step,
                    total_steps,
                    optimizer_cfg.lr,
                    optimizer_cfg.warmup_ratio,
                    optimizer_cfg.schedule,
                    optimizer_cfg.decay_ratio,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if precision == "bfloat16":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(batch)
                        loss = causal_lm_loss(
                            logits,
                            batch,
                            z_loss=loss_cfg.z_loss,
                            label_smoothing=loss_cfg.label_smoothing,
                        )
                        loss = loss / max(1, len(idx) // micro_batch)
                else:
                    logits = model(batch)
                    loss = causal_lm_loss(
                        logits,
                        batch,
                        z_loss=loss_cfg.z_loss,
                        label_smoothing=loss_cfg.label_smoothing,
                    )
                    loss = loss / max(1, len(idx) // micro_batch)
                max_abs_logit_train = max(max_abs_logit_train, float(logits.detach().abs().max()))
                loss.backward()
                accum_loss += float(loss.detach())
                tokens_seen += int(batch.numel())
            grad_norms.append(
                float(torch.nn.utils.clip_grad_norm_(model.parameters(), optimizer_cfg.grad_clip))
            )
            optimizer.step()
            global_step += 1
            step_losses.append({"step": global_step, "loss": round(accum_loss, 6), "lr": lr, "tokens_seen": tokens_seen})

            if global_step % every_n_steps == 0 or global_step == total_steps:
                model.eval()
                with torch.no_grad():
                    val_batch = data.val_ids[: min(4, data.val_ids.shape[0])].to(device)
                    val_logits = model(val_batch)
                    max_abs_logit_val = max(
                        max_abs_logit_val, float(val_logits.detach().abs().max())
                    )
                    val_loss = float(
                        F.cross_entropy(
                            val_logits[:, :-1].reshape(-1, val_logits.shape[-1]),
                            val_batch[:, 1:].reshape(-1),
                        )
                    )
                model.train()
                val_losses.append({"step": global_step, "val_loss": round(val_loss, 6)})
                final_checkpoint = _save_checkpoint(
                    out_dir, global_step, model, model_spec, train_cfg.model_config_path, keep_last, tokenizer_path
                )
            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    if final_checkpoint is None:
        raise RuntimeError("обучение не произвело ни одного чекпойнта")
    elapsed = time.time() - started
    metrics = {
        "actual_params": stats.total,
        "expected_params": model_spec.expected_params,
        "param_delta_pct": round(stats.delta_pct, 6),
        "steps": global_step,
        "epochs": epochs,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(elapsed, 3),
        "loss_curve": step_losses,
        "val_loss": val_losses,
        "final_train_loss": step_losses[-1]["loss"] if step_losses else None,
        "effective_device": device,
        "effective_precision": precision,
        "requested_attention": runtime.get("attention"),
        # E1: стабильность оптимизации — p95 grad_norm и max|logit|.
        "grad_norm_p95": (
            round(_percentile(grad_norms, 0.95), 6) if grad_norms else None
        ),
        "grad_norm_max": round(max(grad_norms), 6) if grad_norms else None,
        "max_abs_logit": round(max_abs_logit_val, 6),
        "max_abs_logit_train": round(max_abs_logit_train, 6),
        "optimizer": optimizer_cfg.name,
        "lr_schedule": optimizer_cfg.schedule,
        "loss_toggles": {
            "z_loss": loss_cfg.z_loss,
            "label_smoothing": loss_cfg.label_smoothing,
            "soft_targets_enabled": loss_cfg.soft_targets.enabled,
            "soft_targets_examples": (
                len(soft_target_examples) if soft_target_examples is not None else 0
            ),
        },
    }
    manifest = _write_manifest(
        out_dir,
        train_cfg,
        model_spec,
        final_checkpoint,
        tokenizer_path,
        data,
        metrics,
        train_cfg.model_config_path,
        device,
        precision,
    )
    # Манифест — часть неизменяемого каталога версии (AD-7): копируется до публикации.
    (final_checkpoint / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    artifacts_root = out_dir.parent
    version = publish_version(artifacts_root, model_spec.model_id, final_checkpoint)
    if not version["reused"]:
        set_current(artifacts_root, model_spec.model_id, version["version"])
    manifest["registry"] = version
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "run_id": train_cfg.run_id,
        "model_id": model_spec.model_id,
        "metrics": metrics,
        "manifest": str(out_dir / "manifest.json"),
        "weights_sha256": manifest["weights_sha256"],
        "config_sha256": manifest["config_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "data_manifest_sha256": manifest["data_manifest_sha256"],
        "build_stack": manifest["build_stack"],
        "status": "ok",
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/skeleton-pretrain.yaml")
    args = parser.parse_args(argv)
    report = run_pretrain(args.config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
