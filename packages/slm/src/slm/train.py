"""Pretrain walking-skeleton модели по train-конфигу (AD-8, AD-17).

Все гиперпараметры читаются из configs/train/*.yaml и configs/model/*.yaml.
Манифест артефакта: weights/config/tokenizer/data sha256 + build_stack=pytorch (AD-7/AD-17).
Данные вне git; проверяются sha256 шардов из data-манифеста.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from .config import (
    ConfigError,
    load_model_config,
    load_train_config,
    read_yaml,
    sha256_bytes,
    sha256_file,
)
from .model import build_model, model_param_stats
from .registry import publish_version, set_current
from .tokenizer import load_tokenizer, token_ids, train_bpe


@dataclass
class PackedData:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    data_manifest_path: str
    data_manifest_sha256: str
    shard_sha256: list[dict]


def _read_shard(path: Path) -> str:
    """JSONL с полем text (data/README.md §2) или сырой текст; .gz поддерживается."""
    if path.suffix == ".gz":
        import gzip

        raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        raw = path.read_text(encoding="utf-8")
    if path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz"):
        lines = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text")
            if not isinstance(text, str) or not text:
                raise ConfigError(f"{path}: JSONL-запись без поля text")
            lines.append(text)
        return "\n".join(lines)
    return raw


def _load_corpus(manifest_path: str | Path) -> tuple[str, list[dict], dict]:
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
    texts: list[str] = []
    checked: list[dict] = []
    for shard in shards:
        path = Path(shard["path"])
        if not path.is_file():
            raise ConfigError(f"шард данных не найден (данные вне git): {path}")
        actual = sha256_file(path)
        if actual != shard["sha256"]:
            raise ConfigError(f"sha256 шарда не совпал: {path}: {actual} != {shard['sha256']}")
        texts.append(_read_shard(path))
        checked.append({"path": str(path), "sha256": actual, "bytes": path.stat().st_size})
    return "\n".join(texts), checked, manifest


def _pack(ids: list[int], seq_len: int) -> torch.Tensor:
    usable = (len(ids) // seq_len) * seq_len
    if usable == 0:
        raise ConfigError(f"корпуса не хватает на один пример seq_len={seq_len}")
    return torch.tensor(ids[:usable], dtype=torch.long).view(-1, seq_len)


def prepare_data(train_cfg, model_spec) -> PackedData:
    data_cfg = train_cfg.section("data")
    text, checked, manifest = _load_corpus(data_cfg["manifest"])
    tokens_budget = int(data_cfg["tokenizer_train_tokens"])
    artifact_dir = Path(train_cfg.value("checkpoint", "out_dir"))
    tok_path = artifact_dir / "tokenizer" / "tokenizer.json"
    if tok_path.is_file():
        tokenizer = load_tokenizer(tok_path)
    else:
        shard_paths = [s["path"] for s in checked]
        artifact = train_bpe(
            shard_paths,
            model_spec.vocab_size,
            tok_path,
            max_chars=tokens_budget,
        )
        tokenizer = load_tokenizer(tok_path)
    if tokenizer.get_vocab_size() != model_spec.vocab_size:
        raise ConfigError(
            f"словарь {tokenizer.get_vocab_size()} != tokenizer.vocab_size={model_spec.vocab_size} (AD-9)"
        )
    ids = token_ids(tokenizer, text)
    seq_len = int(data_cfg["seq_len"])
    val_share = float(data_cfg["val_share"])
    split_at = int(len(ids) * (1.0 - val_share))
    train_ids = ids[:split_at]
    val_ids = ids[split_at:]
    if not val_ids:
        val_ids = ids[-seq_len:]
    return PackedData(
        train_ids=_pack(train_ids, seq_len),
        val_ids=_pack(val_ids, seq_len),
        data_manifest_path=str(data_cfg["manifest"]),
        data_manifest_sha256=sha256_file(data_cfg["manifest"]),
        shard_sha256=checked,
    )


def _lr_at(step: int, total_steps: int, base_lr: float, warmup_ratio: float, schedule: str) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "cosine":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "linear":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * (1.0 - progress)
    raise ConfigError(f"неизвестное расписание: {schedule}")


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

    optimizer_cfg = train_cfg.section("optimizer")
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
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimizer_cfg["lr"]),
        betas=tuple(float(b) for b in optimizer_cfg["betas"]),
        weight_decay=float(optimizer_cfg["weight_decay"]),
    )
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
                lr = _lr_at(global_step, total_steps, float(optimizer_cfg["lr"]), float(optimizer_cfg["warmup_ratio"]), str(optimizer_cfg["schedule"]))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if precision == "bfloat16":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(batch)
                        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
                        loss = loss / max(1, len(idx) // micro_batch)
                else:
                    logits = model(batch)
                    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
                    loss = loss / max(1, len(idx) // micro_batch)
                loss.backward()
                accum_loss += float(loss.detach())
                tokens_seen += int(batch.numel())
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(optimizer_cfg["grad_clip"]))
            optimizer.step()
            global_step += 1
            step_losses.append({"step": global_step, "loss": round(accum_loss, 6), "lr": lr, "tokens_seen": tokens_seen})

            if global_step % every_n_steps == 0 or global_step == total_steps:
                model.eval()
                with torch.no_grad():
                    val_batch = data.val_ids[: min(4, data.val_ids.shape[0])].to(device)
                    val_logits = model(val_batch)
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
