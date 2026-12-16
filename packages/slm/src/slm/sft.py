"""Ролевой SFT (PyTorch) для модели АрхСпайна: masked CE только по ответу.

Этап между претрейном CMP и поставкой ролевой модели (ADR-016, OWN-MODEL-PLAN):
  * данные — JSONL-строки ``{id, role, prompt, target, thought?}``; loss считается
    только по токенам ответа (``labels`` промпта = -100), в формат ответа входит
    ``target_suffix`` (стоп-условие диалога);
  * бюджет промпта задан в токенах; блок нумерованного файла (r4) детерминированно
    ужимается из середины, как в инференсе, а ответ никогда не отрезается целиком
    (иначе батч из одних -100 давал бы NaN — как в инциденте s31337-t5c);
  * шаг с не-конечным loss/градиентом пропускается целиком: параметры и состояние
    оптимизатора не меняются, счётчик ``steps_skipped_nonfinite`` в отчёте;
  * артефакт публикуется в неизменяемый каталог версий с манифестом (AD-7/AD-17):
    weights/config/tokenizer/data sha256 + поля, которых требует ArtifactBackend
    (``checkpoint_date``, ``data_mix_id``).

Всё, что влияет на результат, приходит из YAML (AD-8); torch импортируется лениво,
поэтому разбор конфига/маскирование/обрезка промпта тестируются без torch.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

from .config import ConfigError, load_model_config, load_sft_config, sha256_file
from .registry import publish_version, set_current

IGNORE_INDEX = -100
_FILE_BLOCK = re.compile(
    r"(Файл(?: [^\n]+)? \(нумерация строк\):\n)(.*?)(\n\nФормат ответа)", re.S
)


def resolve_path(value: str | Path) -> Path:
    """Абсолютный путь как есть; относительный — от текущего каталога (корня запуска)."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _encode_ids(tokenizer, text: str) -> list[int]:
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    return [int(token) for token in encoded.ids]


def load_examples(paths: Iterable[str | Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Прочитать JSONL-примеры SFT и вернуть (строки, метаданные файлов для манифеста)."""
    rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    for raw_path in paths:
        path = resolve_path(raw_path)
        if not path.is_file():
            raise ConfigError(f"SFT: файл данных не найден: {path}")
        count = 0
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"SFT: {path}:{lineno}: битый JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ConfigError(f"SFT: {path}:{lineno}: ожидался JSON-объект")
            prompt = row.get("prompt")
            target = row.get("target")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ConfigError(f"SFT: {path}:{lineno}: поле prompt обязано быть непустой строкой")
            if not isinstance(target, str) or not target.strip():
                raise ConfigError(f"SFT: {path}:{lineno}: поле target обязано быть непустой строкой")
            rows.append(row)
            count += 1
        files.append({"path": str(path), "sha256": sha256_file(path), "rows": count})
    if not rows:
        raise ConfigError("SFT: ни одного примера в train-файлах")
    return rows, files


def shrink_file_block(prompt: str, tokenizer, budget_tokens: int) -> str | None:
    """Ужать блок нумерованного файла (r4), выбросив строки из середины.

    Номера строк напечатаны в самом тексте, поэтому удаление строк не сдвигает
    нумерацию; функция детерминирована и не зависит от обучения.
    """
    match = _FILE_BLOCK.search(prompt)
    if match is None:
        return None
    before = prompt[: match.start()]
    header = match.group(1)
    lines = match.group(2).splitlines()
    after = prompt[match.end(2) :]
    keep = set(range(len(lines)))
    while keep:
        joined = "\n".join(lines[index] for index in sorted(keep))
        candidate = before + header + joined + after
        if len(_encode_ids(tokenizer, candidate)) <= budget_tokens:
            return candidate
        if len(keep) == 1:
            break
        ordered = sorted(keep)
        keep.discard(ordered[len(ordered) // 2])
    return None


def prompt_ids_within_budget(prompt: str, tokenizer, budget_tokens: int) -> list[int]:
    """Токены промпта в бюджете: блок файла ужимается, иначе режется голова (хвост формата важен)."""
    if budget_tokens <= 0:
        raise ConfigError("SFT: бюджет промпта обязан быть > 0")
    ids = _encode_ids(tokenizer, prompt)
    if len(ids) <= budget_tokens:
        return ids
    shrunk = shrink_file_block(prompt, tokenizer, budget_tokens)
    if shrunk is not None:
        return _encode_ids(tokenizer, shrunk)
    return ids[-budget_tokens:]


def think_selected(row: dict[str, Any], think_mix: float) -> bool:
    """Детерминированный выбор «мысль включена» по id примера (доля think_mix)."""
    if think_mix <= 0.0:
        return False
    thought = row.get("thought")
    if not isinstance(thought, str) or not thought.strip():
        return False
    if think_mix >= 1.0:
        return True
    key = str(row.get("id") or (str(row["prompt"]) + "\x00" + str(row["target"])))
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return (digest % 1000) < int(round(think_mix * 1000.0))


def encode_example(
    row: dict[str, Any],
    tokenizer,
    *,
    seq_len: int,
    prompt_budget_tokens: int,
    prompt_template: str,
    target_suffix: str,
    think_mix: float,
) -> dict[str, Any]:
    """Собрать ``ids``/``labels`` одного примера с маской промпта (-100).

    Гарантии: ``len(ids) <= seq_len``; в ``labels`` есть хотя бы один токен ответа
    (ненулевой вклад в CE); маркеры шаблона диалога сохраняются — ужимается только
    содержимое ``{prompt}``.
    """
    if prompt_template.count("{prompt}") != 1:
        raise ConfigError("SFT: prompt_template обязан содержать ровно один {prompt}")
    before_tpl, after_tpl = prompt_template.split("{prompt}", 1)
    prefix_ids = _encode_ids(tokenizer, before_tpl)
    suffix_ids = _encode_ids(tokenizer, after_tpl)
    content_budget = prompt_budget_tokens - len(prefix_ids) - len(suffix_ids)
    if content_budget < 1:
        raise ConfigError(
            "SFT: prompt_budget_tokens слишком мал для маркеров шаблона "
            f"({len(prefix_ids) + len(suffix_ids)} токенов)"
        )
    content_ids = prompt_ids_within_budget(row["prompt"], tokenizer, content_budget)
    prompt_ids = prefix_ids + content_ids + suffix_ids
    if len(prompt_ids) > prompt_budget_tokens or not prompt_ids:
        raise ConfigError("SFT: промпт не уложился в бюджет токенов")
    use_thought = think_selected(row, think_mix)
    thought = str(row.get("thought") or "")
    target_text = (
        (f"<think>{thought}</think>\n" if use_thought else "")
        + str(row["target"])
        + target_suffix
    )
    target_ids = _encode_ids(tokenizer, target_text)
    if not target_ids:
        raise ConfigError("SFT: target кодируется в пустую последовательность")
    remaining = seq_len - len(prompt_ids)
    if remaining < 1:
        raise ConfigError(
            f"SFT: seq_len={seq_len} не оставляет места ответу (промпт {len(prompt_ids)} токенов)"
        )
    target_truncated = len(target_ids) > remaining
    if target_truncated:
        target_ids = target_ids[:remaining]
    ids = prompt_ids + target_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + target_ids
    return {
        "id": row.get("id"),
        "role": row.get("role"),
        "ids": ids,
        "labels": labels,
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(target_ids),
        "target_truncated": target_truncated,
        "use_thought": use_thought,
    }


def collate_batch(encoded: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    """Right-padding батча: padding-токены в attention_mask=0 и labels=-100."""
    import torch

    width = max(len(item["ids"]) for item in encoded)
    input_ids = torch.full((len(encoded), width), int(pad_token_id), dtype=torch.long)
    labels = torch.full((len(encoded), width), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for row_index, item in enumerate(encoded):
        length = len(item["ids"])
        input_ids[row_index, :length] = torch.tensor(item["ids"], dtype=torch.long)
        labels[row_index, :length] = torch.tensor(item["labels"], dtype=torch.long)
        attention_mask[row_index, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def masked_ce_loss(
    logits,
    labels,
    *,
    z_loss: float = 0.0,
    label_smoothing: float = 0.0,
):
    """CE следующего токена только по позициям ответа (labels != -100)."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid = shift_labels != IGNORE_INDEX
    if not bool(valid.any().item()):
        return None
    loss = F.cross_entropy(
        shift_logits,
        shift_labels,
        ignore_index=IGNORE_INDEX,
        label_smoothing=float(label_smoothing),
    )
    if z_loss > 0.0:
        log_z = torch.logsumexp(shift_logits.float(), dim=-1)
        loss = loss + float(z_loss) * log_z[valid].pow(2).mean().to(loss.dtype)
    return loss


def grads_are_finite(model) -> bool:
    """True, если все существующие градиенты конечны (NaN/inf → шаг пропускается)."""
    import torch

    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return False
    return True


def _save_checkpoint(
    out_dir: Path,
    step: int,
    model,
    model_config_path: Path,
    keep_last: int,
    tokenizer_path: Path,
) -> Path:
    import torch

    checkpoint = out_dir / f"checkpoint-{step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint / "weights.pt")
    (checkpoint / "config.yaml").write_text(
        model_config_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    tokenizer_dir = checkpoint / "tokenizer"
    tokenizer_dir.mkdir(exist_ok=True)
    (tokenizer_dir / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
    checkpoints = sorted(path for path in out_dir.glob("checkpoint-*") if path.is_dir())
    if keep_last > 0:
        for old in checkpoints[:-keep_last]:
            shutil.rmtree(old)
    return checkpoint


def _evaluate(
    model,
    examples: list[dict[str, Any]],
    *,
    micro_batch: int,
    pad_token_id: int,
    device: str,
    precision: str,
) -> float | None:
    import torch

    if not examples:
        return None
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for start in range(0, len(examples), micro_batch):
            batch = collate_batch(examples[start : start + micro_batch], pad_token_id)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            if precision == "bfloat16":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(input_ids, attention_mask=attention_mask)
                    loss = masked_ce_loss(logits, labels)
            else:
                logits = model(input_ids, attention_mask=attention_mask)
                loss = masked_ce_loss(logits, labels)
            if loss is None:
                continue
            total_loss += float(loss.detach())
            total_batches += 1
    if was_training:
        model.train()
    return total_loss / total_batches if total_batches else None


def _split_rows(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    seed: int,
    val_share: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Валидация: явные val-файлы; иначе детерминированный срез по seed."""
    if val_rows:
        return train_rows, val_rows, "explicit_val_files"
    if val_share <= 0.0 or len(train_rows) < 2:
        return train_rows, [], "none"
    shuffled = list(train_rows)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_share))
    if n_val >= len(shuffled):
        n_val = len(shuffled) - 1
    return shuffled[n_val:], shuffled[:n_val], f"seeded_split:{val_share}"


def run_sft(config_path: str | Path) -> dict[str, Any]:
    """Обучить ролевой SFT по конфигу и опубликовать артефакт (AD-7/AD-8/AD-17)."""
    import torch

    from .model import assert_param_budget, build_model
    from .tokenizer import load_tokenizer
    from .train import _lr_at, build_optimizer

    config_file = resolve_path(config_path)
    cfg = load_sft_config(config_file)
    model_config_path = resolve_path(cfg.model_config_path)
    spec = load_model_config(model_config_path)
    tokenizer_path = resolve_path(cfg.tokenizer_path)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != spec.vocab_size:
        raise ConfigError(
            f"SFT: словарь {tokenizer.get_vocab_size()} != tokenizer.vocab_size={spec.vocab_size} (AD-9)"
        )
    if cfg.seq_len > spec.max_seq_len:
        raise ConfigError(
            f"SFT: data.seq_len={cfg.seq_len} превышает max_seq_len={spec.max_seq_len} "
            "model-конфига; расширьте контекст отдельным model-конфигом (ADR-016 D4)"
        )

    train_rows, train_files_meta = load_examples(cfg.train_files)
    val_rows: list[dict[str, Any]] = []
    val_files_meta: list[dict[str, Any]] = []
    if cfg.val_files:
        val_rows, val_files_meta = load_examples(cfg.val_files)
    train_rows, val_rows, val_source = _split_rows(
        train_rows, val_rows, seed=cfg.seed, val_share=cfg.val_share
    )
    if not train_rows:
        raise ConfigError("SFT: после split не осталось train-примеров")
    data_manifest_path = resolve_path(cfg.data_manifest)
    if not data_manifest_path.is_file():
        raise ConfigError(f"SFT: data.manifest не найден: {data_manifest_path}")

    torch.manual_seed(cfg.seed)
    if cfg.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    requested_device = cfg.device
    device = (
        "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available()
        else requested_device
    )
    precision = cfg.precision if device.startswith("cuda") else "float32"

    model = build_model(spec)
    init_from = resolve_path(cfg.init_from) if cfg.init_from else None
    if init_from is not None:
        checkpoint_dir = init_from if init_from.is_dir() else init_from.parent
        weights_path = checkpoint_dir / "weights.pt"
        if not weights_path.is_file():
            raise ConfigError(f"SFT: init_from без weights.pt: {checkpoint_dir}")
        manifest_path = checkpoint_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_sha = manifest.get("weights_sha256")
            if expected_sha and sha256_file(weights_path) != expected_sha:
                raise ConfigError(
                    f"SFT: weights_sha256 init_from не совпал с манифестом {manifest_path}"
                )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ConfigError(f"SFT: init_from не совместим с моделью: {exc}") from exc
    stats = assert_param_budget(spec, model)
    model.to(device)
    model.train()

    encode_kwargs = {
        "seq_len": cfg.seq_len,
        "prompt_budget_tokens": cfg.prompt_budget_tokens,
        "prompt_template": cfg.prompt_template,
        "target_suffix": cfg.target_suffix,
        "think_mix": cfg.think_mix,
    }
    train_examples = [encode_example(row, tokenizer, **encode_kwargs) for row in train_rows]
    val_examples = [encode_example(row, tokenizer, **encode_kwargs) for row in val_rows]

    optimizer = build_optimizer(model, cfg.optimizer)
    out_dir = resolve_path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples_per_step = cfg.micro_batch * cfg.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_examples) / examples_per_step))
    total_steps = min(cfg.max_steps, steps_per_epoch * cfg.epochs)

    loss_curve: list[dict[str, Any]] = []
    val_losses: list[dict[str, Any]] = []
    grad_norms: list[float] = []
    nonfinite_events: list[dict[str, Any]] = []
    steps_skipped_nonfinite = 0
    optimizer_steps = 0
    tokens_seen = 0
    truncated_targets = sum(1 for item in train_examples if item["target_truncated"])
    started = time.time()
    final_checkpoint: Path | None = None
    step = 0

    while step < total_steps:
        epoch = step // steps_per_epoch
        order = list(range(len(train_examples)))
        random.Random(cfg.seed + epoch).shuffle(order)
        offset_in_epoch = (step - epoch * steps_per_epoch) * examples_per_step
        batch_indices = order[offset_in_epoch : offset_in_epoch + examples_per_step]
        if not batch_indices:
            break
        chunks = [
            batch_indices[start : start + cfg.micro_batch]
            for start in range(0, len(batch_indices), cfg.micro_batch)
        ]
        lr = _lr_at(
            step,
            total_steps,
            cfg.optimizer.lr,
            cfg.optimizer.warmup_ratio,
            cfg.optimizer.schedule,
            cfg.optimizer.decay_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0
        tokens_step = 0
        nonfinite_loss = False
        for chunk in chunks:
            batch = collate_batch([train_examples[index] for index in chunk], cfg.pad_token_id)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            if precision == "bfloat16":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(input_ids, attention_mask=attention_mask)
                    loss = masked_ce_loss(
                        logits,
                        labels,
                        z_loss=cfg.loss.z_loss,
                        label_smoothing=cfg.loss.label_smoothing,
                    )
            else:
                logits = model(input_ids, attention_mask=attention_mask)
                loss = masked_ce_loss(
                    logits,
                    labels,
                    z_loss=cfg.loss.z_loss,
                    label_smoothing=cfg.loss.label_smoothing,
                )
            if loss is None:
                continue
            if not bool(torch.isfinite(loss).item()):
                nonfinite_loss = True
                continue
            scaled = loss / max(1, len(chunks))
            scaled.backward()
            accum_loss += float(scaled.detach())
            micro_count += 1
            tokens_step += int(input_ids.numel())

        skipped_this_step = False
        if nonfinite_loss:
            steps_skipped_nonfinite += 1
            skipped_this_step = True
            nonfinite_events.append({"step": step + 1, "kind": "nonfinite_loss"})
            optimizer.zero_grad(set_to_none=True)
        elif micro_count == 0:
            steps_skipped_nonfinite += 1
            skipped_this_step = True
            nonfinite_events.append({"step": step + 1, "kind": "empty_batch"})
            optimizer.zero_grad(set_to_none=True)
        elif not grads_are_finite(model):
            steps_skipped_nonfinite += 1
            skipped_this_step = True
            nonfinite_events.append({"step": step + 1, "kind": "nonfinite_grad"})
            optimizer.zero_grad(set_to_none=True)
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip))
            if not math.isfinite(grad_norm):
                steps_skipped_nonfinite += 1
                skipped_this_step = True
                nonfinite_events.append({"step": step + 1, "kind": "nonfinite_grad_norm"})
                optimizer.zero_grad(set_to_none=True)
            else:
                grad_norms.append(grad_norm)
                optimizer.step()
                optimizer_steps += 1
        step += 1
        tokens_seen += tokens_step
        loss_curve.append(
            {
                "step": step,
                "loss": round(accum_loss, 6) if micro_count else None,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "skipped_nonfinite": skipped_this_step,
            }
        )
        if step % cfg.every_n_steps == 0 or step == total_steps:
            val_loss = _evaluate(
                model,
                val_examples,
                micro_batch=cfg.micro_batch,
                pad_token_id=cfg.pad_token_id,
                device=device,
                precision=precision,
            )
            if val_loss is not None:
                val_losses.append({"step": step, "val_loss": round(val_loss, 6)})
            final_checkpoint = _save_checkpoint(
                out_dir,
                step,
                model,
                model_config_path,
                cfg.keep_last,
                tokenizer_path,
            )

    if final_checkpoint is None:
        raise RuntimeError("SFT: обучение не произвело ни одного чекпойнта")
    elapsed = time.time() - started
    metrics = {
        "actual_params": stats.total,
        "expected_params": spec.expected_params,
        "param_delta_pct": round(stats.delta_pct, 6),
        "steps": step,
        "optimizer_steps": optimizer_steps,
        "steps_skipped_nonfinite": steps_skipped_nonfinite,
        "nonfinite_events": nonfinite_events,
        "epochs": cfg.epochs,
        "tokens_seen": tokens_seen,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "val_source": val_source,
        "target_truncated_examples": truncated_targets,
        "elapsed_sec": round(elapsed, 3),
        "loss_curve": loss_curve,
        "val_loss": val_losses,
        "final_train_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "effective_device": device,
        "effective_precision": precision,
        "grad_norm_p95": (
            round(sorted(grad_norms)[int(round((len(grad_norms) - 1) * 0.95))], 6)
            if grad_norms
            else None
        ),
        "grad_norm_max": round(max(grad_norms), 6) if grad_norms else None,
        "optimizer": cfg.optimizer.name,
        "lr_schedule": cfg.optimizer.schedule,
        "think_mix": cfg.think_mix,
        "seq_len": cfg.seq_len,
        "prompt_budget_tokens": cfg.prompt_budget_tokens,
    }
    weights_sha = sha256_file(final_checkpoint / "weights.pt")
    config_sha = sha256_file(model_config_path)
    tokenizer_sha = sha256_file(tokenizer_path)
    manifest = {
        "artifact_schema_version": "1.0",
        "run_id": cfg.run_id,
        "model_id": spec.model_id,
        "model_class": spec.model_class,
        "build_stack": "pytorch",
        "stage": "sft",
        "base": {
            "track": "continue_pretrain" if cfg.init_from else "scratch",
            "license": cfg.base_license,
            "init_from": cfg.init_from,
        },
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
        "data_manifest_sha256": sha256_file(data_manifest_path),
        "data_files": train_files_meta + val_files_meta,
        "data_mix_id": cfg.mix_id,
        "checkpoint_date": time.strftime("%Y-%m-%d", time.gmtime()),
        "train_config_sha256": sha256_file(config_file),
        "checkpoint": str(final_checkpoint),
        "expected_params": spec.expected_params,
        "actual_params": stats.total,
        "param_delta_pct": round(stats.delta_pct, 6),
        "seed": cfg.seed,
        "build": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
            "precision": precision,
        },
        "metrics": metrics,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (final_checkpoint / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    artifacts_root = out_dir.parent
    version = publish_version(artifacts_root, spec.model_id, final_checkpoint)
    if not version["reused"]:
        set_current(artifacts_root, spec.model_id, version["version"])
    manifest["registry"] = version
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "run_id": cfg.run_id,
        "model_id": spec.model_id,
        "stage": "sft",
        "metrics": metrics,
        "manifest": str(out_dir / "manifest.json"),
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
        "data_manifest_sha256": manifest["data_manifest_sha256"],
        "build_stack": "pytorch",
        "status": "ok",
    }
    (out_dir / "sft_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
