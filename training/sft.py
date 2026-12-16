#!/usr/bin/env python3
"""SFT skeleton-32m (PyTorch, CUDA 4080) на верифицированных трассах; отбор рецептов на carve-out из train.

  python3 sft.py --recipe thought=on,lr=3e-4 --seed 1337 [--eval-subset 60] [--eval-v1-dev]
Рецепты: thought ∈ {on, off} × lr ∈ {3e-4, 1e-3}; ≥3 сидов. Dev/test симулятора не читаются (только --eval-v1-dev
для контракт-проверки L0 на v1). Улучшение здесь НЕ заявляется: числа — carve-out из train, отбор рецептов.

Безопасный контур ролевого SFT (finding-48, перенесён из packages/slm/src/slm/sft.py):
  * encode_example: бюджет промпта задан в токенах, маркеры шаблона «### User / ### Assistant»
    сохраняются всегда; блок нумерованного файла (r4) детерминированно ужимается из середины,
    хвост «Формат ответа» не выбрасывается; ответ никогда не отбрасывается целиком (иначе
    labels из одних -100 давали бы NaN CE — инцидент s31337-t5c), флаг target_truncated;
  * masked_ce_loss: CE только по позициям ответа (labels != -100), пустой батч → None;
  * guarded_step (контракт ax_sft.guarded_apply): шаг с не-конечным loss/градиентом
    пропускается целиком — параметры, состояние оптимизатора и планировщика не меняются,
    счётчик steps_skipped_nonfinite пишется в отчёт прогона.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim" / "v1"))
try:  # ConfigError из пакета slm; training/sft.py остаётся импортируемым и без него
    from slm.config import ConfigError
except ImportError:  # pragma: no cover

    class ConfigError(ValueError):
        """Ошибка конфигурации/входа SFT."""


HERE = Path(__file__).resolve().parent
CKPT = ROOT / "artifacts" / "skeleton-32m-baseline" / "checkpoint-000902"
MAX_SEQ = 1536  # RoPE-кэш расширен с 1024: дообучение на позициях >1024 (решение записано в ADR-016)
PROMPT_BUDGET = MAX_SEQ - 300
TARGET_STOP = "\n\n"
TARGET_SUFFIX = TARGET_STOP
PROMPT_TEMPLATE = "### User\n{prompt}\n### Assistant\n"
IGNORE_INDEX = -100
PAD_TOKEN_ID = 0
_FILE_BLOCK = re.compile(
    r"(Файл(?: [^\n]+)? \(нумерация строк\):\n)(.*?)(\n\nФормат ответа)", re.S
)


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Безопасный контур: токенизация, бюджет промпта, маска ответа, NaN-гард
# (stdlib-only функции не требуют torch и тестируются без GPU)
# ---------------------------------------------------------------------------


def _encode_ids(tokenizer, text: str) -> list[int]:
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    return [int(token) for token in encoded.ids]


def shrink_file_block(prompt: str, tokenizer, budget_tokens: int) -> str | None:
    """Ужать блок нумерованного файла (r4), выбросив строки из середины.

    Номера строк напечатаны в самом тексте, поэтому удаление строк не сдвигает
    нумерацию; функция детерминирована и не зависит от обучения. Хвост после
    блока (включая «Формат ответа») сохраняется целиком.
    """
    match = _FILE_BLOCK.search(prompt)
    if match is None:
        return None
    before = prompt[: match.start()]
    header = match.group(1)
    lines = match.group(2).splitlines()
    after = prompt[match.end(2):]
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


def think_selected(row: dict, think_mix: float) -> bool:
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


def _prompt_ids_for(
    prompt: str,
    tokenizer,
    budget_tokens: int,
    prompt_template: str = PROMPT_TEMPLATE,
) -> list[int]:
    """Токены промпта с маркерами шаблона; ужимается только содержимое {prompt}."""
    if prompt_template.count("{prompt}") != 1:
        raise ConfigError("SFT: prompt_template обязан содержать ровно один {prompt}")
    before_tpl, after_tpl = prompt_template.split("{prompt}", 1)
    prefix_ids = _encode_ids(tokenizer, before_tpl)
    suffix_ids = _encode_ids(tokenizer, after_tpl)
    content_budget = budget_tokens - len(prefix_ids) - len(suffix_ids)
    if content_budget < 1:
        raise ConfigError(
            "SFT: prompt_budget_tokens слишком мал для маркеров шаблона "
            f"({len(prefix_ids) + len(suffix_ids)} токенов)"
        )
    content_ids = prompt_ids_within_budget(prompt, tokenizer, content_budget)
    prompt_ids = prefix_ids + content_ids + suffix_ids
    if len(prompt_ids) > budget_tokens or not prompt_ids:
        raise ConfigError("SFT: промпт не уложился в бюджет токенов")
    return prompt_ids


def fit_prompt(prompt: str, tok, budget: int) -> str:
    """Совместимость со старым API: ужатый в бюджет токенов текст промпта."""
    ids = prompt_ids_within_budget(prompt, tok, budget)
    if hasattr(tok, "decode"):
        try:
            return tok.decode(ids, skip_special_tokens=False)
        except TypeError:
            return tok.decode(ids)
    return prompt


def encode_example(
    row: dict,
    tokenizer,
    use_thought: bool | None = None,
    *,
    seq_len: int = MAX_SEQ,
    prompt_budget_tokens: int = PROMPT_BUDGET,
    prompt_template: str = PROMPT_TEMPLATE,
    target_suffix: str = TARGET_SUFFIX,
    think_mix: float | None = None,
) -> dict:
    """Собрать ``ids``/``labels`` одного примера с маской промпта (-100).

    Гарантии: ``len(ids) <= seq_len``; в ``labels`` есть хотя бы один токен ответа
    (ненулевой вклад в CE); маркеры шаблона диалога сохраняются — ужимается только
    содержимое ``{prompt}``; при обрезке ответа выставляется ``target_truncated``.
    ``think_mix=None`` берёт значение из глобального THINK_MIX (рецепт прогона);
    поддерживается и старый порядок аргументов ``encode_example(tok, row, use_thought)``.
    """
    if not isinstance(row, dict) and isinstance(tokenizer, dict):
        row, tokenizer = tokenizer, row
    if prompt_template.count("{prompt}") != 1:
        raise ConfigError("SFT: prompt_template обязан содержать ровно один {prompt}")
    prompt_ids = _prompt_ids_for(row["prompt"], tokenizer, prompt_budget_tokens, prompt_template)
    if think_mix is None:
        if use_thought is not None:
            think_mix = THINK_MIX[0] if THINK_MIX[0] >= 0 else (1.0 if use_thought else 0.0)
        else:
            think_mix = THINK_MIX[0] if THINK_MIX[0] >= 0 else 0.0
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
    # Ответ никогда не должен исчезнуть целиком: labels из одних -100 → пустой CE/NaN (s31337-t5c).
    if not any(label != IGNORE_INDEX for label in labels):
        raise ConfigError("SFT: после обрезки в labels не осталось позиций ответа")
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


def collate_batch(encoded: list[dict], pad_token_id: int = PAD_TOKEN_ID) -> dict:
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
    """CE следующего токена только по позициям ответа (labels != -100).

    Пустой батч (нет ни одной позиции ответа) → None: вызывающий код обязан
    пропустить шаг, а не получать nan из 0/0.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid = shift_labels != IGNORE_INDEX
    if not bool(valid.any().item()):
        return None
    # CE в fp32 (как .float() в исходном training/sft.py): bf16-логиты под autocast не теряют точность
    logits_fp32 = shift_logits.float() if shift_logits.dtype != torch.float32 else shift_logits
    loss = F.cross_entropy(
        logits_fp32,
        shift_labels,
        ignore_index=IGNORE_INDEX,
        label_smoothing=float(label_smoothing),
    )
    if z_loss > 0.0:
        log_z = torch.logsumexp(logits_fp32, dim=-1)
        loss = loss + float(z_loss) * log_z[valid].pow(2).mean().to(loss.dtype)
    return loss


def grads_are_finite(model) -> bool:
    """True, если все существующие градиенты конечны (NaN/inf → шаг пропускается)."""
    import torch

    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return False
    return True


def guarded_step(model, optimizer, scheduler, loss, grad_clip: float = 1.0):
    """Один шаг оптимизатора под NaN-защитой (контракт ax_sft.guarded_apply).

    nonfinite = NOT (isfinite(loss) AND все градиенты конечны) либо nonfinite grad-norm:
    одной проверки loss мало — переполнение в backward даёт КОНЕЧНЫЙ loss и NaN-градиент.
    Если шаг негодный, не меняем НИ параметры, НИ состояние оптимизатора/планировщика:
    optimizer.step()/scheduler.step() не вызываются, градиенты обнуляются.
    Возвращает (stepped, event_kind, grad_norm).
    """
    import torch

    if loss is None:
        optimizer.zero_grad(set_to_none=True)
        return False, "empty_batch", None
    if not bool(torch.isfinite(loss).all().item()):
        optimizer.zero_grad(set_to_none=True)
        return False, "nonfinite_loss", None
    if not grads_are_finite(model):
        optimizer.zero_grad(set_to_none=True)
        return False, "nonfinite_grad", None
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return False, "nonfinite_grad_norm", None
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True, None, grad_norm


# ---------------------------------------------------------------------------
# Модель, батчи, обучение
# ---------------------------------------------------------------------------


def load_base():
    import torch
    import yaml
    from slm.config import load_model_config
    from slm.model import build_model

    raw = yaml.safe_load((CKPT / "config.yaml").read_text(encoding="utf-8"))
    raw.setdefault("stability", {})["qk_norm"] = bool((raw.get("stability") or {}).get("qk_norm", False))
    for k, v in raw.items():  # max_seq_len лежит в блоке model — правим там, где он есть
        if isinstance(v, dict) and "max_seq_len" in v:
            v["max_seq_len"] = MAX_SEQ
    raw.setdefault("model", {})["max_seq_len"] = MAX_SEQ
    derived = Path("/tmp/jev-slm-sft-config.yaml")
    derived.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    spec = load_model_config(derived)
    model = build_model(spec)
    state = torch.load(CKPT / "weights.pt", map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state, strict=False)
    return model.to("cuda"), spec


THINK_MIX = [-1.0]


def think_for(row: dict, use_thought: bool) -> bool:
    if THINK_MIX[0] < 0:
        return think_selected(row, 1.0 if use_thought else 0.0)
    return think_selected(row, THINK_MIX[0])


def batches(data, tok, use_thought, bs, seed, shuffle=True, stats=None, device=None):
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = list(range(len(data)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    think_mix = THINK_MIX[0] if THINK_MIX[0] >= 0 else (1.0 if use_thought else 0.0)
    for b in range(0, len(idx), bs):
        ex = [encode_example(data[i], tok, think_mix=think_mix) for i in idx[b:b + bs]]
        if stats is not None:
            stats["examples"] = stats.get("examples", 0) + len(ex)
            stats["target_truncated"] = stats.get("target_truncated", 0) + sum(
                1 for item in ex if item["target_truncated"]
            )
        batch = collate_batch(ex, PAD_TOKEN_ID)
        yield (
            batch["input_ids"].to(device),
            batch["labels"].to(device),
            batch["attention_mask"].to(device),
        )


def train(model, data, tok, lr, seed, epochs, bs, use_thought=True, grad_clip: float = 1.0):
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_total = epochs * math.ceil(len(data) / bs)
    warm = max(5, steps_total // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm)
        * 0.5
        * (1 + math.cos(math.pi * min(1.0, s / steps_total))),
    )
    model.train()
    device = str(next(model.parameters()).device)
    losses: list[float] = []
    loss_curve: list[dict] = []
    nonfinite_events: list[dict] = []
    grad_norms: list[float] = []
    stats = {"examples": 0, "target_truncated": 0}
    steps_skipped_nonfinite = 0
    optimizer_steps = 0
    step = 0
    for ep in range(epochs):
        for ids, lab, mask in batches(
            data,
            tok,
            use_thought=use_thought,
            bs=bs,
            seed=seed * 10 + ep,
            stats=stats if ep == 0 else None,
            device=device,
        ):
            step += 1
            lr_now = float(opt.param_groups[0]["lr"])
            if device.startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, attention_mask=mask)
            else:
                logits = model(ids, attention_mask=mask)
            loss = masked_ce_loss(logits, lab)
            if loss is not None and bool(torch.isfinite(loss).all().item()):
                loss.backward()
            stepped, event, grad_norm = guarded_step(model, opt, sched, loss, grad_clip=grad_clip)
            if not stepped:
                steps_skipped_nonfinite += 1
                nonfinite_events.append({"step": step, "kind": event})
                loss_curve.append(
                    {
                        "step": step,
                        "loss": None,
                        "lr": lr_now,
                        "skipped_nonfinite": True,
                        "kind": event,
                    }
                )
            else:
                losses.append(float(loss.detach()))
                grad_norms.append(float(grad_norm))
                optimizer_steps += 1
                loss_curve.append(
                    {
                        "step": step,
                        "loss": round(float(loss.detach()), 6),
                        "lr": lr_now,
                        "skipped_nonfinite": False,
                    }
                )
    model.eval()
    return {
        "losses": losses,
        "loss_curve": loss_curve,
        "steps": step,
        "optimizer_steps": optimizer_steps,
        "steps_skipped_nonfinite": steps_skipped_nonfinite,
        "nonfinite_events": nonfinite_events,
        "grad_norms": grad_norms,
        "target_truncated_examples": stats["target_truncated"],
        "train_examples": stats["examples"],
    }


def generate(model, tok, row: dict, use_thought: bool, max_new: int = 220):
    """Greedy без KV-cache (полный пересчёт; 32M на 4080 — секунды на пример). Стоп — текст кончается на TARGET_STOP."""
    import torch

    use_thought = think_for(row, use_thought)
    device = next(model.parameters()).device
    budget = min(PROMPT_BUDGET, MAX_SEQ - max_new - 1)
    if budget <= 0:
        raise ConfigError("SFT: max_new слишком велик для MAX_SEQ")
    ids = _prompt_ids_for(str(row["prompt"]), tok, budget)[-(MAX_SEQ - max_new - 1):]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out, first = [], None
    ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        with ctx:
            for _ in range(max_new):
                logits = model(inp)[:, -1].float()
                if first is None:
                    first = logits[0].detach().cpu()
                nxt = int(logits.argmax(-1).item())
                out.append(nxt)
                if tok.decode(out).endswith(TARGET_STOP):
                    break
                inp = torch.cat([inp, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(out).split(TARGET_STOP)[0].strip(), first


def parse_answer(text: str):
    t = text.strip()
    if t.startswith("<think>"):
        t = t.split("</think>", 1)[1] if "</think>" in t else ""
    return t.strip()


def evaluate(model, tok, rows, use_thought, grammar, limit=0):
    import sim as S
    if limit:
        rnd = random.Random(1337); by = {}
        for r in rows:
            by.setdefault(r["role"], []).append(r)
        per = max(1, limit // len(by)); rows = []
        for v in by.values():
            rnd.shuffle(v); rows += v[:per]
    res = []
    for r in rows:
        text, _ = generate(model, tok, r, use_thought)
        ans = parse_answer(text)
        v = S.verify_dns(r["task"], ans) if r["role"] == "decide_next_step" else S.verify(r["task"], ans, grammar, None)
        res.append({"id": r["id"], "role": r["role"], "ok": v["ok"], "raw": text[:200]})
    by = {}
    for x in res:
        s_ = by.setdefault(x["role"], [0, 0]); s_[0] += int(x["ok"]); s_[1] += 1
    return {"acc": round(sum(x["ok"] for x in res) / len(res), 4), "n": len(res), "by_role": {k: v for k, v in by.items()}, "rows": res}


def candidate_scores(model, tok, prompt: str, cands: list[str]) -> list[float]:
    import torch

    device = next(model.parameters()).device
    budget = min(PROMPT_BUDGET, MAX_SEQ - 32)
    ids = _prompt_ids_for(prompt, tok, budget)
    n = len(ids)
    out = []
    ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        with ctx:
            for c in cands:
                t = _encode_ids(tok, c)
                if n + max(0, len(t) - 1) > MAX_SEQ:
                    raise ConfigError("SFT: кандидат не помещается в MAX_SEQ после промпта")
                inp = torch.tensor([ids + t[:-1]], dtype=torch.long, device=device)
                logp = torch.log_softmax(model(inp)[0].float(), dim=-1)
                out.append(float(sum(logp[n - 1 + i, t[i]].item() for i in range(len(t)))))
    return out


def calibrate_dns(model, tok, carve, what: str) -> dict:
    if what != "dns":
        return None
    calib = [json.loads(l) for l in (HERE / "data" / "dns_calib.jsonl").read_text(encoding="utf-8").splitlines() if l]
    cands = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness", "finish", "null"]
    rows = []
    for x in calib + [c for c in carve if c["role"] == "decide_next_step"]:
        sc = candidate_scores(model, tok, x["prompt"], cands)
        rows.append({"scores": sc, "label": x["task"]["expect"], "set": "calib" if x in calib else "carveout"})
    import math
    def nll(T):
        n = 0.0
        for r in rows:
            if r["set"] != "calib":
                continue
            m = max(r["scores"]); z = sum(math.exp((v - m) / T) for v in r["scores"]); li = cands.index(r["label"]) if r["label"] in cands else None
            n += -(r["scores"][li] - m) / T + math.log(z) if li is not None else 0.0
        return n
    Ts = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    best_T = min(Ts, key=nll)
    def ece(temp):
        bins = {}
        for r in rows:
            if r["set"] != "carveout":
                continue
            sc = [v / temp for v in r["scores"]]; m = max(sc); p = [math.exp(v - m) for v in sc]; z = sum(p); p = [v / z for v in p]
            k = max(range(len(p)), key=lambda i: p[i]); conf = p[k]; ok = cands[k] == r["label"]
            bins.setdefault(min(9, int(conf * 10)), []).append((conf, ok))
        return round(sum(len(v) * abs(sum(c for c, _ in v) / len(v) - sum(o for _, o in v) / len(v)) for v in bins.values()) / sum(len(v) for v in bins.values()), 4)
    acc = sum(1 for r in rows if r["set"] == "carveout" and cands[max(range(len(r["scores"])), key=lambda i: r["scores"][i])] == r["label"])
    n_car = sum(1 for r in rows if r["set"] == "carveout")
    return {"T_best": best_T, "ece_T1": ece(1.0), "ece_Tbest": ece(best_T), "acc_carveout_scored": [acc, n_car], "n_calib": len(calib), "candidates": len(cands),
            "note": "кандидаты оцениваются суммой logprob меток; ECE на carve-out dns; калибровка на 48 отдельных рендерах"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="thought=on,lr=3e-4")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval-subset", type=int, default=48)
    ap.add_argument("--eval-full", action="store_true")
    ap.add_argument("--eval-v1-dev", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--data", default="sft_train.jsonl")
    ap.add_argument("--clean", action="store_true", help="чистые наборы (clean_split.py): без утечки в carve-out, дубли ≤2")
    ap.add_argument("--roles", default="", help="фильтр ролей через запятую (например r2_call,r4_findings,r9_contract)")
    ap.add_argument("--extra", default="", help="доп. файлы данных через запятую (в training/data)")
    ap.add_argument("--think-mix", type=float, default=-1.0, help="доля примеров с мыслью 0..1 (детерминированно по id); -1 — как рецепт")
    ap.add_argument("--calib", default="", help="dns: калибровка температуры на data/dns_calib.jsonl")
    ap.add_argument("--eval-think", default="recipe", help="recipe|both")
    ap.add_argument("--load", default="", help="имя прогона: загрузить runs/<name>.pt вместо обучения")
    ap.add_argument("--aug", action="store_true", help="добавить верифицированную аугментацию train (sft_train_aug.jsonl)")
    a = ap.parse_args()
    rec = dict(kv.split("=") for kv in a.recipe.split(","))
    use_thought = rec["thought"] == "on"
    lr = float(rec["lr"])
    from slm.tokenizer import load_tokenizer
    tok = load_tokenizer(CKPT / "tokenizer" / "tokenizer.json")
    t0 = time.perf_counter()
    model, spec = load_base()
    data = [json.loads(l) for l in (HERE / "data" / a.data).read_text(encoding="utf-8").splitlines() if l]
    if a.aug:
        data += [json.loads(l) for l in (HERE / "data" / "sft_train_aug.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if a.clean:
        data = [x for x in data if x["role"] != "decide_next_step"] if not a.roles or "decide_next_step" not in a.roles else data
        data = [json.loads(l) for l in (HERE / "data" / "sft_train_clean.jsonl").read_text(encoding="utf-8").splitlines() if l]
        if "decide_next_step" in (a.roles or "decide_next_step"):
            data = [json.loads(l) for l in (HERE / "data" / "dns_train_clean.jsonl").read_text(encoding="utf-8").splitlines() if l]
    for extra in [x for x in a.extra.split(",") if x]:
        data += [json.loads(l) for l in (HERE / "data" / extra).read_text(encoding="utf-8").splitlines() if l]
    THINK_MIX[0] = a.think_mix
    random.Random(1337).shuffle(data)
    carve = [json.loads(l) for l in (HERE / "data" / "sft_carveout.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if a.roles:
        roles = set(a.roles.split(","))
        data = [x for x in data if x["role"] in roles]
        carve = [x for x in carve if x["role"] in roles]
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    load_s = round(time.perf_counter() - t0, 1)
    # baseline (до SFT) на carve-out — только для seed 1337 (один раз)
    base_eval = None
    if a.seed == 1337 and a.recipe == "thought=on,lr=3e-4" and not a.load and not a.aug:
        base_eval = evaluate(model, tok, carve, use_thought, grammar, limit=0 if a.eval_full else a.eval_subset)
    t1 = time.perf_counter()
    if a.load:
        import torch
        model.load_state_dict(torch.load(HERE / "runs" / f"{a.load}.pt", map_location="cuda"), strict=True); model.eval()
        tr = {
            "losses": [], "loss_curve": [], "steps": 0, "optimizer_steps": 0,
            "steps_skipped_nonfinite": 0, "nonfinite_events": [],
            "target_truncated_examples": 0, "train_examples": 0,
        }
    else:
        tr = train(model, data, tok, lr, a.seed, a.epochs, a.bs, use_thought)
    losses = tr["losses"]
    train_s = round(time.perf_counter() - t1, 1)
    THINK_MIX[0] = -1.0  # на оценке режим мысли задаётся явно
    ev = evaluate(model, tok, carve, use_thought, grammar, limit=0 if a.eval_full else a.eval_subset)
    ev_other = evaluate(model, tok, carve, not use_thought, grammar, limit=0 if a.eval_full else a.eval_subset) if a.eval_think == "both" else None
    calib = calibrate_dns(model, tok, carve, a.calib) if a.calib else None
    name = f"{a.recipe.replace('=', '').replace(',', '-')}-s{a.seed}" + ("-aug" if a.aug else "") + (f"-{a.roles.replace(',', '+')}" if a.roles else "") + ("-clean" if a.clean else "")
    if a.aug:
        out_aug_sha = hashlib.sha256((HERE / "data" / "sft_train_aug.jsonl").read_bytes()).hexdigest()
    out = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "predictor": f"jev-slm-32m-sft/{name}", "recipe": a.recipe, "seed": a.seed,
           "epochs": a.epochs, "bs": a.bs, "max_seq": MAX_SEQ, "n_train": len(data), "train_seconds": train_s, "load_seconds": load_s,
           "loss_first": round(losses[0], 4) if losses else None, "loss_last": round(sum(losses[-10:]) / 10, 4) if losses else None, "loaded_from": a.load or None,
           "steps": tr["steps"], "optimizer_steps": tr["optimizer_steps"],
           "steps_skipped_nonfinite": tr["steps_skipped_nonfinite"], "nonfinite_events": tr["nonfinite_events"],
           "target_truncated_examples": tr["target_truncated_examples"],
           "data_file": a.data + ("+sft_train_aug.jsonl" if a.aug else ""), "data_sha256": hashlib.sha256((HERE / "data" / a.data).read_bytes()).hexdigest(),
           "aug_sha256": (hashlib.sha256((HERE / "data" / "sft_train_aug.jsonl").read_bytes()).hexdigest() if a.aug else None), "n_train_total": len(data),
           "carveout_sha256": hashlib.sha256((HERE / "data" / "sft_carveout.jsonl").read_bytes()).hexdigest(),
           "split": "train-carveout (20 % train, seed 1337); НЕ dev/test", "level": "L1 (sim.verify, без харнесса)",
           "carveout": {k: v for k, v in ev.items() if k != "rows"}, "carveout_other_think_mode": ({k: v for k, v in ev_other.items() if k != "rows"} if ev_other else None),
           "think_mix": a.think_mix, "calibration": calib, "clean": a.clean, "manifest_clean_sha256": (hashlib.sha256((HERE / "data" / "manifest_clean.json").read_bytes()).hexdigest() if a.clean else None), "baseline_carveout": ({k: v for k, v in base_eval.items() if k != "rows"} if base_eval else None)}
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{name}.json").write_text(json.dumps(dict(out, rows=ev["rows"], base_rows=(base_eval or {}).get("rows")), ensure_ascii=False, indent=1))
    if a.save:
        import torch
        torch.save(model.state_dict(), runs / f"{name}.pt")
    if a.eval_v1_dev:
        v1 = [json.loads(l) for l in (ROOT / "evals/archspine-sim/v1/tasks/dev.jsonl").read_text(encoding="utf-8").splitlines() if l]
        import sim as S
        from pathlib import Path as _P
        sys.path.insert(0, str(ROOT / "evals/archspine-sim/adapters"))
        from jev_slm_contract import contract_valid
        valid = 0
        for t in v1:
            text, _ = generate(model, tok, {"prompt": t["prompt"], "thought": "", "target": ""}, use_thought, max_new=140)
            ok, _ = contract_valid(t["role"], parse_answer(text)); valid += int(ok)
        out["v1_dev_contract_valid"] = {"valid": valid, "n": len(v1), "level": "L0-contract"}
    with open(ROOT / "evals/archspine-sim/v1.1/registry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps({k: out[k] for k in ("predictor", "train_seconds", "loss_last", "steps", "optimizer_steps", "steps_skipped_nonfinite", "carveout", "carveout_other_think_mode", "calibration") + (("v1_dev_contract_valid",) if a.eval_v1_dev else ())}, ensure_ascii=False)[:1600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
