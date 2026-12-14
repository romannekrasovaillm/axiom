#!/usr/bin/env python3
"""SFT skeleton-32m (PyTorch, CUDA 4080) на верифицированных трассах; отбор рецептов на carve-out из train.

  python3 sft.py --recipe thought=on,lr=3e-4 --seed 1337 [--eval-subset 60] [--eval-v1-dev]
Рецепты: thought ∈ {on, off} × lr ∈ {3e-4, 1e-3}; ≥3 сидов. Dev/test симулятора не читаются (только --eval-v1-dev
для контракт-проверки L0 на v1). Улучшение здесь НЕ заявляется: числа — carve-out из train, отбор рецептов.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim" / "v1"))
HERE = Path(__file__).resolve().parent
CKPT = ROOT / "artifacts" / "skeleton-32m-baseline" / "checkpoint-000902"
MAX_SEQ = 1536  # RoPE-кэш расширен с 1024: дообучение на позициях >1024 (решение записано в ADR-016)
PROMPT_BUDGET = MAX_SEQ - 300
TARGET_STOP = "\n\n"


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def fit_prompt(prompt: str, tok, budget: int) -> str:
    """Ужимает только блок нумерованного фрагмента файла (r4), выбрасывая строки из середины; остальное не трогает."""
    if len(tok.encode(prompt).ids) <= budget:
        return prompt
    m = re.search(r"(Файл(?: [^\n]+)? \(нумерация строк\):\n)(.*?)(\n\nФормат ответа)", prompt, flags=re.S)
    if not m:
        return prompt
    lines = m.group(2).splitlines()
    keep = set(range(len(lines)))
    while len(tok.encode(m.group(1) + "\n".join(lines[i] for i in sorted(keep)) + m.group(3)).ids) + len(tok.encode(prompt[: m.start()]).ids) > budget and len(keep) > 2:
        mid = sorted(keep)[len(keep) // 2]
        keep.discard(mid)
    new = "\n".join(lines[i] + ("  …" if i not in keep else "") for i in range(len(lines)) if i in keep)
    return prompt[: m.start()] + m.group(1) + new + m.group(3)


def load_base():
    from slm.config import load_model_config
    from slm.model import build_model
    import yaml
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
        return use_thought
    return (int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % 1000) < THINK_MIX[0] * 1000


def encode_example(tok, row: dict, use_thought: bool):
    prompt = fit_prompt(row["prompt"], tok, PROMPT_BUDGET)
    use_thought = think_for(row, use_thought)
    ptext = f"### User\n{prompt}\n### Assistant\n"
    ttext = (f"<think>{row['thought']}</think>\n" if use_thought else "") + row["target"] + TARGET_STOP
    p_ids = tok.encode(ptext, add_special_tokens=False).ids
    t_ids = tok.encode(ttext, add_special_tokens=False).ids
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return ids[:MAX_SEQ], labels[:MAX_SEQ]


def batches(data, tok, use_thought, bs, seed, shuffle=True):
    idx = list(range(len(data)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for b in range(0, len(idx), bs):
        ex = [encode_example(tok, data[i], use_thought) for i in idx[b:b + bs]]
        L = max(len(x[0]) for x in ex)
        ids = torch.zeros(len(ex), L, dtype=torch.long)
        lab = torch.full((len(ex), L), -100, dtype=torch.long)
        mask = torch.zeros(len(ex), L, dtype=torch.long)
        for k, (a, l) in enumerate(ex):
            ids[k, : len(a)] = torch.tensor(a); lab[k, : len(l)] = torch.tensor(l); mask[k, : len(a)] = 1
        yield ids.cuda(), lab.cuda(), mask.cuda()


def train(model, data, tok, lr, seed, epochs, bs, use_thought=True):
    torch.manual_seed(seed); random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_total = epochs * math.ceil(len(data) / bs)
    warm = max(5, steps_total // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
    model.train()
    losses = []
    for ep in range(epochs):
        for ids, lab, mask in batches(data, tok, use_thought=use_thought, bs=bs, seed=seed * 10 + ep):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, attention_mask=mask)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def generate(model, tok, row: dict, use_thought: bool, max_new: int = 220):
    use_thought = think_for(row, use_thought)
    """Greedy без KV-cache (полный пересчёт; 32M на 4080 — секунды на пример). Стоп — текст кончается на TARGET_STOP."""
    prompt = fit_prompt(row["prompt"], tok, PROMPT_BUDGET)
    ids = tok.encode(f"### User\n{prompt}\n### Assistant\n", add_special_tokens=False).ids[-(MAX_SEQ - max_new - 1):]
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    out, first = [], None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(max_new):
            logits = model(inp)[:, -1].float()
            if first is None:
                first = logits[0].detach().cpu()
            nxt = int(logits.argmax(-1).item())
            out.append(nxt)
            if tok.decode(out).endswith(TARGET_STOP):
                break
            inp = torch.cat([inp, torch.tensor([[nxt]], device="cuda")], dim=1)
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


@torch.no_grad()
def candidate_scores(model, tok, prompt: str, cands: list[str]) -> list[float]:
    ids = tok.encode(f"### User\n{fit_prompt(prompt, tok, PROMPT_BUDGET)}\n### Assistant\n", add_special_tokens=False).ids[-(MAX_SEQ - 32):]
    n = len(ids)
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for c in cands:
            t = tok.encode(c, add_special_tokens=False).ids
            inp = torch.tensor([ids + t[:-1]], device="cuda")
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
        model.load_state_dict(torch.load(HERE / "runs" / f"{a.load}.pt", map_location="cuda"), strict=True); model.eval(); losses = []
    else:
        losses = train(model, data, tok, lr, a.seed, a.epochs, a.bs, use_thought)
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
    print(json.dumps({k: out[k] for k in ("predictor", "train_seconds", "loss_last", "carveout", "carveout_other_think_mode", "calibration") + (("v1_dev_contract_valid",) if a.eval_v1_dev else ())}, ensure_ascii=False)[:1600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
