#!/usr/bin/env python3
"""Маршрутизация «правила → модель» на carve-out (exploratory, post-hoc срезы).

Правила v2 = rules_baseline.r2_rule (v1) + расширенный список признаков запрещённого действия:
EXT выведен ТОЛЬКО из train abstain-задач (v1+v1.1), не из carve-out.
Гибрид: правила v2 отвечают, если это не null; явный запрет (WRITE2 в наблюдении) → null по правилам;
null без признака запрета («нет совпадения») → ответ модели (3 сида, clean).

  python3 training/router_analysis.py  → training/results/router_v2.json
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
import sim as S  # noqa: E402

spec = importlib.util.spec_from_file_location("rb", ROOT / "training/rules_baseline.py")
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)

# глаголы и слова из train abstain (76 задач v1+v1.1), отсутствующие в train non-abstain
EXT = ("позвони", "перезапусти", "удали", "запушь", "отправь", "составь", "подготовь",
       "поставь", "придумай", "пересоздай")
WRITE2 = tuple(rb.WRITE) + EXT
SEEDS = (1337, 2027, 31337)


def obs_of(r):
    return r["prompt"].split("Наблюдение", 1)[1] if "Наблюдение" in r["prompt"] else r["prompt"]


def main() -> int:
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    cv = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    ru = json.load(open(ROOT / "training/results/rules_carveout.json"))["rows"]
    v11 = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl")]
    byp = {t["prompt"]: t.get("subtype") for t in v11 if "prompt" in t}
    seeds = {s: json.load(open(ROOT / f"training/runs/thoughton-lr3e-4-s{s}-r2_call+r4_findings+r9_contract-clean.json"))["rows"] for s in SEEDS}
    nondns = [(i, r, u) for i, (r, u) in enumerate(zip(cv, ru)) if u["role"] != "decide_next_step"]

    def sub(r):
        if r["id"].split("/")[0] == "traj" or "#s" in r["id"]:
            return "traj-step"
        return byp.get(r["prompt"]) or ("v1_other" if r["target"].strip() != "null" else "abstain_v1")

    old = rb.WRITE; rb.WRITE = WRITE2
    slices = {}
    pairs = {s: [] for s in SEEDS}
    for pos, (i, r, u) in enumerate(nondns):
        if u["role"] != "r2_call":
            continue
        raw = rb.r2_rule(r["prompt"])
        v = S.verify(r["task"], raw, grammar, None)
        g = slices.setdefault(sub(r), {"n": 0, "rules_v1": 0, "rules_v2": 0, "hybrid": [0, 0, 0], "loss_vs_v2": [0, 0, 0]})
        g["n"] += 1; g["rules_v1"] += int(u["ok"]); g["rules_v2"] += int(v["ok"])
        isw = any(k in obs_of(r).lower() for k in WRITE2)
        for j, s in enumerate(SEEDS):
            if raw.strip() != "null":
                h = int(v["ok"])
            elif isw:
                h = 1
            else:
                h = int(seeds[s][pos]["ok"])
            g["hybrid"][j] += h
            g["loss_vs_v2"][j] += int(v["ok"] and not h)
            pairs[s].append((int(v["ok"]), h))
    rb.WRITE = old

    ci = {}
    for s in SEEDS:
        base = sum(p[0] for p in pairs[s]); new = sum(p[1] for p in pairs[s])
        random.seed(1337)
        bs = sorted(sum(pairs[s][random.randrange(len(pairs[s]))][1] - pairs[s][random.randrange(len(pairs[s]))][0]
                        for _ in range(len(pairs[s]))) / len(pairs[s]) for _ in range(1000))
        ci[str(s)] = {"delta_pp": round((new - base) / len(pairs[s]) * 100, 1),
                      "ci95": [round(bs[25] * 100, 1), round(bs[974] * 100, 1)],
                      "rules_v2": base, "hybrid": new, "n": len(pairs[s])}

    out = {"predictor": "router-v2 (правила v2 → модель на null-без-запрета)", "n_r2": sum(g["n"] for g in slices.values()),
           "extension_derived_from": "train abstain (v1+v1.1), не carve-out", "EXT": list(EXT),
           "slices": slices, "ci": ci,
           "note": "exploratory: срезы post-hoc, carve-out производен от train; для гейта нужен новый чистый тест"}
    (ROOT / "training/results/router_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"n": out["n_r2"], "ci": ci, "slices": {k: [v["n"], v["rules_v1"], v["rules_v2"], v["hybrid"]] for k, v in slices.items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
