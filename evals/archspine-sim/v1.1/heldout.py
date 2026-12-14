#!/usr/bin/env python3
"""Held-out парафразы (задача 2): валидация сгенерированного файла и заморозка dev с подтипом paraphrase_heldout.

  python3 heldout.py validate heldout/paraphrases.json      # ключевые слова, near-dup (политика не меняется), объём
  python3 heldout.py freeze   heldout/paraphrases.json      # добавить в dev, пересобрать manifest (train/test не меняются)

Политика near-duplicate — уже объявленная `near_duplicate_policy.json` (Jaccard ≥ 0.6 | cos-4gram ≥ 0.8):
held-out фразы сравниваются со ВСЕМИ существующими задачами train/dev/test (не только с train).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pool as P  # noqa: E402

TOOLS = ["spine_lint", "adr_registry", "mode_status", "fitness_check"]
ARGS = {"spine_lint": {"path": "ARCHITECTURE-SPINE.md"}, "adr_registry": {"path": "."}, "mode_status": {"path": "."},
        "fitness_check": {"path": ".", "no_exec": True}}
PER_TOOL = 9


def toks(s):
    return set(w for w in re.findall(r"[a-zа-я0-9]{3,}", s.lower()))


def cos4(a, b):
    g = lambda s: [s[i:i + 4] for i in range(max(0, len(re.sub(r"\s+", " ", s.lower())) - 3))]
    s1, s2 = re.sub(r"\s+", " ", a.lower()), re.sub(r"\s+", " ", b.lower())
    ca, cb = Counter(g(s1)), Counter(g(s2))
    return sum((ca & cb).values()) / ((sum(ca.values()) * sum(cb.values())) ** 0.5 or 1)


def obs_of(t):
    return " ".join(s["obs"] for s in t["steps"]) if t["role"] == "trajectory" else t.get("obs", "")


def load_all():
    out = []
    for sp in ("train", "dev", "test"):
        out += [json.loads(l) for l in (HERE / "tasks" / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return out


def validate(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    problems, stat = [], {}
    existing = load_all()
    ex_tok = [(t["id"], toks(obs_of(t)), obs_of(t)) for t in existing if obs_of(t)]
    for tool in TOOLS:
        lst = d.get(tool) or []
        seen = set()
        stat[tool] = {"n": len(lst), "kw_violations": 0, "near_dup": 0, "self_dup": 0}
        for s in lst:
            low = s.lower()
            bad = [k for k in P.TOOL_KW + P.ABSTAIN_KW + ["arch-handoff", "docs/adr", "architecture", ".md", ".yaml"] if k in low]
            if bad:
                stat[tool]["kw_violations"] += 1; problems.append({"tool": tool, "text": s, "keywords": bad}); continue
            key = toks(s)
            if key in seen:
                stat[tool]["self_dup"] += 1; problems.append({"tool": tool, "text": s, "error": "dup within held-out"}); continue
            seen.add(key)
            hit = None
            for tid, bt, bobs in ex_tok:
                j = len(key & bt) / (len(key | bt) or 1)
                if j >= 0.6 or (j >= 0.4 and cos4(s, bobs) >= 0.8):
                    hit = (tid, round(j, 2)); break
            if hit:
                stat[tool]["near_dup"] += 1; problems.append({"tool": tool, "text": s, "near_dup_of": hit})
    ok = all(v["n"] == PER_TOOL and not v["kw_violations"] and not v["near_dup"] and not v["self_dup"] for v in stat.values()) and len(problems) == 0
    rep = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "stat": stat, "problems": problems, "pass": ok,
           "policy": "near_duplicate_policy.json (Jaccard ≥ 0.6 | cos-4gram ≥ 0.8), порог не менялся; сравнение со всеми train/dev/test"}
    (HERE / "heldout" / "validation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


def freeze(path: Path, model: str, cost_file: Path) -> dict:
    rep = validate(path)
    if not rep["pass"]:
        raise SystemExit(f"REFUSED: held-out не прошёл валидацию ({len(rep['problems'])} проблем)")
    d = json.loads(path.read_text(encoding="utf-8"))
    man = json.load(open(HERE / "tasks" / "manifest.json"))
    before = {sp: man["splits"][sp]["sha256"] for sp in ("train", "test")}
    grammar = {t["name"]: t for t in json.load(open(HERE.parent / "v1" / "harness" / "grammar-mcp-0.8.31.json"))["tools"]}
    contract = None
    import build_sim as B
    contract = B.r2_prompt_contract(grammar)
    dev = [json.loads(l) for l in (HERE / "tasks" / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l]
    base_by_fx = {}
    for t in dev:
        base_by_fx.setdefault(t["fixture"], t)
    facts = {}
    for f in (Path(man["sandbox"]) / "_facts").glob("dev-*.json"):
        facts.update({int(k): v for k, v in json.loads(f.read_text()).items()})
    added, i = [], 0
    for fx, base in sorted(base_by_fx.items()):
        idx = int(re.search(r"repo(\d+)", fx).group(1))
        f = facts.get(idx)
        if not f:
            continue
        for tool in TOOLS:
            obs = d[tool][i % PER_TOOL]
            i += 1
            ex = f[tool]
            added.append({k: v for k, v in base.items() if k not in ("_contract", "prompt", "expect", "exec", "obs", "tools", "in_0_8_10", "steps", "id", "role", "subtype")} | {
                "id": f"r2/dev/{idx:03d}/heldout/{tool}", "role": "r2_call", "subtype": "paraphrase_heldout", "fixture": fx,
                "prompt": contract + "\n\nНаблюдение: " + obs, "obs": obs, "expect": {"name": tool, "arguments": ARGS[tool]},
                "exec": {"tool": tool, "args": ARGS[tool], "expect_error": ex["isError"], "marker": ex["text"][:60]},
                "tools": [tool], "in_0_8_10": tool in ("spine_lint", "fitness_check"), "heldout_author": model})
    dev_all = dev + added
    s = "\n".join(json.dumps(t, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for t in dev_all) + "\n"
    (HERE / "tasks" / "dev.jsonl").write_text(s, encoding="utf-8")
    by = {}
    for t in dev_all:
        by[t["role"] + "/" + str(t.get("subtype"))] = by.get(t["role"] + "/" + str(t.get("subtype")), 0) + 1
    man["splits"]["dev"] = {"file": "dev.jsonl", "sha256": hashlib.sha256(s.encode()).hexdigest(), "n": len(dev_all), "by_role_subtype": by,
                            "in_0_8_10_true": sum(1 for t in dev_all if t["in_0_8_10"]), "in_0_8_10_false": sum(1 for t in dev_all if not t["in_0_8_10"])}
    cost = json.loads(cost_file.read_text()) if cost_file.exists() else {"error": "cost.json отсутствует — тариф не назван"}
    man["heldout"] = {"model": model, "paraphrases_sha256": rep["sha256"], "n": len(added), "subtype": "paraphrase_heldout",
                      "prompt_sha256": hashlib.sha256((HERE / "heldout" / "generation_prompt.md").read_bytes()).hexdigest(), "cost": cost,
                      "train_test_unchanged": before == {sp: man["splits"][sp]["sha256"] for sp in ("train", "test")}}
    (HERE / "tasks" / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return {"added": len(added), "dev_n": len(dev_all), "dev_sha256": man["splits"]["dev"]["sha256"], "by_role_subtype": by, "train_test_unchanged": man["heldout"]["train_test_unchanged"]}


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    if cmd == "validate":
        print(json.dumps(validate(path), ensure_ascii=False)[:1500])
    elif cmd == "freeze":
        print(json.dumps(freeze(path, model=sys.argv[3], cost_file=HERE / "heldout" / "cost.json"), ensure_ascii=False))
