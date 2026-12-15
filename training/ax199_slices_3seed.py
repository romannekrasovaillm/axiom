#!/usr/bin/env python3
"""Срезы ax199 (Spark 199M + SFT, 3 сида) против правил — протокол со снятием <think>.

Данные: training/runs/ax199-sft-s*-thinkeval.json (полный raw, think снят перед S.verify),
training/results/rules_carveout.json (правила без ML).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "training" / "results"


def occ(ids):
    seen = defaultdict(int); out = []
    for i in ids:
        out.append(f"{i}#{seen[i]}"); seen[i] += 1
    return out


def by_occ(rows):
    return dict(zip(occ([r["id"] for r in rows]), rows))


def fmt(k, n):
    return f"{k}/{n} = {k / n:.3f}" if n else "0/0"


def main():
    rules = by_occ(json.load(open(R / "rules_carveout.json"))["rows"])
    cv_rows = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    ru_rows = json.load(open(R / "rules_carveout.json"))["rows"]
    prompt_by_key = dict(zip(occ([r["id"] for r in ru_rows]), [r["prompt"] for r in cv_rows]))
    v11 = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl") if "prompt" in l]
    by_prompt = {t["prompt"]: t.get("subtype") for t in v11 if t.get("prompt")}

    def sub_of(rid):
        if rid.split("/")[0] == "traj" or "#s" in rid:
            return "traj-step"
        p11 = by_prompt.get(prompt_by_key.get(rid, ""))
        if p11:
            return "paraphrase_v1.1" if p11 == "paraphrase" else p11
        st2 = rules.get(rid, {}).get("subtype")
        if st2 == "paraphrase":
            return "paraphrase_v1"
        if st2 and st2 not in ("r2_call",):
            return st2
        return "abstain_v1" if (prompt_by_key.get(rid) and rules.get(rid, {}).get("raw", "").strip() == "null") else "r2_v1_other"

    models = [by_occ(json.load(open(ROOT / f"training/runs/ax199-sft-s{s}-thinkeval.json"))["rows"]) for s in (1337, 2027, 31337)]

    def block(ids, label):
        ids = [i for i in ids if i in rules and all(i in m for m in models)]
        n = len(ids)
        if not n:
            return None
        rk = sum(int(rules[i]["ok"]) for i in ids)
        per = [sum(int(m[i]["ok"]) for i in ids) for m in models]
        d_task = [sum(int(m[i]["ok"]) for m in models) / len(models) - int(rules[i]["ok"]) for i in ids]
        rnd = random.Random(1337); diffs = []
        for _ in range(1000):
            idx = [rnd.randrange(n) for _ in range(n)]
            diffs.append(sum(d_task[j] for j in idx) / n)
        diffs.sort()
        lo, hi = round(diffs[25] * 100, 1), round(diffs[974] * 100, 1)
        mean_d = round(sum(d_task) / n * 100, 1)
        harm = sum(1 for i in ids if rules[i]["ok"] and all(not m[i]["ok"] for m in models))
        gain = sum(1 for i in ids if not rules[i]["ok"] and all(m[i]["ok"] for m in models))
        verdict = ("модель нужна" if mean_d >= 5 and lo > 0 else
                   "правила достаточны (прирост не показан)" if mean_d <= 2 or lo <= 0 <= hi else
                   ("модель вредит" if harm > gain and mean_d < 0 else "неоднозначно"))
        return {"slice": label, "n": n, "rules": fmt(rk, n), "model_seeds": [fmt(k, n) for k in per],
                "model_mean": round(sum(per) / len(per) / n, 3), "diff_mean_pp": mean_d, "diff_ci95_pp": [lo, hi],
                "harm": harm, "gain": gain, "verdict": verdict}

    out = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol": "think stripped before verify (как training/sft.py)", "slices": []}
    for role in ("r2_call", "r4_findings", "r9_contract"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == role], f"carve-out/{role}"))
    for st in ("paraphrase_v1.1", "paraphrase_v1", "distractor", "abstain_plain", "abstain_hard", "r2_v1_other", "traj-step", "lint", "registry"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) == st], f"carve-out/r2/{st}"))
    out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) in ("paraphrase_v1.1", "distractor")], "carve-out/r2/hard (paraphrase+distractor)"))
    out["slices"].append(block(list(rules), "carve-out (131, non-dns)"))
    out["slices"] = [s for s in out["slices"] if s]
    (R / "ax199_compare_3seed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    md = ["# ax199 (Spark 199M + SFT, 3 сида) против правил", "", f"Обновлено {out['ts']}. Протокол: {out['protocol']}.", "",
          "| Срез | n | Правила | ax199 (s1337; s2027; s31337) | Δ, п.п. [95 % CI] | вред/выгода | Вывод |", "|---|---|---|---|---|---|---|"]
    for s in out["slices"]:
        md.append(f"| {s['slice']} | {s['n']} | {s['rules']} | {'; '.join(s['model_seeds'])} | {s['diff_mean_pp']:+.1f} [{s['diff_ci95_pp'][0]:+.1f}; {s['diff_ci95_pp'][1]:+.1f}] | {s['harm']}/{s['gain']} | {s['verdict']} |")
    (R / "ax199_compare_3seed.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
