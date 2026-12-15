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
    import argparse
    ap = argparse.ArgumentParser(description="слайсы carve-out: прогоны против правил и против базовой группы (по умолчанию 3 базовых сида)")
    ap.add_argument("--runs", default="ax199-sft-s1337,ax199-sft-s2027,ax199-sft-s31337", help="имена прогонов training/runs/<name>-thinkeval.json через запятую")
    ap.add_argument("--baseline", default="ax199-sft-s1337,ax199-sft-s2027,ax199-sft-s31337", help="базовая группа для Δ(new−base); '' — без сравнения")
    ap.add_argument("--out", default="ax199_compare_3seed", help="базовое имя выходов training/results/<out>.json/.md")
    a = ap.parse_args()
    new_names = [x.strip() for x in a.runs.split(",") if x.strip()]
    base_names = [x.strip() for x in a.baseline.split(",") if x.strip()]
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

    load = lambda names: [by_occ(json.load(open(ROOT / f"training/runs/{n}-thinkeval.json"))["rows"]) for n in names]
    models, base = load(new_names), load(base_names)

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
        # Δ(new − base) по задачам, bootstrap по задачам
        if base:
            db = [sum(int(m[i]["ok"]) for m in models) / len(models) - sum(int(m[i]["ok"]) for m in base) / len(base) for i in ids]
            rnd2 = random.Random(7331); d2 = []
            for _ in range(1000):
                idx = [rnd2.randrange(n) for _ in range(n)]
                d2.append(sum(db[j] for j in idx) / n)
            d2.sort()
            nb = [sum(int(m[i]["ok"]) for i in ids) for m in base]  # по задачам на каждую модель базы
            vs_base = {"base_seeds": [fmt(k, n) for k in nb], "base_mean": round(sum(nb) / len(nb) / n, 3),
                       "diff_mean_pp": round(sum(db) / n * 100, 1), "diff_ci95_pp": [round(d2[25] * 100, 1), round(d2[974] * 100, 1)],
                       "harm": sum(1 for i in ids if all(m[i]["ok"] for m in base) and all(not m[i]["ok"] for m in models)),
                       "gain": sum(1 for i in ids if all(not m[i]["ok"] for m in base) and all(m[i]["ok"] for m in models))}
        else:
            vs_base = None
        verdict = ("модель нужна" if mean_d >= 5 and lo > 0 else
                   "правила достаточны (прирост не показан)" if mean_d <= 2 or lo <= 0 <= hi else
                   ("модель вредит" if harm > gain and mean_d < 0 else "неоднозначно"))
        return {"slice": label, "n": n, "rules": fmt(rk, n), "model_seeds": [fmt(k, n) for k in per],
                "model_mean": round(sum(per) / len(per) / n, 3), "diff_mean_pp": mean_d, "diff_ci95_pp": [lo, hi],
                "harm": harm, "gain": gain, "verdict": verdict, "vs_base": vs_base}

    out = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol": "think stripped before verify (как training/sft.py)", "slices": []}
    for role in ("r2_call", "r4_findings", "r9_contract"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == role], f"carve-out/{role}"))
    for st in ("paraphrase_v1.1", "paraphrase_v1", "distractor", "abstain_plain", "abstain_hard", "r2_v1_other", "traj-step", "lint", "registry"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) == st], f"carve-out/r2/{st}"))
    out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) in ("paraphrase_v1.1", "distractor")], "carve-out/r2/hard (paraphrase+distractor)"))
    out["slices"].append(block(list(rules), "carve-out (131, non-dns)"))
    out["slices"] = [s for s in out["slices"] if s]
    out["runs"], out["baseline_runs"] = new_names, base_names
    (R / f"{a.out}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    tag = lambda names: "; ".join(n.replace("ax199-", "") for n in names)
    md = [f"# ax199 (Spark 199M + SFT) против правил" + (f" и против базовой группы" if base else ""), "",
          f"Обновлено {out['ts']}. Протокол: {out['protocol']}.", f"Прогоны: {tag(new_names)}." + (f" База: {tag(base_names)}." if base else ""), "",
          "| Срез | n | Правила | прогоны | Δ к правилам, п.п. [95 % CI] | вред/выгода | Вывод |" + (" база | Δ к базе, п.п. [95 % CI] | вред/выгода к базе |" if base else ""),
          "|---|---|---|---|---|---|---|" + ("---|---|---|" if base else "")]
    for s in out["slices"]:
        row = f"| {s['slice']} | {s['n']} | {s['rules']} | {'; '.join(s['model_seeds'])} | {s['diff_mean_pp']:+.1f} [{s['diff_ci95_pp'][0]:+.1f}; {s['diff_ci95_pp'][1]:+.1f}] | {s['harm']}/{s['gain']} | {s['verdict']} |"
        if base:
            v = s["vs_base"]
            row += f" {'; '.join(v['base_seeds'])} | {v['diff_mean_pp']:+.1f} [{v['diff_ci95_pp'][0]:+.1f}; {v['diff_ci95_pp'][1]:+.1f}] | {v['harm']}/{v['gain']} |"
        md.append(row)
    (R / f"{a.out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
