#!/usr/bin/env python3
"""Шаг 1: таблица «срез × (правила, модель)» с интервалами и вывод по срезу.

Доли — Wilson 95 % CI (на каждый прогон); разность модель − правила — парный bootstrap по задачам (1000 перевыборок, seed 1337),
для ≥3 сидов: средняя разность и CI по pooled-бутстрапу (перевыборка задач, усреднение по сидам).
Вывод по срезу (допущение — сообщение владельца обрывалось): 
  «модель нужна»    если средняя разность ≥ +5 п.п. и CI не включает 0;
  «правила suffice» если разность ≤ +2 п.п. или CI включает 0;
  «модель вредит»   если задач, где правила верны, а модель нет, больше, чем наоборот (в обоих случаях с CI).
  python3 compare_rules_model.py → training/results/compare_rules_model.json + compare_rules_model.md
"""
from __future__ import annotations

import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "training" / "results"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(max(0.0, (c - h) / d), 3), round(min(1.0, (c + h) / d), 3))


def paired_bootstrap(dm: list[int], dr: list[int], n: int = 1000, seed: int = 1337):
    rnd = random.Random(seed); k = len(dm); diffs = []
    for _ in range(n):
        idx = [rnd.randrange(k) for _ in range(k)]
        diffs.append(sum(dm[i] - dr[i] for i in idx) / k)
    diffs.sort()
    return (round(diffs[int(0.025 * n)], 3), round(diffs[int(0.975 * n) - 1], 3))


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.2f}; {hi:.2f}]"


def _occ(ids):
    """Уникальный ключ (id#occN): в carve-out 12 id общие для двух разных задач."""
    seen = {}
    out = []
    for i in ids:
        seen[i] = seen.get(i, 0) + 1
        out.append(f"{i}#occ{seen[i]}")
    return out


def _rows_by_occ(rows):
    keys = _occ([r["id"] for r in rows])
    return {k: r for k, r in zip(keys, rows)}


def main() -> int:
    rules = _rows_by_occ(json.load(open(R / "rules_carveout.json"))["rows"])
    rules_calib = _rows_by_occ(json.load(open(R / "rules_calib.json"))["rows"])
    tr = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl")] + [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1/tasks/train.jsonl")]
    subtype = {}
    for t in tr:  # сначала v1.1 (с подтипами), v1-задачи не перезаписывают (коллизия id между v1.1 и v1)
        subtype.setdefault(t["id"], ((t.get("subtype") or t["role"]) if t["role"] != "trajectory" else "traj-step"))
    cv_rows = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    ru_rows = json.load(open(R / "rules_carveout.json"))["rows"]
    ru_keys = _occ([r["id"] for r in ru_rows])
    prompt_by_key = dict(zip(ru_keys, [r["prompt"] for r in cv_rows]))
    v11 = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl") if "prompt" in l]
    by_prompt = {t["prompt"]: t.get("subtype") for t in v11 if t.get("prompt")}

    def sub_of(rid):
        if rid.split("/")[0] == "traj" or "#s" in rid:
            return "traj-step"
        p11 = by_prompt.get(prompt_by_key.get(rid, ""))
        if p11:
            if p11 == "paraphrase":
                return "paraphrase_v1.1"
            return p11
        st2 = rules.get(rid, {}).get("subtype")
        if st2 == "paraphrase":
            return "paraphrase_v1"
        if st2 and st2 not in ("r2_call",):
            return st2
        return "abstain_v1" if (prompt_by_key.get(rid) and rules.get(rid, {}).get("raw", "").strip() == "null") else "r2_v1_other"
    A = [json.load(open(R.parent / "runs" / f"thoughton-lr3e-4-s{s}-r2_call+r4_findings+r9_contract-clean.json")) for s in (1337, 2027, 31337)]
    B = [json.load(open(R / f"b_scored_thoughtoff-lr3e-4-s{s}-decide_next_step-clean.json")) for s in (1337, 2027, 31337)]
    model_rows = [_rows_by_occ(run["rows"]) for run in A]
    b_carve = [_rows_by_occ(run["slices"]["dns_carveout"]["rows"]) for run in B]
    b_calib = [_rows_by_occ(run["slices"]["calib"]["rows"]) for run in B]

    def block(ids, rule_map, models, label):
        ids = [i for i in ids if all(i in m for m in models)]
        n = len(ids)
        if n == 0:
            return None
        rk = sum(int(rule_map[i]["ok"]) for i in ids)
        per = [sum(int(m[i]["ok"]) for i in ids) for m in models]
        # парные разности по задачам: усреднение по сидам на каждой задаче
        d_task = [sum(int(m[i]["ok"]) for m in models) / len(models) - int(rule_map[i]["ok"]) for i in ids]
        rnd = random.Random(1337); diffs = []
        for _ in range(1000):
            idx = [rnd.randrange(n) for _ in range(n)]
            diffs.append(sum(d_task[i] for i in idx) / n)
        diffs.sort()
        lo, hi = round(diffs[25], 3), round(diffs[974], 3)
        mean_d = round(sum(d_task) / n, 3)
        harm = sum(1 for i in ids if rule_map[i]["ok"] and all(not m[i]["ok"] for m in models))   # правила верны, модель нет (все сиды)
        gain = sum(1 for i in ids if not rule_map[i]["ok"] and all(m[i]["ok"] for m in models))    # модель верна (все сиды), правила нет
        if mean_d >= 0.05 and lo > 0:
            verdict = "модель нужна"
        elif mean_d <= 0.02 or lo <= 0 <= hi:
            verdict = "правила достаточны (прирост не показан)"
        else:
            verdict = "неоднозначно"
        if harm > gain and mean_d < 0:
            verdict = "модель вредит"
        return {"slice": label, "n": n, "rules": fmt(rk, n), "model_seeds": [fmt(k, n) for k in per],
                "model_mean": round(sum(per) / len(per) / n, 3), "diff_mean_pp": round(mean_d * 100, 1), "diff_ci95_pp": [lo * 100, hi * 100],
                "harm_tasks_rules_ok_model_wrong_all_seeds": harm, "gain_tasks_model_ok_rules_wrong_all_seeds": gain, "verdict": verdict}

    out = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "slices": []}
    for role in ("r2_call", "r4_findings", "r9_contract"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == role], rules, model_rows, f"carve-out/{role}"))
    for st in ("paraphrase_v1.1", "paraphrase_v1", "distractor", "abstain_plain", "abstain_hard", "r2_v1_other", "traj-step"):
        out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) == st], rules, model_rows, f"carve-out/r2/{st}"))
    out["slices"].append(block([i for i in rules if rules[i]["role"] == "r2_call" and sub_of(i) in ("paraphrase_v1.1", "distractor")], rules, model_rows, "carve-out/r2/hard (paraphrase+distractor)"))
    out["slices"].append(block(list(b_carve[0]), {i: rules[i] for i in b_carve[0]}, b_carve, "carve-out/dns (15)"))
    out["slices"].append(block(list(b_calib[0]), rules_calib, b_calib, "calib/dns (48, вне train)"))
    (R / "compare_rules_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    md = ["# Правила (без ML) против моделей: одни срезы, одни verifier'ы", "", f"Обновлено {out['ts']}. Wilson 95 % CI для долей; разность — парный bootstrap по задачам (1000), среднее по 3 сидам.", "",
          "| Срез | n | Правила | Модель (3 сида) | Δ, п.п. [95 % CI] | вред/выгода задач | Вывод |", "|---|---|---|---|---|---|---|"]
    for s in out["slices"]:
        if s:
            md.append(f"| {s['slice']} | {s['n']} | {s['rules']} | {'; '.join(s['model_seeds'])} | {s['diff_mean_pp']:+.1f} [{s['diff_ci95_pp'][0]:+.1f}; {s['diff_ci95_pp'][1]:+.1f}] | {s['harm_tasks_rules_ok_model_wrong_all_seeds']}/{s['gain_tasks_model_ok_rules_wrong_all_seeds']} | {s['verdict']} |")
    (R / "compare_rules_model.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
