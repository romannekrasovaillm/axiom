#!/usr/bin/env python3
"""R4: conformal-порог abstain + проверка «калибровка ∩ SFT» (библиотека: Conformal Prediction Under Calibration
Data Leakage, 2612.27189 — калибровочные примеры, увиденные при дообучении, роняют покрытие conformal с 90 % до 59 %).

Split-conformal для бинарного решения «abstain» по score = noul_probability: порог t = квантиль уровня α среди score
abstain-строк dev → на holdout гарантируется (в среднем) покрытие abstain ≥ 1−α; FPR — доля не-abstain строк с score ≥ t.
Сравнивается с текущим θ_noul = 0,25 (выбран по F1 на dev).

  python3 training/conformal_abstain.py --dev training/results/router_calibration.json --holdout training/results/router_calibration_holdout.json \
      --calib-rows training/data/router_calib_v11dev.jsonl training/data/router_holdout_v1test.jsonl --out training/results/conformal_abstain.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SFT_FILES = ["sft_train_clean.jsonl", "abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "abstain_ext_train.jsonl",
             "abstain_ext_train_v2.jsonl", "abstain_hard_replay.jsonl"]


def task_part(prompt: str) -> str:
    """Только текст задачи: каталог инструментов и формат — общий боilerplate всех промптов (даёт ~90 % общих n-грамм)."""
    i = prompt.find("Наблюдение:")
    return prompt[i + len("Наблюдение:"):].strip() if i >= 0 else prompt.strip()


def ngrams(text: str, n: int = 5):
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(len(toks) - n + 1, 0))}


def leak_check(calib_files: list[str]) -> dict:
    sft_ids, sft_grams = set(), set()
    for f in SFT_FILES:
        p = REPO / "training/data" / f
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line); sft_ids.add(r.get("id")); sft_grams |= ngrams(r.get("prompt") or "")
    out = {"sft_files": SFT_FILES, "id_overlap": [], "sets": {}}
    per_file_grams = {}
    for f in SFT_FILES:
        p = REPO / "training/data" / f
        g = set()
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    g |= ngrams(task_part(json.loads(line).get("prompt") or ""))
        per_file_grams[f] = g
    for cf in calib_files:
        p = Path(cf) if Path(cf).is_absolute() else REPO / cf
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for r in rows:
            if r.get("id") in sft_ids:
                out["id_overlap"].append(r["id"])
        stat = {}
        for f, g in per_file_grams.items():
            fr = []
            for r in rows:
                q = ngrams(task_part(r.get("prompt") or ""))
                if q:
                    fr.append(len(q & g) / len(q))
            if fr:
                stat[f] = {"mean_overlap": round(sum(fr) / len(fr), 3), "near_dup_ge_0.5": sum(1 for x in fr if x >= 0.5), "n": len(fr)}
        worst = max(stat.values(), key=lambda v: v["near_dup_ge_0.5"]) if stat else {}
        out["sets"][p.name] = {"n_rows": len(rows), "near_dup_share_ge_0.5": round(worst.get("near_dup_ge_0.5", 0) / max(len(rows), 1), 3),
                               "by_sft_file": stat}
    return out


def conformal(dev: list[dict], hold: list[dict], alphas=(0.1, 0.2, 0.3)) -> dict:
    import statistics
    pos_dev = sorted(r["noul_probability"] for r in dev if r.get("expected_abstain"))
    res = {}
    for a in alphas:
        k = max(1, int((1 - a) * len(pos_dev)))
        t = pos_dev[min(k, len(pos_dev)) - 1]                   # порог: доля abstain-строк dev с score ≥ t ≥ 1−α
        res[f"alpha={a}"] = _eval(t, hold, f"conformal α={a}")
    res["theta=0.25 (F1, текущий)"] = _eval(0.25, hold, "F1")
    return res


def _eval(t: float, rows: list[dict], name: str) -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        pred = r["noul_probability"] >= t; truth = bool(r.get("expected_abstain"))
        tp += int(pred and truth); fp += int(pred and not truth); fn += int((not pred) and truth); tn += int((not pred) and not truth)
    rec = tp / (tp + fn) if tp + fn else 0.0; fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"name": name, "threshold": round(t, 4), "coverage_abstain(recall)": round(rec, 4), "fpr": round(fpr, 4), "tp/fp/fn/tn": [tp, fp, fn, tn]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(REPO / "training/results/router_calibration.json"))
    ap.add_argument("--holdout", default=str(REPO / "training/results/router_calibration_holdout.json"))
    ap.add_argument("--calib-rows", nargs="+", default=[str(REPO / "training/data/router_calib_v11dev.jsonl"), str(REPO / "training/data/router_holdout_v1test.jsonl"),
                                                     str(REPO / "training/data/abstain_eval_ext.jsonl"), str(REPO / "training/data/sft_carveout.jsonl")])
    ap.add_argument("--out", default=str(REPO / "training/results/conformal_abstain.json"))
    a = ap.parse_args()
    dev = json.loads(Path(a.dev).read_text(encoding="utf-8"))["rows"]
    hold = json.loads(Path(a.holdout).read_text(encoding="utf-8"))["rows"]
    out = {"n_dev": len(dev), "n_holdout": len(hold), "abstain_dev": sum(1 for r in dev if r.get("expected_abstain")),
           "abstain_holdout": sum(1 for r in hold if r.get("expected_abstain")), "leak_check": leak_check(a.calib_rows),
           "conformal_dev_fit_holdout_eval": conformal(dev, hold)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, st in out["leak_check"]["sets"].items():
        print(f"{name:30s} n={st['n_rows']:3d} near-dup(≥0.5 5-грамм задачи)={st['near_dup_share_ge_0.5']:.0%}  " + ", ".join(f"{k.split('_')[0]}:{v['near_dup_ge_0.5']}" for k, v in st["by_sft_file"].items() if v["near_dup_ge_0.5"]))
    print("id_overlap:", out["leak_check"]["id_overlap"])
    for k, v in out["conformal_dev_fit_holdout_eval"].items():
        print(f"{k:28s} t={v['threshold']:.4f} coverage={v['coverage_abstain(recall)']:.3f} fpr={v['fpr']:.3f} tp/fp/fn/tn={v['tp/fp/fn/tn']}")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
