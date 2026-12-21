#!/usr/bin/env python3
"""Статистика по сидам (библиотека Ариадны: pokee-five-seed-analysis, multi-seed-pretrain-stability).

По 3-сидовому score-JSON (hybrid_router_score.py, несколько --model): для каждого среза и стратегии —
mean, std (n-1), min/max, точки сидов и 95 % CI (t-критерий Стьюдента, df=n-1). Победитель объявляется
только если CI кандидата не пересекается с CI базы (rules-only); иначе — «в пределах разброса сидов».
Метрика стабильности (фиксируется ДО прогона в ADR-026): std(acc model, carve-out) по сидам.

  python3 training/seed_stability.py --score-json training/results/hybrid_router_v2_soup3_3seed.json \
      --out training/results/seed_stability_soup3_3seed.json [--md training/results/seed_stability_soup3_3seed.md]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ci95(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    t = T95.get(len(xs) - 1, 1.96)
    h = t * std(xs) / math.sqrt(len(xs))
    return (round(mean(xs) - h, 4), round(mean(xs) + h, 4))


def stats(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": round(mean(xs), 4), "std": round(std(xs), 4), "min": round(min(xs), 4),
            "max": round(max(xs), 4), "ci95": list(ci95(xs)), "points": [round(x, 4) for x in xs]}


def overlaps(a: tuple[float, float] | list, b: tuple[float, float] | list) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def analyze(d: dict) -> dict:
    seeds = d.get("seeds") or []
    out = {"group": d.get("group"), "seeds": [s.get("seed") for s in seeds], "n_seeds": len(seeds), "slices": {}}
    for sl in (seeds[0].get("slices") if seeds else []):
        key = sl["slice"]
        per: dict[str, dict[str, list[float]]] = {}
        for s in seeds:
            for sli in s.get("slices", []):
                if sli["slice"] != key:
                    continue
                for strat, v in sli["strategies"].items():
                    per.setdefault(strat, {"accuracy": [], "harm": []})
                    per[strat]["accuracy"].append(float(v["accuracy"]))
                    per[strat]["harm"].append(float(v.get("harm") or 0))
        block = {strat: {"accuracy": stats(v["accuracy"]), "harm": stats(v["harm"])} for strat, v in per.items()}
        base = block.get("rules_only") or block.get("rules")
        verdicts = {}
        for strat in block:
            if base and strat != "rules_only":
                a, b = block[strat]["accuracy"]["ci95"], base["accuracy"]["ci95"]
                verdicts[strat] = ("лучше rules (CI не пересекаются)" if (not overlaps(a, b) and block[strat]["accuracy"]["mean"] > base["accuracy"]["mean"])
                                   else "хуже rules (CI не пересекаются)" if (not overlaps(a, b) and block[strat]["accuracy"]["mean"] < base["accuracy"]["mean"])
                                   else "в пределах разброса сидов (CI пересекаются)")
        out["slices"][key] = {"n": sl["n"], "by_strategy": block, "verdict_vs_rules": verdicts}
    return out


def render_md(rep: dict, stab: dict | None) -> str:
    lines = [f"# Стабильность по сидам: {rep['group']} (сиды {rep['seeds']})", "",
             "| срез | стратегия | acc mean ± std | min / max | 95 % CI | вердикт к rules |", "|---|---|---|---|---|---|"]
    for key, s in rep["slices"].items():
        for strat, b in s["by_strategy"].items():
            a = b["accuracy"]
            lines.append(f"| {key} | {strat} | {a['mean']:.4f} ± {a['std']:.4f} | {a['min']:.4f} / {a['max']:.4f} | "
                         f"[{a['ci95'][0]:.4f}; {a['ci95'][1]:.4f}] | {s['verdict_vs_rules'].get(strat, '—')} |")
    if stab:
        lines += ["", f"**Стабильность (ADR-026 AS-1/AS-2):** carve-out model acc std по сидам = {stab['carveout_model_acc_std']:.4f} "
                      f"(порог ≤ {stab['threshold_std']}) → {'OK' if stab['std_ok'] else 'FAIL'}; "
                      f"минимальный acc по сидам = {stab['carveout_model_acc_min']:.4f} (порог ≥ {stab['threshold_min']}) → {'OK' if stab['min_ok'] else 'FAIL'}; "
                      f"abstain-ext min = {stab['abstain_ext_model_acc_min']:.4f} (порог ≥ {stab['threshold_ext']}) → {'OK' if stab['ext_ok'] else 'FAIL'}."]
    return "\n".join(lines) + "\n"


def stability(rep: dict, threshold_std: float = 0.05, threshold_min: float = 0.90, threshold_ext: float = 0.82) -> dict:
    def pts(slice_hint: str, strat: str) -> list[float]:
        for key, s in rep["slices"].items():
            if slice_hint in key and strat in s["by_strategy"]:
                return s["by_strategy"][strat]["accuracy"]["points"]
        return []
    cv, ext = pts("carve", "model_only"), pts("ext", "model_only")
    cv_std = std(cv) if cv else float("nan")
    return {"carveout_model_acc_points": cv, "carveout_model_acc_std": round(cv_std, 4),
            "carveout_model_acc_min": round(min(cv), 4) if cv else None, "abstain_ext_model_acc_points": ext,
            "abstain_ext_model_acc_min": round(min(ext), 4) if ext else None,
            "threshold_std": threshold_std, "threshold_min": threshold_min, "threshold_ext": threshold_ext,
            "std_ok": bool(cv and cv_std <= threshold_std), "min_ok": bool(cv and min(cv) >= threshold_min),
            "ext_ok": bool(ext and min(ext) >= threshold_ext)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-json", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--threshold-std", type=float, default=0.05)
    ap.add_argument("--threshold-min", type=float, default=0.90)
    ap.add_argument("--threshold-ext", type=float, default=0.82)
    a = ap.parse_args()
    d = json.loads(Path(a.score_json).read_text(encoding="utf-8"))
    rep = analyze(d)
    rep["stability"] = stability(rep, a.threshold_std, a.threshold_min, a.threshold_ext)
    out = a.out or str(Path(a.score_json).with_name(Path(a.score_json).stem.replace("hybrid_router_v2_", "seed_stability_") + ".json"))
    md = a.md or str(Path(out).with_suffix(".md"))
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(md).write_text(render_md(rep, rep["stability"]), encoding="utf-8")
    st = rep["stability"]
    print(f"сиды {rep['seeds']}: carve-out model acc {st['carveout_model_acc_points']} std={st['carveout_model_acc_std']} "
          f"min={st['carveout_model_acc_min']} abstain-ext min={st['abstain_ext_model_acc_min']} → std_ok={st['std_ok']} min_ok={st['min_ok']} ext_ok={st['ext_ok']}")
    for key, s in rep["slices"].items():
        print(f"  {key:24s} " + " | ".join(f"{strat}: {b['accuracy']['mean']:.4f}±{b['accuracy']['std']:.4f}" for strat, b in s["by_strategy"].items())
              + f" | {s['verdict_vs_rules'].get('hybrid', '')}")
    print("→", out, md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
