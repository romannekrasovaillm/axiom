#!/usr/bin/env python3
"""Сводка репликации TUNE-5c на 3 сидах против парных контролей (cosine без abstain-данных).

Читает:
  training/results/ax199_abstain_s<seed>-t5c.json   (или -t5cv1.json) — рецепт TUNE-5c;
  training/results/ax199_sft1463c_s<seed>.json       — парный контроль того же сида;
  training/runs/<run>-thinkeval.json                 — сырые ответы по задачам (для парного
                                                        bootstrap по задачам).

Предрегистрированные пороги и правило вердикта — ADR-019
(docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md):
  * строки 112-116  — исходные GO / TUNE / STOP-критерии (abstain, hard, traj, tool-call, carve-out;
                      TUNE при abstain 9-13/18; STOP при abstain <= 8/18);
  * строка 129      — добавленные гарды r4 >= 8/16 и r9 >= 14/15;
  * строки 201-202  — префилл-критерии GO (abstain >= 14, hard >= 31, traj >= 16, tool-call >= 64,
                      r4 >= 8, r9 >= 14, carve-out >= 92/131);
  * строки 211-215  — решение по TUNE-5c: гарды не подгонять, репликация на 3 сидах с парными
                      контролями, вердикт по средним трёх сидов против трёх контролей.
Пороги в коде зафиксированы константами (GUARD_SPECS) и не подстраиваются под результат.

Вердикт (decide_verdict):
  * STOP — среднее abstain по полным парам <= 8/18 (ADR-019:116);
  * GO   — все 7 гардов пройдены средним рецепта (ADR-019:201-202 + :129);
  * TUNE — не GO и abstain > 8/18 (одна повторная итерация, ADR-019:115);
  * NOT READY — если доступны не все 3 пары «рецепт ↔ контроль» (полный вердикт не выносится,
    печатается предварительный по доступным полным парам).

Парный bootstrap: для каждого среза считаются попарные разности рецепт−контроль по одной и той
же задаче (усреднённые по парам сидов), затем 95% перцентильный CI пересэмплированием задач с
возвращением (детерминированный random.Random(seed), по умолчанию seed=1337, B=10000).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADR_FILE = "docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md"

# --- канонические имена срезов в training/results/ax199_*.json ---
R2_CALL = "carve-out/r2_call"
R4 = "carve-out/r4_findings"
R9 = "carve-out/r9_contract"
PARAPHRASE_V11 = "carve-out/r2/paraphrase_v1.1"
PARAPHRASE_V1 = "carve-out/r2/paraphrase_v1"
DISTRACTOR = "carve-out/r2/distractor"
ABSTAIN_PLAIN = "carve-out/r2/abstain_plain"
ABSTAIN_HARD = "carve-out/r2/abstain_hard"
R2_OTHER = "carve-out/r2/r2_v1_other"
TRAJ = "carve-out/r2/traj-step"
HARD = "carve-out/r2/hard (paraphrase+distractor)"
CARVEOUT = "carve-out (131, non-dns)"

# Производные метрики, которых нет в JSON срезов как отдельных строк.
DERIVED_ABSTAIN = "carve-out/r2/abstain (plain+hard)"
DERIVED_TOOL_CALL = "carve-out/r2/tool-call (derived)"

SLICE_ORDER = [
    R2_CALL, R4, R9, PARAPHRASE_V11, PARAPHRASE_V1, DISTRACTOR,
    ABSTAIN_PLAIN, ABSTAIN_HARD, R2_OTHER, TRAJ, HARD, CARVEOUT,
    DERIVED_ABSTAIN, DERIVED_TOOL_CALL,
]

DEFAULT_SEEDS = (1337, 2027, 31337)
RECIPE_TEMPLATES = (
    "ax199_abstain_s{seed}-t5c.json",
    "ax199_abstain_s{seed}-t5cv1.json",
)
CONTROL_TEMPLATE = "ax199_sft1463c_s{seed}.json"

# Предрегистрированные гарды. n — знаменатель среза, threshold — порог ADR-019 на числе
# верных задач (среднее по сидам), adr — строки-источники.
GUARD_SPECS = [
    {"key": "abstain", "label": "abstain", "metric": DERIVED_ABSTAIN, "threshold": 14, "n": 18,
     "adr": f"{ADR_FILE}:112-113,201"},
    {"key": "hard", "label": "hard (paraphrase_v1.1+distractor)", "metric": HARD,
     "threshold": 31, "n": 33, "adr": f"{ADR_FILE}:113,201"},
    {"key": "traj", "label": "traj-step", "metric": TRAJ, "threshold": 16, "n": 18,
     "adr": f"{ADR_FILE}:113,201"},
    {"key": "tool_call", "label": "r2 tool-call (r2_call−abstain)", "metric": DERIVED_TOOL_CALL,
     "threshold": 64, "n": 82, "adr": f"{ADR_FILE}:113,201"},
    {"key": "r4", "label": "r4_findings", "metric": R4, "threshold": 8, "n": 16,
     "adr": f"{ADR_FILE}:129,201"},
    {"key": "r9", "label": "r9_contract", "metric": R9, "threshold": 14, "n": 15,
     "adr": f"{ADR_FILE}:129,201"},
    {"key": "carve_out", "label": "carve-out", "metric": CARVEOUT, "threshold": 92, "n": 131,
     "adr": f"{ADR_FILE}:201-202"},
]
GUARD_BY_KEY = {g["key"]: g for g in GUARD_SPECS}
STOP_ABSTAIN_MAX = 8  # ADR-019:116: abstain <= 8/18 -> STOP


# --------------------------------------------------------------------------- утилиты

def occ(ids):
    """Уникальные ключи с суффиксом #0/#1 для повторяющихся id (как в ax199_slices_3seed.py)."""
    seen = defaultdict(int)
    out = []
    for i in ids:
        out.append(f"{i}#{seen[i]}")
        seen[i] += 1
    return out


def parse_model_counts(slice_rec):
    """(ok, n) из записи среза: model_seeds=['87/100 = 0.870'] -> (87.0, 100)."""
    vals = []
    for s in slice_rec.get("model_seeds") or []:
        m = re.match(r"\s*(\d+)\s*/\s*(\d+)", str(s))
        if m:
            vals.append((int(m.group(1)), int(m.group(2))))
    if vals:
        return sum(v[0] for v in vals) / len(vals), vals[0][1]
    n = int(slice_rec.get("n", 0))
    return float(slice_rec.get("model_mean", 0.0)) * n, n


def metric_counts_for_result(result):
    """Словарь metric -> {'ok': <среднее число верных>, 'n': знаменатель} из JSON результата."""
    slices = {s["slice"]: s for s in result.get("slices", [])}
    out = {}
    for name, rec in slices.items():
        ok, n = parse_model_counts(rec)
        out[name] = {"ok": ok, "n": n}
    ab = combine_metrics(out, [ABSTAIN_PLAIN, ABSTAIN_HARD])
    if ab is not None:
        out[DERIVED_ABSTAIN] = {"ok": ab[0], "n": ab[1]}
    r2 = out.get(R2_CALL)
    if r2 is not None and ab is not None:
        out[DERIVED_TOOL_CALL] = {"ok": r2["ok"] - ab[0], "n": r2["n"] - ab[1]}
    return out


def combine_metrics(metrics, names):
    ok = 0.0
    n = 0
    for name in names:
        rec = metrics.get(name)
        if rec is None:
            return None
        ok += rec["ok"]
        n += rec["n"]
    return ok, n


def extract_guard_counts(metrics):
    """guard_key -> среднее число верных (или None)."""
    out = {}
    for g in GUARD_SPECS:
        rec = metrics.get(g["metric"])
        out[g["key"]] = None if rec is None else rec["ok"]
    return out


# --------------------------------------------------------------------------- bootstrap

def paired_task_deltas(recipe_maps, control_maps):
    """Попарные разности рецепт−контроль по задачам, усреднённые по парам сидов.

    recipe_maps/control_maps — списки словарей task_key -> 0/1 (по одной на пару сидов).
    """
    if not recipe_maps or len(recipe_maps) != len(control_maps):
        return {}
    keys = set(recipe_maps[0]) & set(control_maps[0])
    for r, c in zip(recipe_maps[1:], control_maps[1:]):
        keys &= set(r) & set(c)
    k = len(recipe_maps)
    return {
        key: sum(r[key] - c[key] for r, c in zip(recipe_maps, control_maps)) / k
        for key in sorted(keys)
    }


def _quantile(sorted_vals, q):
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_mean_ci(values, n_boot=10000, seed=1337, alpha=0.05):
    """Детерминированный перцентильный bootstrap среднего (в единицах values).

    values сортируется заранее, поэтому результат не зависит от порядка входа;
    ГПСЧ — локальный random.Random(seed), глобальное состояние не затрагивается.
    """
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    n = len(vals)
    rng = random.Random(seed)
    means = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return {
        "mean": mean,
        "ci_lo": _quantile(means, alpha / 2.0),
        "ci_hi": _quantile(means, 1.0 - alpha / 2.0),
        "n": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": alpha,
    }


# --------------------------------------------------------------------------- вердикт

def evaluate_guards(guard_means):
    """Возвращает (passed_keys, failed_keys) по предрегистрированным порогам."""
    passed, failed = [], []
    for g in GUARD_SPECS:
        v = guard_means.get(g["key"])
        if v is None or v + 1e-9 < g["threshold"]:
            failed.append(g["key"])
        else:
            passed.append(g["key"])
    return passed, failed


def decide_verdict(guard_means, complete=True):
    """Вердикт по ADR-019:112-116,129,201-202; complete=False -> NOT READY.

    guard_means — средние по полным парам числа верных задач на сид (в единицах задач среза).
    """
    passed, failed = evaluate_guards(guard_means)
    abstain = guard_means.get("abstain")
    if abstain is None:
        provisional = "NOT READY"
    elif abstain <= STOP_ABSTAIN_MAX + 1e-9:
        provisional = "STOP"
    elif not failed:
        provisional = "GO"
    else:
        provisional = "TUNE"
    verdict = provisional if complete else "NOT READY"
    return {
        "verdict": verdict,
        "provisional": provisional,
        "complete": bool(complete),
        "passed_guards": passed,
        "failed_guards": failed,
        "abstain_mean": abstain,
        "thresholds_adr": {
            "go": f"{ADR_FILE}:112-113,129,201-202",
            "tune": f"{ADR_FILE}:115",
            "stop": f"{ADR_FILE}:116",
            "replication": f"{ADR_FILE}:211-215",
        },
    }


# --------------------------------------------------------------------------- загрузка

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_recipe(results_dir, seed):
    """Ищет файл рецепта сида: сначала точные имена, затем glob ax199_abstain_s<seed>-t5c*.json."""
    results_dir = Path(results_dir)
    for tmpl in RECIPE_TEMPLATES:
        p = results_dir / tmpl.format(seed=seed)
        if p.exists():
            return p
    matches = sorted(results_dir.glob(f"ax199_abstain_s{seed}-t5c*.json"))
    return matches[0] if matches else None


def find_control(results_dir, seed):
    p = Path(results_dir) / CONTROL_TEMPLATE.format(seed=seed)
    return p if p.exists() else None


def load_raw_map(run_names, runs_dir):
    """task_key -> 0/1 (среднее, если в runs несколько прогонов) из <run>-thinkeval.json."""
    runs_dir = Path(runs_dir)
    maps = []
    for name in run_names or []:
        p = runs_dir / f"{name}-thinkeval.json"
        if not p.exists():
            continue
        rows = load_json(p).get("rows", [])
        keys = occ([r["id"] for r in rows])
        maps.append({k: float(bool(r.get("ok"))) for k, r in zip(keys, rows)})
    if not maps:
        return None
    if len(maps) == 1:
        return maps[0]
    keys = set(maps[0])
    for m in maps[1:]:
        keys &= set(m)
    return {k: sum(m[k] for m in maps) / len(maps) for k in sorted(keys)}


def build_slice_task_index(root):
    """slice -> список task_key (повторяет таксономию training/ax199_slices_3seed.py)."""
    root = Path(root)
    r_dir = root / "training" / "results"
    ru_rows = load_json(r_dir / "rules_carveout.json")["rows"]
    rules = dict(zip(occ([r["id"] for r in ru_rows]), ru_rows))
    cv_rows = [json.loads(line) for line in
               (root / "training" / "data" / "sft_carveout.jsonl").open(encoding="utf-8")
               if line.strip()]
    prompt_by_key = dict(zip(occ([r["id"] for r in ru_rows]), [r["prompt"] for r in cv_rows]))
    v11_path = root / "evals" / "archspine-sim" / "v1.1" / "tasks" / "train.jsonl"
    by_prompt = {}
    if v11_path.exists():
        for line in v11_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("prompt"):
                by_prompt[t["prompt"]] = t.get("subtype")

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
        return "abstain_v1" if (prompt_by_key.get(rid)
                                and rules.get(rid, {}).get("raw", "").strip() == "null") else "r2_v1_other"

    idx = defaultdict(list)
    for role, name in (("r2_call", R2_CALL), ("r4_findings", R4), ("r9_contract", R9)):
        idx[name] = [i for i, r in rules.items() if r.get("role") == role]
    for st in ("paraphrase_v1.1", "paraphrase_v1", "distractor", "abstain_plain",
               "abstain_hard", "r2_v1_other", "traj-step", "lint", "registry"):
        idx[f"carve-out/r2/{st}"] = [i for i in idx[R2_CALL] if sub_of(i) == st]
    idx[HARD] = [i for i in idx[R2_CALL] if sub_of(i) in ("paraphrase_v1.1", "distractor")]
    idx[CARVEOUT] = list(rules.keys())
    idx[DERIVED_ABSTAIN] = idx[ABSTAIN_PLAIN] + idx[ABSTAIN_HARD]
    abstain_set = set(idx[DERIVED_ABSTAIN])
    idx[DERIVED_TOOL_CALL] = [i for i in idx[R2_CALL] if i not in abstain_set]
    return dict(idx)


def metric_task_keys(slice_index, metric_name):
    if not slice_index:
        return []
    return list(slice_index.get(metric_name, []))


# --------------------------------------------------------------------------- сводка

def _mean_over(records, metric_name):
    """Среднее ok по списку metrics-словарей и число использованных сидов/знаменатель."""
    vals, ns = [], []
    for m in records:
        rec = m.get(metric_name) if m else None
        if rec is not None:
            vals.append(rec["ok"])
            ns.append(rec["n"])
    if not vals:
        return None, None, 0
    return sum(vals) / len(vals), ns[0], len(vals)


def summarize(results_dir, runs_dir, seeds=DEFAULT_SEEDS, n_boot=10000,
              bootstrap_seed=1337, alpha=0.05, slice_index=None):
    results_dir = Path(results_dir)
    runs_dir = Path(runs_dir)
    seeds = list(seeds)

    seed_rows = []
    for seed in seeds:
        recipe_path = find_recipe(results_dir, seed)
        control_path = find_control(results_dir, seed)
        recipe = load_json(recipe_path) if recipe_path else None
        control = load_json(control_path) if control_path else None
        recipe_metrics = metric_counts_for_result(recipe) if recipe else None
        control_metrics = metric_counts_for_result(control) if control else None
        recipe_raw = load_raw_map(recipe.get("runs", []), runs_dir) if recipe else None
        control_raw = load_raw_map(control.get("runs", []), runs_dir) if control else None
        seed_rows.append({
            "seed": seed,
            "recipe_path": str(recipe_path) if recipe_path else None,
            "control_path": str(control_path) if control_path else None,
            "recipe_name": recipe_path.name if recipe_path else None,
            "control_name": control_path.name if control_path else None,
            "recipe_metrics": recipe_metrics,
            "control_metrics": control_metrics,
            "recipe_guards": extract_guard_counts(recipe_metrics) if recipe_metrics else None,
            "control_guards": extract_guard_counts(control_metrics) if control_metrics else None,
            "recipe_raw": recipe_raw,
            "control_raw": control_raw,
            "recipe_runs": recipe.get("runs", []) if recipe else [],
            "control_runs": control.get("runs", []) if control else [],
            "baseline_runs_in_result": recipe.get("baseline_runs", []) if recipe else [],
            "recipe_ok": recipe is not None,
            "control_ok": control is not None,
            "pair_complete": recipe is not None and control is not None,
        })

    paired = [r for r in seed_rows if r["pair_complete"]]
    paired_seeds = [r["seed"] for r in paired]

    # Порядок метрик: из JSON срезов + производные.
    metric_names = []
    for r in seed_rows:
        for m in (r["recipe_metrics"], r["control_metrics"]):
            if not m:
                continue
            for name in m:
                if name not in metric_names:
                    metric_names.append(name)
    for name in SLICE_ORDER:
        if name not in metric_names:
            metric_names.append(name)

    # Сырые пары для парного bootstrap.
    raw_pairs = [(r["seed"], r["recipe_raw"], r["control_raw"])
                 for r in paired if r["recipe_raw"] and r["control_raw"]]
    if raw_pairs and slice_index is None:
        slice_index = build_slice_task_index(ROOT)

    paired_recipe_metrics = [r["recipe_metrics"] for r in paired]
    paired_control_metrics = [r["control_metrics"] for r in paired]

    metrics_stats = {}
    for name in metric_names:
        r_mean, n, r_used = _mean_over(paired_recipe_metrics, name)
        c_mean, _, c_used = _mean_over(paired_control_metrics, name)
        delta_count = None if (r_mean is None or c_mean is None) else r_mean - c_mean
        delta_pp = None if (delta_count is None or not n) else delta_count / n * 100.0
        ci_pp = None
        if raw_pairs and n:
            task_deltas = paired_task_deltas(
                [rp for _, rp, _ in raw_pairs],
                [cp for _, _, cp in raw_pairs],
            )
            keys = metric_task_keys(slice_index, name)
            vals = [task_deltas[k] for k in keys if k in task_deltas]
            if vals:
                b = bootstrap_mean_ci([v * 100.0 for v in vals], n_boot=n_boot,
                                      seed=bootstrap_seed, alpha=alpha)
                ci_pp = [b["ci_lo"], b["ci_hi"]]
        metrics_stats[name] = {
            "n": n,
            "recipe_mean": r_mean,
            "control_mean": c_mean,
            "recipe_seeds_used": r_used,
            "control_seeds_used": c_used,
            "delta_count": delta_count,
            "delta_pp": delta_pp,
            "ci95_pp": ci_pp,
            "ci_source_seeds": [s for s, _, _ in raw_pairs] if ci_pp is not None else [],
        }

    guard_means = {
        g["key"]: _mean_over(paired_recipe_metrics, g["metric"])[0]
        for g in GUARD_SPECS
    }
    control_guard_means = {
        g["key"]: _mean_over(paired_control_metrics, g["metric"])[0]
        for g in GUARD_SPECS
    }

    complete = len(seeds) > 0 and len(paired) == len(seeds)
    verdict_info = decide_verdict(guard_means, complete=complete)

    missing = []
    for r in seed_rows:
        if not r["recipe_ok"]:
            missing.append(f"s{r['seed']}: нет рецепта (ожидается "
                           f"{RECIPE_TEMPLATES[0].format(seed=r['seed'])} или -t5cv1.json)")
        if not r["control_ok"]:
            missing.append(f"s{r['seed']}: нет контроля ({CONTROL_TEMPLATE.format(seed=r['seed'])})")
    missing_raw = [f"s{r['seed']}" for r in paired if not (r["recipe_raw"] and r["control_raw"])]

    status = "READY" if complete else "NOT READY"
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "complete": complete,
        "seeds": seeds,
        "paired_seeds": paired_seeds,
        "raw_pair_seeds": [s for s, _, _ in raw_pairs],
        "missing": missing,
        "missing_raw": missing_raw,
        "seed_rows": seed_rows,
        "metrics_stats": metrics_stats,
        "guard_means": guard_means,
        "control_guard_means": control_guard_means,
        "verdict": verdict_info,
        "bootstrap": {"n_boot": n_boot, "seed": bootstrap_seed, "alpha": alpha,
                      "unit": "paired by task, percentile 95% CI"},
        "adr": {
            "file": ADR_FILE,
            "go_guards": f"{ADR_FILE}:112-113,129,201-202",
            "tune": f"{ADR_FILE}:115",
            "stop": f"{ADR_FILE}:116",
            "replication": f"{ADR_FILE}:211-215",
        },
        "thresholds": GUARD_SPECS,
        "stop_abstain_max": STOP_ABSTAIN_MAX,
    }


# --------------------------------------------------------------------------- отчёт

def _fmt_count(ok, n):
    if ok is None:
        return "—"
    if n:
        return f"{ok:.1f}/{n} = {ok / n:.3f}"
    return f"{ok:.1f}"


def _fmt_delta(delta_pp, ci):
    if delta_pp is None:
        return "—"
    s = f"{delta_pp:+.1f}"
    if ci is not None:
        s += f" [{ci[0]:+.1f}; {ci[1]:+.1f}]"
    else:
        s += " [CI нет]"
    return s


def _guard_ok(mean, threshold):
    return mean is not None and mean + 1e-9 >= threshold


def render_markdown(summary):
    st = summary["metrics_stats"]
    seeds = summary["seeds"]
    paired_seeds = set(summary["paired_seeds"])
    v = summary["verdict"]
    lines = []
    lines.append("# Репликация TUNE-5c (abstain v4 + r4_extra, cosine LR, база ckpt1463) — 3 сида против парных контролей")
    lines.append("")
    lines.append(f"Обновлено: {summary['generated_at']}. Источник: `training/replicate_summary.py`. "
                 f"Bootstrap: парный по задачам, B={summary['bootstrap']['n_boot']}, "
                 f"seed={summary['bootstrap']['seed']}, 95% перцентильный CI.")
    lines.append("")
    status_line = f"**Статус: {summary['status']}** — полных пар «рецепт ↔ контроль»: "
    status_line += f"{len(summary['paired_seeds'])}/{len(seeds)}"
    if summary["paired_seeds"]:
        status_line += f" ({', '.join('s' + str(s) for s in summary['paired_seeds'])})"
    status_line += "."
    lines.append(status_line)
    if summary["missing"]:
        lines.append("")
        lines.append("Чего не хватает:")
        for m in summary["missing"]:
            lines.append(f"- {m}")
    if summary["missing_raw"]:
        lines.append("")
        lines.append("Нет сырых `*-thinkeval.json` для парного bootstrap: "
                     + ", ".join("s" + s for s in summary["missing_raw"]) + ".")
    lines.append("")

    lines.append("## Предрегистрированные пороги (ADR-019)")
    lines.append("")
    lines.append(f"Источник: `{summary['adr']['file']}` — GO-гарды :112-113, :129, :201-202; "
                 f"TUNE :115 (abstain 9–13/18); STOP :116 (abstain ≤ 8/18); "
                 f"решение о репликации :211-215 (средние 3 сидов против 3 контролей).")
    lines.append("")
    lines.append("| Гард | Порог (среднее на сид) | Строки ADR |")
    lines.append("|---|---|---|")
    for g in summary["thresholds"]:
        lines.append(f"| {g['label']} | ≥ {g['threshold']}/{g['n']} | `{g['adr']}` |")
    lines.append("")
    lines.append("Оговорка по канону: в ранней редакции (think-stripped, ADR-019:113,138) "
                 "carve-out-порог был ≥ 89/131; действующий префилл-критерий GO (ADR-019:201-202) — "
                 "≥ 92/131, применён здесь как более поздний и более строгий.")
    lines.append("")

    lines.append("## По сидам: гарды")
    lines.append("")
    lines.append("| Сид | Роль | abstain | hard | traj-step | tool-call | r4 | r9 | carve-out | Файл |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in summary["seed_rows"]:
        for role, guards, name, ok in (
            ("рецепт", r["recipe_guards"], r["recipe_name"], r["recipe_ok"]),
            ("контроль", r["control_guards"], r["control_name"], r["control_ok"]),
        ):
            if not ok or not guards:
                cells = ["—"] * 7
            else:
                cells = []
                for g in summary["thresholds"]:
                    mean = guards.get(g["key"])
                    cells.append(_fmt_count(mean, g["n"]) if mean is not None else "—")
            lines.append(f"| {r['seed']} | {role} | " + " | ".join(cells) + f" | `{name or '—'}` |")
    lines.append("")

    lines.append("## Средние по полным парам и парная дельта к контролю")
    lines.append("")
    lines.append("| Гард | Порог | Рецепт (среднее) | Контроль (среднее) | Δ, п.п. [95% CI] | Гард пройден |")
    lines.append("|---|---|---|---|---|---|")
    for g in summary["thresholds"]:
        key = g["key"]
        rm = summary["guard_means"].get(key)
        cm = summary["control_guard_means"].get(key)
        ms = st.get(g["metric"], {})
        passed = _guard_ok(rm, g["threshold"])
        mark = "да" if passed else "нет"
        lines.append(
            f"| {g['label']} | ≥ {g['threshold']}/{g['n']} | {_fmt_count(rm, g['n'])} | "
            f"{_fmt_count(cm, g['n'])} | {_fmt_delta(ms.get('delta_pp'), ms.get('ci95_pp'))} | {mark} |"
        )
    lines.append("")

    lines.append("## Разбивка по срезам (полные пары)")
    lines.append("")
    lines.append("| Срез | n | Рецепт (среднее) | Контроль (среднее) | Δ, п.п. [95% CI] | Сидов рец./контр. |")
    lines.append("|---|---|---|---|---|---|")
    for name in SLICE_ORDER + [n for n in st if n not in SLICE_ORDER]:
        ms = st.get(name)
        if not ms or ms.get("n") is None:
            continue
        lines.append(
            f"| {name} | {ms['n']} | {_fmt_count(ms['recipe_mean'], ms['n'])} | "
            f"{_fmt_count(ms['control_mean'], ms['n'])} | "
            f"{_fmt_delta(ms['delta_pp'], ms['ci95_pp'])} | "
            f"{ms['recipe_seeds_used']}/{ms['control_seeds_used']} |"
        )
    lines.append("")

    # Подробно по сидам и срезам — компактная таблица для полной прослеживаемости.
    lines.append("### По сидам и срезам (числа из JSON результатов)")
    lines.append("")
    header = "| Срез | n | " + " | ".join(
        f"s{s} рец. | s{s} ктрл" for s in seeds
    ) + " |"
    lines.append(header)
    lines.append("|---|---|" + "---|" * (2 * len(seeds)))
    by_seed = {r["seed"]: r for r in summary["seed_rows"]}
    for name in SLICE_ORDER + [n for n in st if n not in SLICE_ORDER]:
        ms = st.get(name)
        if not ms or ms.get("n") is None:
            continue
        cells = []
        n_val = ms["n"]
        for s in seeds:
            r = by_seed.get(s)
            for metrics in (r["recipe_metrics"] if r else None,
                            r["control_metrics"] if r else None):
                rec = metrics.get(name) if metrics else None
                if rec is None:
                    cells.append("—")
                else:
                    n_val = rec["n"]
                    cells.append(f"{rec['ok']:.0f}/{rec['n']}")
        lines.append(f"| {name} | {n_val} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Вердикт")
    lines.append("")
    if summary["complete"]:
        lines.append(f"**{v['verdict']}** (по средним {len(summary['paired_seeds'])} сидов против "
                     f"{len(summary['paired_seeds'])} парных контролей).")
    else:
        lines.append(f"**NOT READY** — полный вердикт по 3 сидам не выносится: полных пар "
                     f"{len(summary['paired_seeds'])}/{len(seeds)}.")
        lines.append("")
        if v["provisional"] in ("GO", "TUNE", "STOP"):
            lines.append(f"Предварительный вердикт по доступным полным парам "
                         f"({len(summary['paired_seeds'])}): **{v['provisional']}**.")
        else:
            lines.append(f"Предварительный вердикт: **{v['provisional']}**.")
    lines.append("")
    if v["failed_guards"]:
        failed_desc = []
        for key in v["failed_guards"]:
            g = GUARD_BY_KEY[key]
            mean = summary["guard_means"].get(key)
            failed_desc.append(f"{g['label']} {_fmt_count(mean, g['n'])} < {g['threshold']}/{g['n']}")
        lines.append("Не пройдены гарды: " + "; ".join(failed_desc) + ".")
    else:
        lines.append("Все 7 предрегистрированных гардов пройдены средним рецепта.")
    if v["provisional"] == "STOP":
        lines.append(f"STOP-условие: abstain {_fmt_count(v['abstain_mean'], 18)} ≤ "
                     f"{summary['stop_abstain_max']}/18 (`{summary['adr']['stop']}`).")
    lines.append("")
    lines.append("Правило применения (пороги не менялись):")
    lines.append("- GO — все 7 гардов пройдены средним рецепта (`" + summary["adr"]["go_guards"] + "`);")
    lines.append("- TUNE — не GO и abstain > 8/18 (одна повторная итерация, `" + summary["adr"]["tune"] + "`);")
    lines.append("- STOP — среднее abstain ≤ 8/18 (`" + summary["adr"]["stop"] + "`);")
    lines.append("- окончательный вердикт — только при 3 полных парах сидов (`"
                 + summary["adr"]["replication"] + "`).")
    lines.append("")

    lines.append("## Оговорки")
    lines.append("")
    if not summary["complete"]:
        lines.append("- Данных для окончательного вердикта недостаточно: "
                     + "; ".join(summary["missing"]) + ".")
    if summary["missing_raw"]:
        lines.append("- Для пар " + ", ".join("s" + s for s in summary["missing_raw"])
                     + " нет сырых `*-thinkeval.json` — парный bootstrap CI для них не считается.")
    if any(r["recipe_ok"] and r["control_ok"] is False for r in summary["seed_rows"]):
        lines.append("- Сид с рецептом без контроля исключён из средних и парной дельты "
                     "(сравнивать с контролем другого сида нельзя).")
    wrong_baseline = [
        r["seed"] for r in summary["seed_rows"]
        if r["baseline_runs_in_result"]
        and any(f"s{seed}" in " ".join(r["baseline_runs_in_result"])
                for seed in seeds if seed != r["seed"])
    ]
    if wrong_baseline:
        lines.append("- В JSON результата для сида(ов) " + ", ".join("s" + str(s) for s in wrong_baseline)
                     + " поле `baseline_runs` указывает на контроль другого сида "
                       "(артефакт `eval_abstain_seed.sh` в `replicate3.sh`); скрипт это поле не использует "
                       "и спаривает сид с контролем того же сида по имени файла.")
    lines.append("- Парная дельта: для каждой задачи берётся среднее (рецепт−контроль) по парам "
                 "сидов, затем bootstrap пересэмплирует задачи с возвращением; сид bootstrap "
                 f"фиксирован ({summary['bootstrap']['seed']}), результат детерминирован.")
    lines.append("- Промежуточные JSON-результаты содержат только агрегаты по срезам; per-task "
                 "исходы взяты из `training/runs/<run>-thinkeval.json` (те же прогоны, что в `runs`).")
    lines.append("- Пороги — ровно ADR-019 (см. раздел выше); при расхождении ранней и поздней "
                 "редакции carve-out использован префилл-критерий 92/131.")
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="Сводка репликации TUNE-5c на 3 сидах против парных контролей")
    ap.add_argument("--results-dir", default=str(ROOT / "training" / "results"))
    ap.add_argument("--runs-dir", default=str(ROOT / "training" / "runs"))
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS),
                    help="сиды через запятую (по умолчанию 1337,2027,31337)")
    ap.add_argument("--bootstrap", type=int, default=10000, help="число bootstrap-реплик")
    ap.add_argument("--seed", type=int, default=1337, help="seed bootstrap")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out-md", default=str(ROOT / "training" / "results" / "replicate_t5c_summary.md"))
    ap.add_argument("--out-json", default=str(ROOT / "training" / "results" / "replicate_t5c_summary.json"))
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    summary = summarize(a.results_dir, a.runs_dir, seeds=seeds, n_boot=a.bootstrap,
                        bootstrap_seed=a.seed, alpha=a.alpha)
    md = render_markdown(summary)
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_md).write_text(md, encoding="utf-8")
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        # сырые per-task словари в JSON-сводку не кладём
        clean = dict(summary)
        clean["seed_rows"] = [
            {k: val for k, val in r.items() if k not in ("recipe_raw", "control_raw")}
            for r in summary["seed_rows"]
        ]
        Path(a.out_json).write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")

    v = summary["verdict"]
    print(f"{summary['status']}: полных пар {len(summary['paired_seeds'])}/{len(seeds)} "
          f"({', '.join('s' + str(s) for s in summary['paired_seeds']) or 'нет'})")
    if summary["missing"]:
        for m in summary["missing"]:
            print(f"  не хватает: {m}")
    if summary["status"] != "READY":
        print(f"NOT READY — окончательный вердикт не выносится; предварительный: {v['provisional']}")
    else:
        print(f"ВЕРДИКТ: {v['verdict']}")
    if v["failed_guards"]:
        print("  не пройдены гарды: " + ", ".join(v["failed_guards"]))
    print(f"Отчёт: {a.out_md}")
    if a.out_json:
        print(f"JSON:   {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
