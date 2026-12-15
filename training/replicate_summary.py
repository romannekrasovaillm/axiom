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

Протоколы оценки и уникальные промпты (offer-7 / offer-5 CONCERNS):
  * prefill — rows из training/runs/<run>-prefill-thinkeval.json (и слайсы results/*.json);
  * no-prefill — eval_after из training/runs/<run>.json (генерация без префилла пустого <think>);
  * уникальные промпты — дедуп по нормализованному prompt (пробелы+регистр) из
    training/data/sft_carveout.jsonl (131 оценённая строка, role != decide_next_step);
    промпт верен, только если верны все его повторы. Отдельно сохранена диагностическая
    метрика наивного id→prompt join (last-wins), воспроизводящая 87 из ADR-019:246.
  * отсутствующие per-task файлы протокола дают «н/д» без подмены агрегатами.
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

# Протоколы оценки: prefill (пустой <think> в начале ответа ассистента) и no-prefill
# (eval_after из training/runs/<run>.json, без префилла). Слайсы в results/*.json — prefill.
PROTOCOL_PREFILL = "prefill"
PROTOCOL_NO_PREFILL = "no-prefill"
PROTOCOLS = (PROTOCOL_PREFILL, PROTOCOL_NO_PREFILL)
PROTOCOL_LABELS = {
    PROTOCOL_PREFILL: "prefill (empty <think>)",
    PROTOCOL_NO_PREFILL: "no-prefill (eval_after)",
}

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


def load_no_prefill_role_facts(path):
    """Агрегаты no-prefill из постановки (не первичные файлы); помечаются в отчёте."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data = load_json(p)
    return data if isinstance(data, dict) and data.get("runs") else None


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
    m, _ = load_protocol_map(run_names, runs_dir, PROTOCOL_PREFILL)
    return m


# --------------------------------------------------------------------------- протоколы и уникальные промпты

def normalize_prompt(text):
    """Нормализация промпта: схлопывание пробелов и регистр (как data_audit.py)."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def build_prompt_index(root):
    """Индекс оценённых строк carve-out (131 без decide_next_step): occ-ключ -> prompt/role."""
    root = Path(root)
    path = root / "training" / "data" / "sft_carveout.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    ev = [r for r in rows if r.get("role") != "decide_next_step"]
    keys = occ([r.get("id") for r in ev])
    return [
        {"key": key, "id": r.get("id"), "role": r.get("role"),
         "prompt_norm": normalize_prompt(r.get("prompt", ""))}
        for key, r in zip(keys, ev)
    ]


def unique_prompt_outcomes(prompt_index, raw_map):
    """Метрика по уникальным нормализованным промптам.

    Промпт считается решённым (ok=1), только если ВСЕ его повторы в raw_map верны.
    Возвращает None без данных; иначе n/ok/acc, разбивку по ролям и prompt_ok
    (нормализованный промпт -> 0/1) для парного bootstrap по промптам.
    """
    if not prompt_index or not raw_map:
        return None
    groups = {}
    missing = 0
    for item in prompt_index:
        key = item["key"]
        if key not in raw_map:
            missing += 1
            continue
        g = groups.setdefault(item["prompt_norm"], {"role": item.get("role"), "values": []})
        g["values"].append(float(raw_map[key]))
    if not groups:
        return None
    prompt_ok = {}
    by_role = {}
    for prompt_norm, g in groups.items():
        is_ok = all(v >= 0.5 for v in g["values"])
        prompt_ok[prompt_norm] = 1.0 if is_ok else 0.0
        r = g["role"] or "unknown"
        rec = by_role.setdefault(r, [0, 0])
        rec[0] += int(is_ok)
        rec[1] += 1
    n = len(prompt_ok)
    ok = sum(prompt_ok.values())
    return {
        "n": n,
        "ok": ok,
        "acc": ok / n if n else None,
        "by_role": {
            r: {"ok": float(v[0]), "n": v[1], "acc": v[0] / v[1] if v[1] else None}
            for r, v in by_role.items()
        },
        "prompt_ok": prompt_ok,
        "covered_keys": len(prompt_index) - missing,
        "missing_keys": missing,
    }


def unique_prompt_outcomes_id_lookup(prompt_index, raw_map):
    """Диагностика: наивный join id->prompt (last-wins) — воспроизводит 87 из ADR-019:246.

    На 12 дублирующихся id с разными промптами last-wins склеивает промпты; метрика
    приведена только для сверки с прежним числом, основная — unique_prompt_outcomes.
    """
    if not prompt_index or not raw_map:
        return None
    last_prompt_by_id = {}
    for item in prompt_index:
        last_prompt_by_id[item.get("id")] = item.get("prompt_norm")
    groups = {}
    for key, val in raw_map.items():
        base = key.rsplit("#", 1)[0]
        prompt_norm = last_prompt_by_id.get(base)
        if prompt_norm is None:
            continue
        groups.setdefault(prompt_norm, []).append(float(val))
    if not groups:
        return None
    ok = sum(all(v >= 0.5 for v in vals) for vals in groups.values())
    return {"n": len(groups), "ok": float(ok), "acc": ok / len(groups)}


def _strip_prefill_suffix(run_name):
    name = str(run_name)
    return name[:-len("-prefill")] if name.endswith("-prefill") else name


def find_protocol_run_file(run_name, runs_dir, protocol):
    """Файл прогона для протокола: prefill -> <run>-thinkeval.json; no-prefill -> <run>.json."""
    runs_dir = Path(runs_dir)
    base = _strip_prefill_suffix(run_name)
    if protocol == PROTOCOL_PREFILL:
        candidates = [
            f"{run_name}-thinkeval.json",
            f"{run_name}-prefill-thinkeval.json",
            f"{base}-prefill-thinkeval.json",
        ]
    else:
        candidates = [f"{base}.json", f"{run_name}.json"]
    for cand in candidates:
        p = runs_dir / cand
        if p.exists():
            return p
    return None


def extract_protocol_rows(data, protocol):
    """Строки per-task исходов из файла протокола."""
    if not isinstance(data, dict):
        return None
    if protocol == PROTOCOL_PREFILL:
        rows = data.get("rows")
    else:
        ev = data.get("eval_after")
        rows = ev.get("rows") if isinstance(ev, dict) else None
    return rows if isinstance(rows, list) and rows else None


def load_protocol_map(run_names, runs_dir, protocol):
    """(task_key -> ok, key -> role) для одного или нескольких прогонов протокола."""
    maps = []
    roles = {}
    for name in run_names or []:
        path = find_protocol_run_file(name, runs_dir, protocol)
        if path is None:
            continue
        try:
            data = load_json(path)
        except (OSError, ValueError):
            continue
        rows = extract_protocol_rows(data, protocol)
        if not rows:
            continue
        keys = occ([r.get("id") for r in rows])
        m = {}
        for key, row in zip(keys, rows):
            m[key] = float(bool(row.get("ok")))
            roles.setdefault(key, row.get("role"))
        maps.append(m)
    if not maps:
        return None, None
    if len(maps) == 1:
        return maps[0], roles
    keys = set(maps[0])
    for m in maps[1:]:
        keys &= set(m)
    combined = {k: sum(m[k] for m in maps) / len(maps) for k in sorted(keys)}
    return combined, roles


def metrics_from_raw_map(raw_map, slice_index):
    """metric -> {'ok': <сумма ok по задачам среза>, 'n': <число задач>} из per-task карты."""
    if not raw_map or not slice_index:
        return {}
    out = {}
    for metric_name, keys in slice_index.items():
        present = [k for k in keys if k in raw_map]
        if present:
            out[metric_name] = {"ok": sum(raw_map[k] for k in present), "n": len(present)}
    return out


def role_records_from_metrics(metrics):
    """Роли (r2_call/r4_findings/r9_contract) и общий carve-out из словаря metrics."""
    if not metrics:
        return None
    out = {}
    for role, metric in (("all", CARVEOUT), ("r2_call", R2_CALL),
                         ("r4_findings", R4), ("r9_contract", R9)):
        rec = metrics.get(metric)
        if rec is not None:
            out[role] = {"ok": rec["ok"], "n": rec["n"]}
    return out or None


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
              bootstrap_seed=1337, alpha=0.05, slice_index=None, prompt_index=None,
              root=None, no_prefill_facts=None):
    results_dir = Path(results_dir)
    runs_dir = Path(runs_dir)
    root = Path(root) if root is not None else ROOT
    seeds = list(seeds)
    if isinstance(no_prefill_facts, (str, Path)):
        no_prefill_facts = load_no_prefill_role_facts(no_prefill_facts)

    seed_rows = []
    for seed in seeds:
        recipe_path = find_recipe(results_dir, seed)
        control_path = find_control(results_dir, seed)
        recipe = load_json(recipe_path) if recipe_path else None
        control = load_json(control_path) if control_path else None
        recipe_metrics = metric_counts_for_result(recipe) if recipe else None
        control_metrics = metric_counts_for_result(control) if control else None
        recipe_runs = recipe.get("runs", []) if recipe else []
        control_runs = control.get("runs", []) if control else []
        protocol_raw = {}
        for protocol in PROTOCOLS:
            r_raw, _ = load_protocol_map(recipe_runs, runs_dir, protocol)
            c_raw, _ = load_protocol_map(control_runs, runs_dir, protocol)
            protocol_raw[protocol] = {"recipe_raw": r_raw, "control_raw": c_raw}
        recipe_raw = protocol_raw[PROTOCOL_PREFILL]["recipe_raw"]
        control_raw = protocol_raw[PROTOCOL_PREFILL]["control_raw"]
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
            "protocol_raw": protocol_raw,
            "recipe_runs": recipe_runs,
            "control_runs": control_runs,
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

    have_any_raw = any(
        r["protocol_raw"][p]["recipe_raw"] or r["protocol_raw"][p]["control_raw"]
        for r in seed_rows for p in PROTOCOLS
    )
    if slice_index is None and have_any_raw:
        slice_index = build_slice_task_index(root)
    if prompt_index is None:
        prompt_index = build_prompt_index(root)

    # Per-task и per-prompt метрики по каждому протоколу.
    for r in seed_rows:
        proto_info = {}
        for protocol in PROTOCOLS:
            pr = r["protocol_raw"][protocol]
            if protocol == PROTOCOL_PREFILL:
                r_metrics = r["recipe_metrics"]
                c_metrics = r["control_metrics"]
            else:
                r_metrics = metrics_from_raw_map(pr["recipe_raw"], slice_index) or None
                c_metrics = metrics_from_raw_map(pr["control_raw"], slice_index) or None
            proto_info[protocol] = {
                "recipe_raw": pr["recipe_raw"],
                "control_raw": pr["control_raw"],
                "recipe_metrics": r_metrics,
                "control_metrics": c_metrics,
                "recipe_guards": extract_guard_counts(r_metrics) if r_metrics else None,
                "control_guards": extract_guard_counts(c_metrics) if c_metrics else None,
                "recipe_roles": role_records_from_metrics(r_metrics),
                "control_roles": role_records_from_metrics(c_metrics),
                "recipe_unique": unique_prompt_outcomes(prompt_index, pr["recipe_raw"]),
                "control_unique": unique_prompt_outcomes(prompt_index, pr["control_raw"]),
                "recipe_unique_id_lookup": unique_prompt_outcomes_id_lookup(
                    prompt_index, pr["recipe_raw"]),
                "control_unique_id_lookup": unique_prompt_outcomes_id_lookup(
                    prompt_index, pr["control_raw"]),
            }
        r["protocols"] = proto_info

    # Сырые пары для парного bootstrap (prefill, как и раньше).
    raw_pairs = [(r["seed"], r["recipe_raw"], r["control_raw"])
                 for r in paired if r["recipe_raw"] and r["control_raw"]]

    paired_recipe_metrics = [r["recipe_metrics"] for r in paired]
    paired_control_metrics = [r["control_metrics"] for r in paired]

    metrics_stats = {}
    raw_cover_all = bool(paired) and len(raw_pairs) == len(paired)
    for name in metric_names:
        r_mean, n, r_used = _mean_over(paired_recipe_metrics, name)
        c_mean, _, c_used = _mean_over(paired_control_metrics, name)
        delta_count = None if (r_mean is None or c_mean is None) else r_mean - c_mean
        delta_pp = None if (delta_count is None or not n) else delta_count / n * 100.0
        ci_pp = None
        if raw_cover_all and n and slice_index:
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

    def _protocol_summary(protocol):
        r_metrics_seeds = [r for r in paired if r["protocols"][protocol]["recipe_metrics"]]
        c_metrics_seeds = [r for r in paired if r["protocols"][protocol]["control_metrics"]]
        r_guard_means, c_guard_means = {}, {}
        for g in GUARD_SPECS:
            key = g["key"]
            for side, dest in (("recipe", r_guard_means), ("control", c_guard_means)):
                vals = []
                for r in paired:
                    guards = r["protocols"][protocol][f"{side}_guards"]
                    if guards and guards.get(key) is not None:
                        vals.append(guards[key])
                dest[key] = sum(vals) / len(vals) if vals else None

        role_stats = {}
        for role in ("all", "r2_call", "r4_findings", "r9_contract"):
            rv, cv, n_val = [], [], None
            for r in paired:
                pr = r["protocols"][protocol]
                rr = (pr["recipe_roles"] or {}).get(role)
                cr = (pr["control_roles"] or {}).get(role)
                if rr:
                    rv.append(rr["ok"])
                    n_val = rr["n"]
                if cr:
                    cv.append(cr["ok"])
                    if n_val is None:
                        n_val = cr["n"]
            if rv or cv:
                r_mean = sum(rv) / len(rv) if rv else None
                c_mean = sum(cv) / len(cv) if cv else None
                delta_pp = None if (r_mean is None or c_mean is None or not n_val) \
                    else (r_mean - c_mean) / n_val * 100.0
                role_stats[role] = {
                    "n": n_val,
                    "recipe_mean": r_mean,
                    "control_mean": c_mean,
                    "delta_pp": delta_pp,
                    "recipe_seeds_used": len(rv),
                    "control_seeds_used": len(cv),
                }

        r_ok, c_ok = [], []
        pair_r_ok, pair_c_ok = [], []
        pair_prompt_maps_r, pair_prompt_maps_c = [], []
        unique_n = None
        for r in paired:
            pr = r["protocols"][protocol]
            ru, cu = pr["recipe_unique"], pr["control_unique"]
            if ru:
                r_ok.append(ru["ok"])
                unique_n = ru["n"]
            if cu:
                c_ok.append(cu["ok"])
                if unique_n is None:
                    unique_n = cu["n"]
            if ru and cu:
                pair_r_ok.append(ru["ok"])
                pair_c_ok.append(cu["ok"])
                pair_prompt_maps_r.append(ru["prompt_ok"])
                pair_prompt_maps_c.append(cu["prompt_ok"])
        unique_stats = None
        if r_ok or c_ok:
            r_mean = sum(r_ok) / len(r_ok) if r_ok else None
            c_mean = sum(c_ok) / len(c_ok) if c_ok else None
            pair_r_mean = sum(pair_r_ok) / len(pair_r_ok) if pair_r_ok else None
            pair_c_mean = sum(pair_c_ok) / len(pair_c_ok) if pair_c_ok else None
            pair_delta = None if (pair_r_mean is None or pair_c_mean is None or not unique_n) \
                else (pair_r_mean - pair_c_mean) / unique_n * 100.0
            ci_pp = None
            if pair_prompt_maps_r and pair_prompt_maps_c and unique_n:
                prompt_deltas = paired_task_deltas(pair_prompt_maps_r, pair_prompt_maps_c)
                vals = [v * 100.0 for v in prompt_deltas.values()]
                if vals:
                    b = bootstrap_mean_ci(vals, n_boot=n_boot,
                                          seed=bootstrap_seed, alpha=alpha)
                    ci_pp = [b["ci_lo"], b["ci_hi"]]
            unique_stats = {
                "n": unique_n,
                "recipe_mean_ok": r_mean,
                "control_mean_ok": c_mean,
                "recipe_acc": (r_mean / unique_n if (r_mean is not None and unique_n) else None),
                "control_acc": (c_mean / unique_n if (c_mean is not None and unique_n) else None),
                "paired_recipe_mean_ok": pair_r_mean,
                "paired_control_mean_ok": pair_c_mean,
                "delta_pp": pair_delta,
                "ci95_pp": ci_pp,
                "recipe_seeds_used": len(r_ok),
                "control_seeds_used": len(c_ok),
                "paired_seeds_used": len(pair_r_ok),
                "ci_source_seeds": [
                    r["seed"] for r in paired
                    if r["protocols"][protocol]["recipe_unique"]
                    and r["protocols"][protocol]["control_unique"]
                ] if ci_pp is not None else [],
            }

        have_data = bool(r_metrics_seeds or c_metrics_seeds)
        complete_proto = complete and len(r_metrics_seeds) == len(paired) \
            and len(c_metrics_seeds) == len(paired)
        proto_verdict = None
        if have_data and any(v is not None for v in r_guard_means.values()):
            proto_verdict = decide_verdict(r_guard_means, complete=complete_proto)
        return {
            "available": have_data,
            "recipe_metrics_seeds": [r["seed"] for r in r_metrics_seeds],
            "control_metrics_seeds": [r["seed"] for r in c_metrics_seeds],
            "recipe_raw_seeds": [r["seed"] for r in paired
                                 if r["protocols"][protocol]["recipe_raw"]],
            "control_raw_seeds": [r["seed"] for r in paired
                                  if r["protocols"][protocol]["control_raw"]],
            "roles": role_stats,
            "unique": unique_stats,
            "guard_means": r_guard_means,
            "control_guard_means": c_guard_means,
            "verdict": proto_verdict,
        }

    protocols_summary = {p: _protocol_summary(p) for p in PROTOCOLS}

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
        "protocols": protocols_summary,
        "unique_prompt_index_n": len({item["prompt_norm"] for item in prompt_index}),
        "no_prefill_facts": no_prefill_facts,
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


def _missing_protocol_files(summary, protocol):
    out = []
    for r in summary["seed_rows"]:
        if not r["pair_complete"]:
            continue
        for runs_key, raw_key in (("recipe_runs", "recipe_raw"),
                                  ("control_runs", "control_raw")):
            if r["protocols"][protocol][raw_key] is not None:
                continue
            for run_name in r[runs_key]:
                base = _strip_prefill_suffix(run_name)
                if protocol == PROTOCOL_PREFILL:
                    name = (f"{run_name}-thinkeval.json"
                            if str(run_name).endswith("-prefill")
                            else f"{base}-prefill-thinkeval.json")
                else:
                    name = f"{base}.json"
                if name not in out:
                    out.append(name)
    return out


def _unique_id_lookup_descr(summary, protocol):
    parts = []
    for r in summary["seed_rows"]:
        if not r["pair_complete"]:
            continue
        for side_label, key in (("рецепт", "recipe_unique_id_lookup"),
                                ("контроль", "control_unique_id_lookup")):
            u = r["protocols"][protocol].get(key)
            if u:
                parts.append(f"s{r['seed']} {side_label} {u['ok']:.0f}/{u['n']} = {u['acc']:.3f}")
    return "; ".join(parts)


def _render_protocols_section(summary):
    lines = []
    protos = summary.get("protocols") or {}
    pre = protos.get(PROTOCOL_PREFILL) or {}
    nop = protos.get(PROTOCOL_NO_PREFILL) or {}
    nop_present = bool(nop.get("available"))
    lines.append("## Два протокола оценки и уникальные промпты")
    lines.append("")
    lines.append("- **prefill** — `training/runs/<run>-prefill-thinkeval.json` (`rows`) и слайсы "
                 "`training/results/ax199_*.json`; условие — префилл пустого `<think>\\n\\n</think>\\n` "
                 "(OOD для модели, не встречается в обучении).")
    lines.append("- **no-prefill** — `eval_after` из `training/runs/<run>.json` (генерация без префилла; "
                 "тот же `ax_sft.eval_carveout`/скорер, что и `ax_eval.py`, но без `--prefill`).")
    lines.append("- **Уникальные промпты** — дедуп по нормализованному `prompt` "
                 "(`re.sub(r\"\\s+\", \" \", lower)`) из `training/data/sft_carveout.jsonl` "
                 "(131 оценённая строка без `decide_next_step`); промпт верен, только если верны "
                 "все его повторы. Уникальных промптов — "
                 f"**{summary.get('unique_prompt_index_n', '—')}** (не 87: 87 получается при наивном "
                 "join `id → prompt` с last-wins на 12 дублирующихся id; см. оговорки).")
    lines.append("")

    lines.append("### Средние по полным парам: роли по протоколам")
    lines.append("")
    lines.append("| Метрика | n | prefill рецепт | prefill контроль | Δ prefill, п.п. | "
                 "no-prefill рецепт | no-prefill контроль | Δ no-prefill, п.п. |")
    lines.append("|---|---|---|---|---|---|---|---|")
    role_specs = (
        ("all", "carve-out (131, non-dns)"),
        ("r2_call", "r2_call"),
        ("r4_findings", "r4_findings"),
        ("r9_contract", "r9_contract"),
    )
    for key, label in role_specs:
        cells = [label]
        n_val = None
        for pdata in (pre, nop):
            rec = (pdata.get("roles") or {}).get(key)
            if rec and rec.get("n"):
                n_val = rec["n"]
        cells.append(str(n_val) if n_val is not None else "—")
        for pdata in (pre, nop):
            rec = (pdata.get("roles") or {}).get(key)
            if rec:
                cells.append(_fmt_count(rec.get("recipe_mean"), rec.get("n")))
                cells.append(_fmt_count(rec.get("control_mean"), rec.get("n")))
                d = rec.get("delta_pp")
                cells.append("—" if d is None else f"{d:+.1f}")
            else:
                cells.extend(["н/д", "н/д", "н/д"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Уникальные промпты: парная дельта и CI (bootstrap по уникальным промптам).
    lines.append("### Уникальные промпты (дедуп по нормализованному prompt, ok = все повторы верны)")
    lines.append("")
    lines.append("| Протокол | Уникальных | Рецепт (парные) | Контроль (парные) | "
                 "Δ, п.п. [95% CI] | Сидов (парных/рец./ктрл.) | id-lookup (87-вариант, сверка) |")
    lines.append("|---|---|---|---|---|---|---|")
    for protocol, pdata in ((PROTOCOL_PREFILL, pre), (PROTOCOL_NO_PREFILL, nop)):
        u = pdata.get("unique")
        if u:
            delta_s = _fmt_delta(u.get("delta_pp"), u.get("ci95_pp"))
            seeds_s = f"{u.get('paired_seeds_used')}/{u.get('recipe_seeds_used')}/{u.get('control_seeds_used')}"
            lookup = _unique_id_lookup_descr(summary, protocol) or "—"
            lines.append(
                f"| {PROTOCOL_LABELS[protocol]} | {u['n']} | "
                f"{_fmt_count(u.get('paired_recipe_mean_ok'), u['n'])} | "
                f"{_fmt_count(u.get('paired_control_mean_ok'), u['n'])} | {delta_s} | "
                f"{seeds_s} | {lookup} |"
            )
        else:
            missing = _missing_protocol_files(summary, protocol)
            why = "н/д — нет per-task файлов" + (f": `{', '.join(missing)}`" if missing else "")
            lines.append(
                f"| {PROTOCOL_LABELS[protocol]} | {summary.get('unique_prompt_index_n', '—')} | "
                f"н/д | н/д | н/д | — | {why} |"
            )
    lines.append("")
    lines.append("- Прочерк «н/д» в no-prefill означает, что per-task файл `training/runs/<run>.json` "
                 "с `eval_after.rows` отсутствует в worktree (файлы в `runs/` gitignored); основные "
                 "таблицы не подменяют их агрегатами, но агрегаты постановки (если переданы) "
                 "вынесены ниже отдельным блоком с пометкой «не перепроверено».")
    lines.append("")

    # По сидам: роли и уникальные промпты по протоколам.
    lines.append("### По сидам: роли и уникальные промпты по протоколам")
    lines.append("")
    lines.append("| Сид | Роль | Метрика | prefill | no-prefill | Δ no-prefill−prefill, п.п. |")
    lines.append("|---|---|---|---|---|---|")
    for r in summary["seed_rows"]:
        if not r["pair_complete"]:
            continue
        for side_label, side in (("рецепт", "recipe"), ("контроль", "control")):
            for key, label in (("all", "carve-out"), ("r2_call", "r2_call"),
                               ("r4_findings", "r4_findings"), ("r9_contract", "r9_contract")):
                recs = []
                for protocol in PROTOCOLS:
                    roles = r["protocols"][protocol].get(f"{side}_roles")
                    recs.append((roles or {}).get(key))
                pre_s = _fmt_count(recs[0]["ok"], recs[0]["n"]) if recs[0] else "н/д"
                no_s = _fmt_count(recs[1]["ok"], recs[1]["n"]) if recs[1] else "н/д"
                delta_s = "—"
                if recs[0] and recs[1] and recs[0].get("n"):
                    delta_s = f"{(recs[1]['ok'] - recs[0]['ok']) / recs[0]['n'] * 100:+.1f}"
                lines.append(f"| s{r['seed']} | {side_label} | {label} | {pre_s} | {no_s} | {delta_s} |")
            us = [r["protocols"][p].get(f"{side}_unique") for p in PROTOCOLS]
            pre_s = f"{us[0]['ok']:.0f}/{us[0]['n']} = {us[0]['acc']:.3f}" if us[0] else "н/д"
            no_s = f"{us[1]['ok']:.0f}/{us[1]['n']} = {us[1]['acc']:.3f}" if us[1] else "н/д"
            delta_s = "—"
            if us[0] and us[1] and us[0].get("n"):
                delta_s = f"{(us[1]['ok'] - us[0]['ok']) / us[0]['n'] * 100:+.1f}"
            lines.append(f"| s{r['seed']} | {side_label} | уникальные промпты | "
                         f"{pre_s} | {no_s} | {delta_s} |")
    lines.append("")

    # Гарды и вердикт под каждым протоколом.
    lines.append("### Вердикт и гарды по протоколам (устойчивость)")
    lines.append("")
    lines.append("| Протокол | Доступен | Сидов рец./ктрл. | Вердикт | Предв. | Не пройдены гарды |")
    lines.append("|---|---|---|---|---|---|")
    for protocol, pdata in ((PROTOCOL_PREFILL, pre), (PROTOCOL_NO_PREFILL, nop)):
        vv = pdata.get("verdict")
        seeds_s = f"{len(pdata.get('recipe_metrics_seeds') or [])}/{len(pdata.get('control_metrics_seeds') or [])}"
        if vv is None:
            lines.append(f"| {PROTOCOL_LABELS[protocol]} | нет | {seeds_s} | н/д | н/д | н/д |")
        else:
            failed = ", ".join(GUARD_BY_KEY[k]["label"] for k in vv.get("failed_guards") or []) or "—"
            lines.append(f"| {PROTOCOL_LABELS[protocol]} | да | {seeds_s} | {vv.get('verdict')} | "
                         f"{vv.get('provisional')} | {failed} |")
    lines.append("")
    lines.append("| Гард | Порог | prefill рец. | prefill ктрл. | no-prefill рец. | no-prefill ктрл. |")
    lines.append("|---|---|---|---|---|---|")
    for g in summary["thresholds"]:
        key = g["key"]
        cells = [g["label"], f"≥ {g['threshold']}/{g['n']}"]
        for pdata in (pre, nop):
            cells.append(_fmt_count((pdata.get("guard_means") or {}).get(key), g["n"]))
            cells.append(_fmt_count((pdata.get("control_guard_means") or {}).get(key), g["n"]))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    pre_v = pre.get("verdict")
    nop_v = nop.get("verdict")
    if pre_v and nop_v:
        if pre_v.get("provisional") == nop_v.get("provisional"):
            lines.append(f"Вывод: предварительный вердикт **устойчив** к протоколу — "
                         f"prefill {pre_v.get('provisional')}, no-prefill {nop_v.get('provisional')} "
                         f"(оба по средним доступных пар).")
        else:
            lines.append(f"Вывод: предварительный вердикт **НЕ устойчив** к протоколу — "
                         f"prefill {pre_v.get('provisional')} (не пройдены: "
                         f"{', '.join(pre_v.get('failed_guards') or []) or '—'}), no-prefill "
                         f"{nop_v.get('provisional')} (не пройдены: "
                         f"{', '.join(nop_v.get('failed_guards') or []) or '—'}).")
    else:
        missing = _missing_protocol_files(summary, PROTOCOL_NO_PREFILL)
        lines.append("Вывод: для no-prefill вердикт не вычисляется — в worktree отсутствуют per-task "
                     "файлы `eval_after`" + (f" ({', '.join('`' + m + '`' for m in missing)})" if missing else "")
                     + "; устойчивость вердикта к протоколу по per-task данным не проверяема. "
                       "По доступным слайсам/фактам prefill-вердикт предварительный "
                       f"**{pre_v.get('provisional') if pre_v else '—'}** (не пройдены: "
                       f"{', '.join(pre_v.get('failed_guards') or []) if pre_v else '—'}).")
    lines.append("")

    facts = summary.get("no_prefill_facts")
    if facts:
        fmap = {(rec.get("seed"), rec.get("side")): rec
                for rec in facts.get("runs") or []}
        lines.append("### no-prefill: агрегаты постановки (не первичные файлы; не перепроверено скриптом)")
        lines.append("")
        lines.append(f"Источник: {facts.get('source', 'постановка задачи')}")
        lines.append("")
        lines.append("| Сид | Роль | Рецепт | Контроль | Δ, п.п. |")
        lines.append("|---|---|---|---|---|")
        role_specs_facts = (
            ("all", "carve-out"),
            ("r2_call", "r2_call"),
            ("r4_findings", "r4_findings"),
            ("r9_contract", "r9_contract"),
        )

        def _fact_rec(seed, side, key):
            rec = fmap.get((seed, side))
            if not rec:
                return None
            if key == "all":
                return {"ok": rec.get("ok"), "n": rec.get("n")}
            return (rec.get("by_role") or {}).get(key)

        for r in summary["seed_rows"]:
            if not r["pair_complete"]:
                continue
            for key, label in role_specs_facts:
                rr = _fact_rec(r["seed"], "recipe", key)
                cc = _fact_rec(r["seed"], "control", key)
                pre_s = _fmt_count(rr["ok"], rr["n"]) if rr else "н/д"
                ctl_s = _fmt_count(cc["ok"], cc["n"]) if cc else "н/д"
                d_s = "—"
                if rr and cc and rr.get("n"):
                    d_s = f"{(rr['ok'] - cc['ok']) / rr['n'] * 100:+.1f}"
                lines.append(f"| s{r['seed']} | {label} | {pre_s} | {ctl_s} | {d_s} |")
        lines.append("")
        fact_means = {}
        for key, label in role_specs_facts:
            rv, cv, n_val = [], [], None
            for r in summary["seed_rows"]:
                if not r["pair_complete"]:
                    continue
                rr = _fact_rec(r["seed"], "recipe", key)
                cc = _fact_rec(r["seed"], "control", key)
                if rr:
                    rv.append(rr["ok"])
                    n_val = rr["n"]
                if cc:
                    cv.append(cc["ok"])
                    if n_val is None:
                        n_val = cc["n"]
            if rv or cv:
                rm = sum(rv) / len(rv) if rv else None
                cm = sum(cv) / len(cv) if cv else None
                fact_means[key] = {
                    "n": n_val, "recipe_mean": rm, "control_mean": cm,
                    "delta_pp": (None if (rm is None or cm is None or not n_val)
                                 else (rm - cm) / n_val * 100.0),
                }
        lines.append("| Метрика | n | no-prefill рецепт (факты) | no-prefill контроль (факты) | Δ, п.п. | "
                     "prefill рецепт (расчёт) |")
        lines.append("|---|---|---|---|---|---|")
        for key, label in role_specs_facts:
            fm = fact_means.get(key)
            if not fm:
                continue
            pre_r = (pre.get("roles") or {}).get(key, {})
            delta_s = "—" if fm["delta_pp"] is None else f"{fm['delta_pp']:+.1f}"
            lines.append(
                f"| {label} | {fm['n']} | {_fmt_count(fm['recipe_mean'], fm['n'])} | "
                f"{_fmt_count(fm['control_mean'], fm['n'])} | {delta_s} | "
                f"{_fmt_count(pre_r.get('recipe_mean'), fm['n'])} |"
            )
        lines.append("")
        check_parts = []
        for key, label, gkey, threshold in (
            ("r4_findings", "r4", "r4", 8),
            ("r9_contract", "r9", "r9", 14),
            ("all", "carve-out", "carve_out", 92),
        ):
            fm = fact_means.get(key)
            if fm and fm["recipe_mean"] is not None:
                ok = fm["recipe_mean"] + 1e-9 >= threshold
                pre_m = (pre.get("guard_means") or {}).get(gkey)
                pre_txt = f" (prefill {pre_m:.1f}/{fm['n']} — {'да' if _guard_ok(pre_m, threshold) else 'нет'})" if pre_m is not None else ""
                check_parts.append(f"{label} {fm['recipe_mean']:.1f}/{fm['n']} {'≥' if ok else '<'} "
                                   f"{threshold}/{fm['n']} — {'пройден' if ok else 'не пройден'}{pre_txt}")
        if check_parts:
            lines.append("Проверяемые по role-агрегатам гарды no-prefill: " + "; ".join(check_parts) + ". "
                         "Гарды abstain, hard, traj-step и tool-call требуют разбивки r2 по подтипам "
                         "(per-task eval_after), поэтому вердикт no-prefill по агрегатам не выносится; "
                         "устойчивость вердикта к протоколу остаётся неподтверждённой.")
            lines.append("")
    return lines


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
                     + ", ".join(str(s) for s in summary["missing_raw"]) + ".")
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

    lines.extend(_render_protocols_section(summary))

    lines.append("## Разбивка по срезам (полные пары, протокол prefill)")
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
        lines.append("- Для пар " + ", ".join(str(s) for s in summary["missing_raw"])
                     + " нет сырых `*-thinkeval.json` — парный bootstrap CI по полным парам "
                       "не считается (нужны per-task файлы для всех полных пар).")
    pre_missing = _missing_protocol_files(summary, PROTOCOL_PREFILL)
    if pre_missing:
        lines.append("- В worktree отсутствуют prefill per-task файлы: "
                     + ", ".join(f"`training/runs/{m}`" for m in pre_missing)
                     + " (gitignored; per-task метрики и CI по соответствующим парам не считаются).")
    nop_missing = _missing_protocol_files(summary, PROTOCOL_NO_PREFILL)
    if nop_missing:
        lines.append("- В worktree отсутствуют no-prefill per-task файлы (`eval_after`): "
                     + ", ".join(f"`training/runs/{m}`" for m in nop_missing)
                     + "; разделы no-prefill помечены «н/д», пока эти файлы недоступны.")
    lines.append("- Уникальные промпты: в 131 оценённой строке `sft_carveout.jsonl` — "
                 f"{summary.get('unique_prompt_index_n', '—')} уникальных нормализованных промптов "
                 "(25 групп дублей, 41 лишняя строка; совпадает с offer-5 §4 и offer-6 P4). "
                 "Число **87** из ADR-019:246 получается только при наивном `prompt_by_id = {id: prompt}` "
                 "(last-wins): 12 дублирующихся id с разными промптами склеиваются; сверка в таблице "
                 "уникальных промптов приведена отдельной колонкой.")
    lines.append("- Уникальные промпты: `ok` — все повторы промпта верны; парный bootstrap по "
                 "уникальным промптам использует те же параметры, что и по задачам, и считается "
                 "только по парам сидов, где доступны оба per-task файла.")
    if summary.get("no_prefill_facts"):
        lines.append("- no-prefill role-агрегаты взяты из блока «постановка» (`no_prefill_role_facts.json`), "
                     "потому что пер-task `eval_after` в worktree отсутствуют; они не перепроверены "
                     "по первичным файлам, уникальные промпты и подтипы r2 по ним не считаются.")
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
    ap.add_argument("--no-prefill-facts", default="",
                    help="JSON с role-агрегатами no-prefill из постановки (если per-task eval_after "
                         "недоступны); по умолчанию берётся <results-dir>/no_prefill_role_facts.json, если есть")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    facts_path = a.no_prefill_facts or None
    if not facts_path:
        cand = Path(a.results_dir) / "no_prefill_role_facts.json"
        if cand.exists():
            facts_path = str(cand)
    summary = summarize(a.results_dir, a.runs_dir, seeds=seeds, n_boot=a.bootstrap,
                        bootstrap_seed=a.seed, alpha=a.alpha,
                        no_prefill_facts=facts_path)
    md = render_markdown(summary)
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_md).write_text(md, encoding="utf-8")
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        # сырые per-task словари в JSON-сводку не кладём
        def _strip_raw_fields(obj):
            if isinstance(obj, dict):
                return {
                    k: _strip_raw_fields(val)
                    for k, val in obj.items()
                    if k not in ("recipe_raw", "control_raw", "protocol_raw", "prompt_ok")
                }
            if isinstance(obj, list):
                return [_strip_raw_fields(x) for x in obj]
            return obj

        clean = _strip_raw_fields(dict(summary))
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
    for protocol in PROTOCOLS:
        ps = summary["protocols"][protocol]
        pv = ps.get("verdict")
        u = ps.get("unique")
        verdict_s = (f"{pv['verdict']} (предв. {pv['provisional']})" if pv else "н/д")
        unique_s = (f"{u['paired_recipe_mean_ok']}/{u['n']} рец. vs "
                    f"{u['paired_control_mean_ok']}/{u['n']} ктрл."
                    if u and u.get("paired_recipe_mean_ok") is not None
                    and u.get("paired_control_mean_ok") is not None else "н/д")
        print(f"  {protocol}: вердикт {verdict_s}; уникальные промпты {unique_s}")
    print(f"Отчёт: {a.out_md}")
    if a.out_json:
        print(f"JSON:   {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
