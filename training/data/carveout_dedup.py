#!/usr/bin/env python3
"""Дедупликация carve-out eval-набора и пересчёт thinkeval-метрик.

Задача (offer-5, аудит дублей carve-out):
  * разобрать происхождение дублей в training/data/sft_carveout.jsonl;
  * собрать канонический eval-набор training/data/sft_carveout_unique.jsonl
    (один представитель на уникальный промпт, поле count);
  * пересчитать метрики на 131 оцениваемой строке и на уникальных промптах
    по training/runs/ax199-*-prefill-thinkeval.json.

Исходные данные не изменяются. Скрипт по умолчанию пишет только
training/data/sft_carveout_unique.jsonl (детерминированно из sft_carveout.jsonl);
--no-write отключает запись.

  python3 training/data/carveout_dedup.py

Правила: ADR-017 D2–D4 (чистые наборы, near-duplicate по промпту целиком, уникальность id;
коллизия id v1/v1.1), ADR-019:211-215 (предрегистрированные гарды на 131 строке, пороги не
подгоняются post hoc), AD-7/C-12 (данные вне git, версия по sha256, исходник не меняется).
Отчёт: training/results/carveout_dedup_analysis.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "training" / "data"
DEFAULT_RUNS_DIR = ROOT / "training" / "runs"
DEFAULT_RESULTS_DIR = ROOT / "training" / "results"
SOURCE_NAME = "sft_carveout.jsonl"
UNIQUE_NAME = "sft_carveout_unique.jsonl"
STOP_ROLE = "decide_next_step"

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
DERIVED_ABSTAIN = "carve-out/r2/abstain (plain+hard)"
DERIVED_TOOL_CALL = "carve-out/r2/tool-call (derived)"

# Предрегистрированные гарды ADR-019 (ключ, срез, порог-число, знаменатель).
GUARD_SPECS = [
    ("abstain", DERIVED_ABSTAIN, 14, 18),
    ("hard", HARD, 31, 33),
    ("traj", TRAJ, 16, 18),
    ("tool_call", DERIVED_TOOL_CALL, 64, 82),
    ("r4", R4, 8, 16),
    ("r9", R9, 14, 15),
    ("carve_out", CARVEOUT, 92, 131),
]

# Пары для парного bootstrap: (метка, рецепт, контроль). Для s2027 парный
# контроль в worktree не имеет thinkeval-строк (см. отчёт), поэтому добавлены
# доступные базовые контроли; отсутствие явно печатается.
PAIRS = [
    ("s1337-t5c vs paired control sft1463c-s1337",
     "ax199-abstain-s1337-t5c-prefill", "ax199-sft1463c-s1337-prefill"),
    ("s2027-t5c vs s1337 control (baseline_runs-артефакт)",
     "ax199-abstain-s2027-t5c-prefill", "ax199-sft1463c-s1337-prefill"),
    ("s2027-t5c vs base sft-s2027",
     "ax199-abstain-s2027-t5c-prefill", "ax199-sft-s2027-prefill"),
    ("s1337-t5c vs base sft-s1337",
     "ax199-abstain-s1337-t5c-prefill", "ax199-sft-s1337-prefill"),
]


def jline(x: dict) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def normalize_prompt(text: str) -> str:
    """Нормализация пробелов («по нормализации пробелов»)."""
    return re.sub(r"\s+", " ", text.strip())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def occ(ids) -> list[str]:
    """Уникальные ключи с суффиксами #0/#1 для повторяющихся id (как в слайсере)."""
    seen: dict[str, int] = collections.defaultdict(int)
    out = []
    for i in ids:
        out.append(f"{i}#{seen[i]}")
        seen[i] += 1
    return out


def prompt_groups(rows: list[dict]) -> tuple[list[list[int]], list[str], dict[int, int]]:
    """Группы индексов строк с одинаковым нормализованным промптом (порядок первого появления)."""
    by_key: dict[str, list[int]] = {}
    order: list[str] = []
    for i, r in enumerate(rows):
        key = normalize_prompt(r["prompt"])
        if key not in by_key:
            by_key[key] = []
            order.append(key)
        by_key[key].append(i)
    groups = [by_key[k] for k in order]
    idx_to_group = {i: gi for gi, g in enumerate(groups) for i in g}
    return groups, order, idx_to_group


# --------------------------------------------------------------------------- 1. происхождение дублей

def analyze_origin(all_rows: list[dict], eval_rows: list[dict]) -> dict:
    dns_rows = [r for r in all_rows if r.get("role") == STOP_ROLE]
    groups, order, _ = prompt_groups(eval_rows)
    by_id: dict[str, list[dict]] = collections.defaultdict(list)
    for r in eval_rows:
        by_id[r["id"]].append(r)
    dup_ids = {k: v for k, v in by_id.items() if len(v) > 1}

    id_details = []
    for rid, rows in sorted(dup_ids.items()):
        prompts_same = len({r["prompt"] for r in rows}) == 1
        targets_same = len({json.dumps(r.get("target"), ensure_ascii=False, sort_keys=True) for r in rows}) == 1
        tasks_same = len({json.dumps(r.get("task"), ensure_ascii=False, sort_keys=True) for r in rows}) == 1
        id_details.append({
            "id": rid,
            "n": len(rows),
            "sources": sorted({r["source"] for r in rows}),
            "prompts_equal": prompts_same,
            "targets_equal": targets_same,
            "tasks_equal": tasks_same,
            "prompt_norm_equal": len({normalize_prompt(r["prompt"]) for r in rows}) == 1,
        })

    prompt_details = []
    for g in groups:
        if len(g) <= 1:
            continue
        rows = [eval_rows[i] for i in g]
        prompt_details.append({
            "count": len(rows),
            "ids": [r["id"] for r in rows],
            "roles": sorted({r["role"] for r in rows}),
            "sources": sorted({r["source"] for r in rows}),
            "same_target": len({json.dumps(r.get("target"), ensure_ascii=False, sort_keys=True) for r in rows}) == 1,
            "same_task": len({json.dumps(r.get("task"), ensure_ascii=False, sort_keys=True) for r in rows}) == 1,
            "prompt_head": normalize_prompt(rows[0]["prompt"])[:90],
        })
    prompt_details.sort(key=lambda x: (-x["count"], x["ids"][0]))

    # Разложение 41 лишней строки: повторы внутри одного id + одинаковый промпт у разных id.
    within_id_extra = 0
    cross_id_extra = 0
    groups_multi_id = 0
    groups_same_id = 0
    for g in groups:
        if len(g) <= 1:
            continue
        ids = [eval_rows[i]["id"] for i in g]
        if len(set(ids)) == 1:
            groups_same_id += 1
        else:
            groups_multi_id += 1
        within_id_extra += len(g) - len(set(ids))
        cross_id_extra += len(set(ids)) - 1

    # Альтернативные «схлопывания id» — откуда берётся число 87.
    id_last: dict[str, dict] = {}
    id_first: dict[str, dict] = {}
    for r in eval_rows:
        id_last[r["id"]] = r
        id_first.setdefault(r["id"], r)
    uniq_prompts_id_last = len({normalize_prompt(r["prompt"]) for r in id_last.values()})
    uniq_prompts_id_first = len({normalize_prompt(r["prompt"]) for r in id_first.values()})

    hist = collections.Counter(len(g) for g in groups)
    return {
        "all_rows": len(all_rows),
        "all_unique_ids": len({r["id"] for r in all_rows}),
        "all_unique_prompts": len({normalize_prompt(r["prompt"]) for r in all_rows}),
        "all_roles": dict(collections.Counter(r["role"] for r in all_rows)),
        "all_sources": dict(collections.Counter(r["source"] for r in all_rows)),
        "dns_rows": len(dns_rows),
        "dns_unique_ids": len({r["id"] for r in dns_rows}),
        "dns_unique_prompts": len({normalize_prompt(r["prompt"]) for r in dns_rows}),
        "dns_prompt_overlap": len({normalize_prompt(r["prompt"]) for r in dns_rows} &
                                  {normalize_prompt(r["prompt"]) for r in eval_rows}),
        "eval_rows": len(eval_rows),
        "eval_unique_ids": len({r["id"] for r in eval_rows}),
        "eval_unique_prompts": len(groups),
        "eval_roles": dict(collections.Counter(r["role"] for r in eval_rows)),
        "eval_sources": dict(collections.Counter(r["source"] for r in eval_rows)),
        "unique_reps_roles": dict(collections.Counter(eval_rows[g[0]]["role"] for g in groups)),
        "unique_reps_sources": dict(collections.Counter(eval_rows[g[0]]["source"] for g in groups)),
        "dup_id_groups": len(dup_ids),
        "dup_id_extra_rows": len(eval_rows) - len(by_id),
        "dup_id_diff_prompt": sum(1 for x in id_details if not x["prompt_norm_equal"]),
        "dup_id_same_prompt": sum(1 for x in id_details if x["prompt_norm_equal"]),
        "dup_id_details": id_details,
        "prompt_dup_groups": len(prompt_details),
        "prompt_dup_extra_rows": len(eval_rows) - len(groups),
        "prompt_max_copies": max(len(g) for g in groups),
        "prompt_size_hist": dict(sorted(hist.items())),
        "prompt_dup_details": prompt_details,
        "prompt_groups_multi_id": groups_multi_id,
        "prompt_groups_same_id": groups_same_id,
        "prompt_extra_within_id": within_id_extra,
        "prompt_extra_cross_id": cross_id_extra,
        "prompt_groups_mixed_sources": sum(
            1 for g in groups if len({eval_rows[i]["source"] for i in g}) > 1),
        "id_last_collapse_rows": len(id_last),
        "id_last_collapse_unique_prompts": uniq_prompts_id_last,
        "id_first_collapse_rows": len(id_first),
        "id_first_collapse_unique_prompts": uniq_prompts_id_first,
    }


def print_origin(origin: dict) -> None:
    print("=" * 78)
    print("1. ПРОИСХОЖДЕНИЕ ДУБЛЕЙ")
    print("=" * 78)
    print(f"Файл {SOURCE_NAME}: {origin['all_rows']} строк; "
          f"{origin['all_unique_ids']} уник. id; {origin['all_unique_prompts']} уник. промптов; "
          f"роли={origin['all_roles']}; источники={origin['all_sources']}")
    print(f"  Отброшено как {STOP_ROLE}: {origin['dns_rows']} строк "
          f"({origin['dns_unique_ids']} id, {origin['dns_unique_prompts']} уник. промптов; "
          f"пересечение промптов с non-dns={origin['dns_prompt_overlap']})")
    print(f"  Оцениваемых (non-dns) строк: {origin['eval_rows']} "
          f"роли={origin['eval_roles']} источники={origin['eval_sources']}")
    print(f"  Уникальных id: {origin['eval_unique_ids']} "
          f"(групп дублей id={origin['dup_id_groups']}, лишних строк={origin['dup_id_extra_rows']})")
    print(f"    дубли id с РАЗНЫМ промптом: {origin['dup_id_diff_prompt']}; "
          f"с ОДИНАКОВЫМ промптом: {origin['dup_id_same_prompt']}")
    print(f"  Уникальных промптов (нормализация пробелов): {origin['eval_unique_prompts']} "
          f"(групп дублей={origin['prompt_dup_groups']}, лишних строк={origin['prompt_dup_extra_rows']}, "
          f"max копий={origin['prompt_max_copies']}, гистограмма размеров={origin['prompt_size_hist']})")
    print(f"  Разложение лишних строк промптов: внутри одного id={origin['prompt_extra_within_id']}, "
          f"одинаковый промпт у разных id={origin['prompt_extra_cross_id']} "
          f"(групп с >1 id={origin['prompt_groups_multi_id']}, "
          f"только один id={origin['prompt_groups_same_id']})")
    print(f"  Групп промптов, смешанных по источнику v1/v1.1: {origin['prompt_groups_mixed_sources']}")
    print(f"  Репрезентанты 90 уник. промптов: роли={origin['unique_reps_roles']} "
          f"источники={origin['unique_reps_sources']}")
    print("\n  Дубли id (12 групп):")
    for d in origin["dup_id_details"]:
        same = "prompt=равен" if d["prompts_equal"] else "prompt=РАЗНЫЙ"
        print(f"    {d['id']}: n={d['n']} sources={d['sources']} {same} "
              f"target={'=' if d['targets_equal'] else '≠'} task={'=' if d['tasks_equal'] else '≠'}")
    print("\n  Дубли промптов (25 групп):")
    for d in origin["prompt_dup_details"]:
        print(f"    n={d['count']:2d} ids={d['ids']} roles={d['roles']} sources={d['sources']} "
              f"target={'=' if d['same_target'] else '≠'} task={'=' if d['same_task'] else '≠'} "
              f"obs~={d['prompt_head'][:60]!r}")
    print("\n  Проверка «87»: после схлопывания по id (last-wins) "
          f"{origin['id_last_collapse_rows']} строк -> {origin['id_last_collapse_unique_prompts']} уник. промптов; "
          f"first-wins -> {origin['id_first_collapse_unique_prompts']}. "
          "Это артефакт слияния id↔prompt; на 131 строке — 90 уник. промптов.")


# --------------------------------------------------------------------------- 2. канонический unique набор

def build_unique(eval_rows: list[dict]) -> tuple[list[dict], list[list[int]], list[str]]:
    groups, order, _ = prompt_groups(eval_rows)
    unique_rows = []
    for gi, g in enumerate(groups):
        rep = dict(eval_rows[g[0]])
        rep["count"] = len(g)
        unique_rows.append(rep)
    return unique_rows, groups, order


def write_unique(path: Path, unique_rows: list[dict], eval_rows: list[dict],
                 groups: list[list[int]], order: list[str]) -> dict:
    text = "\n".join(jline(r) for r in unique_rows) + "\n"
    data = text.encode("utf-8")
    if path.exists():
        old = path.read_bytes()
        status = "unchanged" if old == data else "updated"
    else:
        status = "created"
    path.write_bytes(data)

    # Инварианты.
    assert len(unique_rows) == len(groups)
    assert sum(r["count"] for r in unique_rows) == len(eval_rows)
    keys = [normalize_prompt(r["prompt"]) for r in unique_rows]
    assert len(set(keys)) == len(keys)
    assert set(keys) == set(order)
    assert all(r["count"] == len(g) for r, g in zip(unique_rows, groups))
    for r, g in zip(unique_rows, groups):
        assert r["id"] == eval_rows[g[0]]["id"]
        assert r["prompt"] == eval_rows[g[0]]["prompt"]
    return {
        "path": str(path),
        "status": status,
        "rows": len(unique_rows),
        "sha256": sha256_bytes(data),
        "bytes": len(data),
        "count_hist": dict(sorted(collections.Counter(r["count"] for r in unique_rows).items())),
    }


# --------------------------------------------------------------------------- слайсы и thinkeval

def build_slice_index(root: Path, eval_rows: list[dict]) -> dict[str, list[str]]:
    """Срезы carve-out как в training/ax199_slices_3seed.py / replicate_summary.py."""
    rules_path = root / "training" / "results" / "rules_carveout.json"
    cv_path = root / "training" / "data" / "sft_carveout.jsonl"
    if not rules_path.exists() or not cv_path.exists():
        return {}
    ru_rows = json.loads(rules_path.read_text(encoding="utf-8"))["rows"]
    cv_rows = load_jsonl(cv_path)
    ru_keys = occ([r["id"] for r in ru_rows])
    cv_keys = occ([r["id"] for r in cv_rows])
    if ru_keys != cv_keys:
        raise ValueError("порядок rules_carveout.json не совпадает с порядком sft_carveout.jsonl")
    rules = dict(zip(ru_keys, ru_rows))
    prompt_by_key = dict(zip(ru_keys, [r["prompt"] for r in cv_rows]))

    v11_path = root / "evals" / "archspine-sim" / "v1.1" / "tasks" / "train.jsonl"
    by_prompt = {}
    if v11_path.exists():
        for line in v11_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("prompt"):
                by_prompt[t["prompt"]] = t.get("subtype")

    def sub_of(rid: str):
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
        return "abstain_v1" if (prompt_by_key.get(rid) and
                                rules.get(rid, {}).get("raw", "").strip() == "null") else "r2_v1_other"

    idx: dict[str, list[str]] = collections.defaultdict(list)
    for role, name in (("r2_call", R2_CALL), ("r4_findings", R4), ("r9_contract", R9)):
        idx[name] = [k for k, r in rules.items() if r.get("role") == role]
    for st in ("paraphrase_v1.1", "paraphrase_v1", "distractor", "abstain_plain",
               "abstain_hard", "r2_v1_other", "traj-step", "lint", "registry"):
        idx[f"carve-out/r2/{st}"] = [k for k in idx[R2_CALL] if sub_of(k) == st]
    idx[HARD] = [k for k in idx[R2_CALL] if sub_of(k) in ("paraphrase_v1.1", "distractor")]
    idx[CARVEOUT] = list(rules.keys())
    idx[DERIVED_ABSTAIN] = idx[ABSTAIN_PLAIN] + idx[ABSTAIN_HARD]
    abstain_set = set(idx[DERIVED_ABSTAIN])
    idx[DERIVED_TOOL_CALL] = [k for k in idx[R2_CALL] if k not in abstain_set]

    eval_key_set = set(occ([r["id"] for r in eval_rows]))
    return {name: [k for k in keys if k in eval_key_set] for name, keys in idx.items()}


def load_run(path: Path, eval_keys: list[str]) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    if occ([r["id"] for r in rows]) != eval_keys:
        raise ValueError(f"{path.name}: порядок id не совпадает с carve-out возле {rows[:1]}")
    if len(rows) != len(eval_keys):
        raise ValueError(f"{path.name}: n={len(rows)} != {len(eval_keys)}")
    oks = {k: bool(r.get("ok")) for k, r in zip(eval_keys, rows)}
    return {"path": path.name, "meta": data, "oks": oks, "rows": rows}


def run_row_metrics(run: dict, eval_rows: list[dict], groups: list[list[int]],
                    eval_keys: list[str]) -> dict:
    keys = eval_keys
    oks = run["oks"]
    row_ok = sum(1 for k in keys if oks[k])
    n = len(keys)
    # Уникальные промпты: один представитель на группу; проверяем однородность ok.
    het = 0
    uniq_ok = 0
    uniq_mean = 0.0
    for g in groups:
        g_oks = [oks[keys[i]] for i in g]
        if len(set(g_oks)) > 1:
            het += 1
        uniq_ok += int(g_oks[0])
        uniq_mean += sum(g_oks) / len(g_oks)
    # legacy-87: схлопывание id c last-wins, затем уникальные промпты.
    id_last = {}
    for i, r in enumerate(eval_rows):
        id_last[r["id"]] = i
    legacy_prompts = {}
    for i in id_last.values():
        legacy_prompts[normalize_prompt(eval_rows[i]["prompt"])] = keys[i]
    legacy87_ok = sum(1 for k in legacy_prompts.values() if oks[k])
    return {
        "run": run["path"],
        "n": n,
        "ok": row_ok,
        "acc": row_ok / n if n else None,
        "n_unique": len(groups),
        "ok_unique": uniq_ok,
        "acc_unique": uniq_ok / len(groups) if groups else None,
        "ok_unique_group_mean": uniq_mean,
        "hetero_prompt_groups": het,
        "n_legacy87": len(legacy_prompts),
        "ok_legacy87": legacy87_ok,
        "acc_legacy87": legacy87_ok / len(legacy_prompts) if legacy_prompts else None,
        "by_role": run["meta"].get("by_role"),
    }


def guard_counts(oks: dict[str, bool], slice_idx: dict[str, list[str]],
                 eval_rows: list[dict], eval_keys: list[str]) -> dict:
    key_to_row = dict(zip(eval_keys, eval_rows))
    out = {}
    for name, metric, threshold, n_orig in GUARD_SPECS:
        ks = slice_idx.get(metric, [])
        row_ok = sum(1 for k in ks if oks[k])
        # within-slice dedup по нормализованному промпту
        pg: dict[str, list[str]] = collections.OrderedDict()
        for k in ks:
            pk = normalize_prompt(key_to_row[k]["prompt"])
            pg.setdefault(pk, []).append(k)
        up_ok = sum(1 for v in pg.values() if oks[v[0]])
        het = sum(1 for v in pg.values() if len({oks[k] for k in v}) > 1)
        n_u = len(pg)
        scaled_exact = threshold * n_u / n_orig if n_orig else 0.0
        out[name] = {
            "metric": metric,
            "threshold": threshold,
            "n_orig": n_orig,
            "rows_n": len(ks),
            "rows_ok": row_ok,
            "rows_acc": row_ok / len(ks) if ks else None,
            "unique_n": n_u,
            "unique_ok": up_ok,
            "unique_acc": up_ok / n_u if n_u else None,
            "unique_hetero": het,
            "threshold_prop": threshold / n_orig if n_orig else None,
            "threshold_scaled_exact": scaled_exact,
            "threshold_scaled_ceil": math.ceil(scaled_exact - 1e-12),
            "rows_pass": row_ok + 1e-9 >= threshold,
            "unique_pass": up_ok + 1e-9 >= scaled_exact,
            "unique_pass_ceil": up_ok >= math.ceil(scaled_exact - 1e-12),
        }
    return out


def _quantile(sorted_vals, q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_mean_ci(values: list[float], n_boot: int = 10000, seed: int = 1337,
                      alpha: float = 0.05) -> dict:
    vals = sorted(float(v) for v in values)
    mean = sum(vals) / len(vals)
    n = len(vals)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return {"mean": mean, "ci_lo": _quantile(means, alpha / 2.0),
            "ci_hi": _quantile(means, 1.0 - alpha / 2.0), "n": n}


def paired_stats(recipe: dict, control: dict, eval_keys: list[str], groups: list[list[int]],
                 n_boot: int = 10000, seed: int = 1337) -> dict:
    ro, co = recipe["oks"], control["oks"]
    row_deltas = [int(ro[k]) - int(co[k]) for k in eval_keys]
    row_mean = sum(row_deltas) / len(row_deltas)
    # Кластерный (по промптам) bootstrap: одна единица — уникальный промпт.
    prompt_deltas = []
    for g in groups:
        ds = [int(ro[eval_keys[i]]) - int(co[eval_keys[i]]) for i in g]
        prompt_deltas.append(sum(ds) / len(ds))
    prompt_mean = sum(prompt_deltas) / len(prompt_deltas)
    rb = bootstrap_mean_ci(row_deltas, n_boot=n_boot, seed=seed)
    pb = bootstrap_mean_ci(prompt_deltas, n_boot=n_boot, seed=seed)
    # Кластерный bootstrap строковой дельты: ресемплим 90 промпт-кластеров,
    # внутри кластера сохраняем все строки и взвешиваем по их числу.
    cluster_sizes = [len(g) for g in groups]
    cluster_deltas = [sum(row_deltas[i] for i in g) for g in groups]
    rng = random.Random(seed)
    cmeans = []
    for _ in range(n_boot):
        tot = 0.0
        cnt = 0
        for _ in range(len(groups)):
            ci = rng.randrange(len(groups))
            tot += cluster_deltas[ci]
            cnt += cluster_sizes[ci]
        cmeans.append(tot / cnt)
    cmeans.sort()
    cb = {"ci_lo": _quantile(cmeans, 0.025), "ci_hi": _quantile(cmeans, 0.975),
          "n_clusters": len(groups)}
    return {
        "recipe": recipe["path"],
        "control": control["path"],
        "rows": {
            "n": len(row_deltas),
            "recipe_ok": sum(int(ro[k]) for k in eval_keys),
            "control_ok": sum(int(co[k]) for k in eval_keys),
            "delta_pp": row_mean * 100.0,
            "ci95_pp": [rb["ci_lo"] * 100.0, rb["ci_hi"] * 100.0],
        },
        "unique_prompts": {
            "n": len(prompt_deltas),
            "delta_pp": prompt_mean * 100.0,
            "ci95_pp": [pb["ci_lo"] * 100.0, pb["ci_hi"] * 100.0],
        },
        "cluster_rows": {
            "n_clusters": cb["n_clusters"],
            "delta_pp": row_mean * 100.0,
            "ci95_pp": [cb["ci_lo"] * 100.0, cb["ci_hi"] * 100.0],
        },
    }


def analyze_runs(runs_dir: Path, eval_rows: list[dict], groups: list[list[int]],
                 eval_keys: list[str], slice_idx: dict[str, list[str]],
                 n_boot: int = 10000, seed: int = 1337) -> dict:
    paths = sorted(runs_dir.glob("ax199-*-prefill-thinkeval.json"))
    runs = {}
    metrics = {}
    for p in paths:
        try:
            run = load_run(p, eval_keys)
        except ValueError as exc:
            print(f"  ПРОПУСК {p.name}: {exc}")
            continue
        name = p.name[:-len("-thinkeval.json")]
        runs[name] = run
        metrics[name] = run_row_metrics(run, eval_rows, groups, eval_keys)

    print("\n" + "=" * 78)
    print("3. ПЕРЕСЧЁТ THINKEVAL: 131 СТРОКА vs УНИКАЛЬНЫЕ ПРОМПТЫ")
    print("=" * 78)
    print(f"Найдено prefill-thinkeval-файлов: {len(runs)} (из {len(paths)}); "
          f"уникальных промптов={len(groups)}, уникальных id={len({r['id'] for r in eval_rows})}")
    header = (f"{'прогон':42s} {'rows':>9s} {'acc':>6s} {'uniq90':>9s} {'acc':>6s} "
              f"{'legacy87':>9s} {'acc':>6s} het")
    print(header)
    for name, m in metrics.items():
        print(f"{name:42s} {m['ok']:3d}/{m['n']:<3d} {m['acc']:.4f} "
              f"{m['ok_unique']:3d}/{m['n_unique']:<3d} {m['acc_unique']:.4f} "
              f"{m['ok_legacy87']:3d}/{m['n_legacy87']:<3d} {m['acc_legacy87']:.4f} "
              f"{m['hetero_prompt_groups']}")

    # Гарды на строках и на уникальных промптах для ключевых прогонов.
    guard_rows = {}
    for name, run in runs.items():
        guard_rows[name] = guard_counts(run["oks"], slice_idx, eval_rows, eval_keys) if slice_idx else {}

    key_runs = [
        "ax199-abstain-s1337-t5c-prefill",
        "ax199-abstain-s2027-t5c-prefill",
        "ax199-sft1463c-s1337-prefill",
        "ax199-sft-s1337-prefill",
        "ax199-sft-s2027-prefill",
    ]
    print("\nГарды ADR-019: строки (131-протокол) vs уникальные промпты внутри среза.")
    print("Порог на уникальных промптах масштабирован пропорционально n_unique (threshold*nu/n0);")
    print("в скобках — ceil; оба варианта показаны для r4 (граница).")
    if slice_idx:
        # Сводная таблица по ключевым прогонам.
        for name in key_runs:
            if name not in guard_rows:
                print(f"  {name}: НЕТ thinkeval-строк в worktree")
                continue
            print(f"\n  {name}:")
            for gname, _, threshold, n0 in GUARD_SPECS:
                g = guard_rows[name][gname]
                print(f"    {gname:10s} rows {g['rows_ok']:3d}/{g['rows_n']:3d}={g['rows_acc']:.3f} "
                      f"{'PASS' if g['rows_pass'] else 'FAIL'} | "
                      f"uniq {g['unique_ok']:3d}/{g['unique_n']:3d}={g['unique_acc']:.3f} "
                      f"thr={g['threshold_scaled_exact']:.2f} (ceil {g['threshold_scaled_ceil']}) "
                      f"{'PASS' if g['unique_pass'] else 'FAIL'}")
        # Средние рецепта по 2 полным сидам (гарды считаются по среднему на сид).
        r_ok = [n for n in ("ax199-abstain-s1337-t5c-prefill", "ax199-abstain-s2027-t5c-prefill") if n in guard_rows]
        if len(r_ok) == 2:
            print("\n  Средние рецепта TUNE-5c (2 доступных сида 1337, 2027) и вердикт-чувствительность:")
            all_pass_rows = True
            all_pass_uniq = True
            for gname, _, threshold, n0 in GUARD_SPECS:
                gs = [guard_rows[n][gname] for n in r_ok]
                rows_mean = sum(g["rows_ok"] for g in gs) / len(gs)
                uniq_mean = sum(g["unique_ok"] for g in gs) / len(gs)
                scaled = threshold * gs[0]["unique_n"] / n0
                pr = rows_mean + 1e-9 >= threshold
                pu = uniq_mean + 1e-9 >= scaled
                all_pass_rows &= pr
                all_pass_uniq &= pu
                print(f"    {gname:10s} mean rows={rows_mean:.2f}/{n0} thr={threshold} {'PASS' if pr else 'FAIL'} | "
                      f"mean uniq={uniq_mean:.2f}/{gs[0]['unique_n']} thr_prop={scaled:.2f} {'PASS' if pu else 'FAIL'}")
            print(f"  Все гарды на строках: {'PASS' if all_pass_rows else 'FAIL'}; "
                  f"на уникальных промптах (пропорц. порог): {'PASS' if all_pass_uniq else 'FAIL'} "
                  "(официальный вердикт всё равно по предрегистрированному 131-протоколу)")

    print(f"\nПарный bootstrap Δ (рецепт − контроль), 95% CI, B={n_boot} seed={seed}:")
    pairs_out = []
    for label, rname, cname in PAIRS:
        if rname not in runs or cname not in runs:
            missing = [x for x in (rname, cname) if x not in runs]
            print(f"  {label}: НЕДОСТУПНО (нет thinkeval: {missing})")
            pairs_out.append({"label": label, "recipe": rname, "control": cname,
                              "available": False, "missing": missing})
            continue
        st = paired_stats(runs[rname], runs[cname], eval_keys, groups, n_boot=n_boot, seed=seed)
        st.update({"label": label, "available": True})
        pairs_out.append(st)
        print(f"  {label}")
        print(f"    строки: n={st['rows']['n']} {st['rows']['recipe_ok']}/{st['rows']['n']} vs "
              f"{st['rows']['control_ok']}/{st['rows']['n']} Δ={st['rows']['delta_pp']:+.1f} "
              f"[{st['rows']['ci95_pp'][0]:+.1f}; {st['rows']['ci95_pp'][1]:+.1f}]")
        print(f"    уник. промпты: n={st['unique_prompts']['n']} Δ={st['unique_prompts']['delta_pp']:+.1f} "
              f"[{st['unique_prompts']['ci95_pp'][0]:+.1f}; {st['unique_prompts']['ci95_pp'][1]:+.1f}]")
        print(f"    кластерный bootstrap (90 промптов, строковзвеш.): Δ={st['cluster_rows']['delta_pp']:+.1f} "
              f"[{st['cluster_rows']['ci95_pp'][0]:+.1f}; {st['cluster_rows']['ci95_pp'][1]:+.1f}]")

    # Отсутствующий парный контроль s2027: агрегат из result JSON.
    s2027_ctrl_json = DEFAULT_RESULTS_DIR / "ax199_sft1463c_s2027.json"
    s2027_ctrl_note = None
    if s2027_ctrl_json.exists():
        d = json.loads(s2027_ctrl_json.read_text(encoding="utf-8"))
        agg = None
        for s in d.get("slices", []):
            if s.get("slice") == CARVEOUT:
                agg = s
                break
        s2027_ctrl_note = {
            "exists": True,
            "runs": d.get("runs"),
            "agregate_carveout": agg.get("model_seeds") if agg else None,
            "reason": "thinkeval-строки парного контроля s2027 (ax199-sft1463c-s2027-prefill) "
                      "в worktree отсутствуют; уникальные промпты по ним не пересчитываются",
        }
        print(f"\n  Парный контроль s2027: thinkeval-строки отсутствуют; "
              f"агрегат из ax199_sft1463c_s2027.json: {s2027_ctrl_note['agregate_carveout']}")

    return {
        "runs": {name: {k: v for k, v in m.items()} for name, m in metrics.items()},
        "guards": guard_rows,
        "pairs": pairs_out,
        "s2027_control": s2027_ctrl_note,
        "bootstrap": {"n_boot": n_boot, "seed": seed, "alpha": 0.05},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Дедупликация carve-out и пересчёт thinkeval-метрик")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--unique-out", default="", help="путь для sft_carveout_unique.jsonl (по умолчанию в data-dir)")
    ap.add_argument("--no-write", action="store_true", help="не писать unique-файл")
    ap.add_argument("--json-out", default="", help="сохранить сводку в JSON (опционально)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    src = data_dir / SOURCE_NAME
    all_rows = load_jsonl(src)
    eval_rows = [r for r in all_rows if r.get("role") != STOP_ROLE]
    eval_keys = occ([r["id"] for r in eval_rows])

    src_sha = sha256_file(src)
    origin = analyze_origin(all_rows, eval_rows)
    print_origin(origin)

    unique_rows, groups, order = build_unique(eval_rows)
    unique_path = Path(args.unique_out) if args.unique_out else data_dir / UNIQUE_NAME
    print("\n" + "=" * 78)
    print("2. КАНОНИЧЕСКИЙ УНИКАЛЬНЫЙ EVAL-НАБОР")
    print("=" * 78)
    print(f"Исходник {src} sha256={src_sha} (не изменяется)")
    if args.no_write:
        info = {"path": str(unique_path), "status": "not written (--no-write)",
                "rows": len(unique_rows),
                "sha256": sha256_bytes(("\n".join(jline(r) for r in unique_rows) + "\n").encode("utf-8")),
                "count_hist": dict(sorted(collections.Counter(r["count"] for r in unique_rows).items()))}
    else:
        info = write_unique(unique_path, unique_rows, eval_rows, groups, order)
    print(f"Unique: {info['path']} статус={info['status']} rows={info['rows']} "
          f"bytes={info.get('bytes')} sha256={info['sha256']} count_hist={info['count_hist']}")
    print(f"Инварианты: sum(count)={sum(r['count'] for r in unique_rows)} == {len(eval_rows)}; "
          f"уник. промптов={len(unique_rows)}; исходник после чтения sha256={sha256_file(src)} "
          f"{'OK' if sha256_file(src) == src_sha else 'ИЗМЕНИЛСЯ!'}")

    slice_idx = build_slice_index(ROOT, eval_rows)
    metrics = analyze_runs(Path(args.runs_dir), eval_rows, groups, eval_keys, slice_idx,
                           n_boot=args.bootstrap, seed=args.seed)

    out = {
        "source": str(src),
        "source_sha256": src_sha,
        "origin": origin,
        "unique": info,
        "n_eval": len(eval_rows),
        "n_unique_prompts": len(unique_rows),
        "n_unique_ids": len({r["id"] for r in eval_rows}),
        "metrics": metrics,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"\nJSON-сводка: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
