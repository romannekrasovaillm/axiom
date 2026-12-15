#!/usr/bin/env python3
"""Независимый read-only аудит утечек carve-out и дублей в SFT-наборах.

Запуск (из корня репозитория):
    python3 training/data/data_audit.py
    python3 training/data/data_audit.py --extra abstain_train_clean=/tmp/abstain_train.jsonl

Скрипт только читает training/data/*.jsonl и manifest_clean.json; данные не меняет.
Проверяется:
  1) точное совпадение промптов carve-out <-> train: raw, нормализация
     (пробелы/регистр) + sha256 нормализованной строки;
  2) частичное совпадение: шинглы 8 слов (нормализованные слова) — по полному
     промпту и по «содержательной» части (шаблонные шинглы, встречающиеся
     >=10 % уникальных carve-out промптов, исключены: иначе общий префикс
     контракта r2 даёт ложное пересечение у всех r2-строк);
  3) дубли внутри train: одинаковые prompt (raw и нормализованный), одинаковые
     строки/записи, плюс кросс-файловые дубли модели A;
  4) сверка sha256 present-файлов с manifest_clean.json.

Граница записи ADR-176 экземпляра: training/data/**, training/results/**.
Запрошенный в offer-6 путь training/data_audit.py вне allow_paths, поэтому
скрипт лежит в training/data/data_audit.py (вопрос q-9 опубликован на доске).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "training" / "data"

NGRAM = 8
BOILER_FRACTION = 0.10
HIGH_JACCARD = 0.50
HIGH_COVERAGE = 0.50

STOP_ROLE_DNS = "decide_next_step"
CLEAN_MODEL_A = ("sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl")
CLEAN_FILES = (*CLEAN_MODEL_A, "dns_train_clean.jsonl")
OPTIONAL_FILES = ("abstain_train_clean.jsonl", "r4_extra_clean.jsonl")
RAW_FILES = ("sft_train.jsonl", "sft_train_aug.jsonl", "aug2_roles.jsonl", "dns_train.jsonl")

WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_prompt(text: str) -> str:
    """Нормализация пробелов и регистра (как в clean_split, но с регистром)."""
    return re.sub(r"\s+", " ", text.strip().lower())


def norm_sha256(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def shingles(text: str, n: int = NGRAM) -> set[str]:
    toks = words(text)
    if len(toks) < n:
        return set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def canonical_row(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class CarveOut:
    """Индекс carve-out промптов (уникальные по нормализованному промпту)."""

    def __init__(self, rows: list[dict], name: str):
        self.name = name
        self.rows = rows
        self.raw_set = {r["prompt"] for r in rows}
        self.norm_sha_set = {norm_sha256(r["prompt"]) for r in rows}
        by_norm: dict[str, dict] = {}
        for r in rows:
            key = normalize_prompt(r["prompt"])
            if key not in by_norm:
                by_norm[key] = {"id": r.get("id"), "role": r.get("role"), "prompt": r["prompt"], "count": 0}
            by_norm[key]["count"] += 1
        self.unique = list(by_norm.values())
        self.full_sets = [shingles(u["prompt"]) for u in self.unique]
        df: Counter[str] = Counter()
        for s in self.full_sets:
            df.update(s)
        threshold = max(2, math.ceil(BOILER_FRACTION * len(self.unique))) if self.unique else 2
        self.boiler_threshold = threshold
        self.boilerplate = {g for g, c in df.items() if c >= threshold}
        self.content_sets = [{g for g in s if g not in self.boilerplate} for s in self.full_sets]
        self.inv_full = self._index(self.full_sets)
        self.inv_content = self._index(self.content_sets)
        self.boiler_examples = sorted(self.boilerplate)[:5]

    @staticmethod
    def _index(sets: list[set[str]]) -> dict[str, list[int]]:
        inv: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(sets):
            for g in s:
                inv[g].append(i)
        return inv

    def best_partial(self, prompt: str) -> dict:
        full = shingles(prompt)
        content = {g for g in full if g not in self.boilerplate}
        res: dict = {"train_full_shingles": len(full), "train_content_shingles": len(content)}
        for key, ts, sets, inv in (
            ("full", full, self.full_sets, self.inv_full),
            ("content", content, self.content_sets, self.inv_content),
        ):
            if not ts:
                res[key] = None
                continue
            hits: Counter[int] = Counter()
            for g in ts:
                for ci in inv.get(g, ()):
                    hits[ci] += 1
            if not hits:
                res[key] = None
                continue
            best_j = None
            best_cov_carve = None
            best_cov_train = None
            for ci, c in hits.items():
                cs = sets[ci]
                union = len(ts | cs)
                j = c / union if union else 0.0
                cov_c = c / len(cs) if cs else 0.0
                cov_t = c / len(ts) if ts else 0.0
                if best_j is None or j > best_j[0]:
                    best_j = (j, cov_c, cov_t, ci, c, len(cs))
                if best_cov_carve is None or cov_c > best_cov_carve[1]:
                    best_cov_carve = (j, cov_c, cov_t, ci, c, len(cs))
                if best_cov_train is None or cov_t > best_cov_train[2]:
                    best_cov_train = (j, cov_c, cov_t, ci, c, len(cs))
            res[key] = {
                "best_jaccard": best_j,
                "best_cov_carve": best_cov_carve,
                "best_cov_train": best_cov_train,
                "n_carve_hits": len(hits),
            }
        return res


def analyze_carve_vs_dataset(rows: list[dict], carve: CarveOut, label: str, verbose: bool = True) -> dict:
    raw_hits = [r for r in rows if r["prompt"] in carve.raw_set]
    norm_hits = [r for r in rows if norm_sha256(r["prompt"]) in carve.norm_sha_set]

    content_any = 0
    content_high_j = 0
    content_high_cov = 0
    no_content_shingles = 0
    content_pairs: list[dict] = []
    full_pairs: list[dict] = []
    max_full_j = None
    max_content_j = None
    max_content_cov = None

    for idx, r in enumerate(rows):
        p = carve.best_partial(r["prompt"])
        if p["train_content_shingles"] == 0:
            no_content_shingles += 1
        if p["content"] is None:
            c_pair = None
        else:
            best_j = p["content"]["best_jaccard"]
            c_pair = best_j
            content_any += 1
            if best_j[0] >= HIGH_JACCARD:
                content_high_j += 1
            if p["content"]["best_cov_carve"][1] >= HIGH_COVERAGE:
                content_high_cov += 1
            if max_content_j is None or best_j[0] > max_content_j[0]:
                max_content_j = (best_j[0], best_j[1], best_j[2], idx, r, best_j[3], best_j[4], best_j[5], p["train_content_shingles"])
            cov = p["content"]["best_cov_carve"]
            if max_content_cov is None or cov[1] > max_content_cov[0]:
                max_content_cov = (cov[1], cov[0], cov[2], idx, r, cov[3], cov[4], cov[5], p["train_content_shingles"])
            if best_j[0] >= HIGH_JACCARD or p["content"]["best_cov_carve"][1] >= HIGH_COVERAGE:
                ci = best_j[3]
                content_pairs.append({
                    "row": idx,
                    "id": r.get("id"),
                    "role": r.get("role"),
                    "jaccard": round(best_j[0], 4),
                    "cov_carve": round(best_j[1], 4),
                    "cov_train": round(best_j[2], 4),
                    "carve_id": carve.unique[ci]["id"],
                    "carve_role": carve.unique[ci]["role"],
                    "carve_idx": ci,
                    "hits": best_j[4],
                    "train_shingles": p["train_content_shingles"],
                    "carve_shingles": len(carve.content_sets[ci]),
                })
        if p["full"] is not None:
            best_jf = p["full"]["best_jaccard"]
            if max_full_j is None or best_jf[0] > max_full_j[0]:
                max_full_j = (best_jf[0], best_jf[1], best_jf[2], idx, r, best_jf[3], best_jf[4], best_jf[5], p["train_full_shingles"])

    prompt_counts = Counter(r["prompt"] for r in rows)
    norm_counts = Counter(norm_sha256(r["prompt"]) for r in rows)
    line_counts = Counter(canonical_row(r) for r in rows)
    id_counts = Counter(r.get("id") for r in rows)

    result = {
        "label": label,
        "n": len(rows),
        "unique_prompts": len(prompt_counts),
        "unique_ids": len(id_counts),
        "exact_raw_rows": len(raw_hits),
        "exact_raw_unique": len({r["prompt"] for r in raw_hits}),
        "exact_norm_sha_rows": len(norm_hits),
        "exact_norm_sha_unique": len({norm_sha256(r["prompt"]) for r in norm_hits}),
        "exact_examples": [
            {"train_id": r.get("id"), "carve_id": next((c["id"] for c in carve.unique if norm_sha256(c["prompt"]) == norm_sha256(r["prompt"])), None)}
            for r in norm_hits[:3]
        ],
        "duplicates": {
            "prompt_groups": sum(1 for c in prompt_counts.values() if c > 1),
            "prompt_extra_rows": sum(c - 1 for c in prompt_counts.values() if c > 1),
            "prompt_max_copies": max(prompt_counts.values()) if prompt_counts else 0,
            "norm_groups": sum(1 for c in norm_counts.values() if c > 1),
            "norm_extra_rows": sum(c - 1 for c in norm_counts.values() if c > 1),
            "norm_max_copies": max(norm_counts.values()) if norm_counts else 0,
            "line_groups": sum(1 for c in line_counts.values() if c > 1),
            "line_extra_rows": sum(c - 1 for c in line_counts.values() if c > 1),
            "id_groups": sum(1 for c in id_counts.values() if c > 1),
            "id_extra_rows": sum(c - 1 for c in id_counts.values() if c > 1),
            "id_max_copies": max(id_counts.values()) if id_counts else 0,
        },
        "partial": {
            "content_any_rows": content_any,
            "no_content_shingles_rows": no_content_shingles,
            "content_jaccard_ge_0.5_rows": content_high_j,
            "content_carve_coverage_ge_0.5_rows": content_high_cov,
            "rows_ge_threshold": len(content_pairs),
            "max_full_jaccard": _edge(max_full_j),
            "max_content_jaccard": _edge(max_content_j),
            "max_content_cov_carve": _cov_edge(max_content_cov),
            "top_content_pairs": sorted(content_pairs, key=lambda x: (-x["jaccard"], -x["cov_carve"], x["row"]))[:10],
        },
    }
    if verbose:
        print_dataset_result(result, carve)
    return result


def _edge(e) -> dict | None:
    if e is None:
        return None
    j, covc, covt, idx, r, ci, c, cs_len, ts_len = e
    return {
        "jaccard": round(j, 4), "cov_carve": round(covc, 4), "cov_train": round(covt, 4),
        "row": idx, "id": r.get("id"), "role": r.get("role"),
        "carve_id": None, "carve_role": None, "carve_idx": ci,
        "hits": c, "carve_shingles": cs_len, "train_shingles": ts_len,
        "prompt_tail": r["prompt"][-160:],
    }


def _cov_edge(e) -> dict | None:
    if e is None:
        return None
    covc, j, covt, idx, r, ci, c, cs_len, ts_len = e
    return {
        "cov_carve": round(covc, 4), "jaccard": round(j, 4), "cov_train": round(covt, 4),
        "row": idx, "id": r.get("id"), "role": r.get("role"),
        "carve_idx": ci, "hits": c, "carve_shingles": cs_len, "train_shingles": ts_len,
        "prompt_tail": r["prompt"][-160:],
    }


def print_dataset_result(res: dict, carve: CarveOut) -> None:
    def fill(edge):
        if edge is None:
            return None
        ci = edge.get("carve_idx")
        if ci is not None and ci < len(carve.unique):
            edge["carve_id"] = carve.unique[ci]["id"]
            edge["carve_role"] = carve.unique[ci]["role"]
        edge.pop("carve_idx", None)
        return edge

    for k in ("max_full_jaccard", "max_content_jaccard", "max_content_cov_carve"):
        fill(res["partial"][k])
    for item in res["partial"]["top_content_pairs"]:
        item.pop("carve_idx", None)
    d = res["duplicates"]
    p = res["partial"]
    print(f"\n=== {res['label']} (n={res['n']}, unique_prompts={res['unique_prompts']}, unique_ids={res['unique_ids']})")
    print(f"  exact carve {carve.name}: raw_rows={res['exact_raw_rows']} raw_unique={res['exact_raw_unique']} "
          f"norm_sha_rows={res['exact_norm_sha_rows']} norm_sha_unique={res['exact_norm_sha_unique']}")
    print(f"  dups: prompt_groups={d['prompt_groups']} extra={d['prompt_extra_rows']} max={d['prompt_max_copies']} | "
          f"norm_groups={d['norm_groups']} extra={d['norm_extra_rows']} max={d['norm_max_copies']} | "
          f"line_groups={d['line_groups']} extra={d['line_extra_rows']} | id_groups={d['id_groups']} extra={d['id_extra_rows']} max={d['id_max_copies']}")
    print(f"  partial(n={NGRAM}): content_any_rows={p['content_any_rows']} no_content_shingles={p['no_content_shingles_rows']} "
          f"j>={HIGH_JACCARD}: rows={p['content_jaccard_ge_0.5_rows']} cov_carve>={HIGH_COVERAGE}: rows={p['content_carve_coverage_ge_0.5_rows']} "
          f"rows_ge_threshold={p['rows_ge_threshold']}")
    if p["max_full_jaccard"]:
        e = p["max_full_jaccard"]
        print(f"  max FULL jaccard={e['jaccard']} cov_carve={e['cov_carve']} train={e['id']}#{e['row']} <-> carve={e['carve_id']} ({e['carve_role']}) "
              f"hits={e['hits']} shingles={e['train_shingles']}/{e['carve_shingles']}")
    if p["max_content_jaccard"]:
        e = p["max_content_jaccard"]
        print(f"  max CONTENT jaccard={e['jaccard']} cov_carve={e['cov_carve']} train={e['id']}#{e['row']} <-> carve={e['carve_id']} ({e['carve_role']}) "
              f"hits={e['hits']} shingles={e['train_shingles']}/{e['carve_shingles']}")
    if p["max_content_cov_carve"]:
        e = p["max_content_cov_carve"]
        print(f"  max CONTENT cov_carve={e['cov_carve']} jaccard={e['jaccard']} train={e['id']}#{e['row']} <-> carve={e['carve_id']} ({e['carve_role']}) "
              f"hits={e['hits']} shingles={e['train_shingles']}/{e['carve_shingles']}")
    if p["top_content_pairs"]:
        print("  top content pairs:")
        for item in p["top_content_pairs"][:5]:
            print(f"    row={item['row']} {item['id']} ({item['role']}) <-> {item['carve_id']} ({item['carve_role']}) "
                  f"J={item['jaccard']} cov_carve={item['cov_carve']} cov_train={item['cov_train']} hits={item['hits']}/{item['train_shingles']}/{item['carve_shingles']}")


def analyze_combined(names_rows: list[tuple[str, list[dict]]], label: str) -> dict:
    rows = [(name, r) for name, rs in names_rows for r in rs]
    prompt_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name, r in rows:
        prompt_groups[r["prompt"]].append((name, r.get("id")))
    dist = Counter(len(v) for v in prompt_groups.values())
    cross = {p: v for p, v in prompt_groups.items() if len({x[0] for x in v}) > 1}
    over2 = sorted(
        ((len(v), p, v) for p, v in prompt_groups.items() if len(v) > 2),
        key=lambda x: (-x[0], x[1]),
    )
    line_groups = Counter(canonical_row(r) for _, r in rows)
    res = {
        "label": label,
        "n": len(rows),
        "unique_prompts": len(prompt_groups),
        "extra_dup_rows": len(rows) - len(prompt_groups),
        "max_copies": max(len(v) for v in prompt_groups.values()) if prompt_groups else 0,
        "copy_distribution": dict(sorted(dist.items())),
        "cross_file_groups": len(cross),
        "groups_over_2": len(over2),
        "over_2_examples": [
            {"copies": n, "prompt_tail": p[-160:], "rows": v[:8]} for n, p, v in over2[:5]
        ],
        "identical_line_groups": sum(1 for c in line_groups.values() if c > 1),
    }
    print(f"\n=== COMBINED {label}: n={res['n']} unique_prompts={res['unique_prompts']} extra_rows={res['extra_dup_rows']} "
          f"max_copies={res['max_copies']} dist={res['copy_distribution']} cross_file_groups={res['cross_file_groups']} "
          f"groups_over_2={res['groups_over_2']} identical_line_groups={res['identical_line_groups']}")
    for ex in res["over_2_examples"][:3]:
        print(f"  copies={ex['copies']} rows={ex['rows']} prompt_tail={ex['prompt_tail']!r}")
    return res


def manifest_check(data_dir: Path) -> dict:
    mp = data_dir / "manifest_clean.json"
    out: dict = {"manifest": None, "files": {}}
    if not mp.exists():
        return out
    man = json.loads(mp.read_text(encoding="utf-8"))
    out["manifest"] = "manifest_clean.json"
    out["carveout_sha256_manifest"] = man.get("carveout_sha256")
    cp = data_dir / "sft_carveout.jsonl"
    if cp.exists():
        out["carveout_sha256_actual"] = hashlib.sha256(cp.read_bytes()).hexdigest()
    for name, info in man.get("files", {}).items():
        p = data_dir / name
        entry = {"manifest_n": info.get("n"), "manifest_sha256": info.get("sha256"), "exists": p.exists()}
        if p.exists():
            data = p.read_bytes()
            entry["actual_sha256"] = hashlib.sha256(data).hexdigest()
            entry["sha_match"] = entry["actual_sha256"] == info.get("sha256")
            entry["size"] = len(data)
            try:
                rows = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
                entry["actual_n"] = len(rows)
                entry["n_match"] = entry["actual_n"] == info.get("n")
            except Exception as exc:  # noqa: BLE001
                entry["parse_error"] = str(exc)
        out["files"][name] = entry
    return out


def print_manifest_check(mc: dict) -> None:
    print("\n=== MANIFEST CHECK")
    if not mc.get("manifest"):
        print("  manifest_clean.json: отсутствует")
        return
    print(f"  carveout_sha256 manifest={mc.get('carveout_sha256_manifest')} actual={mc.get('carveout_sha256_actual')} "
          f"match={mc.get('carveout_sha256_manifest') == mc.get('carveout_sha256_actual')}")
    for name, e in mc["files"].items():
        if not e["exists"]:
            print(f"  {name}: MISSING (manifest n={e['manifest_n']} sha256={e['manifest_sha256']})")
        else:
            print(f"  {name}: exists n={e.get('actual_n')}/{e['manifest_n']} sha_match={e.get('sha_match')} "
                  f"actual={e.get('actual_sha256')} manifest={e['manifest_sha256']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only аудит утечек carve-out и дублей SFT-наборов")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="каталог с data-файлами")
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH",
                    help="дополнительный файл для аудита (например, реконструированный abstain)")
    ap.add_argument("--no-raw", action="store_true", help="не аудировать исходные (не clean) train-файлы")
    ap.add_argument("--json-out", default="", help="сохранить сводку в JSON (read-only для данных)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    carve_all = load_jsonl(data_dir / "sft_carveout.jsonl")
    carve_eval_rows = [r for r in carve_all if r.get("role") != STOP_ROLE_DNS]
    carve_dns_rows = [r for r in carve_all if r.get("role") == STOP_ROLE_DNS]
    carve_131 = CarveOut(carve_eval_rows, "carve-out-131")
    carve_146 = CarveOut(carve_all, "carve-out-146")
    carve_dns = CarveOut(carve_dns_rows, "carve-out-dns-15")

    print(f"carve-out file: sft_carveout.jsonl rows={len(carve_all)} rows_131(non-dns)={len(carve_eval_rows)} "
          f"unique_prompts_131={len(carve_131.unique)} unique_ids_131={len({r.get('id') for r in carve_eval_rows})} "
          f"dns_rows={len(carve_dns_rows)} unique_prompts_dns={len(carve_dns.unique)}")
    carve_pc = Counter(r["prompt"] for r in carve_eval_rows)
    carve_ic = Counter(r.get("id") for r in carve_eval_rows)
    carve_dup_info = {
        "prompt_groups": sum(1 for c in carve_pc.values() if c > 1),
        "prompt_extra_rows": len(carve_eval_rows) - len(carve_pc),
        "prompt_max_copies": max(carve_pc.values()) if carve_pc else 0,
        "id_groups": sum(1 for c in carve_ic.values() if c > 1),
        "id_extra_rows": len(carve_eval_rows) - len(carve_ic),
        "id_max_copies": max(carve_ic.values()) if carve_ic else 0,
    }
    print(f"carve-131 internal dups: prompt_groups={carve_dup_info['prompt_groups']} extra={carve_dup_info['prompt_extra_rows']} "
          f"max={carve_dup_info['prompt_max_copies']} | id_groups={carve_dup_info['id_groups']} extra={carve_dup_info['id_extra_rows']} "
          f"max={carve_dup_info['id_max_copies']}")
    print(f"shingles n={NGRAM}, boilerplate threshold: df>={carve_131.boiler_threshold} of {len(carve_131.unique)} unique carve prompts "
          f"(>{BOILER_FRACTION:.0%}); boilerplate shingles={len(carve_131.boilerplate)}; examples={carve_131.boiler_examples}")

    summary: dict = {
        "carveout": {
            "rows_total": len(carve_all),
            "rows_131": len(carve_eval_rows),
            "unique_prompts_131": len(carve_131.unique),
            "unique_ids_131": len({r.get("id") for r in carve_eval_rows}),
            "dns_rows": len(carve_dns_rows),
            "unique_prompts_dns": len(carve_dns.unique),
            "duplicates_131": carve_dup_info,
            "boilerplate_threshold": carve_131.boiler_threshold,
            "boilerplate_shingles": len(carve_131.boilerplate),
            "boilerplate_examples": carve_131.boiler_examples,
        },
        "datasets": [],
        "raw_sources": [],
        "combined": {},
    }

    extras: list[tuple[str, Path]] = []
    for item in args.extra:
        if "=" not in item:
            raise SystemExit(f"--extra ожидает LABEL=PATH, получено: {item}")
        label, path = item.split("=", 1)
        extras.append((label, Path(path)))

    present_clean = []
    for fn in CLEAN_FILES:
        p = data_dir / fn
        if not p.exists():
            print(f"\n=== {fn}: MISSING")
            summary["datasets"].append({"label": fn, "exists": False})
            continue
        rows = load_jsonl(p)
        present_clean.append((fn, rows))
        # dns_train_clean сравниваем с 131 (как в задаче) и дополнительно с dns-carve
        carve = carve_131 if fn != "dns_train_clean.jsonl" else carve_131
        res = analyze_carve_vs_dataset(rows, carve, fn)
        if fn == "dns_train_clean.jsonl":
            res_146 = analyze_carve_vs_dataset(rows, carve_146, fn + " vs carve-146", verbose=False)
            res_dns = analyze_carve_vs_dataset(rows, carve_dns, fn + " vs carve-dns-15")
            res["vs_carve_146_exact"] = res_146["exact_norm_sha_rows"]
            res["vs_carve_146_partial"] = res_146["partial"]["max_content_jaccard"]
            res["vs_dns_carve_exact"] = res_dns["exact_norm_sha_rows"]
            res["vs_dns_carve_partial"] = res_dns["partial"]["max_content_jaccard"]
        summary["datasets"].append(res)

    for fn in OPTIONAL_FILES:
        p = data_dir / fn
        if not p.exists():
            print(f"\n=== {fn}: MISSING (файл в training/.gitignore и отсутствует в worktree)")
            summary["datasets"].append({"label": fn, "exists": False})
    for label, p in extras:
        if not p.exists():
            print(f"\n=== EXTRA {label}: MISSING ({p})")
            summary["datasets"].append({"label": label, "exists": False, "path": str(p)})
            continue
        rows = load_jsonl(p)
        res = analyze_carve_vs_dataset(rows, carve_131, label)
        res["path"] = str(p)
        summary["datasets"].append(res)

    if not args.no_raw:
        for fn in RAW_FILES:
            p = data_dir / fn
            if not p.exists():
                continue
            rows = load_jsonl(p)
            res = analyze_carve_vs_dataset(rows, carve_131, f"RAW {fn}", verbose=True)
            if fn == "dns_train.jsonl":
                raw_dns_hits = sum(1 for r in rows if r["prompt"] in carve_dns.raw_set)
                print(f"  RAW dns_train.jsonl exact raw vs carve-dns-15: {raw_dns_hits} "
                      f"(manifest_clean table leak_removed для dns_train.jsonl = 13)")
                res["exact_raw_vs_dns_carve_15"] = raw_dns_hits
            summary["raw_sources"].append(res)

    if present_clean:
        model_a = [(name, rows) for name, rows in present_clean if name in CLEAN_MODEL_A]
        if model_a:
            summary["combined"]["model_A_clean"] = analyze_combined(model_a, "model_A_clean")
        dns = [(name, rows) for name, rows in present_clean if name == "dns_train_clean.jsonl"]
        if dns:
            summary["combined"]["model_B_dns_clean"] = analyze_combined(dns, "model_B_dns_clean")

    mc = manifest_check(data_dir)
    summary["manifest_check"] = mc
    print_manifest_check(mc)

    # Итоговый вердикт по clean-наборам (сырьё и реконструкции не считаются clean-файлами).
    clean_results = [d for d in summary["datasets"]
                     if d.get("label") in CLEAN_FILES and d.get("exists", True) and "n" in d]
    exact_leaks = [d["label"] for d in clean_results if d.get("exact_norm_sha_rows", 0) > 0]
    high_partial = [d["label"] for d in clean_results
                    if d["partial"]["content_jaccard_ge_0.5_rows"] > 0]
    cov_partial = [d["label"] for d in clean_results
                   if d["partial"]["content_carve_coverage_ge_0.5_rows"] > 0 and d["label"] not in high_partial]
    missing_manifest = [n for n, e in mc.get("files", {}).items() if not e["exists"]]
    if exact_leaks:
        verdict = "ЕСТЬ РИСК (точная утечка)"
    elif high_partial:
        verdict = "ЕСТЬ РИСК (частичные near-duplicate пересечения)"
    elif missing_manifest:
        verdict = "ЧАСТИЧНО (есть непроверенные файлы)"
    else:
        verdict = "ЧИСТО"
    print("\n=== VERDICT")
    print(f"  exact_leaks_clean={exact_leaks} high_partial_j>=0.5={high_partial} "
          f"coverage_only>=0.5={cov_partial} missing_manifest_files={missing_manifest}")
    print(f"  VERDICT: {verdict}")
    summary["verdict"] = {
        "verdict": verdict, "exact_leaks_clean": exact_leaks,
        "high_partial_j_ge_0.5": high_partial, "coverage_only_ge_0.5": cov_partial,
        "missing_manifest_files": missing_manifest,
    }

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
