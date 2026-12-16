#!/usr/bin/env python3
"""Гейт покрытия ячеек r4-lint: eval (carve-out) ↔ обучающий набор.

r4_lint_analysis.md §5.3 п.10: «для каждой eval-задачи r4 собирать ключ
(subtype, rule, k, line) и требовать ≥1 совпадения в обучающем наборе».
Дешёвый CPU-гейт перед запуском GPU-SFT: показывает, какие ячейки carve-out
не покрыты обучением (на TUNE-5c он бы сразу показал 5 из 6 непокрытых).

Ключ ячейки: (kind, rule, k), где kind ∈ {prevents, rule, dup_ad_id, dup_legacy},
rule — поле `rule` из lint-JSON, k — число AD-блоков в excerpt (k=0 для прочих).
Дополнительно проверяется формулировка dup_ad_id: в carve-out
`повторное определение AD-NNN (первое — строка M)`.

  python3 training/data/check_r4_coverage.py
  python3 training/data/check_r4_coverage.py --train aug2_clean.jsonl,r4_extra_clean_v2.jsonl
  python3 training/data/check_r4_coverage.py --strict   # exit 1, если есть непокрытые ячейки
  python3 training/data/check_r4_coverage.py --json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_r4_extra_v3 as M  # noqa: E402

DEFAULT_TRAIN = [
    "sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl",
    "abstain_train_clean.jsonl", "r4_extra_clean_v1.jsonl", "r4_extra_clean_v2.jsonl",
    "r4_extra_clean.jsonl", "r4_extra_v3_clean.jsonl",
]
BASE_TRAIN = ["sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl"]


def lint_cells(prompt: str) -> tuple[list[tuple[str, str, int]], list[str]] | None:
    if not prompt.startswith("Инструмент spine_lint вернул:"):
        return None
    try:
        lint, excerpt, _ = M.parse_prompt(prompt)
    except Exception:  # noqa: BLE001 — повреждённая строка не должна ронять гейт
        return None
    k = sum(1 for line in excerpt.splitlines() if "→## AD-" in line)
    if not lint.get("issues"):
        return [("none", "none", k)], []
    cells = []
    msgs = []
    for it in lint["issues"]:
        kind = M._issue_kind(it.get("rule", ""), it.get("message", ""))
        cells.append((kind, it.get("rule", ""), k))
        msgs.append(it.get("message", ""))
    return cells, msgs


def collect_cells(path: Path) -> tuple[collections.Counter, set[str]]:
    cells = collections.Counter()
    msgs = set()
    seen = set()
    if not path.exists():
        return cells, msgs
    txt = path.read_text(encoding="utf-8")
    for line in txt.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if r.get("role") != "r4_findings":
            continue
        p = r.get("prompt", "")
        np = M.norm(p)
        if np in seen:
            continue
        seen.add(np)
        lp = lint_cells(p)
        if lp is None:
            continue
        row_cells, raw_msgs = lp
        for c in row_cells:
            cells[c] += 1
        msgs.update(raw_msgs)
    return cells, msgs


def dup_ad_id_wording_ok(msgs: set[str]) -> bool:
    return any(m.startswith("повторное определение AD-") and "(первое — строка " in m for m in msgs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(M.D))
    ap.add_argument("--train", default="", help="через запятую; по умолчанию все существующие из стандартного списка")
    ap.add_argument("--carve", default="sft_carveout.jsonl")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    d = Path(a.data_dir)
    if a.train:
        names = [x.strip() for x in a.train.split(",") if x.strip()]
    else:
        names = [n for n in DEFAULT_TRAIN if (d / n).exists()]
    carve_cells, carve_msgs = collect_cells(d / a.carve)
    # carve-out: ячейки только тех промптов, что реально оцениваются (роль r4_findings уже отфильтрована)
    train_cells = collections.Counter()
    train_msgs: set[str] = set()
    per_file = {}
    for n in names:
        c, m = collect_cells(d / n)
        per_file[n] = {"cells": {f"{k[0]}/{k[1]}/k{k[2]}": v for k, v in sorted(c.items())}, "unique_prompts": sum(c.values())}
        train_cells.update(c)
        train_msgs |= m
    missing = []
    table = []
    for cell in sorted(carve_cells):
        cnt = train_cells.get(cell, 0)
        table.append({"kind": cell[0], "rule": cell[1], "k": cell[2], "carve": carve_cells[cell], "train": cnt})
        if cnt == 0:
            missing.append(f"{cell[0]}/{cell[1]}/k{cell[2]}")
    dup_wording = dup_ad_id_wording_ok(carve_msgs)
    train_dup_wording = dup_ad_id_wording_ok(train_msgs)
    result = {
        "train_files": names,
        "carve_cells": len(carve_cells),
        "covered": len(carve_cells) - len(missing),
        "missing": missing,
        "dup_ad_id_wording_in_carve": dup_wording,
        "dup_ad_id_wording_in_train": train_dup_wording,
        "table": table,
        "per_file": per_file,
    }
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(f"Файлы обучения: {', '.join(names)}")
        print(f"Ячеек carve-out: {len(carve_cells)}; покрыто: {result['covered']}; НЕ покрыто: {len(missing)}")
        print(f"{'kind':12} {'rule':12} {'k':>2} {'carve':>5} {'train':>5}")
        for row in table:
            mark = "" if row["train"] else "  <-- MISSING"
            print(f"{row['kind']:12} {row['rule']:12} {row['k']:>2} {row['carve']:>5} {row['train']:>5}{mark}")
        if dup_wording:
            print(f"dup_ad_id wording carve-out: есть; в обучении: {'есть' if train_dup_wording else 'НЕТ'}")
        if missing:
            print("MISSING: " + ", ".join(missing))
    if a.strict and missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
