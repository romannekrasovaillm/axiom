#!/usr/bin/env python3
"""Шаг 0: чистые обучающие наборы — из train удаляется любая запись, чей промпт совпадает с промптом carve-out
(и dns-carve-out для модели B); дубли одинаковых промптов внутри train ограничиваются 2 копиями.

  python3 clean_split.py → sft_train_clean.jsonl, aug1_clean.jsonl, aug2_clean.jsonl, dns_train_clean.jsonl, manifest_clean.json
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).resolve().parent / "data"


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    def load(f):
        return [json.loads(l) for l in open(D / f) if l.strip()]
    carve = load("sft_carveout.jsonl")
    carve_prompts = {x["prompt"] for x in carve}
    dns_carve = {x["prompt"] for x in carve if x["role"] == "decide_next_step"}
    table = []
    out_files = {}

    def clean(rows, holdout, name, cap=2):
        before = len(rows)
        leak = [x for x in rows if x["prompt"] in holdout]
        rows = [x for x in rows if x["prompt"] not in holdout]
        cnt = defaultdict(int)
        kept = []
        for x in rows:
            cnt[x["prompt"]] += 1
            if cnt[x["prompt"]] <= cap:
                kept.append(x)
        table.append({"file": name, "before": before, "after_leak_filter": len(rows), "leak_removed": len(leak), "dup_removed": len(rows) - len(kept), "after": len(kept)})
        return kept

    A1 = clean([x for x in load("sft_train.jsonl") if x["role"] != "decide_next_step"], carve_prompts, "sft_train.jsonl (без dns)")
    A2 = clean([x for x in load("sft_train_aug.jsonl") if x["role"] != "decide_next_step"], carve_prompts, "sft_train_aug.jsonl (без dns)")
    A3 = clean(load("aug2_roles.jsonl"), carve_prompts, "aug2_roles.jsonl")
    A4 = clean(load("abstain_train.jsonl"), carve_prompts, "abstain_train.jsonl") if (D / "abstain_train.jsonl").exists() else []
    A5 = clean(load("r4_extra.jsonl"), carve_prompts, "r4_extra.jsonl") if (D / "r4_extra.jsonl").exists() else []
    B = clean(load("dns_train.jsonl"), dns_carve, "dns_train.jsonl")
    for name, rows in (("sft_train_clean.jsonl", A1), ("aug1_clean.jsonl", A2), ("aug2_clean.jsonl", A3), ("dns_train_clean.jsonl", B),
                       *(([("abstain_train_clean.jsonl", A4)]) if A4 else []), *(([("r4_extra_clean.jsonl", A5)]) if A5 else [])):
        s = "\n".join(j(x) for x in rows) + "\n"
        (D / name).write_text(s, encoding="utf-8")
        out_files[name] = {"n": len(rows), "sha256": hashlib.sha256(s.encode()).hexdigest(), "unique_prompts": len({x["prompt"] for x in rows}),
                           "by_role": dict(Counter(x["role"] for x in rows))}
    # контроль: ни один промпт чистого train не совпадает с carve-out
    allA = A1 + A2 + A3
    assert not any(x["prompt"] in carve_prompts for x in allA) and not any(x["prompt"] in dns_carve for x in B)
    assert not any(x["prompt"] in carve_prompts for x in A4) and not any(x["prompt"] in carve_prompts for x in A5)
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rule": "исключены записи с промптом, совпадающим с carve-out; дубли промптов ≤2 копий",
           "carveout_sha256": hashlib.sha256((D / "sft_carveout.jsonl").read_bytes()).hexdigest(), "table": table, "files": out_files,
           "model_A_total": len(allA), "model_A_unique_prompts": len({x["prompt"] for x in allA}), "model_B_total": len(B),
           "abstain_aug_total": len(A4), "r4_extra_total": len(A5), "r4_extra_note": "отдельный файл; в базовый набор A НЕ входит — --extra-data r4_extra_clean.jsonl (ADR-019, обновление 15.12: доля/приор r4 после инъекции r2-строк)", "abstain_aug_note": "отдельный файл; в базовый набор A НЕ входит — подключается через ax_sft.py --extra-data abstain_train_clean.jsonl (ADR-019 Decision п.3)",
           "dev_test_touched": False, "audit_dev_exact_prompt_overlap": 42, "audit_note": "42/122 задач dev v1.1 имеют побайтно совпадающий промпт с train — только счётчик, без меток и без прогонов"}
    (D / "manifest_clean.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"{'файл':34s} {'до':>6s} {'leak':>6s} {'dup':>6s} {'после':>7s} unique")
    for r in table:
        print(f"{r['file']:34s} {r['before']:6d} {r['leak_removed']:6d} {r['dup_removed']:6d} {r['after']:7d} {out_files[[k for k in out_files if k.startswith(r['file'].split('.')[0].split('_')[0]) or (k=='aug1_clean.jsonl' and 'aug' in r['file'] and 'roles' not in r['file']) or (k=='aug2_clean.jsonl' and 'roles' in r['file'])][0]]['unique_prompts']}")
    print("model A total:", man["model_A_total"], "unique prompts:", man["model_A_unique_prompts"], "| model B:", man["model_B_total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
