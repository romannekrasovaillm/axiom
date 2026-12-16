#!/usr/bin/env python3
"""Шаг 0: чистые обучающие наборы — из train удаляется любая запись, чей промпт совпадает с промптом carve-out
(и dns-carve-out для модели B), плюс near-verbatim промпты модели A (8-словные шинглы, Jaccard >= 0.90 к carve-out:
находка finding-18 P1 — «Покажи список.» vs «Покажи их список.» в aug1_clean:104,144); дубли одинаковых промптов
внутри train ограничиваются 2 копиями.

  python3 clean_split.py → sft_train_clean.jsonl, aug1_clean.jsonl, aug2_clean.jsonl, dns_train_clean.jsonl, manifest_clean.json
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).resolve().parent / "data"

# Near-verbatim (finding-18): совпадение 8-словных шинглов всего промпта ≥ 0.90 с промптом carve-out.
# Порог 0.90 отделяет ровно пару aug1_clean:104/144 (J=0.9508) от ближайших шаблонных семейств
# (sft_train_clean max 0.8810, aug2_clean 0.8025, aug1_clean после фильтра 0.8413).
NEAR_NGRAM = 8
NEAR_JACCARD = 0.90


def _words(text):
    return re.findall(r"\w+", text.lower(), re.UNICODE)


def _shingles(text, n=NEAR_NGRAM):
    w = _words(text)
    if len(w) < n:
        return set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def _near_dup(prompt, holdout_shingles, threshold=NEAR_JACCARD):
    s = _shingles(prompt)
    if not s:
        return False
    for hs in holdout_shingles:
        if hs and len(s & hs) / len(s | hs) >= threshold:
            return True
    return False


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    def load(f):
        return [json.loads(l) for l in open(D / f) if l.strip()]
    carve = load("sft_carveout.jsonl")
    carve_prompts = {x["prompt"] for x in carve}
    dns_carve = {x["prompt"] for x in carve if x["role"] == "decide_next_step"}
    carve_shingles = [_shingles(x["prompt"]) for x in carve]
    table = []
    out_files = {}

    def clean(rows, holdout, name, cap=2, near_shingles=None):
        before = len(rows)
        leak = [x for x in rows if x["prompt"] in holdout]
        rows = [x for x in rows if x["prompt"] not in holdout]
        near = []
        if near_shingles is not None:
            near = [x for x in rows if _near_dup(x["prompt"], near_shingles)]
            rows = [x for x in rows if not _near_dup(x["prompt"], near_shingles)]
        cnt = defaultdict(int)
        kept = []
        for x in rows:
            cnt[x["prompt"]] += 1
            if cnt[x["prompt"]] <= cap:
                kept.append(x)
        table.append({"file": name, "before": before, "after_leak_filter": len(rows), "leak_removed": len(leak), "near_removed": len(near), "dup_removed": len(rows) - len(kept), "after": len(kept)})
        return kept

    # near-verbatim к carve-out применяется к базовым наборам модели A (finding-18 P1); extras и модель B
    # (dns) пока только exact: у dns_train_clean есть near-совпадения с dns-carve (отличаются цифрой) —
    # вынесено вопросом на доску, здесь данные B не меняются без решения.
    A1 = clean([x for x in load("sft_train.jsonl") if x["role"] != "decide_next_step"], carve_prompts, "sft_train.jsonl (без dns)", near_shingles=carve_shingles)
    A2 = clean([x for x in load("sft_train_aug.jsonl") if x["role"] != "decide_next_step"], carve_prompts, "sft_train_aug.jsonl (без dns)", near_shingles=carve_shingles)
    A3 = clean(load("aug2_roles.jsonl"), carve_prompts, "aug2_roles.jsonl", near_shingles=carve_shingles)
    A4 = clean(load("abstain_train.jsonl"), carve_prompts, "abstain_train.jsonl") if (D / "abstain_train.jsonl").exists() else []
    A5 = clean(load("r4_extra.jsonl"), carve_prompts, "r4_extra.jsonl") if (D / "r4_extra.jsonl").exists() else []
    B = clean(load("dns_train.jsonl"), dns_carve, "dns_train.jsonl")
    for name, rows in (("sft_train_clean.jsonl", A1), ("aug1_clean.jsonl", A2), ("aug2_clean.jsonl", A3), ("dns_train_clean.jsonl", B),
                       *(([("abstain_train_clean.jsonl", A4)]) if A4 else []), *(([("r4_extra_clean.jsonl", A5)]) if A5 else [])):
        s = "\n".join(j(x) for x in rows) + "\n"
        (D / name).write_text(s, encoding="utf-8")
        out_files[name] = {"n": len(rows), "sha256": hashlib.sha256(s.encode()).hexdigest(), "unique_prompts": len({x["prompt"] for x in rows}),
                           "by_role": dict(Counter(x["role"] for x in rows))}
    # контроль: ни один промпт чистого train не совпадает с carve-out (exact) и у модели A нет near-verbatim (finding-18)
    allA = A1 + A2 + A3
    assert not any(x["prompt"] in carve_prompts for x in allA) and not any(x["prompt"] in dns_carve for x in B)
    assert not any(_near_dup(x["prompt"], carve_shingles) for x in allA)
    assert not any(x["prompt"] in carve_prompts for x in A4) and not any(x["prompt"] in carve_prompts for x in A5)
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "rule": "исключены записи с промптом, совпадающим с carve-out, и near-verbatim модели A (8-словные шинглы, Jaccard ≥ 0.90); дубли промптов ≤2 копий",
           "near_dup_rule": {"dataset": "model A base (sft_train_clean, aug1_clean, aug2_clean)", "ngram": NEAR_NGRAM, "jaccard": NEAR_JACCARD, "finding": "finding-18 P1"},
           "carveout_sha256": hashlib.sha256((D / "sft_carveout.jsonl").read_bytes()).hexdigest(), "table": table, "files": out_files,
           "model_A_total": len(allA), "model_A_unique_prompts": len({x["prompt"] for x in allA}), "model_B_total": len(B),
           "abstain_aug_total": len(A4), "r4_extra_total": len(A5), "r4_extra_note": "отдельный файл; в базовый набор A НЕ входит — --extra-data r4_extra_clean.jsonl (ADR-019, обновление 15.12: доля/приор r4 после инъекции r2-строк)", "abstain_aug_note": "отдельный файл; в базовый набор A НЕ входит — подключается через ax_sft.py --extra-data abstain_train_clean.jsonl (ADR-019 Decision п.3)",
           "dev_test_touched": False, "audit_dev_exact_prompt_overlap": 42, "audit_note": "42/122 задач dev v1.1 имеют побайтно совпадающий промпт с train — только счётчик, без меток и без прогонов"}
    (D / "manifest_clean.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"{'файл':34s} {'до':>6s} {'leak':>6s} {'near':>6s} {'dup':>6s} {'после':>7s} unique")
    for r in table:
        print(f"{r['file']:34s} {r['before']:6d} {r['leak_removed']:6d} {r['near_removed']:6d} {r['dup_removed']:6d} {r['after']:7d} {out_files[[k for k in out_files if k.startswith(r['file'].split('.')[0].split('_')[0]) or (k=='aug1_clean.jsonl' and 'aug' in r['file'] and 'roles' not in r['file']) or (k=='aug2_clean.jsonl' and 'roles' in r['file'])][0]]['unique_prompts']}")
    print("model A total:", man["model_A_total"], "unique prompts:", man["model_A_unique_prompts"], "| model B:", man["model_B_total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
