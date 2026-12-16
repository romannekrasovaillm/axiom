#!/usr/bin/env python3
"""Регресс-гард finding-18 P1: near-verbatim промпты carve-out не должны попадать в чистые наборы модели A.

Фон: aug1_clean.jsonl:104/144 («…Покажи список.» vs carve «…Покажи их список.», J8=0.9508) переживали
точный фильтр clean_split.py. Теперь clean_split.py удаляет near-verbatim (8-словные шинглы, Jaccard ≥ 0.90)
к промптам sft_carveout.jsonl; тест проверяет инвариант по фактическим файлам и сверяет manifest_clean.json.

  pytest training/test_clean_near_dup.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_split as CS  # noqa: E402

D = Path(__file__).resolve().parent / "data"
CLEAN_A = ("sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl")
FINDING18_IDS = ("aug/r2/repo026/mode_status/1642", "aug/r2/repo023/mode_status/1456")


def _load(name: str) -> list[dict]:
    with open(D / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _max_jaccard_to_carve(prompt: str, carve_sets: list[set], inv: dict) -> tuple[float, int]:
    ts = CS._shingles(prompt)
    if not ts:
        return 0.0, -1
    inter: Counter = Counter()
    for sh in ts:
        for i in inv.get(sh, ()):
            inter[i] += 1
    best = (0.0, -1)
    for i, c in inter.items():
        j = c / (len(ts) + len(carve_sets[i]) - c)
        if j > best[0]:
            best = (j, i)
    return best


def test_near_dup_helper_catches_finding18_pair():
    carve = _load("sft_carveout.jsonl")
    c = next(r for r in carve if r["id"] == "r2/train/004/mode_status")
    assert "Покажи их список." in c["prompt"]
    mutant = c["prompt"].replace("Покажи их список.", "Покажи список.")
    assert mutant != c["prompt"]
    assert CS._near_dup(mutant, [CS._shingles(c["prompt"])])
    # не-близкий шаблон (общий контракт r2, но другой сценарий) не должен срабатывать
    other = c["prompt"].replace("Покажи их список.", "Придумай название для нового проекта.")
    assert not CS._near_dup(other, [CS._shingles(c["prompt"])])


def test_finding18_rows_removed_from_aug1():
    rows = _load("aug1_clean.jsonl")
    ids = {r["id"] for r in rows}
    for bad in FINDING18_IDS:
        assert bad not in ids
    assert len(rows) == 944
    # промпт-«Покажи список.» (без «их») не встречается в aug1_clean ни в каком виде
    assert not any("Покажи список." in r["prompt"] and "Покажи их список." not in r["prompt"] for r in rows)


def test_no_near_verbatim_in_model_a():
    carve = _load("sft_carveout.jsonl")
    carve_sets = [CS._shingles(r["prompt"]) for r in carve]
    inv: dict = defaultdict(list)
    for i, s in enumerate(carve_sets):
        for sh in s:
            inv[sh].append(i)
    for fn in CLEAN_A:
        for n, r in enumerate(_load(fn), 1):
            j, ci = _max_jaccard_to_carve(r["prompt"], carve_sets, inv)
            assert j < CS.NEAR_JACCARD, (
                f"{fn}:{n} id={r.get('id')} J8={j:.4f} к carve {carve[ci].get('id')} ≥ {CS.NEAR_JACCARD}"
            )


def test_manifest_matches_files():
    man = json.loads((D / "manifest_clean.json").read_text(encoding="utf-8"))
    assert man["near_dup_rule"]["jaccard"] == CS.NEAR_JACCARD
    assert man["near_dup_rule"]["ngram"] == CS.NEAR_NGRAM
    for fn in (*CLEAN_A, "dns_train_clean.jsonl"):
        raw = (D / fn).read_bytes()
        e = man["files"][fn]
        assert e["n"] == sum(1 for line in raw.decode("utf-8").splitlines() if line.strip())
        assert e["sha256"] == hashlib.sha256(raw).hexdigest()
    all_a = [r for fn in CLEAN_A for r in _load(fn)]
    assert man["model_A_total"] == len(all_a) == 2835
    assert man["model_A_unique_prompts"] == len({r["prompt"] for r in all_a}) == 2589
