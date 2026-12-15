#!/usr/bin/env python3
"""Дополнительные r4_findings-строки из генераторов augment2 (r4_lint, r4_registry) с новым seed.

Зачем (ADR-019, обновление 15.12): инъекция abstain+близнецы (604 r2-строки) снижает долю r4 в миксе (12,8 % → 10,5 %)
и уводит приор r4 к «пустому» ответу `[]` (TUNE-1 под префиллом: 11 из 13 ошибок r4 — `[]` при наличии находок, база 9/16).
Новые r4-строки восстанавливают долю и приор находок; содержимое — то же семейство, что aug2/carve-out, с другими индексами.
Защита от утечки — clean_split (точное совпадение промптов с carve-out).

  python3 training/build_r4_extra.py [--n-lint 120] [--n-registry 120] [--seed 20261216]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import augment2  # noqa: E402

D = ROOT / "training/data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lint", type=int, default=120)
    ap.add_argument("--n-registry", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    carve = {json.loads(l)["prompt"] for l in open(D / "sft_carveout.jsonl") if l.strip()}
    rows, seen = [], set()

    def add(kind, x):
        if not x or x["prompt"] in carve or x["prompt"] in seen:
            return
        seen.add(x["prompt"])
        x = dict(x); x["id"] = f"aug2x/r4/{kind}/{len(rows)}"; x["source"] = "aug2x-r4"
        rows.append(x)

    # генераторы часто возвращают None (~5 % успешно для lint) — идём до нужного количества или лимита попыток
    for kind, fn, want, limit in (("lint", augment2.r4_lint, a.n_lint, a.n_lint * 40), ("registry", augment2.r4_registry, a.n_registry, a.n_registry * 4)):
        got, i = 0, 0
        while got < want and i < limit:
            x = fn(rnd, 20_000 + (0 if kind == "lint" else 50_000) + i); i += 1
            if x is None:
                continue
            before = len(rows); add(kind, x); got += int(len(rows) > before)

    assert all(r["role"] == "r4_findings" for r in rows)
    s = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    (D / "r4_extra.jsonl").write_text(s, encoding="utf-8")
    kinds = Counter("lint" if "/lint/" in r["id"] else "registry" for r in rows)
    empty = sum(1 for r in rows if r["target"].strip() == "[]")
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": "aug2x-r4-v1",
           "why": "восстановить долю r4 и приор находок после инъекции abstain+близнецы (TUNE-1 prefill: r4 3/16, 11× «[]» при наличии находок)",
           "n_total": len(rows), "by_kind": dict(kinds), "n_empty_target": empty, "seed": a.seed,
           "leak_guard": "промпты, совпадающие с carve-out, отброшены; dev/test не читались",
           "sha256": hashlib.sha256(s.encode()).hexdigest()}
    (D / "manifest_r4_extra.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"r4_extra.jsonl: {len(rows)} строк {dict(kinds)}, target=[] у {empty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
