#!/usr/bin/env python3
"""Анализ режима мысли модели A: как часто модель сама выбирает <think>, корректна ли мысль, точность с мыслью/без."""
from __future__ import annotations

import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
d = json.load(open(run))
carve = {json.loads(l)["id"]: json.loads(l) for l in open(Path(__file__).resolve().parent / "data" / "sft_carveout.jsonl")}
rows = d["rows"]
th = [r for r in rows if r["raw"].lstrip().startswith("<think>")]
no = [r for r in rows if not r["raw"].lstrip().startswith("<think>")]
closed = {"<think>"}
well = [r for r in th if "</think>" in r["raw"]]
faith = []
for r in th:
    exp = carve[r["id"]]["task"]["expect"]
    name = exp.get("name") if isinstance(exp, dict) else None
    if name:
        faith.append(name in r["raw"].split("</think>")[0] or (name is None))
out = {"predictor": d["predictor"], "n": len(rows), "thought_emitted": len(th), "well_formed": len(well),
       "acc_with_thought": round(sum(r["ok"] for r in th) / max(1, len(th)), 3), "acc_without_thought": round(sum(r["ok"] for r in no) / max(1, len(no)), 3),
       "faithful_tool_mention_r2": [sum(faith), len(faith)],
       "by_role_thought_rate": {role: [sum(1 for r in th if r["role"] == role), sum(1 for r in rows if r["role"] == role)] for role in sorted({r["role"] for r in rows})}}
print(json.dumps(out, ensure_ascii=False))
Path(run).with_suffix(".think.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
