#!/usr/bin/env python3
"""Проверки abstain_ext_train_v2: состав 972, манифест, отсутствие утечки.</summary>
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "training/data"


def norm(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def toks(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zа-я0-9_]+", norm(text)) if len(t) >= 3}


def obs_of(prompt: str) -> str:
    parts = re.split(r"Наблюдение(?:\s*\([^)]*\))?\s*:\s*", prompt)
    return parts[-1] if len(parts) > 1 else prompt


def main() -> int:
    path = D / "abstain_ext_train_v2.jsonl"
    man = json.loads((D / "manifest_abstain_ext_train_v2.json").read_text(encoding="utf-8"))
    data = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(data) == man["n"] == 972, (len(data), man["n"])
    assert man["output_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert man["output"] == "training/data/abstain_ext_train_v2.jsonl", man["output"]
    assert man["by_target"] == {"null": 900, "call": 72}, man["by_target"]
    cats = Counter(r["task"]["cat"] for r in data)
    for cat in ("missing_data", "out_of_catalog", "contradictory"):
        assert cats[cat] == 300, (cat, cats[cat])
    assert cats["contrast_spine_lint"] == 30
    assert cats["contrast_adr_registry"] == 15
    assert cats["contrast_mode_status"] == 12
    assert cats["contrast_fitness_check"] == 15
    assert len({r["id"] for r in data}) == len(data)
    assert len({norm(r["prompt"]) for r in data}) == len(data)
    catalog = {t["name"] for t in json.loads((ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text(encoding="utf-8"))["tools"]}
    for r in data:
        assert "Доступные инструменты (закрытый набор" in r["prompt"]
        assert r["role"] == "r2_call" and r.get("thought")
        if r["target"] == "null":
            assert r["task"]["expect"]["name"] is None
        else:
            call = json.loads(r["target"])
            assert call["name"] in catalog and call["name"] == r["task"]["expect"]["name"]
            assert call["arguments"] == r["task"]["expect"]["arguments"]
    for name in ("abstain_eval_ext.jsonl", "sft_carveout.jsonl"):
        other = [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert not ({norm(r["prompt"]) for r in data} & {norm(r["prompt"]) for r in other}), f"exact overlap with {name}"
        if name == "abstain_eval_ext.jsonl":
            ots = [toks(obs_of(r["prompt"])) for r in other]
            worst = max((len(toks(obs_of(r["prompt"])) & ot) / len(toks(obs_of(r["prompt"])) | ot)
                         for r in data for ot in ots if toks(obs_of(r["prompt"])) and ot), default=0.0)
            assert worst < 0.80, f"near-dup с eval_ext: {worst:.3f}"
    print(f"OK abstain_ext_train_v2: n={len(data)}, cats={dict(cats)}, guard<0.80")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
