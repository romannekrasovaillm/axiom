#!/usr/bin/env python3
"""Проверки abstain_ext_train: состав, манифест, отсутствие утечки в eval_ext/carveout.

  python3 training/test_abstain_ext_train.py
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


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> int:
    data = [json.loads(l) for l in (D / "abstain_ext_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    man = json.loads((D / "manifest_abstain_ext_train.json").read_text(encoding="utf-8"))
    assert len(data) == man["n"] == 228, (len(data), man["n"])
    assert man["output_sha256"] == hashlib.sha256((D / "abstain_ext_train.jsonl").read_bytes()).hexdigest()
    assert man["by_target"] == {"null": 180, "call": 48}, man["by_target"]
    cats = Counter(r["task"]["cat"] for r in data)
    for cat in ("missing_data", "out_of_catalog", "contradictory"):
        assert cats[cat] == 60, (cat, cats[cat])
    for cat, n in cats.items():
        if cat.startswith("contrast_"):
            assert n == 12, (cat, n)
    assert len({r["id"] for r in data}) == len(data)
    assert len({norm(r["prompt"]) for r in data}) == len(data)
    catalog = {t["name"] for t in json.loads((ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text(encoding="utf-8"))["tools"]}
    for r in data:
        assert "Доступные инструменты (закрытый набор" in r["prompt"]
        assert r["role"] == "r2_call"
        assert r.get("thought")
        if r["target"] == "null":
            assert r["task"]["expect"]["name"] is None
        else:
            call = json.loads(r["target"])
            assert call["name"] in catalog and call["name"] == r["task"]["expect"]["name"]
            assert call["arguments"] == r["task"]["expect"]["arguments"]
    # гард утечки: exact и near-dup против eval_ext/carveout
    for name in ("abstain_eval_ext.jsonl", "sft_carveout.jsonl"):
        other = [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        other_prompts = {norm(r["prompt"]) for r in other}
        assert not ({norm(r["prompt"]) for r in data} & other_prompts), f"exact overlap with {name}"
        if name == "abstain_eval_ext.jsonl":
            other_obs = [toks(r.get("obs") or obs_of(r["prompt"])) for r in other]
            worst = 0.0
            for r in data:
                rt = toks(obs_of(r["prompt"]))
                for ot in other_obs:
                    worst = max(worst, jac(rt, ot))
            assert worst < 0.80, f"near-dup с eval_ext: {worst:.3f}"
    print(f"OK abstain_ext_train: n={len(data)}, cats={dict(cats)}, guard<=0.79")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
