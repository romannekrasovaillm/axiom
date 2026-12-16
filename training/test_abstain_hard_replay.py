#!/usr/bin/env python3
"""Проверки abstain_hard_replay: манифест, состав, отсутствие exact/near-dup с eval_ext/carveout."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "training/data"
def norm(t): return " ".join(str(t or "").lower().split())
def toks(t): return {x for x in re.findall(r"[a-zа-я0-9_]+", norm(t)) if len(x) >= 3}
def obs(p):
    parts = re.split(r"Наблюдение(?:\s*\([^)]*\))?\s*:\s*", p); return parts[-1] if len(parts) > 1 else p
def main():
    data = [json.loads(l) for l in (D / "abstain_hard_replay.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    man = json.loads((D / "manifest_abstain_hard_replay.json").read_text(encoding="utf-8"))
    assert len(data) == man["n"] == 822, (len(data), man["n"])
    assert man["output_sha256"] == hashlib.sha256((D / "abstain_hard_replay.jsonl").read_bytes()).hexdigest()
    assert man["by_target"] == {"null": 702, "call": 120}, man["by_target"]
    assert all(r.get("thought") and r["role"] == "r2_call" for r in data)
    for name in ("abstain_eval_ext.jsonl", "sft_carveout.jsonl"):
        other = [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert not ({norm(r["prompt"]) for r in data} & {norm(r["prompt"]) for r in other}), f"exact {name}"
        if name == "abstain_eval_ext.jsonl":
            worst = 0.0
            ot = [toks(obs(r["prompt"])) for r in other]
            for r in data:
                rt = toks(obs(r["prompt"]))
                for o in ot:
                    if rt and o: worst = max(worst, len(rt & o) / len(rt | o))
            assert worst < 0.80, worst
    print(f"OK abstain_hard_replay: n={len(data)}, by_target={man['by_target']}, guard<0.80")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
