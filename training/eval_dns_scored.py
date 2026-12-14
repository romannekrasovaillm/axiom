#!/usr/bin/env python3
"""Оценка советника (модель B) в scored-режиме по примерам: calib (48 рендеров вне train) и dns-carve-out, с тем же verifier'ом, что правила.

  python3 eval_dns_scored.py --runs thoughtoff-lr3e-4-s1337-decide_next_step-clean,... → training/results/b_scored_<run>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft as SFT  # noqa: E402
import sim as S  # noqa: E402

CANDS = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness", "finish", "null"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    model, spec = SFT.load_base()
    tok = SFT.load_tokenizer(SFT.CKPT / "tokenizer" / "tokenizer.json") if hasattr(SFT, "load_tokenizer") else None
    from slm.tokenizer import load_tokenizer
    tok = load_tokenizer(SFT.CKPT / "tokenizer" / "tokenizer.json")
    slices = {"calib": "dns_calib.jsonl", "dns_carveout": "sft_carveout.jsonl"}
    (ROOT / "training/results").mkdir(exist_ok=True)
    for run in a.runs.split(","):
        model.load_state_dict(torch.load(SFT.HERE / "runs" / f"{run}.pt", map_location="cuda"), strict=True); model.eval()
        out = {"predictor": f"jev-slm-32m-sft/{run}", "mode": "scored (sum logprob по 10 кандидатам)", "slices": {}}
        for sl, f in slices.items():
            rows = [json.loads(l) for l in (SFT.HERE / "data" / f).read_text(encoding="utf-8").splitlines() if l]
            if sl == "dns_carveout":
                rows = [x for x in rows if x["role"] == "decide_next_step"]
            res = []
            for x in rows:
                sc = SFT.candidate_scores(model, tok, x["prompt"], CANDS)
                k = max(range(len(sc)), key=lambda i: sc[i]); pred = "null" if CANDS[k] == "null" else CANDS[k]
                v = S.verify_dns(x["task"], pred)
                res.append({"id": x["id"], "role": "decide_next_step", "subtype": sl, "ok": v["ok"], "pred": pred, "expect": x["task"]["expect"]})
            out["slices"][sl] = {"n": len(res), "acc": round(sum(r["ok"] for r in res) / len(res), 4), "rows": res}
            print(run, sl, out["slices"][sl]["acc"], out["slices"][sl]["n"])
        (ROOT / "training/results" / f"b_scored_{run}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
