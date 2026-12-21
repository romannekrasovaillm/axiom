#!/usr/bin/env python3
"""Дрейф строк привязанного embedding/lm_head base → стадии SFT (скилл tokenizer-vocab-health,
Sparse Token Forgetting). Модель — tied head, поэтому «drift lm_head» = drift строк embedding.

Считает cos(base_row, stage_row) по каждому токену; связывает с частотой токена в таргетах SFT
(<5 вхождений = starving): если starving-токены дрейфуют сильнее — механизм забывания подтверждён.

  JAX_PLATFORMS=cpu python embed_drift.py --base ~/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463 \
      --stage tune1463:runs/deep1665-tune1463-tokDS.pkl --stage extfixR:runs/deep1665-tune1463-extfixR-tokDS.pkl ... \
      --out results/deep1665/embed_drift.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

REPO = Path(__file__).resolve().parent.parent
TOK_DS = "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"


def target_counts(files: list[str]) -> Counter:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK_DS)
    c: Counter = Counter()
    for f in files:
        for line in open(REPO / "training/data" / f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = ((r.get("thought") or "") + "\n" + (r.get("target") or "")).strip()
            if t:
                c.update(tok.encode(t).ids)
    return c


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32); b = b.astype(np.float32)
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return num / den


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463")
    ap.add_argument("--stage", action="append", default=[], help="name:path.pkl (можно много раз)")
    ap.add_argument("--out", default=str(REPO / "training/results/deep1665/embed_drift.json"))
    a = ap.parse_args()
    import jax
    import ax_sft as A
    A.TOKENIZER = TOK_DS
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK_DS)
    cfg = A.load_cfg()
    base = np.asarray(A.load_params(a.base, cfg).embedding)
    out = {"base": a.base, "vocab": int(base.shape[0]), "stages": {}}
    s1 = target_counts(["sft_train_clean.jsonl", "abstain_train_clean.jsonl", "r4_extra_clean.jsonl"])
    s3 = target_counts(["abstain_hard_replay.jsonl"])
    ids = np.arange(base.shape[0])
    for spec in a.stage:
        name, path = spec.split(":", 1)
        with open(path if Path(path).is_absolute() else REPO / "training" / path, "rb") as f:
            st = np.asarray(pickle.load(f).embedding)
        c = cos_rows(base, st)
        s1v = np.array([s1.get(int(i), 0) for i in ids]); s3v = np.array([s3.get(int(i), 0) for i in ids])
        starv1 = s1v < 5; starv3 = s3v < 5
        worst = np.argsort(c)[:30]
        rec = {
            "pkl": path, "mean_cos": round(float(c.mean()), 4), "median_cos": round(float(np.median(c)), 4),
            "p05_cos": round(float(np.percentile(c, 5)), 4), "frac_cos_lt_0.95": round(float((c < 0.95).mean()), 4),
            "frac_cos_lt_0.90": round(float((c < 0.90).mean()), 4),
            "mean_cos_starving_stage1(<5)": round(float(c[starv1].mean()), 4),
            "mean_cos_seen_stage1(>=5)": round(float(c[~starv1].mean()), 4),
            "mean_cos_starving_stage3(<5)": round(float(c[starv3].mean()), 4),
            "mean_cos_seen_stage3(>=5)": round(float(c[~starv3].mean()), 4),
            "mean_cos_sft_vocab(stage1>=5)_drift": round(float((1 - c[~starv1]).mean()), 5),
            "mean_cos_unused_vocab_drift": round(float((1 - c[starv1]).mean()), 5),
            "worst_tokens": [{"tok": tok.decode([int(i)]), "cos": round(float(c[i]), 4), "s1": int(s1v[i]), "s3": int(s3v[i])} for i in worst],
        }
        out["stages"][name] = rec
        print(f"{name:9s} mean cos {rec['mean_cos']} p05 {rec['p05_cos']} <0.95: {rec['frac_cos_lt_0.95']*100:.1f}% | "
              f"S1-vocab drift {rec['mean_cos_sft_vocab(stage1>=5)_drift']:.4f} vs unused {rec['mean_cos_unused_vocab_drift']:.4f} | "
              f"starving-stage3 cos {rec['mean_cos_starving_stage3(<5)']} seen {rec['mean_cos_seen_stage3(>=5)']}")
        print("   worst:", [(w['tok'], w['cos'], w['s1'], w['s3']) for w in rec["worst_tokens"][:12]])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
