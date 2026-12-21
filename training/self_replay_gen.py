#!/usr/bin/env python3
"""R3 (библиотека: Task-Aware Self-Replay, 2612.21572): реплей собственными ответами исходной модели.

Генерирует для строк базового SFT (sft_train_clean.jsonl) ответы модели стадии 1 (T=0.7, без think), проверяет
верификатором симулятора; строка получает target = ответ модели, если он верен, иначе остаётся золото (качество реплея
гарантировано). Полученный файл подставляется в стадию 2 как --base-data вместо золота (вариант «SR» vs «R»).

  python ax_tok_wrap.py? — нет: JAX_PLATFORMS=cpu допустимо, но долго; GPU: . ./deep1665_env.sh && python self_replay_gen.py \
      --pkl runs/deep1665-tune1463-tokDS.pkl --data sft_train_clean.jsonl --out sft_train_selfreplay_s1337.jsonl --temperature 0.7
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ax_sft as A  # noqa: E402

DS = "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
ROOT = A.ROOT
PREFILL = "<think>\n\n</think>\n\n"


def strip_think(t: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", t, flags=re.S).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--data", default="sft_train_clean.jsonl")
    ap.add_argument("--out", default="sft_train_selfreplay_s1337.jsonl")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import pickle
    from net import infer
    import sim as S
    A.TOKENIZER = DS
    cfg = A.load_cfg(); tok = A.tok_load()
    with open(ROOT / "training" / a.pkl if not Path(a.pkl).is_absolute() else a.pkl, "rb") as f:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(f))
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    # preflight fixtures: r4-строки требуют восстановленные fixtures (ADR-024)
    sys.path.insert(0, str(ROOT / "training"))
    import ax_eval
    rows_in = [json.loads(l) for l in open(ROOT / "training/data" / a.data, encoding="utf-8") if l.strip()]
    ax_eval.preflight_fixtures([{"task": r.get("task") or {"fixture": r.get("fixture")}} for r in rows_in[:1]], log=lambda s: None)
    if a.limit:
        rows_in = rows_in[:a.limit]
    out, n_model, n_gold, t0 = [], 0, 0, time.time()
    for i, r in enumerate(rows_in):
        pids = tok.encode("<|user|>") + tok.encode(r["prompt"]) + [A.EOS] + tok.encode("<|assistant|>") + tok.encode(PREFILL)
        gen = infer.generate_fast(params, cfg, [A.BOS] + pids, max_new_tokens=160, temperature=a.temperature,
                                  seed=a.seed * 1000 + i, chunk_size=64, compile_cache_dir=str(ROOT / "training/.jax_cache"))
        txt = strip_think(tok.decode(gen)[:1200])
        task = r.get("task") or {}
        role = r.get("role", "r2_call")
        ok = False
        try:
            ok = bool(S.verify({"role": role, "expect": task.get("expect"), "fixture": task.get("fixture"), "exec": task.get("exec")},
                               txt, grammar, None)["ok"])
        except Exception:
            ok = False
        new = dict(r)
        if ok and txt:
            new["target"] = txt; new["thought"] = ""; new["self_replay"] = True; n_model += 1
        else:
            new["self_replay"] = False; n_gold += 1
        out.append(new)
        if (i + 1) % 200 == 0:
            print(f"{i+1}/{len(rows_in)} model_ok={n_model} gold={n_gold} ({time.time()-t0:.0f}s)", flush=True)
    dst = ROOT / "training/data" / a.out
    with open(dst, "w", encoding="utf-8") as w:
        for r in out:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {dst}: строк {len(out)}, ответ модели {n_model} ({n_model/len(out)*100:.1f} %), золото {n_gold}; {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
