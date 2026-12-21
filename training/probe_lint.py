#!/usr/bin/env python3
"""Проба lint-слайса (L10): почему SFT-модель (рука A, ckpt 1665 + tokenizer.model) отвечает `[]`
на lint_lean-промпты с явно перечисленной ошибкой, хотя registry даёт 6/6.

Строит варианты одного eval-промпта и in-distribution train-промпта и печатает greedy-ответы:
  eval        — r4/train/022/lint как есть (все eval lint_lean используют AD-901)
  eval_ad042  — тот же промпт с AD-901 → AD-042 (проверка «аллергии» на AD-901)
  train_id    — aug2x/r4/lint/1 (обучающий пример с находкой)
  train_ad901 — aug2x/r4/lint/1 с его AD → AD-901 (обратная проверка)
Работает на CPU (JAX_PLATFORMS=cpu), GPU не трогает:
  JAX_PLATFORMS=cpu python probe_lint.py --pkl runs/deep1665-tune1665-tokDS.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ax_sft as A  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DS = "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
ROOT = A.ROOT


def all_r4() -> list[tuple[str, str, str]]:
    """Все r4-задания carve-out (lint + registry): для --margin по слайсу."""
    cv = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    return [(f"{r['id']}", r["prompt"], r["target"]) for r in cv if r["role"] == "r4_findings"]


def variants() -> list[tuple[str, str, str]]:
    cv = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()}
    ev = cv["r4/train/022/lint"]
    tr = [json.loads(l) for l in open(ROOT / "training/data/r4_extra_clean.jsonl") if '"aug2x/r4/lint/1"' in l][0]
    tr_ad = re.search(r"AD-\d+", tr["prompt"]).group(0)
    return [
        ("eval", ev["prompt"], ev["target"]),
        ("eval_ad042", ev["prompt"].replace("AD-901", "AD-042"), ev["target"].replace("AD-901", "AD-042")),
        ("train_id", tr["prompt"], tr["target"]),
        ("train_ad901", tr["prompt"].replace(tr_ad, "AD-901"), tr["target"].replace(tr_ad, "AD-901")),
    ]


def _tok_id(tok, piece: str):
    """id одиночного токена (piece должен токенизироваться в 1 id), иначе None."""
    enc = tok.encode(piece)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    return int(ids[0]) if len(ids) == 1 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="runs/deep1665-tune1665-tokDS.pkl")
    ap.add_argument("--prefill", default="<think>\n\n</think>\n\n")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--margin", action="store_true",
                    help="вместо генерации: топ-5 следующих токенов и зазор logprob после '[' и '[{'")
    ap.add_argument("--out", default="results/deep1665/probe_lint.json")
    ap.add_argument("--variants", default="", help="через запятую: eval,eval_ad042,train_id,train_ad901 (пусто — все)")
    ap.add_argument("--pad-to", type=int, default=256, help="правый паддинг промпта до кратной длины (меньше рекомпиляций XLA); 0 — выкл")
    ap.add_argument("--all-r4", action="store_true", help="вместо вариантов — все 16 r4-заданий carve-out (для --margin)")
    ap.add_argument("--prefixes", default="\n,\n[,\n[{", help="префиксы после prefill для --margin, через запятую (\n раскрывается)")
    a = ap.parse_args()
    import jax
    import sim as S
    from net import infer
    A.TOKENIZER = DS
    cfg = A.load_cfg()
    tok = A.tok_load()
    with open(a.pkl, "rb") as f:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    task = {json.loads(l)["id"]: json.loads(l)["task"] for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()}
    out = {"pkl": a.pkl, "prefill": a.prefill, "variants": []}
    from net import model as M
    only = {x for x in a.variants.split(",") if x}
    prefixes = [x.replace("\\n", "\n") for x in a.prefixes.split(",")]
    for name, prompt, target in (all_r4() if a.all_r4 else variants()):
        if only and name not in only:
            continue
        r4_id = name if a.all_r4 else None
        if r4_id:
            out["variants"].append({"name": r4_id, "margins": {}})
        pids = tok.encode("<|user|>") + tok.encode(prompt) + [A.EOS] + tok.encode("<|assistant|>") + tok.encode(a.prefill)
        if a.margin:
            for pre in prefixes:
                n_real = len([A.BOS] + pids + tok.encode(pre))
                seq = [A.BOS] + pids + tok.encode(pre)
                # правый паддинг до кратной длины: без него XLA перекомпилирует forward на каждый промпт
                pad_to = int(a.pad_to)
                if pad_to and len(seq) % pad_to:
                    seq = seq + [A.PAD] * (pad_to - len(seq) % pad_to)
                ids = jnp.array([seq])
                lg = M.forward(params, cfg, ids, chunk_size=A.CE_CHUNK)[0, n_real - 1]
                lp = jax.nn.log_softmax(lg)
                top = jnp.argsort(-lp)[:5]
                pieces = [repr(tok.decode([int(t)])) + f" {float(lp[t]):.3f}" for t in top]
                gap = float(lp[top[0]] - lp[top[1]])
                print(f"== {name} after {pre!r}: " + " | ".join(pieces) + f"  gap(top1-top2)={gap:.3f}", flush=True)
                if r4_id:
                    out["variants"][-1]["margins"][pre] = {"top": [(repr(tok.decode([int(t)])), round(float(lp[t]), 3)) for t in top], "gap": round(gap, 3)}
                    # зазор между '[]' и '[' (пустой список против находки) — маркер хрупкости lint
                    lp_list = float(lp[int(_tok_id(tok, "[]"))]) if _tok_id(tok, "[]") is not None else None
                    lp_open = float(lp[int(_tok_id(tok, "["))]) if _tok_id(tok, "[]") is not None else None
                    out["variants"][-1]["margins"][pre]["lp_list_minus_open"] = (round(lp_list - lp_open, 3) if lp_list is not None and lp_open is not None else None)
            continue
        t0 = time.time()
        gen = infer.generate_fast(params, cfg, [A.BOS] + pids, max_new_tokens=a.max_new, temperature=0.0, seed=0,
                                  chunk_size=A.CE_CHUNK, compile_cache_dir=str(ROOT / "training/.jax_cache"))
        txt = tok.decode(gen)[:1200]
        v = S.verify(task["r4/train/022/lint"], re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S), grammar, None) \
            if name.startswith("eval") else None
        out["variants"].append({"name": name, "gen": txt, "verify": v, "sec": round(time.time() - t0, 1)})
        print(f"== {name} ({out['variants'][-1]['sec']}s) verify={v and v['ok']}\n{txt[:300]}\n", flush=True)
    print("EXPECTED eval:", variants()[0][2][:200])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
