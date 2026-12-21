#!/usr/bin/env python3
"""Eval Axiom-чекпойнта роутера на произвольном JSONL-наборе (r2_call/r4/r9).

Тот же протокол, что training/ax_eval.py (carve-out), но:
  * входной набор задаётся `--data` (sft_carveout.jsonl, abstain_eval_ext.jsonl, …);
  * пути axiom/токенизатора задаются флагами (для запуска на GB10 со снимком пина);
  * результат пишется в `--out` в формате `rows: id/role/ok/raw` (как у ax_eval).

Пример:
  venv-axiom/bin/python training/router_eval_dataset.py \
    --pkl training/runs/ax199-final-s1337.pkl \
    --data training/data/abstain_eval_ext.jsonl \
    --prefill $'<think>\\n\\n</think>\\n' \
    --out training/runs/ax199-final-s1337-abstain-ext-prefill-thinkevaluation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AXIOM = "/home/roman/axiom"
DEFAULT_TOKENIZER = "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json"
BOS, EOS = 1, 2
CE_CHUNK = 256
THINK_RE = re.compile(r"</think>")


def strip_think(raw: str) -> str:
    m = list(THINK_RE.finditer(raw))
    return raw[m[-1].end():].lstrip() if m else raw.lstrip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--axiom", default=DEFAULT_AXIOM)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--prefill", default="")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--include-dns", action="store_true",
                    help="включать decide_next_step (по умолчанию как ax_eval/ax_sft: только 131 строка carve-out без dns)")
    ap.add_argument("--compile-cache", default=str(ROOT / "training" / ".jax_cache"))
    a = ap.parse_args(argv)

    import jax
    import numpy as np
    from tokenizers import Tokenizer

    # ADR-025: IEEE fp32 для eval по умолчанию (AX_EVAL_MATMUL_PRECISION="" — не трогать дефолт jax)
    import os
    _prec = os.environ.get("AX_EVAL_MATMUL_PRECISION", "highest")
    if _prec:
        jax.config.update("jax_default_matmul_precision", _prec)
    matmul_precision = str(jax.config.jax_default_matmul_precision)
    print(f"jax_default_matmul_precision={matmul_precision}", flush=True)

    axiom = Path(a.axiom).resolve()
    sys.path.insert(0, str(axiom))
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    from net import infer
    from net.config import load_config

    import dataclasses

    cfg = load_config(str(axiom / "net/config-arch195m.json"))
    if hasattr(cfg, "grad_ckpt_policy"):
        cfg = dataclasses.replace(cfg, grad_ckpt_policy="per_layer")
    tok = Tokenizer.from_file(a.tokenizer)

    def enc(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    def dec(ids: list[int]) -> str:
        return tok.decode(list(ids), skip_special_tokens=False)

    with open(a.pkl, "rb") as f:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))

    rows_in = [json.loads(line) for line in open(a.data, encoding="utf-8") if line.strip()]
    if not a.include_dns:
        rows_in = [r for r in rows_in if r.get("role") != "decide_next_step"]
    grammar = {
        t["name"]: t
        for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]
    }
    import sim as S

    data_bytes = Path(a.data).read_bytes()
    out_rows, n_ok, n_ok_raw = [], 0, 0
    prefill_ids = enc(a.prefill) if a.prefill else []
    t0 = time.time()
    for i, r in enumerate(rows_in):
        pids = [BOS] + enc("<|user|>") + enc(r["prompt"]) + [EOS] + enc("<|assistant|>") + prefill_ids
        gen = infer.generate_fast(
            params, cfg, pids,
            max_new_tokens=a.max_new_tokens, temperature=0.0, seed=0,
            chunk_size=CE_CHUNK, compile_cache_dir=a.compile_cache,
        )
        raw = dec(gen)[:1200]
        cleaned = strip_think(raw)
        v = S.verify(r["task"], cleaned, grammar, None)
        v0 = S.verify(r["task"], raw, grammar, None)
        out_rows.append({
            "id": r["id"], "role": r.get("role", r["task"].get("role")),
            "subtype": r.get("subtype"), "ok": bool(v["ok"]), "ok_raw": bool(v0["ok"]),
            "had_think": "</think>" in raw, "raw": raw,
        })
        n_ok += int(v["ok"]); n_ok_raw += int(v0["ok"])
        if i % 20 == 0:
            print(f"eval {i}/{len(rows_in)} ok={n_ok} raw={n_ok_raw}", flush=True)
    by_role: dict[str, list[int]] = {}
    for r in out_rows:
        s = by_role.setdefault(r["role"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
    out = {
        "n": len(out_rows),
        "acc": round(n_ok / max(1, len(out_rows)), 4),
        "acc_as_scored": round(n_ok_raw / max(1, len(out_rows)), 4),
        "n_think": sum(1 for r in out_rows if r["had_think"]),
        "by_role": {k: f"{v[0]}/{v[1]}" for k, v in by_role.items()},
        "rows": out_rows,
        "pkl": a.pkl,
        "data": a.data,
        "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "wall_s": round(time.time() - t0, 1),
        "prefill": a.prefill,
        "axiom": str(axiom),
        "max_new_tokens": a.max_new_tokens,
        "matmul_precision": matmul_precision,
    }
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"acc={out['acc']} acc_as_scored={out['acc_as_scored']} n_think={out['n_think']} "
        f"{out['by_role']} wall={out['wall_s']}s -> {outp}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
