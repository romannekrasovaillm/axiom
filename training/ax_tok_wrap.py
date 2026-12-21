#!/usr/bin/env python
"""Запуск ax_sft.py / ax_eval.py с подменённым токенизатором (без правки самого модуля).

Использование:
  python ax_tok_wrap.py sft  <TOK|ds|v4> -- <аргументы ax_sft.py>
  python ax_tok_wrap.py eval <TOK|ds|v4> -- <аргументы ax_eval.py>
  ds = datasets/axiom-slice-v1/tokenizer/tokenizer.model (токенизатор претрейн-датасета domain-48k),
  v4 = tokenizer-v4-48k/tokenizer.json (текущий TOKENIZER в ax_sft.py).
"""
import runpy
import sys

mode, tok, rest = sys.argv[1], sys.argv[2], sys.argv[4:] if len(sys.argv) > 3 and sys.argv[3] == "--" else sys.argv[3:]
DS = "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
V4 = "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json"
path = {"ds": DS, "v4": V4}.get(tok, tok)

import ax_sft as A  # noqa: E402

A.TOKENIZER = path
import os
os.environ["AX_TOKENIZER_OVERRIDE"] = "1"  # ax_eval: токенизатор задан явно, проверка манифеста пропускается (ADR-022)
if os.environ.get("AX_SFT_CAST_BF16") == "1":
    # база в fp32 (общая копия 1463) → привести к bf16, как у финальных чекпойнтов (иначе jit_step не влезает в 16 ГБ)
    import jax
    _lp = A.load_params
    A.load_params = lambda ckpt, cfg: jax.tree_util.tree_map(lambda x: x.astype(jax.numpy.bfloat16), _lp(ckpt, cfg))
print(f"[ax_tok_wrap] mode={mode} tokenizer={path} cast_bf16={os.environ.get('AX_SFT_CAST_BF16') == '1'}", flush=True)
sys.argv = [f"ax_{mode}.py", *rest]
if mode == "sft":
    A.main()
elif mode == "eval":
    runpy.run_path("ax_eval.py", run_name="__main__")
else:
    raise SystemExit(f"unknown mode {mode}")
