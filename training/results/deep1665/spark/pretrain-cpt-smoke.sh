#!/usr/bin/env bash
# Пилот CPT-ноги (jev-slm ADR-027, finetune-gates): 20 шагов в копии каталога — resume с копии, lr на шаге 1665 ≈ 3.0e-4, темп шага.
set -euo pipefail
cd /home/roman/axiom-r4
export LD_LIBRARY_PATH=$(ls -d "$HOME"/venv-axiom-0112/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")
RUN=pretrain-199m-domain-48k-cpt
OUT="$HOME/gb10-shared/runs/${RUN}-smoke"
DATA="$HOME/gb10-shared/datasets/axiom-pretrain-domain-48k"
exec env \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.72 AXIOM_MEM_CAP_GIB=88 \
  TF_GPU_ALLOCATOR=cuda_malloc_async XLA_FLAGS="--xla_gpu_autotune_level=1" \
  JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_cc_0112_cpt" \
  AXIOM_ACCUM_JIT=1 AXIOM_MASTER_DTYPE=bf16 AXIOM_MASTER_COMP=kahan AXIOM_GRAD_CKPT_POLICY=per_layer_block \
  AXIOM_MLA_BWD_BF16=1 AXIOM_CE_BF16=1 AXIOM_MLA_PERSIST=1 AXIOM_MLA_DENSE_FLASH=0 AXIOM_COMPUTE_DTYPE=bf16 AXIOM_GEMM_FP8=1 \
  "$HOME/venv-axiom-0112/bin/python" tools/pretrain_run.py \
  --config-path net/config-pretrain-199m-48k.json --model-preset l3-full \
  --shard-root "$DATA/raw" --tokens-root "$DATA/tokens" \
  --streams D,R,K,S,J --mix D=0.22,R=0.24,K=0.17,S=0.25,J=0.12 \
  --seq-len 8192 --accum-tokens 262144 --stage pretrain \
  --schedule cosine --lr 0.0012 --warmup-ratio 0.01 --decay-ratio 0.15 \
  --steps 20 --total-steps 2495 \
  --run-ref "$RUN" --budget-file evidence/budget/$RUN.json --budget-limit-usd 1 \
  --stop-file "$OUT/STOP" --stop-check-every 1 \
  --checkpoint-every 20 --keep-last 1 --resume \
  --micro-batch 1 --log-every 1 \
  --out "$OUT" >> "$OUT/pretrain.log" 2>&1
