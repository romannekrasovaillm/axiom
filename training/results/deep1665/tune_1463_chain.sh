#!/bin/bash
# Рука B P0-L1/L14: ckpt 1463 + tokenizer.model (правильный токенизатор датасета), рецепт TUNE-6, fp32 (как рука A).
# Запуск 2026-12-18 после падения AX_SFT_CAST_BF16 (jax.bfloat16 нет в jax CPU-venv; для честного A/B — без cast).
set -u
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
RECIPE="--epochs 2 --lr 0.0003 --lr-schedule cosine --warmup-frac 0.03 --seed 1337 --bs 2 --think-mix 0.5 --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl --skip-before"
S=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
python ax_tok_wrap.py sft ds -- --ckpt "$S" $RECIPE --out runs/deep1665-tune1463-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee results/deep1665/tune_1463_tokDS.log
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1463-tokDS.pkl --out results/deep1665/eval_tune1463_tokDS.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -2
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1463-tokDS.pkl --prefill $'<think>\n' --out results/deep1665/eval_tune1463_tokDS.think.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -2
date > results/deep1665/tune_1463_chain.done
