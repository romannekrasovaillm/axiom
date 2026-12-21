#!/bin/bash
# Стадии 2-3 прод-конвейера (extfix4 → hard1) на руке B (1463 + tokenizer.model), IEEE fp32 eval.
set -u
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
C="--lr-schedule cosine --warmup-frac 0.03 --seed 1337 --bs 2 --think-mix 0.5 --skip-before"
# extfix4-стиль: 1 эпоха, lr 1e-4, только extra (5070 строк)
python ax_tok_wrap.py sft ds -- --init-pkl runs/deep1665-tune1463-tokDS.pkl --epochs 1 --lr 0.0001 $C --base-data "" \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl,abstain_ext_train.jsonl,abstain_ext_train_v2.jsonl \
  --out runs/deep1665-tune1463-extfix-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee results/deep1665/stage2_1463_tokDS.log
# hard1-стиль: 2 эпохи, lr 5e-5, abstain_hard_replay (822 строки)
python ax_tok_wrap.py sft ds -- --init-pkl runs/deep1665-tune1463-extfix-tokDS.pkl --epochs 2 --lr 0.00005 $C --base-data "" \
  --extra-data abstain_hard_replay.jsonl --out runs/deep1665-tune1463-hard1-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee results/deep1665/stage3_1463_tokDS.log
for st in extfix hard1; do
  python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1463-${st}-tokDS.pkl --out results/deep1665/eval_tune1463_${st}_tokDS.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
  python router_eval_dataset.py --pkl runs/deep1665-tune1463-${st}-tokDS.pkl --data data/abstain_eval_ext.jsonl \
    --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' \
    --out results/deep1665/eval_ext_tune1463_${st}_tokDS.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
done
date > results/deep1665/stage23_1463_chain.done
