#!/bin/bash
# Полный конвейер на сиде $1 (правильный токенизатор): TUNE-6 → extfixR (реплей базы) → hard1R (реплей) → soup(1,2,3) → eval IEEE fp32.
set -u
SEED=$1
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
R=results/deep1665
CK=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
C="--lr-schedule cosine --warmup-frac 0.03 --seed $SEED --bs 2 --think-mix 0.5 --skip-before"
T=runs/deep1665-s${SEED}
python ax_tok_wrap.py sft ds -- --ckpt "$CK" --epochs 2 --lr 0.0003 $C \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl --out $T-tune-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/pipe_s${SEED}_1.log
python ax_tok_wrap.py sft ds -- --init-pkl $T-tune-tokDS.pkl --epochs 1 --lr 0.0001 $C \
  --base-data sft_train_clean.jsonl \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl,abstain_ext_train.jsonl,abstain_ext_train_v2.jsonl \
  --out $T-extfixR-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/pipe_s${SEED}_2.log
python ax_tok_wrap.py sft ds -- --init-pkl $T-extfixR-tokDS.pkl --epochs 2 --lr 0.00005 $C \
  --base-data sft_train_clean.jsonl --extra-data abstain_hard_replay.jsonl --out $T-hard1R-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/pipe_s${SEED}_3.log
python soup.py --pkls $T-tune-tokDS.pkl $T-extfixR-tokDS.pkl $T-hard1R-tokDS.pkl --out $T-soup3-tokDS.pkl 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python ax_tok_wrap.py eval ds -- --pkl $T-tune-tokDS.pkl --out $R/eval_tune1463_s${SEED}_stage1.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python ax_tok_wrap.py eval ds -- --pkl $T-soup3-tokDS.pkl --out $R/eval_tune1463_s${SEED}_soup3.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python router_eval_dataset.py --pkl $T-soup3-tokDS.pkl --data data/abstain_eval_ext.jsonl \
  --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' \
  --out $R/eval_ext_tune1463_s${SEED}_soup3.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
date > $R/pipe_s${SEED}.done
