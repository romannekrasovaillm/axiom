#!/bin/bash
# R3 self-replay (TASR): после R1 (rev_eval.done) — генерация ответов стадии 1 на базовых строках, стадия 2 «SR»
# (реплей ответами стадии 1 вместо золота) vs 2R (золото): carve-out + ext (GPU) + stream loss n-tail=1 (CPU).
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/rev_eval.done ]; do sleep 60; done
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
python self_replay_gen.py --pkl runs/deep1665-tune1463-tokDS.pkl --data sft_train_clean.jsonl --out sft_train_selfreplay_s1337.jsonl --temperature 0.7 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/self_replay_gen.log | tail -2
python ax_tok_wrap.py sft ds -- --init-pkl runs/deep1665-tune1463-tokDS.pkl --epochs 1 --lr 0.0001 --lr-schedule cosine --warmup-frac 0.03 --seed 1337 --bs 2 --think-mix 0.5 --skip-before \
  --base-data sft_train_selfreplay_s1337.jsonl \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl,abstain_ext_train.jsonl,abstain_ext_train_v2.jsonl \
  --out runs/deep1665-tune1463-extfixSR-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/stage2SR_1463_tokDS.log | tail -1
P=runs/deep1665-tune1463-extfixSR-tokDS.pkl
python ax_tok_wrap.py eval ds -- --pkl $P --out $R/eval_tune1463_extfixSR.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python router_eval_dataset.py --pkl $P --data data/abstain_eval_ext.jsonl --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' --out $R/eval_ext_tune1463_extfixSR.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
JAX_PLATFORMS=cpu python stream_loss_sft.py --n-tail 1 --base runs/deep1665-tune1463-tokDS.pkl --pkl extfixR:runs/deep1665-tune1463-extfixR-tokDS.pkl --pkl extfixSR:$P --probe-file data/sft_carveout.jsonl --probe-n 20 --out $R/stream_loss_SR.json > $R/stream_loss_SR.log 2>&1
date > $R/r3_chain.done
