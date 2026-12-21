#!/usr/bin/env bash
# P0-L1: рецепт TUNE-6 (ckpt, epochs 2, lr 3e-4 cosine, seed 1337, bs 2, think 0.5, extra abstain+r4)
# с ПРАВИЛЬНЫМ токенизатором (tokenizer.model, ADR-022): рука A — ckpt 1665, рука B — ckpt 1463.
source /home/roman/jev-slm/training/deep1665_env.sh
cd /home/roman/jev-slm/training
RECIPE="--epochs 2 --lr 0.0003 --lr-schedule cosine --warmup-frac 0.03 --seed 1337 --bs 2 --think-mix 0.5 --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl --skip-before"
R=/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001665
S=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
python ax_tok_wrap.py sft ds -- --ckpt $R $RECIPE --out runs/deep1665-tune1665-tokDS > results/deep1665/tune_1665_tokDS.log 2>&1
AX_SFT_CAST_BF16=1 python ax_tok_wrap.py sft ds -- --ckpt $S $RECIPE --out runs/deep1665-tune1463-tokDS > results/deep1665/tune_1463_tokDS.log 2>&1
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.4
P='<think>
</think>
'
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1665-tokDS.pkl --prefill "$P" --out results/deep1665/eval_tune1665_tokDS.json > results/deep1665/eval_tune_1665_tokDS.log 2>&1 &
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1463-tokDS.pkl --prefill "$P" --out results/deep1665/eval_tune1463_tokDS.json > results/deep1665/eval_tune_1463_tokDS.log 2>&1 &
wait
echo TUNE_CHAIN_DONE > results/deep1665/tune_tok_chain.done
