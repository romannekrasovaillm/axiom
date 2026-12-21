#!/usr/bin/env bash
source /home/roman/jev-slm/training/deep1665_env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
cd /home/roman/jev-slm/training
COMMON="--epochs 1 --seed 1337 --skip-before"
python ax_tok_wrap.py sft ds -- --ckpt /home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463 $COMMON --out runs/deep1665-full-sft1463-tokDS > results/deep1665/sft_full_1463.log 2>&1
python ax_tok_wrap.py sft ds -- --ckpt /home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001665 $COMMON --out runs/deep1665-full-sft1665-tokDS > results/deep1665/sft_full_1665.log 2>&1
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-full-sft1463-tokDS.pkl --out results/deep1665/eval_full_sft1463.json > results/deep1665/eval_full_1463.log 2>&1 &
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-full-sft1665-tokDS.pkl --out results/deep1665/eval_full_sft1665.json > results/deep1665/eval_full_1665.log 2>&1 &
wait
echo FULL_DONE > results/deep1665/sft_full_chain.done
