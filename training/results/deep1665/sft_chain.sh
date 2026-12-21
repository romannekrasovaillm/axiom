#!/usr/bin/env bash
source /home/roman/jev-slm/training/deep1665_env.sh
cd /home/roman/jev-slm/training
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
R=/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001665
S=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
D="--base-data sft_train_clean.jsonl --epochs 1 --bs 2 --seed 1337 --skip-before"
python ax_tok_wrap.py sft ds -- --ckpt $S $D --out runs/deep1665-sft1463-tokDS > results/deep1665/sft_1463_tokDS.log 2>&1
python ax_tok_wrap.py sft ds -- --ckpt $R $D --out runs/deep1665-sft1665-tokDS > results/deep1665/sft_1665_tokDS.log 2>&1
python ax_tok_wrap.py sft v4 -- --ckpt $R $D --out runs/deep1665-sft1665-tokV4 > results/deep1665/sft_1665_tokV4.log 2>&1
echo SFT_DONE > results/deep1665/sft_chain.done
