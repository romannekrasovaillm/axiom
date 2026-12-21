#!/bin/bash
# После tune_1463_chain: рука A (1665) на GPU с IEEE fp32 (highest) для сопоставимости с рукой B и CPU-пробой.
set -u
while [ ! -f /home/roman/jev-slm/training/results/deep1665/tune_1463_chain.done ]; do sleep 30; done
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1665-tokDS.pkl --out results/deep1665/eval_tune1665_tokDS.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -2
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1665-tokDS.pkl --prefill $'<think>\n' --out results/deep1665/eval_tune1665_tokDS.think.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -2
date > results/deep1665/post_1463_chain.done
