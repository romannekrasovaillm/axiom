#!/usr/bin/env bash
# вторая рука: 1463 в bf16-инициализации (как 1665), полный рецепт; затем eval обеих рук
source /home/roman/jev-slm/training/deep1665_env.sh
cd /home/roman/jev-slm/training
while [ ! -f results/deep1665/sft_full_chain.done ]; do sleep 15; done
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 AX_SFT_CAST_BF16=1
S=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
python ax_tok_wrap.py sft ds -- --ckpt $S --epochs 1 --seed 1337 --skip-before --out runs/deep1665-full-sft1463-tokDS > results/deep1665/sft_full_1463.log 2>&1
unset XLA_PYTHON_CLIENT_MEM_FRACTION AX_SFT_CAST_BF16
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-full-sft1463-tokDS.pkl --out results/deep1665/eval_full_sft1463.json > results/deep1665/eval_full_1463.log 2>&1 &
wait
echo FULL2_DONE > results/deep1665/sft_full_chain2.done
