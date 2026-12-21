#!/bin/bash
# Ждёт seeds_driver.done → ставит кандидаты сидов 2027/31337 в runs/ → 3-сидовый скоринг v2 → гейт D7.
set -u
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/seeds_driver.done ]; do sleep 60; done
cd /home/roman/jev-slm
DATA="training/data/sft_train_clean.jsonl training/data/abstain_train_clean.jsonl training/data/r4_extra_clean.jsonl training/data/abstain_ext_train.jsonl training/data/abstain_ext_train_v2.jsonl training/data/abstain_hard_replay.jsonl"
for S in 2027 31337; do
  python3 training/install_candidate.py --pkl training/runs/deep1665-s${S}-soup3-tokDS.pkl --name ax199-soup3-s${S}-tokDS \
    --carveout-eval training/results/deep1665/eval_tune1463_s${S}_soup3.f32h.json \
    --ext-eval training/results/deep1665/eval_ext_tune1463_s${S}_soup3.f32h.json \
    --data $DATA --note "ADR-026: TUNE-6 -> extfixR -> hard1R -> soup3; ckpt1463 + tokenizer.model" || exit 1
done
python3 training/hybrid_router_score.py --policy v2 \
  --model training/runs/ax199-soup3-s1337-tokDS-prefill-thinkeval.json \
  --model training/runs/ax199-soup3-s2027-tokDS-prefill-thinkeval.json \
  --model training/runs/ax199-soup3-s31337-tokDS-prefill-thinkeval.json \
  --out-json training/results/hybrid_router_v2_soup3_3seed.json --out-report training/results/hybrid_router_v2_soup3_3seed.md
python3 training/router_gate_3seed.py --score-json training/results/hybrid_router_v2_soup3_3seed.json --out training/results/router_gate_soup3_3seed.json
date > $R/finalize_seeds.done
