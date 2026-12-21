#!/bin/bash
# После finalize_seeds.done: статистика по сидам (mean/std/CI, вердикты, стабильность ADR-026).
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/finalize_seeds.done ]; do sleep 60; done
cd /home/roman/jev-slm
python3 training/seed_stability.py --score-json training/results/hybrid_router_v2_soup3_3seed.json \
  --out training/results/seed_stability_soup3_3seed.json --md training/results/seed_stability_soup3_3seed.md > $R/stability_after_finalize.log 2>&1
date > $R/stability_after_finalize.done
