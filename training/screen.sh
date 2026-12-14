#!/usr/bin/env bash
# Скрининг рецептов SFT: thought ∈ {on,off} × lr ∈ {3e-4,1e-3}, 3 сида, epochs 3, eval на carve-out subset 48 (12/роль)
set -u
cd "$(dirname "$0")/.."
LOG=training/screening.log
for recipe in thought=on,lr=3e-4 thought=off,lr=3e-4 thought=on,lr=1e-3 thought=off,lr=1e-3; do
  for seed in 1337 2027 31337; do
    echo "=== $(date -u +%H:%M:%S) START $recipe s$seed" >> "$LOG"
    python3 training/sft.py --recipe "$recipe" --seed "$seed" --epochs 3 --eval-subset 48 --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
  done
done
echo "=== $(date -u +%H:%M:%S) DONE" >> "$LOG"
