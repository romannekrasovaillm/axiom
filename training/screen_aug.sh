#!/usr/bin/env bash
# Фаза 1: 4 рецепта × seed 1337 на train+aug; фаза 2: лучший рецепт (по carve-out) ещё 2 сида — запускается отдельно.
set -u
cd "$(dirname "$0")/.."
LOG=training/screening_aug.log
for recipe in thought=on,lr=3e-4 thought=off,lr=3e-4 thought=on,lr=1e-3 thought=off,lr=1e-3; do
  echo "=== $(date -u +%H:%M:%S) START $recipe s1337 aug" >> "$LOG"
  python3 training/sft.py --recipe "$recipe" --seed 1337 --epochs 2 --eval-subset 48 --aug --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
echo "=== $(date -u +%H:%M:%S) DONE-PHASE1" >> "$LOG"
