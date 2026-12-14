#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=training/screening_aug.log
for args in "thought=on,lr=3e-4 1337" "thought=off,lr=3e-4 2027" "thought=off,lr=3e-4 31337" "thought=on,lr=3e-4 2027"; do
  set -- $args
  echo "=== $(date -u +%H:%M:%S) START $1 s$2 aug" >> "$LOG"
  python3 training/sft.py --recipe "$1" --seed "$2" --epochs 2 --eval-subset 48 --aug --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
echo "=== $(date -u +%H:%M:%S) DONE-PHASE2" >> "$LOG"
