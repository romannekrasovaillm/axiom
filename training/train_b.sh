#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=training/train_v1.log
for seed in 1337 2027 31337; do
  echo "=== $(date -u +%H:%M:%S) START B2 s$seed" >> "$LOG"
  python3 training/sft.py --recipe thought=off,lr=3e-4 --seed $seed --epochs 3 --data dns_train.jsonl --roles decide_next_step --calib dns --eval-full --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
echo "=== $(date -u +%H:%M:%S) DONE-B2" >> "$LOG"
