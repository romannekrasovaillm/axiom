#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=training/train_clean.log
for seed in 1337 2027 31337; do
  echo "=== $(date -u +%H:%M:%S) START A-clean s$seed" >> "$LOG"
  python3 training/sft.py --recipe thought=on,lr=3e-4 --seed $seed --epochs 2 --clean --extra aug1_clean.jsonl,aug2_clean.jsonl --roles r2_call,r4_findings,r9_contract --think-mix 0.5 --eval-full --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
for seed in 1337 2027 31337; do
  echo "=== $(date -u +%H:%M:%S) START B-clean s$seed" >> "$LOG"
  python3 training/sft.py --recipe thought=off,lr=3e-4 --seed $seed --epochs 3 --clean --roles decide_next_step --calib dns --eval-full --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
echo "=== $(date -u +%H:%M:%S) DONE" >> "$LOG"
