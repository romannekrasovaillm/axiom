#!/usr/bin/env bash
# Модель A (роли R2/R4/R9 + траектории, мысль 50/50) и модель B (dns + abstain, калибровка); 3 сида каждая.
set -u
cd "$(dirname "$0")/.."
LOG=training/train_v1.log
for seed in 1337 2027 31337; do
  echo "=== $(date -u +%H:%M:%S) START A s$seed" >> "$LOG"
  python3 training/sft.py --recipe thought=on,lr=3e-4 --seed $seed --epochs 2 --aug --extra aug2_roles.jsonl --roles r2_call,r4_findings,r9_contract --think-mix 0.5 --eval-think both --eval-subset 60 --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
for seed in 1337 2027 31337; do
  echo "=== $(date -u +%H:%M:%S) START B s$seed" >> "$LOG"
  python3 training/sft.py --recipe thought=off,lr=3e-4 --seed $seed --epochs 3 --data dns_train.jsonl --roles decide_next_step --calib dns --eval-full --save 2>&1 | grep -vE 'hook|aws-|patterns|scrub|код возврата|Warning|warn|torch.load|^\s*$' | tail -1 >> "$LOG"
done
echo "=== $(date -u +%H:%M:%S) DONE" >> "$LOG"
