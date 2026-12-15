#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "^bash ./training/replicate3.sh$" >/dev/null; do sleep 60; done
sleep 20
CKPT=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463 EXTRA="abstain_train_clean.jsonl,r4_extra_clean.jsonl" PREFIX=ax199-abstain LR_SCHED=cosine ./training/run_abstain_seed.sh 1337 -t6
sleep 90; while pgrep -f "ax_sft.py.*ax199-abstain-s1337-t6" >/dev/null; do sleep 60; done
PREFILL=1 ./training/eval_abstain_seed.sh ax199-abstain-s1337-t6 ax199-sft1463c-s1337 ax199_abstain_s1337-t6
echo "post_repl done $(date -u +%FT%TZ)"
