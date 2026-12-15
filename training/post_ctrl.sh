#!/usr/bin/env bash
# После контрольного прогона (cosine, база 1463): его префилл-оценка → сразу TUNE-5c (abstain v4 + r4_extra, cosine).
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "^/home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_sft.py.*sft1463c" >/dev/null; do sleep 30; done
sleep 15
PREFILL=1 ./training/eval_abstain_seed.sh ax199-sft1463c-s1337 ax199-sft-s1337 ax199_sft1463c_s1337
CKPT=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463 EXTRA="abstain_train_clean.jsonl,r4_extra_clean.jsonl" PREFIX=ax199-abstain LR_SCHED=cosine ./training/run_abstain_seed.sh 1337 -t5c
echo "post_ctrl done $(date -u +%FT%TZ)"
