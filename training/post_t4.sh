#!/usr/bin/env bash
# После TUNE-4: префилл-оценки базовых сидов 2027/31337 → оценка TUNE-4 (PREFILL=1) → парная база на ckpt1463 (seed 1337).
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "^/home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_sft.py.*-t4" >/dev/null; do sleep 30; done
sleep 15
./training/eval_prefill_all.sh ax199-sft-s2027 ax199-sft-s31337
PREFILL=1 ./training/eval_abstain_seed.sh ax199-abstain-s1337-t4 ax199-sft-s1337 ax199_abstain_s1337-t4
CKPT=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463 EXTRA= PREFIX=ax199-sft1463 ./training/run_abstain_seed.sh 1337
echo "post_t4 done $(date -u +%FT%TZ)"
