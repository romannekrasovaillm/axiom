#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "^/home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_sft.py.*-t5c" >/dev/null; do sleep 30; done
sleep 15
PREFILL=1 ./training/eval_abstain_seed.sh ax199-abstain-s1337-t5c ax199-sft1463c-s1337 ax199_abstain_s1337-t5c
echo "post_t5c done $(date -u +%FT%TZ)"
