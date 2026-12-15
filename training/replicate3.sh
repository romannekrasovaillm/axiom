#!/usr/bin/env bash
# Репликация TUNE-5c (abstain v4 + r4_extra, cosine, база 1463) на сидах 2027/31337 с парными контролями (cosine, без extra).
# Чередование: abstain-2027 → control-2027 → abstain-31337 → control-31337; после каждой пары — префилл-оценка.
set -uo pipefail
cd "$(dirname "$0")/.."
CK=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
for s in 2027 31337; do
  CKPT=$CK EXTRA="abstain_train_clean.jsonl,r4_extra_clean.jsonl" PREFIX=ax199-abstain LR_SCHED=cosine ./training/run_abstain_seed.sh $s -t5c
  sleep 90; while pgrep -f "ax_sft.py.*ax199-abstain-s${s}-t5c" >/dev/null; do sleep 60; done
  PREFILL=1 ./training/eval_abstain_seed.sh ax199-abstain-s${s}-t5c ax199-sft1463c-s1337 ax199_abstain_s${s}-t5c
  CKPT=$CK EXTRA= PREFIX=ax199-sft1463c LR_SCHED=cosine ./training/run_abstain_seed.sh $s
  sleep 90; while pgrep -f "ax_sft.py.*ax199-sft1463c-s${s}" >/dev/null; do sleep 60; done
  PREFILL=1 ./training/eval_abstain_seed.sh ax199-sft1463c-s${s} ax199-sft-s${s} ax199_sft1463c_s${s}
done
echo "replicate3 done $(date -u +%FT%TZ)"
