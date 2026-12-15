#!/usr/bin/env bash
# Переоценка существующих pkl с префиллом пустого <think> (thinking выключен) — без нового обучения.
set -uo pipefail
cd "$(dirname "$0")/.."
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "GPU занята, жду"; sleep 60; done
for run in "$@"; do
  [ -f "training/runs/$run-prefill-thinkeval.json" ] && continue
  echo "== $run"
  LD_LIBRARY_PATH="$LDLP" /home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_eval.py --pkl "training/runs/$run.pkl" \
    --prefill $'<think>\n\n</think>\n' 2>&1 | grep -E "^acc\(|devices"
done
