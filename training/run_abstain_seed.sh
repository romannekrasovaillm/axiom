#!/usr/bin/env bash
# SFT модели A (199M) на 4080 с abstain-набором — ADR-019 Decision п.3. Рецепт идентичен трём базовым сидам
# (ckpt1400 Spark, bs 2, lr 3e-4, 2 эпохи), отличие только --extra-data abstain_train_clean.jsonl.
# GPU: jax-cuda12-plugin в venv-axiom-0112cpu-py312, CUDA-библиотеки из miniconda nvidia/* (ADR-019, «Обновление»).
#   ./run_abstain_seed.sh <seed> [out-suffix]   → training/runs/ax199-abstain-s<seed>.json + .log
set -euo pipefail
SEED="${1:?seed}"; SUF="${2:-}"
cd "$(dirname "$0")/.."
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
CKPT=$(python3 -c "import json;print(json.load(open('training/runs/ax199-sft-s1337.json'))['ckpt'])")
OUT="training/runs/ax199-abstain-s${SEED}${SUF}"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "GPU занята:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; exit 3
fi
setsid nohup env LD_LIBRARY_PATH="$LDLP" /home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_sft.py \
  --ckpt "$CKPT" --bs 2 --lr 3e-4 --epochs 2 --seed "$SEED" --skip-before \
  --extra-data abstain_train_clean.jsonl --out "$OUT" > "$OUT.log" 2>&1 < /dev/null &
echo "PID $! → $OUT.log"; sleep 20; tail -3 "$OUT.log"
