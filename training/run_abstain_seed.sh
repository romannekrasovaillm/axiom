#!/usr/bin/env bash
# SFT модели A (199M) на 4080 с abstain-набором — ADR-019 Decision п.3. Рецепт идентичен трём базовым сидам
# (ckpt1400 Spark, bs 2, lr 3e-4, 2 эпохи), отличие только --extra-data abstain_train_clean.jsonl.
# GPU: jax-cuda12-plugin в venv-axiom-0112cpu-py312, CUDA-библиотеки из miniconda nvidia/* (ADR-019, «Обновление»).
#   ./run_abstain_seed.sh <seed> [out-suffix]   → training/runs/ax199-abstain-s<seed>.json + .log
#   env: CKPT=<путь> (по умолчанию ckpt базовых сидов, Spark step-1400); EXTRA=<файл|пусто> (по умолчанию abstain_train_clean.jsonl);
#        PREFIX=<префикс имени прогона> (по умолчанию ax199-abstain; например ax199-final для ckpt1658)
set -euo pipefail
SEED="${1:?seed}"; SUF="${2:-}"
cd "$(dirname "$0")/.."
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
CKPT="${CKPT:-$(python3 -c "import json;print(json.load(open('training/runs/ax199-sft-s1337.json'))['ckpt'])")}"
EXTRA="${EXTRA-abstain_train_clean.jsonl}"
EXTRA_ARG=(); [ -n "$EXTRA" ] && EXTRA_ARG=(--extra-data "$EXTRA")
PREFIX="${PREFIX:-ax199-abstain}"
THINK_ARG=(); [ -n "${THINK_MIX:-}" ] && THINK_ARG=(--think-mix "$THINK_MIX")   # напр. THINK_MIX=0 — рецепт без <think>
LR_ARG=(); [ -n "${LR_SCHED:-}" ] && LR_ARG=(--lr-schedule "$LR_SCHED")             # напр. LR_SCHED=cosine — warmup+косинус
OUT="training/runs/${PREFIX}-s${SEED}${SUF}"
[ -f "$OUT.pkl" ] && { echo "уже обучено: $OUT.pkl — пропускаю"; exit 0; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "GPU занята:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; exit 3
fi
setsid nohup env LD_LIBRARY_PATH="$LDLP" /home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_sft.py \
  --ckpt "$CKPT" --bs 2 --lr 3e-4 --epochs 2 --seed "$SEED" --skip-before "${EXTRA_ARG[@]}" "${THINK_ARG[@]}" "${LR_ARG[@]}" \
  --out "$OUT" > "$OUT.log" 2>&1 < /dev/null &
echo "PID $! → $OUT.log"; sleep 20; tail -3 "$OUT.log"
