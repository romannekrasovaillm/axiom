#!/usr/bin/env bash
# Оценка кандидата-чекпойнта роутера: carve-out 131 + расширенный abstain 17 + hybrid v2 скоринг.
# Запуск (GPU свободна): scripts/router_eval_candidate.sh <run_name> [venv-python]
#   run_name = имя файла training/runs/<run>.pkl
set -euo pipefail
RUN="${1:?run_name}"; PY="${2:-/home/roman/venv-axiom-0112cpu-py312/bin/python}"
cd "$(dirname "$0")/.."
PREFILL=$'<think>\n\n</think>\n'
# GPU-JAX: CUDA-библиотеки из miniconda nvidia (как в training/run_abstain_seed.sh)
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
export LD_LIBRARY_PATH="$LDLP"
"$PY" training/router_eval_dataset.py --pkl "training/runs/${RUN}.pkl" \
  --data training/data/sft_carveout.jsonl --prefill "$PREFILL" \
  --out "training/runs/${RUN}-prefill-thinkeval.json"
"$PY" training/router_eval_dataset.py --pkl "training/runs/${RUN}.pkl" \
  --data training/data/abstain_eval_ext.jsonl --prefill "$PREFILL" \
  --out "training/runs/${RUN}-abstain-ext-prefill-thinkeval.json"
python3 training/hybrid_router_score.py --rules training/results/rules_carveout.json \
  --model "training/runs/${RUN}-prefill-thinkeval.json" --policy v2 \
  --out-json "training/results/hybrid_router_v2_${RUN}.json" \
  --out-report "training/results/hybrid_router_v2_${RUN}.md"
