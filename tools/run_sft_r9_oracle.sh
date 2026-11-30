#!/usr/bin/env bash
# Прогон эксперимента B ADR-086 п. 6: SFT на оракульных контрактах R9.
#
# По умолчанию — ТОЛЬКО ПЛАН (--plan): скрипт печатает команды и смету и не
# запускает ни обучения, ни модели.  Исполнение — явные --execute --allow-gpu;
# без обоих флагов запуск отклоняется (AD-7: одна нагрузка, волна 3 без GPU).
#
# Смета AD-8 обязательна: evidence/budget/<run_ref>.json проверяется до плана.
# Скрипт не подменяет шаги: build -> verify -> SFT -> журнал стадии -> страж
# журнала; порядок зафиксирован здесь, а не в голове оператора.
#
# Использование:
#   tools/run_sft_r9_oracle.sh --plan
#   tools/run_sft_r9_oracle.sh --plan --json
#   tools/run_sft_r9_oracle.sh --plan --run-ref axiom-sft-r9-v3-oracle \
#       --train-input data/train.jsonl --golden-input data/golden.jsonl
#
# Коды возврата: 0 — план напечатан/прогон исполнен; 1 — страж журнала FAIL;
# 2 — отказ входа (смета, аргументы, запрет GPU).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="plan"
JSON=0
ALLOW_GPU=0
RUN_REF="axiom-sft-r9-v3-oracle"
BUDGET="evidence/budget/${RUN_REF}.json"
OUT_DIR="evidence/runs/${RUN_REF}"
DATA_DIR="data/datasets/r9-oracle-sft"
TRAIN_INPUT="data/datasets/roles-v2-s1337/r9/train-compact-v2.jsonl"
GOLDEN_INPUT="data/datasets/roles-v2-s1337/r9/golden.jsonl"
PYTHON="${PYTHON:-python3}"
STEPS="4000"
SEED="1337"
VARIANT="V2"
CHECKPOINT="~/gb10-shared/checkpoints/sft-roles-r9-oracle"
TREE_HASH=""
GPU_HOURS="0"
WALL_CLOCK_S="0"
BUDGET_SET=0
OUT_SET=0

usage() {
  sed -n '1,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
  printf 'ошибка: %s\n' "$*" >&2
  exit 2
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --plan) MODE="plan" ;;
    --execute) MODE="execute" ;;
    --allow-gpu) ALLOW_GPU=1 ;;
    --json) JSON=1 ;;
    --run-ref) shift; [ "$#" -gt 0 ] || die "--run-ref без значения"; RUN_REF="$1"; if [ "$BUDGET_SET" -eq 0 ]; then BUDGET="evidence/budget/${RUN_REF}.json"; fi; if [ "$OUT_SET" -eq 0 ]; then OUT_DIR="evidence/runs/${RUN_REF}"; fi ;;
    --budget) shift; [ "$#" -gt 0 ] || die "--budget без значения"; BUDGET="$1"; BUDGET_SET=1 ;;
    --out) shift; [ "$#" -gt 0 ] || die "--out без значения"; OUT_DIR="$1"; OUT_SET=1 ;;
    --data) shift; [ "$#" -gt 0 ] || die "--data без значения"; DATA_DIR="$1" ;;
    --train-input) shift; [ "$#" -gt 0 ] || die "--train-input без значения"; TRAIN_INPUT="$1" ;;
    --golden-input) shift; [ "$#" -gt 0 ] || die "--golden-input без значения"; GOLDEN_INPUT="$1" ;;
    --python) shift; [ "$#" -gt 0 ] || die "--python без значения"; PYTHON="$1" ;;
    --steps) shift; [ "$#" -gt 0 ] || die "--steps без значения"; STEPS="$1" ;;
    --seed) shift; [ "$#" -gt 0 ] || die "--seed без значения"; SEED="$1" ;;
    --variant) shift; [ "$#" -gt 0 ] || die "--variant без значения"; VARIANT="$1" ;;
    --checkpoint) shift; [ "$#" -gt 0 ] || die "--checkpoint без значения"; CHECKPOINT="$1" ;;
    --tree-hash) shift; [ "$#" -gt 0 ] || die "--tree-hash без значения"; TREE_HASH="$1" ;;
    --gpu-hours) shift; [ "$#" -gt 0 ] || die "--gpu-hours без значения"; GPU_HOURS="$1" ;;
    --wall-clock-s) shift; [ "$#" -gt 0 ] || die "--wall-clock-s без значения"; WALL_CLOCK_S="$1" ;;
    -h|--help) usage; exit 0 ;;
    *) die "неизвестный аргумент: $1" ;;
  esac
  shift
done

[ -f "$BUDGET" ] || die "смета отсутствует: $BUDGET — запуск блокирован (AD-8/C-041)"

case "$STEPS" in
  ''|*[!0-9]*) die "--steps: нужно целое положительное число" ;;
esac
[ "$STEPS" -gt 0 ] || die "--steps: нужно целое положительное число"
case "$SEED" in
  ''|*[!0-9]*) die "--seed: нужно целое неотрицательное число" ;;
esac
case "$VARIANT" in
  V0|V1|V2|V3|V4) ;;
  *) die "--variant: ожидается V0–V4" ;;
esac

BUDGET_JSON="$("$PYTHON" - "$BUDGET" "$RUN_REF" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = sys.argv[2]
try:
    value = json.loads(path.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    print(f"смета не читается: {exc}", file=sys.stderr)
    raise SystemExit(2)
if not isinstance(value, dict):
    print("смета не объект", file=sys.stderr)
    raise SystemExit(2)
if value.get("run_ref") != expected:
    print(
        f"run_ref сметы {value.get('run_ref')!r} != {expected!r}",
        file=sys.stderr,
    )
    raise SystemExit(2)
estimate = value.get("gpu_hours_estimate")
if not isinstance(estimate, (int, float)) or isinstance(estimate, bool) or estimate <= 0:
    print("gpu_hours_estimate отсутствует или не положительное число", file=sys.stderr)
    raise SystemExit(2)
print(json.dumps({
    "run_ref": expected,
    "gpu_hours_estimate": estimate,
    "usd_estimate": value.get("usd_estimate"),
    "limit_usd": value.get("limit_usd"),
}, ensure_ascii=False))
PY
)" || exit 2

if [ "$MODE" = "execute" ]; then
  [ "$ALLOW_GPU" -eq 1 ] || die "исполнение требует --allow-gpu (AD-7: GPU в этой волне запрещён)"
  [ -n "${NET_JAX_BACKEND:-}" ] || die "исполнение требует NET_JAX_BACKEND (канонический бэкенд)"
  [ -n "$TREE_HASH" ] || die "исполнение требует --tree-hash чекпойнта (пин значением, AD-11)"
  [ "$GPU_HOURS" != "0" ] || die "исполнение требует --gpu-hours (факт, не 0)"
  [ "$WALL_CLOCK_S" != "0" ] || die "исполнение требует --wall-clock-s (факт, не 0)"
fi

build_cmd="$PYTHON tools/build_r9_oracle_sft.py build --input $TRAIN_INPUT --golden $GOLDEN_INPUT --out $DATA_DIR --snapshot-id r9-oracle-sft --render compact-v1"
verify_cmd="$PYTHON tools/build_r9_oracle_sft.py verify $DATA_DIR"
sft_cmd="$PYTHON tools/run_sft_smoke.py --data $DATA_DIR/train.jsonl --out $OUT_DIR/sft --steps $STEPS --seed $SEED"
journal_cmd="$PYTHON tools/write_sft_roles_journal.py --run-ref $RUN_REF --variant $VARIANT --roles r9 --dataset-card $DATA_DIR/card.json --train $DATA_DIR/train.jsonl --golden $DATA_DIR/golden.jsonl --seed $SEED --qat-weights off --checkpoint-path $CHECKPOINT --checkpoint-tree-hash ${TREE_HASH:-TREE_HASH} --gpu-hours $GPU_HOURS --wall-clock-s $WALL_CLOCK_S --budget $BUDGET --out $OUT_DIR/stage-journal.json"
check_cmd="$PYTHON tools/check_stage_journal.py --stage sft_roles $OUT_DIR/stage-journal.json"

if [ "$JSON" -eq 1 ]; then
  "$PYTHON" - "$BUDGET_JSON" "$RUN_REF" "$STEPS" "$SEED" "$VARIANT" "$OUT_DIR" "$DATA_DIR" "$build_cmd" "$verify_cmd" "$sft_cmd" "$journal_cmd" "$check_cmd" "$MODE" <<'PY'
import json
import sys

(
    budget_json,
    run_ref,
    steps,
    seed,
    variant,
    out_dir,
    data_dir,
    build_cmd,
    verify_cmd,
    sft_cmd,
    journal_cmd,
    check_cmd,
    mode,
) = sys.argv[1:]
budget = json.loads(budget_json)
print(json.dumps({
    "run_ref": run_ref,
    "mode": mode,
    "gpu_hours_estimate": budget["gpu_hours_estimate"],
    "usd_estimate": budget["usd_estimate"],
    "limit_usd": budget["limit_usd"],
    "steps": int(steps),
    "seed": int(seed),
    "variant": variant,
    "out_dir": out_dir,
    "data_dir": data_dir,
    "commands": [build_cmd, verify_cmd, sft_cmd, journal_cmd, check_cmd],
    "gpu_used": False,
}, ensure_ascii=False, indent=2))
PY
  exit 0
fi

printf '[plan] run_ref=%s\n' "$RUN_REF"
printf '[plan] budget=%s %s\n' "$BUDGET" "$BUDGET_JSON"
printf '[plan] stage=sft_roles variant=%s roles=r9 steps=%s seed=%s\n' "$VARIANT" "$STEPS" "$SEED"
printf '[plan] 1/5 build: %s\n' "$build_cmd"
printf '[plan] 2/5 verify: %s\n' "$verify_cmd"
printf '[plan] 3/5 sft: %s\n' "$sft_cmd"
printf '[plan] 4/5 journal: %s\n' "$journal_cmd"
printf '[plan] 5/5 check: %s\n' "$check_cmd"
printf '[plan] GPU: не запускается (AD-7, волна 3); исполнение — только --execute --allow-gpu\n'
printf '[plan] done\n'

if [ "$MODE" = "plan" ]; then
  exit 0
fi

# Исполнение (только с --execute --allow-gpu и NET_JAX_BACKEND).
"$PYTHON" tools/check_budget_gate.py --preflight "$RUN_REF" || exit $?
eval "$build_cmd"
eval "$verify_cmd"
eval "$sft_cmd"
eval "$journal_cmd"
eval "$check_cmd"
