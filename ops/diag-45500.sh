#!/usr/bin/env bash
# ops/diag-45500.sh — сторож-триггер диагностики сдвига loss на шаге 45 500.
#
# ADR-060 (детектор changepoint) и поправка 2026-11-14 к решению по сдвигу
# 42 375: пре-сдвигового чекпоинта не осталось (ретенция keep_last=3), поэтому
# проверка кросс-региональная — forward-only loss чекпоинта >= 45 500 на двух
# фиксированных регионах потока W (pre.bin / post.bin).  Скрипт дожидается
# шага, штатно останавливает обучение STOP-файлом, считает две оценки,
# пишет summary.json и ГАРАНТИРОВАННО поднимает обучение обратно.
#
# Режимы:
#   ops/diag-45500.sh             — рабочий прогон;
#   ops/diag-45500.sh --dry-run   — печать плана, ничего не изменяя.
#
# Коды выхода:
#   0  — диагностика выполнена (перезапуск делает trap на EXIT);
#   1  — не удалось открыть driver.log (bootstrap-сбой);
#   2  — обучение не остановилось за 30 мин (перезапуск делает trap);
#   3  — нет подходящего чекпоинта step-* >= TARGET_STEP с params/;
#   4  — не выполнены предусловия (входы/инструменты), обучение не тронуто;
#   64 — неверные аргументы.
#
# Скрипт не выполняет git-операций, ничего не удаляет рекурсивно и не пишет
# в $REPO; единственная запись вне $DIAG — страховочная копия чекпоинта
# хардлинками в /home/roman/gb10-shared/diag-ckpts (по ТЗ).

set -uo pipefail

# --- Точные константы (ТЗ, менять нельзя) -----------------------------------
RUN=/home/roman/gb10-shared/runs/axiom-long-pretrain-20261023/long-jax2-ab14050
ORCH=/home/roman/axiom-run/overnight/long_jax2_ab_full.sh
DIAG=/home/roman/axiom-run/diag-45500
REPO=/home/roman/axiom
PY=/home/roman/venv-axiom-0112/bin/python
EVAL=$REPO/tools/eval_checkpoint.py
DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy
PRE=$DIAG/pre.bin
POST=$DIAG/post.bin
TARGET_STEP=45500
PRE_THRESHOLD=4.365
PRE_BYTES=4194304
POST_BYTES=4194304

# --- Производные пути -------------------------------------------------------
PRETRAIN_DIR=$RUN/pretrain
PINNED_DIR=$PRETRAIN_DIR/pinned
CURSOR=$PINNED_DIR/cursor.json
STOP_FILE=$PRETRAIN_DIR/STOP
BACKUP_ROOT=/home/roman/gb10-shared/diag-ckpts
DRIVER_LOG=$DIAG/driver.log
RESTART_LOG=$DIAG/restart.log
PRE_JSON=$DIAG/pre.json
POST_JSON=$DIAG/post.json
SUMMARY_JSON=$DIAG/summary.json
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY_HELPER=$SCRIPT_DIR/diag_45500_summary.py

# --- Параметры ожидания -----------------------------------------------------
POLL_SECS=120            # опрос cursor.json
LOG_EVERY_POLLS=10       # логировать каждый 10-й опрос
STOP_WAIT_SECS=1800      # ожидание остановки обучения после STOP
STOP_POLL_SECS=10        # опрос процессов при остановке
EVAL_TIMEOUT_SECS=1800   # таймаут каждой оценки
RESTART_CHECK_SECS=60    # проверка появления процесса после перезапуска

# --- Состояние --------------------------------------------------------------
RESTART_DONE=0
CKPT=""
CKPT_NAME=""
CKPT_STEP=""

print_dry_run() {
  cat <<EOF
[diag-45500] DRY-RUN — только план; файлы не создаются и не удаляются
  RUN=$RUN
  ORCH=$ORCH
  DIAG=$DIAG
  REPO=$REPO
  PY=$PY
  EVAL=$EVAL
  DOMAIN=$DOMAIN
  PRE=$PRE ($PRE_BYTES байт)
  POST=$POST ($POST_BYTES байт)
  TARGET_STEP=$TARGET_STEP
  PRE_THRESHOLD=$PRE_THRESHOLD
  STOP-файл=$STOP_FILE
  чекпоинты=$PINNED_DIR/step-*
  страховочная копия=$BACKUP_ROOT/step-<номер>
  отчёты=$PRE_JSON, $POST_JSON, $SUMMARY_JSON
  журналы=$DRIVER_LOG, $RESTART_LOG
  helper=$SUMMARY_HELPER

План:
  1. ждать cursor.json step >= $TARGET_STEP (опрос каждые ${POLL_SECS} с)
  2. создать $STOP_FILE и ждать остановки обучения до ${STOP_WAIT_SECS} с
  3. выбрать наименьший чекпоинт step-* >= $TARGET_STEP с params/
  4. cp -al чекпоинта в $BACKUP_ROOT (если копии ещё нет)
  5. две последовательные оценки, таймаут ${EVAL_TIMEOUT_SECS} с каждая:
       $PY $EVAL --ckpt step<N>=\$CKPT --domain-ids $DOMAIN \\
         --w-shard $PRE --seq 2048 --max-tokens 1048576 --chunk-size 32 \\
         --out $PRE_JSON
       то же с --w-shard $POST --out $POST_JSON
  6. summary.json: verdict no_global_degradation при pre_loss <= $PRE_THRESHOLD,
     иначе degradation_suspect; ошибка разбора — inconclusive
  7. trap EXIT/INT/TERM: удалить STOP и, если обучение не запущено,
     выполнить перезапуск ORCH с кампанийным env (журнал $RESTART_LOG)
EOF
}

case "${1:-}" in
  --dry-run)
    if [ "$#" -ne 1 ]; then
      printf 'diag-45500: --dry-run не принимает дополнительных аргументов\n' >&2
      exit 64
    fi
    print_dry_run
    exit 0
    ;;
  "")
    ;;
  *)
    printf 'diag-45500: неизвестный аргумент: %s\n' "$1" >&2
    exit 64
    ;;
esac

# Весь дальнейший вывод — в журнал (ТЗ, п. 1).  Каталог должен существовать:
# pre.bin/post.bin уже лежат в $DIAG; mkdir -p делает запуск идемпотентным.
# Ловушки ставятся ДО первого выхода: любое завершение после этого проходит
# через гарантированный перезапуск.
log() {
  printf '%s [diag-45500] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

# --- Процессы обучения ------------------------------------------------------

# PID-ы процессов обучения.  Исключаем себя ($$) и сам pgrep; остальное —
# точное совпадение по cmdline (pgrep -f) с двумя шаблонами ТЗ.
training_pids() {
  local pattern pid comm
  for pattern in 'tools/pretrain_run\.py' 'long_jax2_ab_full\.sh'; do
    while IFS= read -r pid; do
      if [ -z "$pid" ]; then
        continue
      fi
      if [ "$pid" = "$$" ]; then
        continue
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        continue
      fi
      comm="$(cat "/proc/$pid/comm" 2>/dev/null)"
      if [ "$comm" = "pgrep" ]; then
        continue
      fi
      printf '%s\n' "$pid"
    done < <(pgrep -f -- "$pattern" 2>/dev/null)
  done
}

training_alive() {
  local pid
  while IFS= read -r pid; do
    if [ -n "$pid" ]; then
      return 0
    fi
  done < <(training_pids)
  return 1
}

# --- Гарантированный перезапуск ---------------------------------------------

start_training() {
  (
    cd "$REPO" || exit 1
    setsid nohup env \
      XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.96 \
      JAX_COMPILATION_CACHE_DIR=/home/roman/.cache/jax_cc_0112 \
      TF_GPU_ALLOCATOR=cuda_malloc_async \
      AXIOM_KDA_SOLVE=jax \
      AXIOM_MLA_DENSE_FLASH=0 \
      AXIOM_KDA_CC_IMPL=jax \
      AXIOM_GRAD_CKPT_POLICY=per_layer_block \
      AXIOM_MASTER_DTYPE=bf16 \
      AXIOM_MASTER_COMP=kahan \
      AXIOM_MLA_BWD_BF16=1 \
      AXIOM_CE_BF16=1 \
      AXIOM_COMPUTE_DTYPE=bf16 \
      AXIOM_MLA_PERSIST=1 \
      AXIOM_MTP_KDA_IMPL=campaign \
      AXIOM_GEMM_FP8=1 \
      AXIOM_MOE_BWD=fused \
      XLA_FLAGS=--xla_gpu_autotune_level=1 \
      bash "$ORCH" >>"$RESTART_LOG" 2>&1
  ) &
}

# Идемпотентен: EXIT-ловушка может сработать после INT/TERM.
restart_training() {
  if [ "$RESTART_DONE" = "1" ]; then
    return 0
  fi
  RESTART_DONE=1

  if [ -e "$STOP_FILE" ]; then
    if rm -f -- "$STOP_FILE"; then
      log "STOP-файл удалён: $STOP_FILE"
    else
      log "ERROR: не удалось удалить STOP-файл: $STOP_FILE"
    fi
  fi

  if training_alive; then
    log "процессы обучения уже работают — перезапуск не требуется"
    return 0
  fi

  log "процессы обучения не найдены — перезапускаю $ORCH"
  start_training
  sleep "$RESTART_CHECK_SECS"
  if training_alive; then
    log "перезапуск подтверждён через ${RESTART_CHECK_SECS} с"
  else
    log "ERROR: перезапуск не подтверждён через ${RESTART_CHECK_SECS} с"
  fi
  return 0
}

cleanup_on_exit() {
  local rc=$?
  log "выход (код $rc): гарантированный перезапуск"
  restart_training
  exit "$rc"
}

on_signal() {
  local signal_name=$1
  local signal_code=$2
  log "получен сигнал $signal_name: аварийное завершение"
  restart_training
  exit "$signal_code"
}

trap 'cleanup_on_exit' EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM

if ! mkdir -p -- "$DIAG"; then
  printf 'diag-45500: не удалось создать каталог журнала %s\n' "$DIAG" >&2
  exit 1
fi
exec >>"$DRIVER_LOG" 2>&1

# --- Предусловия ------------------------------------------------------------

check_inputs() {
  local ok=0 path size expected
  for path in "$PRE" "$POST"; do
    expected=$PRE_BYTES
    if [ "$path" = "$POST" ]; then
      expected=$POST_BYTES
    fi
    if [ ! -f "$path" ]; then
      log "ERROR: вход не найден: $path"
      ok=1
      continue
    fi
    size="$(stat -c %s -- "$path" 2>/dev/null)"
    case "$size" in
      ''|*[!0-9]*)
        log "ERROR: не читается размер: $path"
        ok=1
        continue
        ;;
    esac
    if [ "$size" -ne "$expected" ]; then
      log "ERROR: $path: $size байт, ожидалось $expected"
      ok=1
    else
      log "вход OK: $path ($size байт)"
    fi
  done

  # Без инструмента оценки и цели перезапуска останавливать обучение нельзя.
  for path in "$PY" "$EVAL" "$DOMAIN" "$ORCH" "$SUMMARY_HELPER"; do
    if [ ! -e "$path" ]; then
      log "ERROR: не найден обязательный путь: $path"
      ok=1
    fi
  done
  if [ -e "$PY" ] && [ ! -x "$PY" ]; then
    log "ERROR: интерпретатор не исполняемый: $PY"
    ok=1
  fi
  if [ ! -d "$REPO" ]; then
    log "ERROR: нет каталога репозитория: $REPO"
    ok=1
  fi
  return "$ok"
}

# --- Ожидание шага ----------------------------------------------------------

read_cursor_step() {
  "$PY" -c '
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        document = json.load(handle)
    step = document.get("step", 0) if isinstance(document, dict) else 0
    step = int(step)
except Exception:
    step = 0
if step < 0:
    step = 0
print(step)
' "$CURSOR"
}

wait_for_target_step() {
  local polls=0 step
  if [ ! -f "$CURSOR" ]; then
    log "WARN: курсор ещё не создан: $CURSOR — жду появления"
  fi
  while :; do
    step="$(read_cursor_step)"
    case "$step" in
      ''|*[!0-9]*) step=0 ;;
    esac
    if [ "$step" -ge "$TARGET_STEP" ]; then
      log "шаг $step >= $TARGET_STEP — останавливаю обучение"
      return 0
    fi
    polls=$((polls + 1))
    if [ $((polls % LOG_EVERY_POLLS)) -eq 0 ]; then
      log "ожидание: шаг $step, цель $TARGET_STEP (опрос $polls)"
    fi
    sleep "$POLL_SECS"
  done
}

# --- Остановка и чекпоинт ---------------------------------------------------

stop_training() {
  local waited=0
  if ! : >"$STOP_FILE"; then
    log "ERROR: не удалось создать STOP-файл: $STOP_FILE"
    return 2
  fi
  log "STOP-файл создан: $STOP_FILE"
  while training_alive; do
    if [ "$waited" -ge "$STOP_WAIT_SECS" ]; then
      log "ERROR: обучение не остановилось за ${STOP_WAIT_SECS} с"
      return 2
    fi
    sleep "$STOP_POLL_SECS"
    waited=$((waited + STOP_POLL_SECS))
    if [ $((waited % 60)) -eq 0 ]; then
      log "ожидание остановки: ${waited} с"
    fi
  done
  log "обучение остановлено (${waited} с после STOP)"
  return 0
}

# 0 — найден; 1 — нет каталога step-* >= TARGET_STEP; 2 — нет params/.
find_checkpoint() {
  local dir name number best="" best_number=""
  for dir in "$PINNED_DIR"/step-*; do
    if [ ! -d "$dir" ]; then
      continue
    fi
    name=${dir##*/}
    number=${name#step-}
    case "$number" in
      ''|*[!0-9]*) continue ;;
    esac
    number=$((10#$number))
    if [ "$number" -lt "$TARGET_STEP" ]; then
      continue
    fi
    if [ -z "$best_number" ] || [ "$number" -lt "$best_number" ]; then
      best=$dir
      best_number=$number
    fi
  done
  if [ -z "$best" ]; then
    return 1
  fi
  CKPT=$best
  CKPT_NAME=${best##*/}
  CKPT_STEP=$best_number
  if [ ! -d "$CKPT/params" ]; then
    return 2
  fi
  return 0
}

backup_checkpoint() {
  local dest=$BACKUP_ROOT/$CKPT_NAME
  if [ -d "$dest" ]; then
    log "страховочная копия уже существует: $dest"
    return 0
  fi
  if ! mkdir -p -- "$BACKUP_ROOT"; then
    log "WARN: не удалось создать каталог копий: $BACKUP_ROOT"
    return 1
  fi
  if cp -al -- "$CKPT" "$dest"; then
    log "страховочная копия (хардлинки): $dest"
    return 0
  fi
  log "WARN: cp -al не удалась: $CKPT -> $dest"
  return 1
}

# --- Оценка и сводка --------------------------------------------------------

run_eval() {
  local shard=$1 out=$2 label=$3 rc=0
  log "оценка $label: timeout ${EVAL_TIMEOUT_SECS} с, чекпоинт step${CKPT_STEP}, отчёт $out"
  timeout "$EVAL_TIMEOUT_SECS" env \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    "$PY" "$EVAL" \
    --ckpt "step${CKPT_STEP}=$CKPT" \
    --domain-ids "$DOMAIN" \
    --w-shard "$shard" \
    --seq 2048 \
    --max-tokens 1048576 \
    --chunk-size 32 \
    --out "$out"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "оценка $label завершена: rc=0"
  else
    log "ERROR: оценка $label: rc=$rc (timeout=${EVAL_TIMEOUT_SECS} с)"
  fi
  return "$rc"
}

write_inconclusive_summary() {
  local ts
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if printf '{"ckpt": "%s", "pre_loss": null, "post_loss": null, "delta": null, "verdict": "inconclusive", "threshold": %s, "ts": "%s"}\n' \
      "$CKPT" "$PRE_THRESHOLD" "$ts" >"$SUMMARY_JSON"; then
    log "summary (fallback): $SUMMARY_JSON — verdict inconclusive"
  else
    log "ERROR: не удалось записать $SUMMARY_JSON"
  fi
}

compute_summary() {
  log "вычисление решения по pre.json/post.json"
  if [ ! -f "$SUMMARY_HELPER" ]; then
    log "ERROR: helper сводки не найден: $SUMMARY_HELPER"
    write_inconclusive_summary
    return 0
  fi
  if "$PY" "$SUMMARY_HELPER" \
      --ckpt "$CKPT" \
      --pre "$PRE_JSON" \
      --post "$POST_JSON" \
      --threshold "$PRE_THRESHOLD" \
      --out "$SUMMARY_JSON"; then
    log "summary записан: $SUMMARY_JSON"
    return 0
  fi
  log "ERROR: helper сводки завершился с ошибкой"
  write_inconclusive_summary
  return 0
}

# --- Основной сценарий ------------------------------------------------------

main() {
  log "старт диагностики: цель шаг $TARGET_STEP, STOP=$STOP_FILE"
  if ! check_inputs; then
    log "ERROR: предусловия не выполнены — обучение не трогаю"
    exit 4
  fi

  wait_for_target_step

  local rc=0
  stop_training
  rc=$?
  if [ "$rc" -ne 0 ]; then
    log "ERROR: остановка не удалась (rc=$rc) — перезапуск через trap"
    exit "$rc"
  fi

  find_checkpoint
  rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$rc" -eq 2 ]; then
      log "ERROR: у чекпоинта нет params/: $CKPT"
    else
      log "ERROR: нет чекпоинта step-* >= $TARGET_STEP в $PINNED_DIR"
    fi
    exit 3
  fi
  log "выбран чекпоинт: $CKPT (step $CKPT_STEP)"

  backup_checkpoint || log "WARN: страховочная копия не создана — продолжаю"

  run_eval "$PRE" "$PRE_JSON" "pre" || log "WARN: оценка pre не удалась"
  run_eval "$POST" "$POST_JSON" "post" || log "WARN: оценка post не удалась"

  compute_summary

  log "диагностика завершена; перезапуск выполнит trap EXIT"
  exit 0
}

main
