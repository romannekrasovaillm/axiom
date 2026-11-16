#!/usr/bin/env bash
# ops/diag-transition-46500.sh — оценка на переходе W→Q (шаг 46 500).
#
# ADR-060 / решение по сдвигу loss от 2026-11-14 (поправка о переходе W→Q).
# Предыдущая диагностика (44 100 vs 46 209/46 233) дала рост loss на обоих
# регионах потока W (+0,269 pre, +0,201 post), вердикт degradation_suspect.
# Нужна вторая точка на переходе 46 500, чтобы решить по тренду:
#
#     delta_pre = pre_loss(46500) - pre_loss(44100)
#     delta_pre >  0,32  → degrades_further
#     0,22 .. 0,32       → stable
#     delta_pre <  0,22  → improving
#
# Механизм остановки отличается от ops/diag-45500.sh и принципиален:
#   1) STOP-файл создаётся, чтобы тренер штатно завершил шаг, а cron-страж
#      (guard-ab.sh, */5) НЕ перезапускал обучение во время оценки;
#   2) оркестратор добивается TERM-сигналом, и STOP держится до конца обеих
#      оценок — иначе оркестратор считает 1 шаг прогрессом и запускает новый
#      сегмент (цикл 1-шаговых сегментов).
# STOP удаляется ровно в одном месте — в trap EXIT/INT/TERM при
# гарантированном перезапуске обучения.
#
# Режимы:
#   ops/diag-transition-46500.sh             — рабочий прогон;
#   ops/diag-transition-46500.sh --dry-run   — печать плана, ничего не изменяя.
#
# Коды выхода:
#   0  — диагностика выполнена (перезапуск и маркер done делает trap);
#   1  — не удалось создать каталог журнала (bootstrap-сбой);
#   2  — тренер/оркестратор не остановились в отведённое время;
#   4  — не выполнены предусловия (входы/инструменты), обучение не тронуто;
#   64 — неверные аргументы.
#
# Скрипт не выполняет git-операций, ничего не удаляет рекурсивно и не пишет
# в $REPO; единственная запись вне $DIAG — страховочная копия чекпоинта
# хардлинками в /home/roman/gb10-shared/diag-ckpts.

set -uo pipefail

# --- Точные константы (ТЗ, менять нельзя) -----------------------------------
RUN=/home/roman/gb10-shared/runs/axiom-long-pretrain-20261023/long-jax2-ab14050
ORCH=/home/roman/axiom-run/overnight/long_jax2_ab_full.sh
DIAG=/home/roman/axiom-run/diag-transition-46500
REPO=/home/roman/axiom
PY=/home/roman/venv-axiom-0112/bin/python
EVAL=$REPO/tools/eval_checkpoint.py
DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy
PRE=/home/roman/axiom-run/diag-45500/pre.bin
POST=/home/roman/axiom-run/diag-45500/post.bin
BASE_CKPT=/home/roman/gb10-shared/diag-ckpts/step-00044100
TARGET_STEP=46500
CKPT_MAX_STEP=46600

# Порог тренда и параметры оценки (ТЗ).
DEGRADE_THRESHOLD=0.32
IMPROVE_THRESHOLD=0.22
MAX_TOKENS=524288
PRE_BYTES=4194304
POST_BYTES=4194304
BASE_NAME=c44100

# --- Производные пути -------------------------------------------------------
PRETRAIN_DIR=$RUN/pretrain
PINNED_DIR=$PRETRAIN_DIR/pinned
CURSOR=$PINNED_DIR/cursor.json
STOP_FILE=$PRETRAIN_DIR/STOP
BACKUP_ROOT=/home/roman/gb10-shared/diag-ckpts
DRIVER_LOG=$DIAG/driver.log
RESTART_LOG=$DIAG/restart.log
DONE_FILE=$DIAG/done
PRE_JSON=$DIAG/pre.json
POST_JSON=$DIAG/post.json
SUMMARY_JSON=$DIAG/summary.json
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY_HELPER=$SCRIPT_DIR/diag_45500_summary.py

# --- Шаблоны процессов ------------------------------------------------------
# Якорь ^ и [.] обязательны: pgrep/pkill -f не должны совпасть с собственной
# командной строкой агента (в ней встречается имя скрипта) или с pgrep/pkill.
TRAINER_RE='^/home/roman/venv-axiom-0112/bin/python tools/pretrain_run[.]py'
ORCH_ANY_RE='long_jax2_ab_full[.]sh'

# --- Параметры ожидания -----------------------------------------------------
POLL_SECS=120            # опрос cursor.json и каталога чекпоинтов
LOG_EVERY_POLLS=10       # логировать каждый 10-й опрос курсора
STOP_WAIT_SECS=300       # ожидание остановки тренера после STOP
STOP_POLL_SECS=5         # опрос процессов тренера
ORCH_WAIT_SECS=120       # ожидание завершения оркестратора после TERM
ORCH_POLL_SECS=2         # опрос процессов оркестратора/тренера
GPU_WAIT_SECS=120        # ожидание освобождения GPU
GPU_POLL_SECS=5          # опрос nvidia-smi
EVAL_TIMEOUT_SECS=1500   # таймаут каждой оценки
EVAL_KILL_AFTER_SECS=30  # KILL потомкам, игнорирующим TERM от timeout
RESTART_CHECK_SECS=60    # проверка появления процесса после перезапуска

# --- Состояние --------------------------------------------------------------
RESTART_DONE=0
CKPT=""
CKPT_NAME=""
CKPT_STEP=""

print_dry_run() {
  cat <<EOF
[diag-transition-46500] DRY-RUN — только план; файлы не создаются и не удаляются
  RUN=$RUN
  ORCH=$ORCH
  DIAG=$DIAG
  REPO=$REPO
  PY=$PY
  EVAL=$EVAL
  DOMAIN=$DOMAIN
  PRE=$PRE ($PRE_BYTES байт)
  POST=$POST ($POST_BYTES байт)
  BASE_CKPT=$BASE_CKPT (имя в отчёте: $BASE_NAME)
  TARGET_STEP=$TARGET_STEP (допустимый диапазон $TARGET_STEP..$CKPT_MAX_STEP)
  порог тренда: delta_pre > $DEGRADE_THRESHOLD → degrades_further;
                $IMPROVE_THRESHOLD..$DEGRADE_THRESHOLD → stable;
                < $IMPROVE_THRESHOLD → improving
  STOP-файл=$STOP_FILE
  чекпоинты=$PINNED_DIR/step-*
  страховочная копия=$BACKUP_ROOT/step-<номер>
  отчёты=$PRE_JSON, $POST_JSON, $SUMMARY_JSON
  журналы=$DRIVER_LOG, $RESTART_LOG
  helper=$SUMMARY_HELPER

План:
  1. ждать cursor.json step >= $TARGET_STEP (опрос каждые ${POLL_SECS} с)
     и чекпоинт step-* в [$TARGET_STEP, $CKPT_MAX_STEP] с params/
  2. создать $STOP_FILE и ждать остановки тренера до ${STOP_WAIT_SECS} с
  3. pkill -TERM -f '^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh'
     и ждать до ${ORCH_WAIT_SECS} с;
     STOP НЕ удаляется до конца обеих оценок
  4. дождаться свободного GPU (nvidia-smi, до ${GPU_WAIT_SECS} с;
     занят — WARN и продолжение)
  5. cp -al чекпоинта в $BACKUP_ROOT (если копии ещё нет)
  6. две последовательные оценки, таймаут ${EVAL_TIMEOUT_SECS} с каждая:
       $PY $EVAL --ckpt $BASE_NAME=\$BASE_CKPT --ckpt c<N>=\$CKPT \\
         --domain-ids $DOMAIN --w-shard \$SHARD \\
         --seq 2048 --max-tokens $MAX_TOKENS --chunk-size 32 --out \$OUT
  7. summary.json (helper $SUMMARY_HELPER): поля ckpt, pre_base, pre_new,
     delta_pre, post_base, post_new, delta_post, verdict, ts
  8. гарантированный перезапуск в trap EXIT/INT/TERM: удалить STOP и, если
     обучение не запущено,
     setsid nohup bash $ORCH >> $RESTART_LOG 2>&1 </dev/null &
     затем создать $DONE_FILE
EOF
}

case "${1:-}" in
  --dry-run)
    if [ "$#" -ne 1 ]; then
      printf 'diag-transition-46500: --dry-run не принимает дополнительных аргументов\n' >&2
      exit 64
    fi
    print_dry_run
    exit 0
    ;;
  "")
    ;;
  *)
    printf 'diag-transition-46500: неизвестный аргумент: %s\n' "$1" >&2
    exit 64
    ;;
esac

# --- Журнал и ловушки -------------------------------------------------------

log() {
  printf '%s [diag-transition-46500] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

if ! mkdir -p -- "$DIAG"; then
  printf 'diag-transition-46500: не удалось создать каталог журнала %s\n' "$DIAG" >&2
  exit 1
fi

# Весь дальнейший вывод — в журнал (ТЗ).  Ловушки ставятся сразу после
# создания каталога журнала: любое завершение, способное затронуть обучение,
# проходит через гарантированный перезапуск.
exec >>"$DRIVER_LOG" 2>&1

# --- Процессы обучения ------------------------------------------------------

# PID-ы процессов, чья командная строка совпала с шаблоном.  Исключаются
# собственный shell, pgrep и pkill: их cmdline содержит тот же шаблон.
process_pids() {
  local pattern=$1 pid comm
  while IFS= read -r pid; do
    if [ -z "$pid" ]; then
      continue
    fi
    if [ "$pid" = "$$" ] || [ "$pid" = "$BASHPID" ]; then
      continue
    fi
    comm="$(cat "/proc/$pid/comm" 2>/dev/null)"
    case "$comm" in
      pgrep|pkill) continue ;;
    esac
    if kill -0 "$pid" 2>/dev/null; then
      printf '%s\n' "$pid"
    fi
  done < <(pgrep -f -- "$pattern" 2>/dev/null)
}

any_process() {
  local pid
  while IFS= read -r pid; do
    if [ -n "$pid" ]; then
      return 0
    fi
  done < <(process_pids "$1")
  return 1
}

trainer_alive() {
  any_process "$TRAINER_RE"
}

orchestrator_alive() {
  any_process "$ORCH_ANY_RE"
}

training_alive() {
  trainer_alive || orchestrator_alive
}

# --- Гарантированный перезапуск ---------------------------------------------

start_training() {
  setsid nohup bash "$ORCH" >>"$RESTART_LOG" 2>&1 </dev/null &
}

# Идемпотентен: EXIT-ловушка может сработать после INT/TERM.
# Единственное место, где удаляется STOP (ТЗ: STOP держится до конца оценок).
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

mark_done() {
  if : >"$DONE_FILE"; then
    log "маркер завершения создан: $DONE_FILE"
  else
    log "ERROR: не удалось создать маркер завершения: $DONE_FILE"
  fi
}

cleanup_on_exit() {
  local rc=$?
  log "выход (код $rc): гарантированный перезапуск"
  restart_training
  mark_done
  exit "$rc"
}

on_signal() {
  local signal_name=$1
  local signal_code=$2
  log "получен сигнал $signal_name: аварийное завершение"
  restart_training
  mark_done
  exit "$signal_code"
}

trap 'cleanup_on_exit' EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM

# --- Предусловия ------------------------------------------------------------

check_inputs() {
  local ok=0 path expected size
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

  # Без инструмента оценки, базового чекпоинта и цели перезапуска
  # останавливать обучение нельзя.
  for path in "$PY" "$EVAL" "$DOMAIN" "$ORCH" "$SUMMARY_HELPER" "$BASE_CKPT/params"; do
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
  if [ ! -d "$PINNED_DIR" ]; then
    log "WARN: каталог pinned пока отсутствует: $PINNED_DIR — жду появления"
  fi
  return "$ok"
}

# --- Ожидание шага и чекпоинта ----------------------------------------------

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

# Наименьший каталог step-N в [TARGET_STEP, CKPT_MAX_STEP] с params/.
# 0 — найден; 1 — подходящего каталога пока нет.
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
    if [ "$number" -lt "$TARGET_STEP" ] || [ "$number" -gt "$CKPT_MAX_STEP" ]; then
      continue
    fi
    if [ ! -d "$dir/params" ]; then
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
  return 0
}

wait_for_checkpoint() {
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
      if find_checkpoint; then
        log "шаг $step >= $TARGET_STEP; выбран чекпоинт $CKPT (step $CKPT_STEP)"
        return 0
      fi
      polls=$((polls + 1))
      if [ $((polls % LOG_EVERY_POLLS)) -eq 0 ]; then
        log "ожидание чекпоинта step-* в [$TARGET_STEP, $CKPT_MAX_STEP] с params/ (опрос $polls)"
      fi
    else
      polls=$((polls + 1))
      if [ $((polls % LOG_EVERY_POLLS)) -eq 0 ]; then
        log "ожидание: шаг $step, цель $TARGET_STEP (опрос $polls)"
      fi
    fi
    sleep "$POLL_SECS"
  done
}

# --- Остановка обучения -----------------------------------------------------

# Шаг 3: STOP создаётся, тренер штатно завершает шаг и выходит.
stop_trainer() {
  local waited=0
  if ! : >"$STOP_FILE"; then
    log "ERROR: не удалось создать STOP-файл: $STOP_FILE"
    return 2
  fi
  log "STOP-файл создан: $STOP_FILE"
  while trainer_alive; do
    if [ "$waited" -ge "$STOP_WAIT_SECS" ]; then
      log "ERROR: тренер не остановился за ${STOP_WAIT_SECS} с"
      return 2
    fi
    sleep "$STOP_POLL_SECS"
    waited=$((waited + STOP_POLL_SECS))
    if [ $((waited % 60)) -eq 0 ]; then
      log "ожидание остановки тренера: ${waited} с после STOP"
    fi
  done
  log "тренер остановлен (${waited} с после STOP)"
  return 0
}

# Шаг 4: оркестратор добивается TERM; STOP остаётся на месте до конца оценок.
kill_orchestrator() {
  local waited=0 rc=0
  pkill -TERM -f "^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh" 2>/dev/null
  rc=$?
  case "$rc" in
    0) log "оркестратору отправлен TERM: ^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh" ;;
    1) log "WARN: процесс оркестратора не найден — жду завершения оставшихся" ;;
    *) log "WARN: pkill вернул $rc" ;;
  esac

  while trainer_alive || orchestrator_alive; do
    if [ "$waited" -ge "$ORCH_WAIT_SECS" ]; then
      log "ERROR: процессы обучения не завершились за ${ORCH_WAIT_SECS} с"
      return 2
    fi
    sleep "$ORCH_POLL_SECS"
    waited=$((waited + ORCH_POLL_SECS))
  done
  log "обучение остановлено (${waited} с после TERM); STOP держится"
  return 0
}

# Шаг 5: GPU должен освободиться до запуска оценки.  Занятый GPU не блокирует
# диагностику навсегда: WARN и продолжение (ТЗ).
wait_gpu_free() {
  local waited=0 output rc
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "WARN: nvidia-smi не найден — проверка занятости GPU пропущена"
    return 0
  fi
  while :; do
    output="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      log "WARN: nvidia-smi завершился с rc=$rc — проверка занятости GPU пропущена"
      return 0
    fi
    output="$(printf '%s' "$output" | tr -d '[:space:]')"
    if [ -z "$output" ]; then
      log "GPU свободен (compute-приложений нет)"
      return 0
    fi
    if [ "$waited" -ge "$GPU_WAIT_SECS" ]; then
      log "WARN: GPU занят через ${GPU_WAIT_SECS} с (pids: $output) — продолжаю оценку"
      return 0
    fi
    sleep "$GPU_POLL_SECS"
    waited=$((waited + GPU_POLL_SECS))
  done
}

# --- Чекпоинт и оценки ------------------------------------------------------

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

run_eval() {
  local shard=$1 out=$2 label=$3 rc=0
  if [ -e "$out" ]; then
    log "WARN: удаляю прежний отчёт $label: $out"
    if ! rm -f -- "$out"; then
      log "ERROR: не удалось удалить прежний отчёт: $out"
      return 2
    fi
  fi
  log "оценка $label: timeout ${EVAL_TIMEOUT_SECS} с, чекпоинты $BASE_NAME/$CKPT_STEP, отчёт $out"
  # </dev/null и timeout с KILL-страховкой: прошлый прогон подвисал после
  # записи JSON, наследуя stdin и оставляя потомков.
  timeout --kill-after="$EVAL_KILL_AFTER_SECS" "$EVAL_TIMEOUT_SECS" env \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    "$PY" "$EVAL" \
    --ckpt "$BASE_NAME=$BASE_CKPT" \
    --ckpt "c${CKPT_STEP}=$CKPT" \
    --domain-ids "$DOMAIN" \
    --w-shard "$shard" \
    --seq 2048 \
    --max-tokens "$MAX_TOKENS" \
    --chunk-size 32 \
    --out "$out" </dev/null
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "оценка $label завершена: rc=0"
  else
    log "ERROR: оценка $label: rc=$rc (timeout=${EVAL_TIMEOUT_SECS} с)"
  fi
  if [ -f "$out" ]; then
    log "отчёт $label записан: $out"
  else
    log "ERROR: отчёт $label не появился: $out"
  fi
  return "$rc"
}

# --- Сводка -----------------------------------------------------------------

write_inconclusive_summary() {
  local ts
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if printf '{"ckpt": "%s", "pre_base": null, "pre_new": null, "delta_pre": null, "post_base": null, "post_new": null, "delta_post": null, "verdict": "inconclusive", "ts": "%s"}\n' \
      "$CKPT" "$ts" >"$SUMMARY_JSON"; then
    log "summary (fallback): $SUMMARY_JSON — verdict inconclusive"
  else
    log "ERROR: не удалось записать $SUMMARY_JSON"
  fi
}

compute_summary() {
  log "вычисление тренда по pre.json/post.json"
  if [ ! -f "$SUMMARY_HELPER" ]; then
    log "ERROR: helper сводки не найден: $SUMMARY_HELPER"
    write_inconclusive_summary
    return 0
  fi
  if "$PY" "$SUMMARY_HELPER" \
      --mode transition \
      --ckpt "$CKPT" \
      --pre "$PRE_JSON" \
      --post "$POST_JSON" \
      --base-name "$BASE_NAME" \
      --new-name "c${CKPT_STEP}" \
      --degrade-threshold "$DEGRADE_THRESHOLD" \
      --improve-threshold "$IMPROVE_THRESHOLD" \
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
  local rc=0
  log "старт диагностики перехода W→Q: цель шаг $TARGET_STEP, STOP=$STOP_FILE"
  if ! check_inputs; then
    log "ERROR: предусловия не выполнены — обучение не трогаю"
    exit 4
  fi

  wait_for_checkpoint

  stop_trainer
  rc=$?
  if [ "$rc" -ne 0 ]; then
    log "ERROR: остановка тренера не удалась (rc=$rc) — перезапуск через trap"
    exit "$rc"
  fi

  kill_orchestrator
  rc=$?
  if [ "$rc" -ne 0 ]; then
    log "ERROR: остановка оркестратора не удалась (rc=$rc) — перезапуск через trap"
    exit "$rc"
  fi

  wait_gpu_free
  backup_checkpoint || log "WARN: страховочная копия не создана — продолжаю"

  run_eval "$PRE" "$PRE_JSON" "pre" || log "WARN: оценка pre не удалась"
  run_eval "$POST" "$POST_JSON" "post" || log "WARN: оценка post не удалась"

  compute_summary

  log "диагностика завершена; перезапуск и маркер done выполнит trap EXIT"
  exit 0
}

main
