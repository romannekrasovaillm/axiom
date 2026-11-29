#!/usr/bin/env bash
# eval_accept_r9_ab.sh — план приёмки A/B R9: SFT v2d против лучшего шага
# rl4-anchor-r9-v2d-full по стоп-правилу ADR-085 §10 (ADR-084 §5).
#
# Скрипт НЕ запускает GPU-работу сам по себе: без --dry-run он исполняет
# последовательность на GB10 (его запускает архитектор/человек, AD-7/AD-8).
# --dry-run печатает команды и ничего не трогает: ни nvidia-smi, ни лок, ни
# сеть, ни файлы прогона.
#
# Последовательность (каждый шаг — стоп при отказе):
#   1. журнал стадии rl4-anchor → лучший шаг (последний до срабатывания
#      стоп-правила; шаг 0 = SFT — RL-чекпойнт не принимается);
#   2. смета AD-8: tools/check_budget_gate.py --preflight;
#   3. карта: nvidia-smi util < 10 % и нет процессов SFT/RL/фасада;
#   4. лок кампании flock -n (~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock);
#   5. фасад A (SFT v2d, :8097) → /health → warmup → eval n=150 T=0;
#   6. фасад B (лучший шаг rl4-anchor) → /health → warmup → eval n=150 T=0;
#   7. независимый пересчёт: tools/check_eval_comparability.py --mode ab
#      --adr084 (json_valid не хуже, status_match строго выше, false_complete=0,
#      invented_step_refs не хуже).  Невыполнение — RL-чекпойнт не принимается,
#      остаётся SFT (честный FAIL).
#
# Пины eval: XLA_FLAGS=--xla_gpu_deterministic_ops (иначе
# environment_pin_mismatch), NET_JAX_BACKEND=gpu, JAX_PLATFORMS=cuda,
# JAX_DEFAULT_MATMUL_PRECISION=highest, seed 1337, T=0, guard r9,
# раскладка compact-v1, tokenizer/sha и checkpoint sha/step — значениями.
#
# Коды возврата: 0 — ACCEPT (ADR-084 §5), 1 — REJECT (честный FAIL, остаётся
# SFT), 2 — NOT_COMPARABLE, 3 — лок занят, 4 — карта занята/недоступна,
# 5 — журнал/чекпойнт не найдены, 6 — eval не измерен/ошибка входа,
# 7 — смета AD-8 не открывает прогон.
#
# Примеры:
#   tools/eval_accept_r9_ab.sh --dry-run
#   tools/eval_accept_r9_ab.sh \
#     --stage-journal "$HOME/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json" \
#     --baseline-ckpt "$HOME/gb10-shared/checkpoints/sft-checkpoints" \
#     --rl-ckpt-root "$HOME/gb10-shared/checkpoints/rl-roles/rl4-anchor-r9-v2d-full"
#
set -euo pipefail
IFS=$'\n\t'

DRY_RUN=0

usage() {
  sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
}

log() {
  printf 'eval_accept_r9_ab: %s\n' "$*"
}

die() {
  local code="$1"
  shift
  printf 'eval_accept_r9_ab: %s\n' "$*" >&2
  exit "$code"
}

# ---------------------------------------------------------------------------
# Аргументы (после разбора — значения по умолчанию; всё переопределяемо)
# ---------------------------------------------------------------------------
REPO="${AXIOM_REPO:-$HOME/axiom-rl}"
PYTHON_BIN="${AXIOM_PYTHON:-$HOME/venv-axiom-0112/bin/python}"
SHARED="${GB10_SHARED:-$HOME/gb10-shared}"
STAGE_JOURNAL="${STAGE_JOURNAL:-$HOME/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json}"
LOCK="${CAMPAIGN_LOCK:-$SHARED/.locks/axiom-r9-campaign-20261129.lock}"
BASELINE_CKPT="${BASELINE_CKPT:-$SHARED/checkpoints/sft-checkpoints}"
BASELINE_STEP="${BASELINE_STEP:-4000}"
BASELINE_TREE="${BASELINE_TREE_HASH:-834fe52e}"
RL_CKPT_ROOT="${RL_CKPT_ROOT:-$SHARED/checkpoints/rl-roles/rl4-anchor-r9-v2d-full}"
TOKENIZER="${TOKENIZER:-$SHARED/datasets/axiom-slice-v1/tokenizer/tokenizer.model}"
GOLDEN="${GOLDEN:-$SHARED/datasets/roles/roles-v1-s1337/r9/golden.jsonl}"
GOLDEN_SHA="${GOLDEN_SHA256:-}"
PORT="${PORT:-8097}"
MODEL="${MODEL:-axiom-arch-slice}"
OUT_DIR="${OUT_DIR:-$REPO/evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29}"
MAX_RUNTIME="${MAX_RUNTIME:-900}"
STOP_TOLERANCE="${STOP_TOLERANCE:-0.10}"
STOP_STEPS="${STOP_RULE_STEPS:-1}"
BUDGET_REF="${BUDGET_REF:-axiom-eval-rl4-anchor-r150-2026-11-29}"

while (($#)); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --repo)
      REPO="${2:?--repo требует путь}"
      shift 2
      ;;
    --python)
      PYTHON_BIN="${2:?--python требует путь}"
      shift 2
      ;;
    --stage-journal)
      STAGE_JOURNAL="${2:?--stage-journal требует путь}"
      shift 2
      ;;
    --lock)
      LOCK="${2:?--lock требует путь}"
      shift 2
      ;;
    --baseline-ckpt)
      BASELINE_CKPT="${2:?--baseline-ckpt требует путь}"
      shift 2
      ;;
    --baseline-step)
      BASELINE_STEP="${2:?--baseline-step требует число}"
      shift 2
      ;;
    --baseline-tree-hash)
      BASELINE_TREE="${2:?--baseline-tree-hash требует значение}"
      shift 2
      ;;
    --rl-ckpt-root)
      RL_CKPT_ROOT="${2:?--rl-ckpt-root требует путь}"
      shift 2
      ;;
    --tokenizer)
      TOKENIZER="${2:?--tokenizer требует путь}"
      shift 2
      ;;
    --golden)
      GOLDEN="${2:?--golden требует путь}"
      shift 2
      ;;
    --golden-sha256)
      GOLDEN_SHA="${2:?--golden-sha256 требует значение}"
      shift 2
      ;;
    --port)
      PORT="${2:?--port требует число}"
      shift 2
      ;;
    --model)
      MODEL="${2:?--model требует имя}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?--out-dir требует путь}"
      shift 2
      ;;
    --max-runtime)
      MAX_RUNTIME="${2:?--max-runtime требует число}"
      shift 2
      ;;
    --stop-tolerance)
      STOP_TOLERANCE="${2:?--stop-tolerance требует число}"
      shift 2
      ;;
    --stop-rule-steps)
      STOP_STEPS="${2:?--stop-rule-steps требует число}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die 2 "неизвестный аргумент: $1 (см. --help)"
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Вспомогательные проверки (в dry-run только печать)
# ---------------------------------------------------------------------------
require_file() {
  local path="$1" what="$2"
  if ((DRY_RUN)); then
    printf '+ test -f %q  # %s\n' "$path" "$what"
    return 0
  fi
  [[ -f "$path" ]] || die 5 "не найден $what: $path"
}

require_dir() {
  local path="$1" what="$2"
  if ((DRY_RUN)); then
    printf '+ test -d %q  # %s\n' "$path" "$what"
    return 0
  fi
  [[ -d "$path" ]] || die 5 "не найден $what: $path"
}

# ---------------------------------------------------------------------------
# 1. Лучший шаг из журнала стадии (ADR-085 §10)
# ---------------------------------------------------------------------------
BEST_STEP=""
TRIGGER_STEP=""
BEST_TREE=""
SELECT_NOTE=""

select_best_step() {
  local journal="$1"
  if ((DRY_RUN)); then
    printf '+ jq -r %q %q  # golden_history: шаги и status_match\n' \
      '.golden_history[] | [.step, .status_match] | @tsv' "$journal"
    printf '+ %q - %q ... # выбрать последний шаг до стоп-правила ADR-085 §10\n' \
      "$PYTHON_BIN" "$journal"
    BEST_STEP="<best-step>"
    TRIGGER_STEP="<trigger-step>"
    BEST_TREE="<tree-hash>"
    SELECT_NOTE="dry-run: шаг будет выбран из golden_history при живом прогоне"
    log "шаг B: ${BEST_STEP} (${SELECT_NOTE})"
    return 0
  fi
  [[ -f "$journal" ]] || die 5 "журнал стадии не найден: $journal"
  local output
  output="$("$PYTHON_BIN" - "$journal" "$STOP_TOLERANCE" "$STOP_STEPS" <<'PY'
import json
import sys

path, tolerance_arg, steps_arg = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(path, encoding="utf-8") as handle:
        journal = json.load(handle)
except (OSError, json.JSONDecodeError) as exc:
    print(f"ERROR\t-1\t\tжурнал не читается: {exc}")
    raise SystemExit(3)

history = [
    entry for entry in (journal.get("golden_history") or [])
    if isinstance(entry, dict) and entry.get("step") is not None
]
history.sort(key=lambda entry: int(entry["step"]))
if not history:
    print("ERROR\t-1\t\tв журнале нет golden_history — шаг не выбрать")
    raise SystemExit(3)

stop = journal.get("stop_rule") or {}
try:
    tolerance = float(stop.get("tolerance", tolerance_arg))
except (TypeError, ValueError):
    tolerance = float(tolerance_arg)
try:
    threshold = int(stop.get("threshold_steps", steps_arg))
except (TypeError, ValueError):
    threshold = int(steps_arg)

base = history[0]
try:
    base_status = float(base.get("status_match") or 0.0)
except (TypeError, ValueError):
    base_status = 0.0

trigger = None
trigger_delta = None
for entry in history[1:]:
    step = int(entry["step"])
    if step < threshold:
        continue
    try:
        status = float(entry.get("status_match") or 0.0)
    except (TypeError, ValueError):
        continue
    delta = status - base_status
    if delta < -tolerance:
        trigger = entry
        trigger_delta = delta
        break

if trigger is not None:
    index = history.index(trigger)
    best = history[index - 1] if index > 0 else base
    note = (
        f"стоп на шаге {trigger['step']} "
        f"(delta={trigger_delta:.6f} < -{tolerance}); "
        f"берём шаг до срабатывания — {best['step']}"
    )
else:
    best = history[-1]
    note = (
        f"стоп-правило не сработало (tolerance={tolerance}, "
        f"threshold={threshold}); берём последний замер — {best['step']}"
    )

step = int(best.get("step") or 0)
trees = {}
for record in journal.get("step_history") or []:
    if isinstance(record, dict) and record.get("step") is not None:
        trees[int(record["step"])] = record.get("policy_tree_hash") or ""
policy = journal.get("policy_checkpoint") or {}
tree = trees.get(step) or policy.get("tree_hash") or ""
trigger_step = int(trigger["step"]) if trigger is not None else -1
print(f"{step}\t{trigger_step}\t{tree}\t{note}")
PY
)"
  IFS=$'\t' read -r BEST_STEP TRIGGER_STEP BEST_TREE SELECT_NOTE <<<"$output"
  if [[ "$BEST_STEP" == "ERROR" ]]; then
    die 5 "журнал стадии: ${SELECT_NOTE}"
  fi
  log "шаг B: ${BEST_STEP}, стоп-шаг: ${TRIGGER_STEP}, ${SELECT_NOTE}"
  if ((BEST_STEP <= 0)); then
    die 1 "лучший шаг rl4-anchor = ${BEST_STEP} (SFT-инициализация): RL-чекпойнт не принимается, остаётся SFT (честный FAIL)"
  fi
}

# ---------------------------------------------------------------------------
# 2. Смета AD-8
# ---------------------------------------------------------------------------
budget_preflight() {
  if ((DRY_RUN)); then
    printf '+ ( cd %q && %q tools/check_budget_gate.py --preflight %q )\n' \
      "$REPO" "$PYTHON_BIN" "$BUDGET_REF"
    return 0
  fi
  (cd "$REPO" && "$PYTHON_BIN" tools/check_budget_gate.py --preflight "$BUDGET_REF") \
    || die 7 "смета ${BUDGET_REF} не открывает прогон (AD-8)"
}

# ---------------------------------------------------------------------------
# 3. Карта: util < 10 % и нет процессов SFT/RL/фасада
# ---------------------------------------------------------------------------
check_gpu_idle() {
  if ((DRY_RUN)); then
    printf '+ nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1  # < 10%%\n'
    printf '+ pgrep -af %q  # пусто (кроме своего pid)\n' 'run_rl_roles|run_sft|run_sft_smoke|pretrain_run|pocket_server'
    return 0
  fi
  command -v nvidia-smi >/dev/null 2>&1 || die 4 "nvidia-smi не найден"
  local util busy
  util="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits \
    | head -n1 | tr -d '[:space:]')"
  [[ "$util" =~ ^[0-9]+$ ]] || die 4 "nvidia-smi вернул не число: '$util'"
  if ((util >= 10)); then
    die 4 "GPU занята: util=${util}% >= 10% (AD-7: одна нагрузка за раз)"
  fi
  busy="$(pgrep -af 'run_rl_roles|run_sft|run_sft_smoke|pretrain_run|pocket_server' \
    | grep -v -E "^($$|$BASHPID) " || true)"
  if [[ -n "$busy" ]]; then
    printf '%s\n' "$busy" >&2
    die 4 "на карте есть процессы SFT/RL/фасада — отказ (AD-7)"
  fi
  log "GPU свободна: util=${util}%"
}

# ---------------------------------------------------------------------------
# 4. Лок кампании
# ---------------------------------------------------------------------------
take_campaign_lock() {
  local lock_dir
  lock_dir="$(dirname "$LOCK")"
  if ((DRY_RUN)); then
    printf '+ mkdir -p %q && exec 9>>%q && flock -n 9  # занят -> отказ (AD-7)\n' \
      "$lock_dir" "$LOCK"
    return 0
  fi
  mkdir -p "$lock_dir"
  exec 9>>"$LOCK"
  if ! flock -n 9; then
    die 3 "лок кампании занят: ${LOCK} (AD-7: одна нагрузка за раз)"
  fi
  log "лок кампании взят: ${LOCK}"
}

# ---------------------------------------------------------------------------
# 5-6. Фасад и прогрев
# ---------------------------------------------------------------------------
FACADE_PID=""

stop_facade() {
  local pid="${FACADE_PID:-}"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  if ((DRY_RUN)); then
    printf '+ kill %q; wait %q\n' "$pid" "$pid"
    FACADE_PID=""
    return 0
  fi
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  log "фасад остановлен: pid=${pid}"
  FACADE_PID=""
}

port_health_ok() {
  local port="$1"
  curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1
}

check_port_free() {
  local port="$1"
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time 2 http://127.0.0.1:%q/health  # должен отказать\n' \
      "$port"
    return 0
  fi
  if port_health_ok "$port"; then
    die 4 "порт ${port} уже отвечает /health — чужой фасад (AD-7)"
  fi
}

start_facade() {
  local ckpt="$1" port="$2" logfile="$3"
  local tokenizer_dir
  tokenizer_dir="$(dirname "$TOKENIZER")"
  local -a cmd=(
    env
    "NET_JAX_BACKEND=gpu"
    "JAX_PLATFORMS=cuda"
    "XLA_FLAGS=--xla_gpu_deterministic_ops"
    "$PYTHON_BIN" -u -m env.pocket_server
    --config-path net/config-arch195m.json
    --ckpt "$ckpt"
    --tokenizer-dir "$tokenizer_dir"
    --host 127.0.0.1
    --port "$port"
    --max-len 4096
    --prompt-format tokens
    --decode-guard r9
    --guard-temperature request
    --no-repeat-ngram 4
  )
  if ((DRY_RUN)); then
    printf '+ ( cd %q && ' "$REPO"
    printf '%q ' "${cmd[@]}"
    printf '> %q 2>&1 & echo $! > %q )\n' "$logfile" "${logfile}.pid"
    FACADE_PID="<pid>"
    return 0
  fi
  (cd "$REPO" && exec "${cmd[@]}") >"$logfile" 2>&1 &
  FACADE_PID=$!
  printf '%s\n' "$FACADE_PID" >"${logfile}.pid"
  log "фасад запущен: pid=${FACADE_PID} ckpt=${ckpt} port=${port}"
}

wait_health() {
  local port="$1" timeout="${2:-180}"
  if ((DRY_RUN)); then
    printf '+ until curl -fsS --max-time 2 http://127.0.0.1:%q/health >/dev/null 2>&1; do sleep 1; done  # timeout %ss\n' \
      "$port" "$timeout"
    return 0
  fi
  local deadline
  deadline=$((SECONDS + timeout))
  while ((SECONDS < deadline)); do
    if port_health_ok "$port"; then
      log "фасад отвечает: :${port}"
      return 0
    fi
    sleep 1
  done
  die 6 "фасад :${port} не поднялся за ${timeout}s; лог: ${OUT_DIR}/facade-${port}.log"
}

warmup() {
  local port="$1" out="$2"
  local payload url
  url="http://127.0.0.1:${port}/v1/chat/completions"
  payload="$(printf \
    '{"model":"%s","messages":[{"role":"user","content":"warmup"}],"temperature":0.0,"seed":1337,"max_tokens":1,"stream":false}' \
    "$MODEL")"
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time 300 -H %q -d %q %q > %q\n' \
      'Content-Type: application/json' "$payload" "$url" "$out"
    return 0
  fi
  curl -fsS --max-time 300 -H 'Content-Type: application/json' \
    -d "$payload" "$url" >"$out" \
    || die 6 "прогрев фасада :${port} не удался (см. ${out})"
}

snapshot_health() {
  local port="$1" out="$2"
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time 10 http://127.0.0.1:%q/health > %q\n' \
      "$port" "$out"
    return 0
  fi
  curl -fsS --max-time 10 "http://127.0.0.1:${port}/health" >"$out" \
    || die 6 "GET /health :${port} не удался"
}

health_tree_hash() {
  local file="$1"
  "$PYTHON_BIN" - "$file" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        data = json.load(handle)
except (OSError, json.JSONDecodeError):
    print("")
    raise SystemExit(0)
value = data.get("tree_hash") if isinstance(data, dict) else None
print(value if isinstance(value, str) else "")
PY
}

manifest_field() {
  local manifest="$1" field="$2"
  "$PYTHON_BIN" - "$manifest" "$field" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        data = json.load(handle)
except (OSError, json.JSONDecodeError):
    print("")
    raise SystemExit(0)
value = data.get(sys.argv[2]) if isinstance(data, dict) else None
print(value if isinstance(value, str) else "")
PY
}

assert_tree_prefix() {
  local label="$1" actual="$2" expected="$3"
  if ((DRY_RUN)); then
    printf '+ assert tree_hash %q: %q ~ %q\n' "$label" "$actual" "$expected"
    return 0
  fi
  [[ -n "$actual" ]] || die 6 "${label}: /health не отдал tree_hash"
  if [[ -z "$expected" ]]; then
    log "${label}: tree_hash=${actual} (ожидание не задано)"
    return 0
  fi
  case "$actual" in
    "$expected"*) return 0 ;;
  esac
  case "$expected" in
    "$actual"*) return 0 ;;
  esac
  die 6 "${label}: tree_hash=${actual} не совпадает с ожидаемым ${expected}"
}

# ---------------------------------------------------------------------------
# 7. Eval n=150 T=0 (пин XLA_FLAGS обязателен)
# ---------------------------------------------------------------------------
run_eval() {
  local label="$1" port="$2" ckpt="$3" tree="$4" ckpt_sha="$5" step="$6" out="$7"
  local -a cmd=(
    env
    "XLA_FLAGS=--xla_gpu_deterministic_ops"
    "NET_JAX_BACKEND=gpu"
    "JAX_PLATFORMS=cuda"
    "JAX_DEFAULT_MATMUL_PRECISION=highest"
    "$PYTHON_BIN" tools/eval_roles.py
    --base-url "http://127.0.0.1:${port}/v1"
    --model "$MODEL"
    --golden "$GOLDEN"
    --roles r9
    --n 150
    --min-n 150
    --render compact-v1
    --timeout 90
    --max-runtime "$MAX_RUNTIME"
    --seed 1337
    --backend gpu
    --precision highest
    --determinism xla_gpu_deterministic_ops
    --ckpt "$ckpt"
    --ckpt-tree-hash "$tree"
    --ckpt-sha256 "$ckpt_sha"
    --ckpt-step "$step"
    --tokenizer "$TOKENIZER"
    --server-prompt-format tokens
    --decode-guard r9
    --role-max-tokens 256
    --no-repeat-ngram 4
    --config net/config-arch195m.json
    --out "$out"
  )
  if [[ -n "$GOLDEN_SHA" ]]; then
    cmd+=(--expect-golden-sha256 "$GOLDEN_SHA")
  fi
  if ((DRY_RUN)); then
    printf '+ ( cd %q && ' "$REPO"
    printf '%q ' "${cmd[@]}"
    printf ')\n'
    return 0
  fi
  local rc
  set +e
  (cd "$REPO" && "${cmd[@]}")
  rc=$?
  set -e
  if ((rc > 1)); then
    die 6 "${label}: eval_roles rc=${rc} (>1: NOT_MEASURED/ошибка входа); артефакт: ${out}"
  fi
  log "${label}: eval_roles rc=${rc} (0/1 — измерено; пороги роли не подменяются)"
}

# ---------------------------------------------------------------------------
# 8. Сводка и независимый пересчёт
# ---------------------------------------------------------------------------
write_summary() {
  local a_report="$1" b_report="$2"
  if ((DRY_RUN)); then
    printf '+ %q - %q %q %q %q %q > %q  # сводка A/B\n' \
      "$PYTHON_BIN" "$OUT_DIR" "$a_report" "$b_report" \
      "$BEST_STEP" "$BEST_TREE" "$OUT_DIR/ab-run-summary.json"
    return 0
  fi
  "$PYTHON_BIN" - "$OUT_DIR" "$a_report" "$b_report" \
    "$BEST_STEP" "$TRIGGER_STEP" "$BEST_TREE" <<'PY'
import json
import sys
from datetime import datetime, timezone

out_dir, a_path, b_path, best_step, trigger_step, best_tree = sys.argv[1:7]

def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)

summary = {
    "schema": "axiom-eval-ab-run/1",
    "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    "artifacts": {"baseline": a_path, "candidate": b_path},
    "rl4_anchor": {
        "best_step": int(best_step),
        "trigger_step": int(trigger_step),
        "tree_hash": best_tree,
    },
    "baseline": {
        "checkpoint": load(a_path).get("pins", {}).get("checkpoint"),
        "golden": load(a_path).get("pins", {}).get("golden"),
        "tokenizer_sha256": load(a_path).get("pins", {}).get("tokenizer_sha256"),
        "status": load(a_path).get("acceptance_status"),
        "r9": load(a_path).get("roles", {}).get("R9"),
    },
    "candidate": {
        "checkpoint": load(b_path).get("pins", {}).get("checkpoint"),
        "golden": load(b_path).get("pins", {}).get("golden"),
        "tokenizer_sha256": load(b_path).get("pins", {}).get("tokenizer_sha256"),
        "status": load(b_path).get("acceptance_status"),
        "r9": load(b_path).get("roles", {}).get("R9"),
    },
}
with open(f"{out_dir}/ab-run-summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
PY
}

independent_recount() {
  local a_report="$1" b_report="$2"
  local -a cmd=(
    "$PYTHON_BIN" tools/check_eval_comparability.py
    --baseline "$a_report"
    --candidate "$b_report"
    --mode ab
    --adr084
    --json
    --out "$OUT_DIR/adr084-verdict.json"
  )
  if ((DRY_RUN)); then
    printf '+ ( cd %q && ' "$REPO"
    printf '%q ' "${cmd[@]}"
    printf ')\n'
    return 0
  fi
  local rc
  set +e
  (cd "$REPO" && "${cmd[@]}")
  rc=$?
  set -e
  case "$rc" in
    0) log "ADR-084 §5: ACCEPT — RL-чекпойнт принимается" ;;
    1) log "ADR-084 §5: REJECT — RL-чекпойнт не принимается, остаётся SFT (честный FAIL)" ;;
    2) log "ADR-084 §5: NOT_COMPARABLE — см. ${OUT_DIR}/adr084-verdict.json" ;;
    *) log "ADR-084 §5: ошибка пересчёта rc=${rc}" ;;
  esac
  return "$rc"
}

trap stop_facade EXIT

# ---------------------------------------------------------------------------
# Основная последовательность
# ---------------------------------------------------------------------------
log "режим: $([[ $DRY_RUN -eq 1 ]] && echo dry-run || echo ЖИВОЙ ПРОГОН НА GB10)"
log "repo=${REPO} python=${PYTHON_BIN}"
log "journal=${STAGE_JOURNAL}"

select_best_step "$STAGE_JOURNAL"

if [[ "$BEST_STEP" == "<best-step>" ]]; then
  RL_CKPT="${RL_CKPT_ROOT}/step-<best-step>"
  BASELINE_CKPT_SHA="<sha256-manifest>"
  RL_CKPT_SHA="<sha256-manifest>"
  BASELINE_HEALTH_TREE="<health-tree-hash>"
  RL_HEALTH_TREE="<health-tree-hash>"
else
  strict_dir="$RL_CKPT_ROOT/step-$(printf '%06d' "$BEST_STEP")"
  short_dir="$RL_CKPT_ROOT/step-${BEST_STEP}"
  BASELINE_MANIFEST="$BASELINE_CKPT/manifest.json"
  RL_MANIFEST="$strict_dir/manifest.json"
  if ((DRY_RUN)); then
    RL_CKPT="$strict_dir"
    BASELINE_CKPT_SHA="<sha256-manifest>"
    RL_CKPT_SHA="<sha256-manifest>"
    BASELINE_MANIFEST_TREE="<manifest-tree>"
    RL_MANIFEST_TREE="<manifest-tree>"
    printf '+ test -d %q || test -d %q  # чекпойнт шага B\n' \
      "$strict_dir" "$short_dir"
    printf '+ test -f %q && test -f %q  # manifest.json обоих чекпойнтов\n' \
      "$BASELINE_MANIFEST" "$RL_MANIFEST"
    printf '+ sha256sum %q %q  # ckpt sha значением\n' \
      "$BASELINE_MANIFEST" "$RL_MANIFEST"
  else
    require_dir "$BASELINE_CKPT" "чекпойнт A (SFT v2d)"
    require_file "$GOLDEN" "golden R9"
    require_file "$TOKENIZER" "tokenizer.model"
    require_file "$PYTHON_BIN" "python прогона"
    if [[ -d "$strict_dir" ]]; then
      RL_CKPT="$strict_dir"
    elif [[ -d "$short_dir" ]]; then
      RL_CKPT="$short_dir"
    else
      die 5 "чекпойнт шага ${BEST_STEP} не найден: ${strict_dir} или ${short_dir}"
    fi
    RL_MANIFEST="$RL_CKPT/manifest.json"
    require_file "$BASELINE_MANIFEST" "manifest.json чекпойнта A"
    require_file "$RL_MANIFEST" "manifest.json чекпойнта B"
    BASELINE_CKPT_SHA="$(sha256sum "$BASELINE_MANIFEST" | cut -d' ' -f1)"
    RL_CKPT_SHA="$(sha256sum "$RL_MANIFEST" | cut -d' ' -f1)"
    BASELINE_MANIFEST_TREE="$(manifest_field "$BASELINE_MANIFEST" checkpoint_hash)"
    RL_MANIFEST_TREE="$(manifest_field "$RL_MANIFEST" checkpoint_hash)"
    log "A: ${BASELINE_CKPT} tree≈${BASELINE_MANIFEST_TREE} sha=${BASELINE_CKPT_SHA}"
    log "B: ${RL_CKPT} tree≈${RL_MANIFEST_TREE} sha=${RL_CKPT_SHA}"
    if [[ -n "$BASELINE_TREE" && -n "$BASELINE_MANIFEST_TREE" ]]; then
      case "$BASELINE_MANIFEST_TREE" in
        "$BASELINE_TREE"*) ;;
        *)
          case "$BASELINE_TREE" in
            "$BASELINE_MANIFEST_TREE"*) ;;
            *) die 5 "baseline manifest tree=${BASELINE_MANIFEST_TREE} не совпадает с ${BASELINE_TREE}" ;;
          esac
          ;;
      esac
    fi
    if [[ -n "$BEST_TREE" && -n "$RL_MANIFEST_TREE" ]]; then
      case "$RL_MANIFEST_TREE" in
        "$BEST_TREE"*) ;;
        *)
          case "$BEST_TREE" in
            "$RL_MANIFEST_TREE"*) ;;
            *) die 5 "RL manifest tree=${RL_MANIFEST_TREE} не совпадает с журналом ${BEST_TREE}" ;;
          esac
          ;;
      esac
    fi
    if [[ -z "$BEST_TREE" ]]; then
      BEST_TREE="$RL_MANIFEST_TREE"
    fi
    BASELINE_HEALTH_TREE=""
    RL_HEALTH_TREE=""
  fi
fi

if ((DRY_RUN)); then
  printf '+ mkdir -p %q\n' "$OUT_DIR"
fi

budget_preflight
check_gpu_idle
check_port_free "$PORT"
take_campaign_lock

if ((!DRY_RUN)); then
  mkdir -p "$OUT_DIR"
fi

BASELINE_REPORT="$OUT_DIR/acceptance-a-sft-v2d.json"
RL_REPORT="$OUT_DIR/acceptance-b-rl4-step.json"
if [[ "$BEST_STEP" != "<best-step>" ]]; then
  RL_REPORT="$OUT_DIR/acceptance-b-rl4-step-$(printf '%06d' "$BEST_STEP").json"
fi

# --- фасад A ---------------------------------------------------------------
log "фасад A: SFT v2d step=${BASELINE_STEP}"
start_facade "$BASELINE_CKPT" "$PORT" "$OUT_DIR/facade-a.log"
wait_health "$PORT" 180
warmup "$PORT" "$OUT_DIR/warmup-a.json"
snapshot_health "$PORT" "$OUT_DIR/health-a.json"
if ((DRY_RUN)); then
  BASELINE_HEALTH_TREE="<health-tree-hash>"
else
  BASELINE_HEALTH_TREE="$(health_tree_hash "$OUT_DIR/health-a.json")"
fi
assert_tree_prefix "A" "$BASELINE_HEALTH_TREE" "$BASELINE_TREE"
run_eval "A" "$PORT" "$BASELINE_CKPT" "$BASELINE_HEALTH_TREE" \
  "$BASELINE_CKPT_SHA" "$BASELINE_STEP" "$BASELINE_REPORT"
stop_facade

# --- фасад B ---------------------------------------------------------------
log "фасад B: rl4-anchor step=${BEST_STEP}"
start_facade "$RL_CKPT" "$PORT" "$OUT_DIR/facade-b.log"
wait_health "$PORT" 180
warmup "$PORT" "$OUT_DIR/warmup-b.json"
snapshot_health "$PORT" "$OUT_DIR/health-b.json"
if ((DRY_RUN)); then
  RL_HEALTH_TREE="<health-tree-hash>"
else
  RL_HEALTH_TREE="$(health_tree_hash "$OUT_DIR/health-b.json")"
fi
assert_tree_prefix "B" "$RL_HEALTH_TREE" "$BEST_TREE"
run_eval "B" "$PORT" "$RL_CKPT" "$RL_HEALTH_TREE" \
  "$RL_CKPT_SHA" "$BEST_STEP" "$RL_REPORT"
stop_facade

# --- независимый пересчёт --------------------------------------------------
write_summary "$BASELINE_REPORT" "$RL_REPORT"
independent_recount "$BASELINE_REPORT" "$RL_REPORT"
rc=$?
log "артефакты: ${OUT_DIR}"
exit "$rc"
