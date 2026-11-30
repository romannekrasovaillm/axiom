#!/usr/bin/env bash
# run_sft_r9_oracle.sh — план эксперимента B (линия W2-12): SFT R9 v3-oracle
# на минимальных оракульных контрактах + приёмка A/B против инкумбента v2d.
#
# Скрипт НЕ запускает GPU-работу сам по себе: без --dry-run он исполняет
# последовательность на GB10 (его запускает архитектор/человек, AD-7/AD-8).
# --dry-run печатает команды и ничего не трогает: ни nvidia-smi, ни лок, ни
# сеть, ни файлы прогона (закреплено тестом с ловушками на PATH).
#
# Что меняется против v2d — только цель ассистента (минимальный контракт
# оракула); рецепт, префикс, база и раскладка — как у v2d:
#   steps 4000 · seq 512 · lr 2e-4 cosine warmup 3 % · seed 1337 · qat on ·
#   save_every 200 · база axiom-40m/step-00001221 · данные compact-v1.
#
# Последовательность (каждый шаг — стоп при отказе):
#   0. вход: python, токенизатор, golden, набор + манифест, чекпойнты;
#   1. набор (CPU): tools/build_r9_oracle_sft.py verify — sha, цель == контракт
#      оракула, golden ∩ train = 0 по id (AD-12); sha файла == манифесту;
#   2. потолок golden (CPU): tools/build_r9_oracle_sft.py audit --first 150 —
#      сколько записей оценки недостижимы при рендере compact-v1;
#   3. смета AD-8: tools/check_budget_gate.py --preflight;
#   4. рецепт (если задан --v2d-journal): сверка lr/warmup/steps/seq/seed/базы
#      журнала v2d с планом — расхождение = отказ (меняется только цель);
#   5. карта: nvidia-smi util < 10 % и нет процессов SFT/RL/фасада (AD-7);
#   6. порт свободен; лок кампании flock -n (занят — отказ);
#   7. симлинк data/r9-train-oracle-v1.jsonl -> ~/gb10-shared (C-032);
#   8. SFT: tools/run_sft_smoke.py с аргументами рецепта v2d, --seq-len 512,
#      чекпойнты в ~/gb10-shared/checkpoints/sft-ckpt-v3-oracle; pid-файл,
#      таймаут по смете; XLA_FLAGS=--xla_gpu_deterministic_ops;
#   9. журнал стадии sft_roles: tools/write_sft_roles_journal.py (копии полей
#      из нативного журнала, манифеста и сметы) + tools/check_stage_journal.py;
#  10. приёмка n=150, guard r9, T=0, tools/eval_roles.py --render facade —
#      фасад с --role-render compact-v1 (рендер как в обучении v2d),
#      --think-budget 0 (блок мысли запрещён), --guard-temperature zero;
#      нога A — v2d (в той же сессии и раскладке, AD-11), нога B — v3-oracle;
#      tree_hash и render фасада сверяются с ожидаемыми (fail-closed);
#  11. сравнимость: tools/check_eval_comparability.py --mode ab; сводка с
#      предрегистрированным прочтением (пороги роли не меняются).
#
# Пины eval: XLA_FLAGS=--xla_gpu_deterministic_ops, NET_JAX_BACKEND=gpu,
# JAX_PLATFORMS=cuda, JAX_DEFAULT_MATMUL_PRECISION=highest, seed 1337, T=0,
# guard r9, раскладка compact-v1 (фасад), tokenizer и checkpoint sha/step —
# значениями.
#
# Коды возврата: 0 — прогон исполнен, оба замера есть (вердикт роли — в
# артефактах: PASS/FAIL печатается как есть); 2 — ошибка аргументов;
# 3 — лок занят; 4 — карта занята/недоступна; 5 — вход не найден или не
# сходится (набор, verify, рецепт); 6 — SFT не исполнен / журнал не по
# контракту; 7 — смета AD-8 не открывает прогон; 8 — приёмка не измерена
# или A/B несравнимы; 9 — таймаут SFT по смете.
#
# Примеры:
#   tools/run_sft_r9_oracle.sh --dry-run
#   tools/run_sft_r9_oracle.sh --only accept   # SFT уже исполнен, журнал на месте
#   tools/run_sft_r9_oracle.sh --v2d-journal ~/gb10-shared/runs/axiom-sft-r9-v2d/stage-journal.json

set -euo pipefail
IFS=$'\n\t'

DRY_RUN=0
ONLY="all"
ME="run_sft_r9_oracle"

usage() {
  sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'
}

log() {
  printf '%s: %s\n' "$ME" "$*"
}

die() {
  local code="$1"
  shift
  printf '%s: %s\n' "$ME" "$*" >&2
  exit "$code"
}

# ---------------------------------------------------------------------------
# Аргументы: переопределяемое (env → CLI).  Производные пути (лок, набор,
# токенизатор, golden, чекпойнты) считаются ПОСЛЕ разбора — от итоговых
# SHARED/REPO, а не от значений по умолчанию (иначе --shared не действует).
# ---------------------------------------------------------------------------
REPO="${AXIOM_REPO:-}"
PYTHON_BIN="${AXIOM_PYTHON:-}"
SHARED="${GB10_SHARED:-}"
LOCK="${CAMPAIGN_LOCK:-}"
DATASET_DIR=""
TRAIN=""
MANIFEST=""
TOKENIZER=""
GOLDEN=""
GOLDEN_SHA=""
BASE_CKPT=""
BASE_TREE=""
V2D_CKPT=""
V2D_TREE=""
V2D_JOURNAL=""
CKPT_DIR=""
RUN_OUT=""
EVAL_OUT=""
RUN_REF="axiom-sft-r9-v3-oracle"
BUDGET_REF="axiom-sft-r9-v3-oracle"
DATA_LINK="data/r9-train-oracle-v1.jsonl"
V2D_STEP="4000"
RUN_OUT_REL="evidence/runs/$RUN_REF"
EVAL_OUT_REL="evidence/runs/eval-sft-r9-v3-oracle"
STEPS="4000"
SEQ_LEN="512"
LR="2e-4"
WARMUP="0.03"
SEED="1337"
SAVE_EVERY="200"
POOL_DOCS=""
DOC_CHARS="0"
N="150"
PORT="8099"
MODEL="axiom-arch-slice"
SFT_TIMEOUT="6000"
EVAL_MAX_RUNTIME="900"
HEALTH_TIMEOUT="240"
WARMUP_TIMEOUT="300"
VARIANT="V2"

# Предрегистрация прочтения (константы видны в dry-run ДО запуска; менять —
# только до прогона).  Пороги роли (ADR-082 п. 6: json_valid ≥ 0,95,
# schema_valid ≥ 0,95, status_match = 1,0, false_complete = 0,
# invented_step_refs = 0) живут в tools/eval_roles.py и здесь не дублируются.
PREREG_INV_PER_ANSWER_MAX="0.1"   # «invented ≈ 0» = ≤ 0,1 ссылки на ответ (≤ 15 при n=150)
PREREG_FC_MAX="0"                 # false_complete = 0
PREREG_SM_BASELINE="0.946667"     # status_match v2d, n=150 (evidence/runs/eval-v2d-compact)
PREREG_SM_HALF_WIDTH="0.0356"     # 2·SE доли 0,95 при n=150 ≈ 3,6 п.п. — «≈ 0,95»
PREREG_SM_MIN="0.947"             # «status_match ≥ 0,947» из постановки

while (($#)); do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --only) ONLY="${2:?--only требует all|sft|accept}"; shift 2 ;;
    --repo) REPO="${2:?--repo требует путь}"; shift 2 ;;
    --python) PYTHON_BIN="${2:?--python требует путь}"; shift 2 ;;
    --shared) SHARED="${2:?--shared требует путь}"; shift 2 ;;
    --lock) LOCK="${2:?--lock требует путь}"; shift 2 ;;
    --train) TRAIN="${2:?--train требует путь}"; shift 2 ;;
    --manifest) MANIFEST="${2:?--manifest требует путь}"; shift 2 ;;
    --tokenizer) TOKENIZER="${2:?--tokenizer требует путь}"; shift 2 ;;
    --golden) GOLDEN="${2:?--golden требует путь}"; shift 2 ;;
    --golden-sha256) GOLDEN_SHA="${2:?--golden-sha256 требует значение}"; shift 2 ;;
    --base-ckpt) BASE_CKPT="${2:?--base-ckpt требует путь}"; shift 2 ;;
    --base-tree-hash) BASE_TREE="${2:?--base-tree-hash требует значение}"; shift 2 ;;
    --v2d-ckpt) V2D_CKPT="${2:?--v2d-ckpt требует путь}"; shift 2 ;;
    --v2d-tree-hash) V2D_TREE="${2:?--v2d-tree-hash требует значение}"; shift 2 ;;
    --v2d-journal) V2D_JOURNAL="${2:?--v2d-journal требует путь}"; shift 2 ;;
    --ckpt-dir) CKPT_DIR="${2:?--ckpt-dir требует путь}"; shift 2 ;;
    --run-out) RUN_OUT="${2:?--run-out требует путь}"; shift 2 ;;
    --eval-out) EVAL_OUT="${2:?--eval-out требует путь}"; shift 2 ;;
    --steps) STEPS="${2:?--steps требует число}"; shift 2 ;;
    --seq-len) SEQ_LEN="${2:?--seq-len требует число}"; shift 2 ;;
    --lr) LR="${2:?--lr требует число}"; shift 2 ;;
    --warmup) WARMUP="${2:?--warmup требует число}"; shift 2 ;;
    --seed) SEED="${2:?--seed требует число}"; shift 2 ;;
    --save-every) SAVE_EVERY="${2:?--save-every требует число}"; shift 2 ;;
    --pool-docs) POOL_DOCS="${2:?--pool-docs требует число}"; shift 2 ;;
    --n) N="${2:?--n требует число}"; shift 2 ;;
    --port) PORT="${2:?--port требует число}"; shift 2 ;;
    --model) MODEL="${2:?--model требует имя}"; shift 2 ;;
    --budget-ref) BUDGET_REF="${2:?--budget-ref требует имя}"; shift 2 ;;
    --sft-timeout) SFT_TIMEOUT="${2:?--sft-timeout требует число}"; shift 2 ;;
    --eval-max-runtime) EVAL_MAX_RUNTIME="${2:?--eval-max-runtime требует число}"; shift 2 ;;
    --health-timeout) HEALTH_TIMEOUT="${2:?--health-timeout требует число}"; shift 2 ;;
    --warmup-timeout) WARMUP_TIMEOUT="${2:?--warmup-timeout требует число}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die 2 "неизвестный аргумент: $1 (см. --help)" ;;
  esac
done
case "$ONLY" in
  all|sft|accept) ;;
  *) die 2 "--only допускает all|sft|accept (получено '$ONLY')" ;;
esac

# Значения по умолчанию — от итоговых SHARED/REPO (после разбора аргументов).
REPO="${REPO:-$HOME/axiom}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/venv-axiom-0112/bin/python}"
SHARED="${SHARED:-$HOME/gb10-shared}"
LOCK="${LOCK:-$SHARED/.locks/axiom-r9-campaign-20261129.lock}"
DATASET_DIR="${DATASET_DIR:-$SHARED/datasets/roles/roles-r9-oracle-s1337/r9}"
TRAIN="${TRAIN:-$DATASET_DIR/train-oracle-v1.jsonl}"
MANIFEST="${MANIFEST:-$DATASET_DIR/manifest.json}"
TOKENIZER="${TOKENIZER:-$SHARED/datasets/axiom-slice-v1/tokenizer/tokenizer.model}"
GOLDEN="${GOLDEN:-$SHARED/datasets/roles/roles-v1-s1337/r9/golden.jsonl}"
GOLDEN_SHA="${GOLDEN_SHA:-abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2}"
BASE_CKPT="${BASE_CKPT:-$SHARED/checkpoints/axiom-40m/step-00001221}"
BASE_TREE="${BASE_TREE:-feda38cca3196dc4c8c1bf94a6e41a7b437ef00ba58d992c98077471b988741a}"
V2D_CKPT="${V2D_CKPT:-$SHARED/checkpoints/sft-checkpoints}"
V2D_TREE="${V2D_TREE:-834fe52e}"
CKPT_DIR="${CKPT_DIR:-$SHARED/ckpt-v3-oracle/$RUN_REF}"
RUN_OUT="${RUN_OUT:-$REPO/$RUN_OUT_REL}"
EVAL_OUT="${EVAL_OUT:-$REPO/$EVAL_OUT_REL}"

# Канонический каталог чекпойнтов выводит сам раннер: checkpoints/sft-<родитель --ckpt-dir>.
EXPECTED_CANONICAL="$SHARED/checkpoints/sft-$(basename "$(dirname "$CKPT_DIR")")"
NATIVE_JOURNAL="$RUN_OUT/stage-journal.json"
ROLES_JOURNAL="$RUN_OUT/sft_roles-journal.json"
FLOOR_REPORT="$EVAL_OUT/golden-oracle-floor.json"
V2D_REPORT="$EVAL_OUT/acceptance-a-sft-v2d.json"
V3_REPORT="$EVAL_OUT/acceptance-b-v3-oracle.json"
COMPARABILITY="$EVAL_OUT/comparability.json"
SUMMARY="$EVAL_OUT/ab-run-summary.json"
V3_TREE="<tree-hash из нативного журнала>"
FACADE_PID=""
FACADE_PIDFILE=""

# ---------------------------------------------------------------------------
# Единый паттерн: команда собрана один раз (массив) — печать и исполнение из неё
# ---------------------------------------------------------------------------
print_cmd() {
  printf '+ ( cd %q && ' "$REPO"
  printf '%q ' "$@"
  printf ')\n'
}

run_cmd() {
  # $1 — код возврата при отказе, $2 — сообщение; далее — команда (массив).
  local code="$1" message="$2"
  shift 2
  if ((DRY_RUN)); then
    print_cmd "$@"
    return 0
  fi
  local rc=0
  (cd "$REPO" && "$@") || rc=$?
  if ((rc != 0)); then
    die "$code" "$message (rc=$rc)"
  fi
}

start_bg() {
  # $1 — имя (тег) для лога/pid-файла, $2 — каталог; далее — команда.
  # Своя группа процессов (setsid): стоп — kill -TERM -- -<pid>; fd 9 лока
  # наследуется — лок держится, пока жива нагрузка.  Печать (dry-run) и
  # исполнение — одна и та же команда.
  local tag="$1" out_dir="$2"
  shift 2
  local log="$out_dir/$tag.log" pid_file="$out_dir/$tag.pid"
  if ((DRY_RUN)); then
    printf '+ ( cd %q && setsid ' "$REPO"
    printf '%q ' "$@"
    printf ') > %q 2>&1 & echo $! > %q  # pid; стоп: kill -TERM -- -<pid>\n' "$log" "$pid_file"
    FACADE_PID="<pid-$tag>"
    FACADE_PIDFILE=""
    return 0
  fi
  (cd "$REPO" && exec setsid "$@") >"$log" 2>&1 &
  FACADE_PID=$!
  FACADE_PIDFILE="$pid_file"
  printf '%s\n' "$FACADE_PID" >"$pid_file"
  log "запущено $tag: pid=$FACADE_PID (стоп: kill -TERM -- -$FACADE_PID), лог: $log"
}

stop_bg() {
  local pid="${FACADE_PID:-}"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  if ((DRY_RUN)); then
    printf '+ kill -TERM -- -%q; wait %q; rm -f <pid-файл>  # остановка\n' "$pid" "$pid"
    FACADE_PID=""
    return 0
  fi
  kill -TERM -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  rm -f "${FACADE_PIDFILE:-}"
  FACADE_PIDFILE=""
  log "остановлено: pid=$pid"
  FACADE_PID=""
}

on_exit() {
  stop_bg
}
trap on_exit EXIT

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

py() {
  # $1 — код при отказе, $2 — сообщение, $3 — комментарий dry-run; далее —
  # аргументы для python-сниппета на stdin.
  local code="$1" message="$2" comment="$3"
  shift 3
  if ((DRY_RUN)); then
    local rendered="" arg
    for arg in "$@"; do
      rendered+="$(printf '%q ' "$arg")"
    done
    printf '+ %q - %s # %s\n' "$PYTHON_BIN" "$rendered" "$comment"
    return 0
  fi
  local rc=0
  "$PYTHON_BIN" - "$@" || rc=$?
  if ((rc != 0)); then
    die "$code" "$message (rc=$rc)"
  fi
}

json_field() {
  # $1 — файл, $2 — путь через точку; пусто, если нет.
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import json, sys
try:
    node = json.loads(open(sys.argv[1], encoding="utf-8").read())
    for key in sys.argv[2].split("."):
        node = node[key]
except Exception:
    node = None
print("" if node is None or isinstance(node, (dict, list)) else node)
PY
}

# ---------------------------------------------------------------------------
# 0. Вход
# ---------------------------------------------------------------------------
check_inputs() {
  require_file "$PYTHON_BIN" "python прогона (venv с jax)"
  require_file "$TOKENIZER" "tokenizer.model"
  require_file "$GOLDEN" "golden R9"
  require_file "$REPO/net/config-arch195m.json" "конфиг модели"
  if [[ "$ONLY" != "accept" ]]; then
    require_file "$TRAIN" "train-oracle-v1.jsonl"
    require_file "$MANIFEST" "manifest.json набора"
    require_dir "$BASE_CKPT" "базовый чекпойнт axiom-40m/step-00001221"
  else
    require_file "$NATIVE_JOURNAL" "нативный журнал стадии SFT (--only accept)"
    require_file "$ROLES_JOURNAL" "журнал sft_roles (--only accept)"
  fi
  require_dir "$V2D_CKPT" "чекпойнт v2d (нога A)"
  require_file "$V2D_CKPT/manifest.json" "manifest.json чекпойнта v2d"
  if [[ -n "$V2D_JOURNAL" ]]; then
    require_file "$V2D_JOURNAL" "журнал v2d для сверки рецепта"
  fi
}

# ---------------------------------------------------------------------------
# 1-2. Набор: verify и потолок golden (CPU, до всякого захвата карты)
# ---------------------------------------------------------------------------
verify_dataset() {
  run_cmd 5 "набор не проходит verify (sha / цель != контракт оракула / golden ∩ train ≠ 0)" \
    "$PYTHON_BIN" tools/build_r9_oracle_sft.py verify "$(dirname "$MANIFEST")" --golden "$GOLDEN"
  # Отказ до захвата карты, а не после SFT: журнал sft_roles требует измеренный
  # golden ∩ train (manifest.golden_check.status == ok) — иначе выводилка
  # откажет на шаге 9, когда GPU-часы уже потрачены.
  py 5 "в манифесте набора golden ∩ train не измерен (golden_check.status != ok): пересоберите набор с --golden" \
    "manifest: sha файла == outputs.train.sha256; golden_check.status == ok, пересечение 0" \
    "$TRAIN" "$MANIFEST" <<'PY'
import hashlib, json, sys
manifest = json.load(open(sys.argv[2], encoding="utf-8"))
actual = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
expected = manifest["outputs"]["train"]["sha256"]
if actual != expected:
    print(f"sha256 {actual} != manifest {expected}", file=sys.stderr)
    raise SystemExit(1)
check = manifest.get("golden_check") or {}
if check.get("status") != "ok" or check.get("intersection_ids") != 0:
    print(f"golden_check: status={check.get('status')!r} intersection={check.get('intersection_ids')!r}", file=sys.stderr)
    raise SystemExit(1)
PY
}

audit_golden_floor() {
  run_cmd 5 "аудит golden не исполнен" \
    "$PYTHON_BIN" tools/build_r9_oracle_sft.py audit \
    --input "$GOLDEN" --first "$N" --out "$FLOOR_REPORT"
}

# ---------------------------------------------------------------------------
# 3-4. Смета и рецепт
# ---------------------------------------------------------------------------
budget_preflight() {
  run_cmd 7 "смета $BUDGET_REF не открывает прогон (AD-8)" \
    "$PYTHON_BIN" tools/check_budget_gate.py --preflight "$BUDGET_REF"
  py 7 "таймаут SFT не согласован со сметой" \
    "--sft-timeout < лимита сметы (резерв на приёмку)" \
    "$REPO/evidence/budget/$BUDGET_REF.json" "$SFT_TIMEOUT" <<'PY'
import json, sys
estimate = json.load(open(sys.argv[1], encoding="utf-8"))
timeout_s, limit_s = float(sys.argv[2]), float(estimate["gpu_hours_estimate"]) * 3600.0
if timeout_s >= limit_s:
    print(f"--sft-timeout {timeout_s:.0f} с >= лимит сметы {limit_s:.0f} с", file=sys.stderr)
    raise SystemExit(1)
PY
}

recipe_cross_check() {
  if [[ -z "$V2D_JOURNAL" ]]; then
    log "сверка рецепта с журналом v2d: --v2d-journal не задан — пропущена (рецепт = смета v2d + журнал v2e: lr 2e-4, warmup 0,03, 4000 шагов; seq 512)"
    return 0
  fi
  py 5 "рецепт v2d расходится с планом: меняется не только цель — прогон не сравним" \
    "рецепт v2d == план (lr/warmup/steps/seq_len/seed/база)" \
    "$V2D_JOURNAL" "$LR" "$WARMUP" "$STEPS" "$SEQ_LEN" "$SEED" "$BASE_TREE" <<'PY'
import json, sys
journal = json.loads(open(sys.argv[1], encoding="utf-8").read())
lr, warmup, steps, seq_len, seed, base_tree = sys.argv[2:8]
actual = {
    "lr": float(journal["optimizer"]["lr"]),
    "warmup_ratio": float(journal["optimizer"]["warmup_ratio"]),
    "steps": int(journal["steps"]),
    "seq_len": int(journal["pool"]["seq_len"]),
    "seed": int(journal["seed"]),
    "base_tree_hash": str(
        journal.get("base_tree_hash")
        or (journal.get("base_checkpoint_info") or {}).get("tree_hash")
        or ""
    ),
}
expected = {
    "lr": float(lr), "warmup_ratio": float(warmup), "steps": int(steps),
    "seq_len": int(seq_len), "seed": int(seed), "base_tree_hash": base_tree,
}
diff = {k: (actual[k], expected[k]) for k in expected if actual[k] != expected[k]}
for key, (a, e) in diff.items():
    print(f"recipe mismatch {key}: v2d={a!r} plan={e!r}", file=sys.stderr)
raise SystemExit(1 if diff else 0)
PY
}

# ---------------------------------------------------------------------------
# 5-7. Карта, порт, лок, симлинк
# ---------------------------------------------------------------------------
check_gpu_idle() {
  if ((DRY_RUN)); then
    printf '+ nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1  # < 10%%\n'
    printf '+ pgrep -af %q  # пусто (кроме своего pid)\n' \
      'run_rl_roles|run_sft|run_sft_smoke|pretrain_run|pocket_server|teacher_think'
    return 0
  fi
  command -v nvidia-smi >/dev/null 2>&1 || die 4 "nvidia-smi не найден"
  local util busy
  util="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
  [[ "$util" =~ ^[0-9]+$ ]] || die 4 "nvidia-smi вернул не число: '$util'"
  if ((util >= 10)); then
    die 4 "GPU занята: util=${util}% >= 10% (AD-7: одна нагрузка за раз)"
  fi
  busy="$(pgrep -af 'run_rl_roles|run_sft|run_sft_smoke|pretrain_run|pocket_server|teacher_think' \
    | grep -v -E "^($$|$BASHPID) " || true)"
  if [[ -n "$busy" ]]; then
    printf '%s\n' "$busy" >&2
    die 4 "на карте есть процессы SFT/RL/фасада/учителя — отказ (AD-7)"
  fi
  log "GPU свободна: util=${util}%"
}

port_health_ok() {
  curl -fsS --max-time 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

check_port_free() {
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time 2 http://127.0.0.1:%s/health  # должен отказать (свободен)\n' "$PORT"
    return 0
  fi
  if port_health_ok "$PORT"; then
    die 4 "порт $PORT уже отвечает /health — чужой фасад (AD-7)"
  fi
}

take_campaign_lock() {
  if ((DRY_RUN)); then
    printf '+ mkdir -p %q && exec 9>>%q && flock -n 9  # занят -> отказ (AD-7)\n' \
      "$(dirname "$LOCK")" "$LOCK"
    return 0
  fi
  mkdir -p "$(dirname "$LOCK")"
  exec 9>>"$LOCK"
  if ! flock -n 9; then
    die 3 "лок кампании занят: $LOCK (AD-7: одна нагрузка за раз)"
  fi
  log "лок кампании взят: $LOCK"
}

link_dataset() {
  local link="$REPO/$DATA_LINK"
  if ((DRY_RUN)); then
    printf '+ mkdir -p %q && ln -sfn %q %q  # симлинк набора (чужой симлинк не перенацеливается)\n' \
      "$(dirname "$link")" "$TRAIN" "$link"
    return 0
  fi
  if [[ -L "$link" && "$(readlink -f "$link")" != "$(readlink -f "$TRAIN")" ]]; then
    die 5 "$link уже указывает на $(readlink "$link"), а не на $TRAIN — перенацеливать чужой симлинк нельзя"
  fi
  if [[ -e "$link" && ! -L "$link" ]]; then
    die 5 "$link — не симлинк (копия данных в чекауте запрещена, C-032)"
  fi
  mkdir -p "$(dirname "$link")"
  ln -sfn "$TRAIN" "$link"
  log "симлинк набора: $link -> $TRAIN"
}

# ---------------------------------------------------------------------------
# 8. SFT — аргументы рецепта v2d; против v2d меняется только --data
# ---------------------------------------------------------------------------
sft_command() {
  SFT_CMD=(
    env
    "NET_JAX_BACKEND=gpu"
    "JAX_PLATFORMS=cuda"
    "JAX_DEFAULT_MATMUL_PRECISION=highest"
    "XLA_FLAGS=--xla_gpu_deterministic_ops"
    "$PYTHON_BIN" tools/run_sft_smoke.py
    --data "$DATA_LINK"
    --out "$RUN_OUT_REL"
    --steps "$STEPS"
    --seq-len "$SEQ_LEN"
    --pool-docs "$POOL_DOCS"
    --doc-chars "$DOC_CHARS"
    --lr "$LR"
    --warmup-ratio "$WARMUP"
    --seed "$SEED"
    --config-path net/config-arch195m.json
    --qat-weights
    --ckpt-dir "$CKPT_DIR"
    --save-every "$SAVE_EVERY"
    --resume-from "$BASE_CKPT"
    --tokenizer "$TOKENIZER"
    --json
  )
}

resolve_pool_docs() {
  if [[ -n "$POOL_DOCS" ]]; then
    return 0
  fi
  if ((DRY_RUN)); then
    POOL_DOCS="<n из manifest.json>"
    return 0
  fi
  POOL_DOCS="$(json_field "$MANIFEST" n)"
  [[ "$POOL_DOCS" =~ ^[0-9]+$ ]] || die 5 "manifest.json: n не число ('$POOL_DOCS')"
}

run_sft() {
  resolve_pool_docs
  sft_command
  local -a cmd=(timeout --kill-after=60 "$SFT_TIMEOUT" "${SFT_CMD[@]}")
  if ((DRY_RUN)); then
    printf '# таймаут %s с по смете %s (лимит 2,6 GPU-ч на прогон: SFT + приёмка A/B)\n' "$SFT_TIMEOUT" "$BUDGET_REF"
    start_bg sft "$RUN_OUT" "${cmd[@]}"
    stop_bg
    printf '+ test -f %q; status=executed, steps=%s, seq_len=%s, ckpt=%s  # нативный журнал\n' \
      "$NATIVE_JOURNAL" "$STEPS" "$SEQ_LEN" "$EXPECTED_CANONICAL"
    return 0
  fi
  mkdir -p "$RUN_OUT"
  start_bg sft "$RUN_OUT" "${cmd[@]}"
  local sft_pid="$FACADE_PID" rc=0
  wait "$sft_pid" || rc=$?
  rm -f "${FACADE_PIDFILE:-}"
  FACADE_PID=""
  FACADE_PIDFILE=""
  if ((rc == 124 || rc == 137)); then
    die 9 "SFT остановлен по таймауту ${SFT_TIMEOUT} с (смета, AD-8); чекпойнты: $EXPECTED_CANONICAL"
  fi
  if ((rc != 0)); then
    die 6 "SFT завершился с кодом $rc; журнал: $NATIVE_JOURNAL; лог: $RUN_OUT/sft.log"
  fi
}

check_native_journal() {
  py 6 "нативный журнал не сходится с планом/набором" \
    "нативный журнал: status=executed, steps/seq_len/sha/ckpt по плану" \
    "$NATIVE_JOURNAL" "$MANIFEST" "$EXPECTED_CANONICAL" "$STEPS" "$SEQ_LEN" <<'PY'
import json, sys
journal = json.loads(open(sys.argv[1], encoding="utf-8").read())
manifest = json.loads(open(sys.argv[2], encoding="utf-8").read())
canonical, steps, seq_len = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
ckpt = journal.get("checkpoint") or {}
checks = [
    ("status", journal.get("status") == "executed", journal.get("status")),
    ("steps", int(journal.get("steps") or 0) == steps, journal.get("steps")),
    ("pool.seq_len", int((journal.get("pool") or {}).get("seq_len") or 0) == seq_len, (journal.get("pool") or {}).get("seq_len")),
    ("dataset_card.sha256", (journal.get("dataset_card") or {}).get("sha256") == manifest["outputs"]["train"]["sha256"], (journal.get("dataset_card") or {}).get("sha256")),
    ("checkpoint.canonical", ckpt.get("canonical") == canonical, ckpt.get("canonical")),
    ("checkpoint.tree_hash", bool(ckpt.get("tree_hash")), ckpt.get("tree_hash")),
    ("checkpoint.roundtrip_ok", ckpt.get("roundtrip_ok") is True, ckpt.get("roundtrip_ok")),
    ("loss_fell", journal.get("loss_fell") is True or journal.get("loss_fell") is None, journal.get("loss_fell")),
]
bad = [f"{name}={value!r}" for name, ok, value in checks if not ok]
for item in bad:
    print("journal:", item, file=sys.stderr)
raise SystemExit(1 if bad else 0)
PY
  if ((DRY_RUN)); then
    V3_TREE="<tree-hash из нативного журнала>"
  else
    V3_TREE="$(json_field "$NATIVE_JOURNAL" checkpoint.tree_hash)"
    log "нативный журнал: status=executed steps=$STEPS seq_len=$SEQ_LEN ckpt=$EXPECTED_CANONICAL tree=${V3_TREE:0:8}"
  fi
}

# ---------------------------------------------------------------------------
# 9. Журнал стадии sft_roles (stage_set v2) — копии полей, проверка контракта
# ---------------------------------------------------------------------------
write_roles_journal() {
  run_cmd 6 "журнал sft_roles не выведен (источники неполны или противоречив)" \
    "$PYTHON_BIN" tools/write_sft_roles_journal.py \
    --native "$NATIVE_JOURNAL" --manifest "$MANIFEST" --run-ref "$RUN_REF" \
    --variant "$VARIANT" --role r9 --budget-ref "$BUDGET_REF" --out "$ROLES_JOURNAL"
  run_cmd 6 "журнал sft_roles не проходит контракт SFT-ROLES-STAGE §3" \
    "$PYTHON_BIN" tools/check_stage_journal.py --stage sft_roles "$ROLES_JOURNAL"
}

# ---------------------------------------------------------------------------
# 10. Приёмка n=150, guard r9, T=0, --render facade
# ---------------------------------------------------------------------------
facade_command() {
  # $1 — чекпойнт.  Меряем модель: грамматика роли как в приёмке v2d, блок
  # мысли запрещён (--think-budget 0), температура принудительно 0.
  FACADE_CMD=(
    env
    "NET_JAX_BACKEND=gpu"
    "JAX_PLATFORMS=cuda"
    "JAX_DEFAULT_MATMUL_PRECISION=highest"
    "XLA_FLAGS=--xla_gpu_deterministic_ops"
    "$PYTHON_BIN" -u -m env.pocket_server
    --config-path net/config-arch195m.json
    --ckpt "$1"
    --tokenizer-dir "$(dirname "$TOKENIZER")"
    --host 127.0.0.1
    --port "$PORT"
    --max-len 4096
    --prompt-format tokens
    --role-render compact-v1
    --decode-guard r9
    --guard-temperature zero
    --no-repeat-ngram 4
    --role-max-tokens 256
    --think-budget 0
  )
}

wait_health() {
  if ((DRY_RUN)); then
    printf '+ until curl -fsS --max-time 2 http://127.0.0.1:%s/health >/dev/null 2>&1; do sleep 1; done  # таймаут %s с\n' \
      "$PORT" "$HEALTH_TIMEOUT"
    return 0
  fi
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  while ((SECONDS < deadline)); do
    if port_health_ok "$PORT"; then
      log "фасад отвечает: :$PORT"
      return 0
    fi
    sleep 1
  done
  die 8 "фасад :$PORT не поднялся за ${HEALTH_TIMEOUT} с; лог: $EVAL_OUT"
}

warmup() {
  local tag="$1" payload url
  url="http://127.0.0.1:${PORT}/v1/chat/completions"
  payload="$(printf \
    '{"model":"%s","messages":[{"role":"user","content":"warmup"}],"temperature":0.0,"seed":%s,"max_tokens":1,"stream":false}' \
    "$MODEL" "$SEED")"
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time %s -H %q -d %q %q > %q/warmup-%s.json\n' \
      "$WARMUP_TIMEOUT" 'Content-Type: application/json' "$payload" "$url" "$EVAL_OUT" "$tag"
    return 0
  fi
  curl -fsS --max-time "$WARMUP_TIMEOUT" -H 'Content-Type: application/json' \
    -d "$payload" "$url" >"$EVAL_OUT/warmup-$tag.json" \
    || die 8 "прогрев фасада не удался (:$PORT)"
}

snapshot_health() {
  local tag="$1"
  if ((DRY_RUN)); then
    printf '+ curl -fsS --max-time 10 http://127.0.0.1:%s/health > %q/health-%s.json\n' "$PORT" "$EVAL_OUT" "$tag"
    return 0
  fi
  curl -fsS --max-time 10 "http://127.0.0.1:${PORT}/health" >"$EVAL_OUT/health-$tag.json" \
    || die 8 "GET /health :$PORT не удался"
}

assert_health_pins() {
  # $1 — метка ноги, $2 — тег, $3 — ожидаемый префикс tree_hash.  Поля /health
  # фасада: role_render, tree_hash, no_repeat_ngram, role_max_tokens,
  # loaded; think_budget появляется только при > 0 (здесь 0 — поля нет).
  py 8 "$1: пины /health не совпадают с ожидаемыми" \
    "$1: /health.tree_hash начинается с $3, role_render=compact-v1, no_repeat=4, role_max_tokens=256, think_budget=0" \
    "$EVAL_OUT/health-$2.json" "$3" <<'PY'
import json, sys
health = json.loads(open(sys.argv[1], encoding="utf-8").read())
tree, expected = str(health.get("tree_hash") or ""), sys.argv[2]
checks = [
    ("loaded", health.get("loaded") is True, health.get("loaded")),
    ("tree_hash", bool(tree) and (tree.startswith(expected) or expected.startswith(tree)), tree),
    ("role_render", health.get("role_render") == "compact-v1", health.get("role_render")),
    ("no_repeat_ngram", health.get("no_repeat_ngram") == 4, health.get("no_repeat_ngram")),
    ("role_max_tokens", health.get("role_max_tokens") == 256, health.get("role_max_tokens")),
    ("think_budget", int(health.get("think_budget") or 0) == 0, health.get("think_budget")),
]
bad = [f"{name}={value!r}" for name, ok, value in checks if not ok]
for item in bad:
    print("health:", item, file=sys.stderr)
raise SystemExit(1 if bad else 0)
PY
}

eval_command() {
  # $1 — чекпойнт, $2 — tree_hash (из /health), $3 — sha256 manifest.json,
  # $4 — шаг, $5 — отчёт.  --render facade: раскладку делает фасад, клиент
  # берёт фактический режим из /health (W2-9).
  EVAL_CMD=(
    env
    "XLA_FLAGS=--xla_gpu_deterministic_ops"
    "NET_JAX_BACKEND=gpu"
    "JAX_PLATFORMS=cuda"
    "JAX_DEFAULT_MATMUL_PRECISION=highest"
    "$PYTHON_BIN" tools/eval_roles.py
    --base-url "http://127.0.0.1:${PORT}/v1"
    --model "$MODEL"
    --golden "$GOLDEN"
    --roles r9
    --n "$N"
    --min-n "$N"
    --render facade
    --timeout 90
    --max-runtime "$EVAL_MAX_RUNTIME"
    --seed "$SEED"
    --backend gpu
    --precision highest
    --determinism xla_gpu_deterministic_ops
    --ckpt "$1"
    --ckpt-tree-hash "$2"
    --ckpt-sha256 "$3"
    --ckpt-step "$4"
    --tokenizer "$TOKENIZER"
    --server-prompt-format tokens
    --decode-guard r9
    --role-max-tokens 256
    --no-repeat-ngram 4
    --config net/config-arch195m.json
    --expect-golden-sha256 "$GOLDEN_SHA"
    --out "$5"
  )
}

run_eval() {
  # $1 — метка ноги, $2 — отчёт.  Коды eval_roles 0/1 — измерено (вердикт
  # роли в отчёте); >1 — NOT_MEASURED/ошибка входа.
  local label="$1" report="$2" rc=0
  if ((DRY_RUN)); then
    print_cmd "${EVAL_CMD[@]}"
    return 0
  fi
  (cd "$REPO" && "${EVAL_CMD[@]}") || rc=$?
  if ((rc > 1)); then
    die 8 "$label: eval_roles rc=$rc (>1: NOT_MEASURED/ошибка входа); артефакт: $report"
  fi
  log "$label: eval_roles rc=$rc (0/1 — измерено; пороги роли не подменяются)"
}

acceptance_leg() {
  # $1 — метка, $2 — тег, $3 — чекпойнт, $4 — ожидаемый префикс tree_hash,
  # $5 — шаг, $6 — отчёт.
  local label="$1" tag="$2" ckpt="$3" tree_expected="$4" step="$5" report="$6"
  local tree sha
  log "нога $label: ckpt=$ckpt step=$step"
  check_port_free
  facade_command "$ckpt"
  start_bg "facade-$tag" "$EVAL_OUT" "${FACADE_CMD[@]}"
  wait_health
  warmup "$tag"
  snapshot_health "$tag"
  if ((DRY_RUN)); then
    tree="<health-tree-hash>"
    sha="<sha256-manifest.json>"
  else
    tree="$(json_field "$EVAL_OUT/health-$tag.json" tree_hash)"
    sha="$(sha256sum "$ckpt/manifest.json" | cut -d' ' -f1)"
  fi
  assert_health_pins "$label" "$tag" "$tree_expected"
  eval_command "$ckpt" "$tree" "$sha" "$step" "$report"
  run_eval "$label" "$report"
  stop_bg
}

comparability() {
  run_cmd 8 "A/B несравнимы или ошибка пересчёта пинов (см. $COMPARABILITY)" \
    "$PYTHON_BIN" tools/check_eval_comparability.py \
    --baseline "$V2D_REPORT" --candidate "$V3_REPORT" --mode ab \
    --json --out "$COMPARABILITY"
}

write_summary() {
  # $@ — аргументы сниппета; файлы читаются только что написанные.
  py 8 "сводка не записана" \
    "сводка A/B + предрегистрированное прочтение -> $EVAL_OUT_REL/ab-run-summary.json" \
    "$V2D_REPORT" "$V3_REPORT" "$FLOOR_REPORT" "$COMPARABILITY" "$MANIFEST" \
    "$NATIVE_JOURNAL" "$ROLES_JOURNAL" "$SUMMARY" "$N" "$RUN_REF" "$BUDGET_REF" \
    "$REPO/evidence/budget/$BUDGET_REF.json" \
    "$PREREG_INV_PER_ANSWER_MAX" "$PREREG_FC_MAX" "$PREREG_SM_BASELINE" \
    "$PREREG_SM_HALF_WIDTH" "$PREREG_SM_MIN" <<'PY'
import json, sys
from datetime import datetime, timezone

(a_path, b_path, floor_path, cmp_path, manifest_path, native_path, roles_path,
 out_path, n_s, run_ref, budget_ref, budget_path, inv_max_s, fc_max_s, sm_base_s,
 sm_half_s, sm_min_s) = sys.argv[1:18]

def load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

n = int(n_s)
a, b = load(a_path), load(b_path)
if not isinstance(a, dict) or not isinstance(b, dict):
    print("артефакт A/B не читается", file=sys.stderr)
    raise SystemExit(1)

def block(report):
    r9 = (report.get("roles") or {}).get("R9") or {}
    pins = report.get("pins") or {}
    return {
        "acceptance_status": report.get("acceptance_status"),
        "verdict": report.get("verdict"),
        "R9": {k: r9.get(k) for k in (
            "json_valid", "schema_valid", "status_match", "false_complete",
            "invented_step_refs", "n", "measured_n", "errors", "passed")},
        "pins": {
            "checkpoint": pins.get("checkpoint"),
            "ckpt_step": pins.get("ckpt_step"),
            "golden_sha256": (pins.get("golden") or {}).get("sha256"),
            "tokenizer": pins.get("tokenizer"),
            "tokenizer_sha256": pins.get("tokenizer_sha256"),
            "render": pins.get("render"),
            "render_requested": pins.get("render_requested"),
            "render_source": pins.get("render_source"),
            "decode_guard": pins.get("decode_guard"),
            "temperature": pins.get("temperature"),
            "seed": pins.get("seed"),
            "server_role_max_tokens": pins.get("server_role_max_tokens"),
            "server_no_repeat_ngram": pins.get("server_no_repeat_ngram"),
            "backend": pins.get("backend"),
            "precision": pins.get("precision"),
            "determinism": pins.get("determinism"),
            "code_sha256": pins.get("code_sha256"),
        },
    }

leg_a, leg_b = block(a), block(b)
floor = load(floor_path)
floor_n = None
if floor and floor.get("inputs"):
    floor_n = floor["inputs"][0]
manifest = load(manifest_path) or {}
native = load(native_path) or {}
roles = load(roles_path) or {}
estimate = load(budget_path) or {}
comparability = load(cmp_path) or {}

r9 = leg_b["R9"]
status_match = float(r9.get("status_match") or 0.0)
invented = int(r9.get("invented_step_refs") or 0)
false_complete = int(r9.get("false_complete") or 0)
measured = int(r9.get("measured_n") or 0)
inv_rate = invented / measured if measured else None
sm_baseline, sm_half, sm_min = float(sm_base_s), float(sm_half_s), float(sm_min_s)

# --- предрегистрированное прочтение (пороги роли — в eval_roles, тут не меняются) ---
if inv_rate is None:
    h1 = "not_measured"
elif inv_rate <= float(inv_max_s) and false_complete <= int(fc_max_s):
    h1 = "goals"
else:
    h1 = "not_goals"
ceiling = (floor_n or {}).get("status_match_ceiling_compact")
if status_match >= 1.0 - 1e-9:
    sm_reading = "threshold_reached"
elif status_match < sm_min - sm_half:
    sm_reading = "regression"
elif ceiling is not None and ceiling < 1.0 - 1e-9 and status_match >= ceiling - sm_half:
    sm_reading = "floor_limited"
elif abs(status_match - sm_baseline) <= sm_half:
    sm_reading = "base_limit_confirmed"
else:
    sm_reading = "improved_not_threshold"
window = manifest.get("window") or {}
confound = {
    "seq_len": window.get("seq_len"),
    "measure": window.get("measure"),
    "source_target_complete_share": (window.get("source_target") or {}).get("target_complete_share"),
    "oracle_target_complete_share": (window.get("oracle_target") or {}).get("target_complete_share"),
    "source_target_no_target": (window.get("source_target") or {}).get("no_target"),
    "oracle_target_no_target": (window.get("oracle_target") or {}).get("no_target"),
    "note": (
        "цель короче шаблонной: при seq_len рецепта в окно помещается больше "
        "оракульных целей, чем исходных; если доли различаются, улучшение "
        "нельзя приписать только снятию шаблонных фраз"
    ),
}
summary = {
    "schema": "axiom-sft-r9-oracle-ab/1",
    "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    "run_ref": run_ref,
    "experiment": {"line": "W2-12", "name": "B", "changed_vs_v2d": "target only"},
    "artifacts": {"baseline_v2d": a_path, "candidate_v3": b_path,
                  "golden_floor": floor_path, "comparability": cmp_path,
                  "native_journal": native_path, "roles_journal": roles_path},
    "baseline_v2d_in_session": leg_a,
    "candidate_v3_oracle": leg_b,
    "v2d_recorded_reference_n150": {
        "source": "evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json",
        "json_valid": 0.973333, "status_match": 0.946667,
        "false_complete": 4, "invented_step_refs": 174,
        "note": "клиентский рендер compact-v1, фасад другой ревизии — справочно, не для сравнения (AD-11)",
    },
    "comparability": {
        "verdict": comparability.get("verdict") or comparability.get("status"),
        "report": comparability,
    },
    "golden_floor": {
        "n": (floor_n or {}).get("evaluated", {}).get("with_label"),
        "mismatch_label_vs_oracle_compact": (floor_n or {}).get("mismatch_label_vs_oracle_compact"),
        "status_match_ceiling_compact": ceiling,
        "by_pair": (floor_n or {}).get("by_pair_label_to_oracle_compact"),
    },
    "experiment_reading": {
        "preregistered": True,
        "invented_step_refs": {
            "value": invented, "per_answer": inv_rate,
            "rule": f"per_answer <= {inv_max_s} и false_complete <= {fc_max_s} => «цели»",
            "reading": h1,
        },
        "status_match": {
            "value": status_match,
            "rule": (
                f"1,0 => threshold_reached; < {sm_min} - {sm_half} => regression; "
                f"≈ потолок golden => floor_limited; |sm - {sm_baseline}| <= {sm_half} "
                "=> base_limit_confirmed; иначе improved_not_threshold"
            ),
            "reading": sm_reading,
        },
        "role_verdict_v3": leg_b["verdict"] or leg_b["acceptance_status"],
        "role_verdict_v2d_in_session": leg_a["verdict"] or leg_a["acceptance_status"],
        "thresholds": "ROLES-IN-ARCHSPINE §7 (ADR-082 п. 6) — не менялись",
    },
    "confound_target_length": confound,
    "dataset": {
        "n": manifest.get("n"),
        "sha256": (manifest.get("outputs") or {}).get("train", {}).get("sha256"),
        "status_distribution": manifest.get("status_distribution"),
        "label_flips_vs_source": (manifest.get("label_flips_vs_source") or {}).get("count"),
        "truncated_records": manifest.get("truncated_records"),
        "input_groups": manifest.get("input_groups"),
    },
    "sft": {
        "status": native.get("status"), "steps": native.get("steps"),
        "seq_len": (native.get("pool") or {}).get("seq_len"),
        "loss_first": native.get("loss_first"), "loss_last": native.get("loss_last"),
        "tokens_seen": native.get("tokens_seen"),
        "checkpoint": native.get("checkpoint"),
        "gpu_hours_actual": native.get("gpu_hours_actual"),
        "wall_clock_s": native.get("wall_clock_s"),
    },
    "roles_journal": {
        "stage": roles.get("stage"), "stage_set_version": roles.get("stage_set_version"),
        "status": roles.get("status"), "variant": roles.get("variant"),
        "gpu_hours": roles.get("gpu_hours"), "budget_hours": roles.get("budget_hours"),
    },
    "budget": {
        "run_ref": budget_ref,
        "gpu_hours_estimate": estimate.get("gpu_hours_estimate"),
        "stop_rule": estimate.get("stop_rule"),
    },
}
with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
print(
    "A/B: v2d(sm={a}) vs v3-oracle(sm={b}, inv={inv}, fc={fc}) | reading: {h1} / {smr} | "
    "v3 role verdict: {v}".format(
        a=leg_a["R9"].get("status_match"), b=status_match, inv=invented,
        fc=false_complete, h1=h1, smr=sm_reading,
        v=leg_b["verdict"] or leg_b["acceptance_status"],
    )
)
PY
}

# ---------------------------------------------------------------------------
# Основная последовательность
# ---------------------------------------------------------------------------
log "режим: $([[ $DRY_RUN -eq 1 ]] && echo 'dry-run (ничего не запускается)' || echo 'ЖИВОЙ ПРОГОН НА GB10')"
log "repo=$REPO python=$PYTHON_BIN shared=$SHARED"
log "рецепт: steps=$STEPS seq_len=$SEQ_LEN lr=$LR warmup=$WARMUP seed=$SEED save_every=$SAVE_EVERY base=$BASE_CKPT"
log "меняется против v2d: только цель ассистента (набор $TRAIN)"
log "предрегистрация: invented/ответ<=$PREREG_INV_PER_ANSWER_MAX и false_complete<=$PREREG_FC_MAX => цели; status_match: базовая $PREREG_SM_BASELINE ± $PREREG_SM_HALF_WIDTH, минимум $PREREG_SM_MIN"
log "пороги роли: ROLES-IN-ARCHSPINE §7 / ADR-082 п. 6 — не меняются"

check_inputs
if [[ "$ONLY" != "accept" ]]; then
  verify_dataset
fi
audit_golden_floor
budget_preflight
recipe_cross_check

if [[ "$ONLY" != "accept" ]]; then
  check_gpu_idle
  check_port_free
  take_campaign_lock
  if ((!DRY_RUN)); then mkdir -p "$EVAL_OUT"; fi
  link_dataset
  run_sft
  check_native_journal
  write_roles_journal
else
  py 6 "нативный журнал отсутствует (--only accept)" "нативный журнал на месте" "$NATIVE_JOURNAL" <<'PY'
import json, sys
journal = json.loads(open(sys.argv[1], encoding="utf-8").read())
if journal.get("status") != "executed":
    raise SystemExit(1)
PY
  if ((!DRY_RUN)); then
    V3_TREE="$(json_field "$NATIVE_JOURNAL" checkpoint.tree_hash)"
  fi
fi

if [[ "$ONLY" != "sft" ]]; then
  if ((DRY_RUN)); then
    printf '+ mkdir -p %q\n' "$EVAL_OUT"
  fi
  acceptance_leg "A: SFT v2d" a "$V2D_CKPT" "$V2D_TREE" "$V2D_STEP" "$V2D_REPORT"
  acceptance_leg "B: SFT v3-oracle" b "$EXPECTED_CANONICAL" "$V3_TREE" "$STEPS" "$V3_REPORT"
  comparability
  write_summary
  log "артефакты: $EVAL_OUT"
fi

if [[ "$ONLY" == "sft" ]]; then
  log "стадия SFT исполнена; журнал sft_roles: $ROLES_JOURNAL; приёмка — отдельно: $0 --only accept"
fi
exit 0
