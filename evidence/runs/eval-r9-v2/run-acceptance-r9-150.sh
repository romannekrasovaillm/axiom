#!/usr/bin/env bash
# Каноническая приёмка R9 на n=150 (ADR-080, ADR-082 §5/§6, AD-2, AD-11).
#
# Запуск — ТОЛЬКО на cc-gpu после освобождения GB10 (AD-7: одна нагрузка).
# Не запускать на рабочем стенде и не поднимать второй сервер на том же GPU.
#
#   bash evidence/runs/eval-r9-v2/run-acceptance-r9-150.sh
#
# Переменные (все можно переопределить):
#   REPO            чекаут с этим скриптом и tools/eval_roles.py (по умолчанию — корень репо)
#   PY              интерпретатор с JAX/Orbax (по умолчанию ~/venv-axiom-0112/bin/python)
#   CKPT            каталог чекпойнта (по умолчанию инкумбент v2c sft_step_4000)
#   JOURNAL         stage-journal.json прогона SFT (для tree_hash)
#   GOLDEN          roles-v1-s1337/r9/golden.jsonl (314 записей, берутся первые 150)
#   TOKENIZER_DIR   каталог tokenizer.model + tokenizer-manifest.json
#   OUT_DIR         каталог артефактов приёмки
#   PORT            порт фасада (по умолчанию 8099)
#
# Код возврата: 0 PASS, 1 FAIL, 3 NOT_MEASURED, 2 ошибка входа/префлайта.

set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PY="${PY:-$HOME/venv-axiom-0112/bin/python}"
CKPT="${CKPT:-$HOME/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000}"
JOURNAL="${JOURNAL:-$HOME/axiom-feat/evidence/runs/axiom-sft-r9-v2c/stage-journal.json}"
GOLDEN="${GOLDEN:-$HOME/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl}"
GOLDEN_SHA_EXPECTED="abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2"
TOKENIZER_DIR="${TOKENIZER_DIR:-$HOME/gb10-shared/datasets/axiom-slice-v1/tokenizer}"
OUT_DIR="${OUT_DIR:-$REPO/evidence/runs/eval-r9-v2/acceptance-2026-11-28}"
PORT="${PORT:-8099}"

mkdir -p "$OUT_DIR"
STATUS_FILE="$OUT_DIR/STATUS.txt"

not_measured() {
    printf 'NOT_MEASURED: %s\n' "$*" | tee "$STATUS_FILE" >&2
    exit 3
}

echo "== R9 acceptance n=150 =="
echo "repo=$REPO"
echo "python=$PY"
echo "ckpt=$CKPT"
echo "journal=$JOURNAL"
echo "golden=$GOLDEN"
echo "out=$OUT_DIR"

# -- AD-11: пины окружения (до любых импортов JAX) --------------------------
export NET_JAX_BACKEND=gpu
export JAX_PLATFORMS=cuda
export JAX_DEFAULT_MATMUL_PRECISION=highest
export AXIOM_COMPUTE_DTYPE=fp32
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops"

cd "$REPO" || not_measured "нет каталога $REPO"
[ -x "$PY" ] || not_measured "нет интерпретатора $PY"
[ -f tools/eval_roles.py ] || not_measured "нет tools/eval_roles.py в $REPO"
[ -d "$CKPT" ] || not_measured "нет чекпойнта $CKPT"
if [ ! -f "$JOURNAL" ] && [ -f "$HOME/gb10-shared/runs/axiom-sft-r9-v2c/stage-journal.json" ]; then
    JOURNAL="$HOME/gb10-shared/runs/axiom-sft-r9-v2c/stage-journal.json"
fi
[ -f "$JOURNAL" ] || not_measured "нет журнала SFT $JOURNAL"
[ -f "$GOLDEN" ] || not_measured "нет golden $GOLDEN"
[ -f "$TOKENIZER_DIR/tokenizer.model" ] || not_measured "нет tokenizer.model в $TOKENIZER_DIR"
[ -f "$TOKENIZER_DIR/tokenizer-manifest.json" ] || not_measured "нет tokenizer-manifest.json в $TOKENIZER_DIR"

# -- AD-7: одна нагрузка на GB10 -------------------------------------------
"$PY" tools/check_gb10_single_load.py > "$OUT_DIR/gb10-single-load.txt" 2>&1 \
    || not_measured "AD-7: GB10 занят другой нагрузкой (см. gb10-single-load.txt)"
cat "$OUT_DIR/gb10-single-load.txt"

# -- AD-11: заголовок прогона (политика, устройства, детерминизм) ----------
"$PY" tools/check_precision_pinning.py \
    --profile gate --python "$PY" --case-dir "$REPO" \
    > "$OUT_DIR/precision-pinning.txt" 2>&1 \
    || not_measured "AD-11: пиннинг не подтверждён (см. precision-pinning.txt)"
cat "$OUT_DIR/precision-pinning.txt"

# -- AD-4/AD-11: пины данных и чекпойнта -----------------------------------
ACTUAL_SHA="$(sha256sum "$GOLDEN" | awk '{print $1}')"
[ "$ACTUAL_SHA" = "$GOLDEN_SHA_EXPECTED" ] \
    || not_measured "golden sha256=$ACTUAL_SHA, ожидался $GOLDEN_SHA_EXPECTED"
TREE="$("$PY" - "$JOURNAL" <<'PY'
import json, sys
journal = json.load(open(sys.argv[1], encoding="utf-8"))
checkpoint = journal.get("checkpoint") or {}
print(checkpoint.get("tree_hash") or "")
PY
)"
[ -n "$TREE" ] || not_measured "в $JOURNAL нет checkpoint.tree_hash"
echo "golden_sha256=$ACTUAL_SHA"
echo "checkpoint_tree_hash=$TREE"

# -- фасад: модель грузится лениво, прогрев делает eval_roles --------------
"$PY" -m env.pocket_server \
    --config-path net/config-arch195m.json \
    --ckpt "$CKPT" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --host 127.0.0.1 --port "$PORT" \
    --seed 1337 --max-len 8192 \
    --prompt-format tokens \
    --decode-guard r9 \
    --role-max-tokens 1024 \
    --no-repeat-ngram 0 \
    > "$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT
sleep 2
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    not_measured "фасад завершился при старте (см. server.log)"
fi

# -- приёмка: n=150, таймаут 90 с/запрос; 2100 с + прогрев ≤420 с = ≤0,7 GPU-ч
"$PY" tools/eval_roles.py \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --model axiom-arch-slice \
    --golden "$GOLDEN" \
    --roles r9 \
    --n 150 \
    --min-n 150 \
    --timeout 90 \
    --max-runtime 2100 \
    --render none \
    --seed 1337 \
    --backend gpu \
    --precision highest \
    --determinism xla_gpu_deterministic_ops \
    --ckpt "$CKPT" \
    --ckpt-tree-hash "$TREE" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.model" \
    --config net/config-arch195m.json \
    --server-prompt-format tokens \
    --decode-guard r9 \
    --role-max-tokens 1024 \
    --no-repeat-ngram 0 \
    --expect-golden-sha256 "$GOLDEN_SHA_EXPECTED" \
    --health-timeout 5 \
    --warmup-timeout 420 \
    --out "$OUT_DIR/acceptance-r9-150.json" \
    2>&1 | tee "$OUT_DIR/eval.log"
CODE="${PIPESTATUS[0]}"

case "$CODE" in
    0) echo "PASS" > "$STATUS_FILE" ;;
    1) echo "FAIL" > "$STATUS_FILE" ;;
    3) echo "NOT_MEASURED" > "$STATUS_FILE" ;;
    *) echo "ERROR($CODE)" > "$STATUS_FILE" ;;
esac
echo "== status: $(cat "$STATUS_FILE") (artifact: $OUT_DIR/acceptance-r9-150.json) =="
exit "$CODE"
