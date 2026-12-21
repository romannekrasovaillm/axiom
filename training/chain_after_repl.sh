#!/usr/bin/env bash
# Цепочка ПОСЛЕ replicate3.sh и post_repl.sh (их не трогаем):
#   добить репликацию TUNE-5c на сиде 31337 на ПРАВИЛЬНОМ наборе — r4_extra_clean_v1.jsonl (131 строка,
#   n_train 3572, как у t5c-1337/2027; прогон t5c на 31337 шёл на v2 — 431 строка / 3872 строки — и дивергировал).
# Шаги: дождаться конца post_repl.sh → проверить baseline prefill ax199-sft1463c-s31337 → проверить n_train=3572 →
#        py_compile ax_sft.py → run_abstain_seed.sh 31337 -t5cv1 → дождаться pkl → PREFILL=1 eval vs baseline.
# Запуск: setsid nohup bash training/chain_after_repl.sh > training/runs/chain_after_repl.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=training/runs/chain_after_repl.log
CK=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
RUN=ax199-abstain-s31337-t5cv1
BASE=ax199-sft1463c-s31337
OUT=ax199_abstain_s31337-t5cv1
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
gpu_wait() { while nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; do sleep 30; done; }

say "chain_after_repl start pid $$"

# 1) ждём завершения post_repl.sh (он ждёт replicate3.sh, затем TUNE-6 1337 + eval)
say "жду завершения post_repl.sh"
while pgrep -f '^bash ./training/post_repl.sh$' >/dev/null; do sleep 30; done
say "post_repl.sh завершён"

# 1a) baseline prefill для ax199-sft1463c-s31337 считает replicate3.sh; если файла нет — досчитываем сами
BASEJ="training/runs/${BASE}-prefill-thinkeval.json"
if [ ! -f "$BASEJ" ]; then
  if [ -f "training/runs/${BASE}.pkl" ]; then
    say "WARN: нет ${BASEJ} — считаю baseline prefill (ax_eval --prefill)"
    NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
    LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
    gpu_wait
    LD_LIBRARY_PATH="$LDLP" /home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_eval.py \
      --pkl "training/runs/${BASE}.pkl" --prefill $'<think>\n\n</think>\n' 2>&1 \
      | grep -v "^E1215\|^W1215\|^I1215" | tee -a "$LOG"
  else
    say "ERROR: нет training/runs/${BASE}.pkl — baseline не посчитать"; exit 1
  fi
fi
say "baseline: ${BASEJ} ($( [ -f "$BASEJ" ] && echo есть || echo НЕТ ))"

# 2) контроль набора: должно быть ровно 3572 строки (как у t5c-1337/2027)
NFILT=$(python3 - <<'EOF'
import json
from pathlib import Path
D = Path('training/data')
rows = []
for f in ("sft_train_clean.jsonl","aug1_clean.jsonl","aug2_clean.jsonl","abstain_train_clean.jsonl","r4_extra_clean_v1.jsonl"):
    rows += [json.loads(l) for l in open(D/f) if l.strip()]
print(sum(1 for r in rows if r["role"] in ("r2_call","r4_findings","r9_contract")))
EOF
)
say "n_train (v1) = $NFILT"
if [ "$NFILT" != "3572" ]; then say "ERROR: ожидалось 3572 строки, получено $NFILT — прерываю"; exit 1; fi

# 3) ax_sft.py правит другой агент — ждём консистентного состояния (py_compile)
for i in $(seq 1 60); do
  if python3 -m py_compile training/ax_sft.py 2>>"$LOG"; then say "py_compile ax_sft.py OK"; break; fi
  say "py_compile ax_sft.py не прошёл — жду 60с (попытка $i/60)"
  if [ "$i" = 60 ]; then say "ERROR: py_compile не проходит — прерываю"; exit 1; fi
  sleep 60
done

# 4) запуск TUNE-5c-v1 (ретрай, если GPU занята: run_abstain_seed.sh выходит с кодом 3)
STARTED=0
for i in $(seq 1 30); do
  gpu_wait
  CKPT=$CK EXTRA="abstain_train_clean.jsonl,r4_extra_clean_v1.jsonl" PREFIX=ax199-abstain LR_SCHED=cosine \
    ./training/run_abstain_seed.sh 31337 -t5cv1 >>"$LOG" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then STARTED=1; break; fi
  say "run_abstain_seed.sh не стартовал (rc=$rc) — повтор через 60с ($i/30)"
  sleep 60
done
[ "$STARTED" = 1 ] || { say "ERROR: не удалось стартовать ${RUN}"; exit 1; }
say "обучение запущено: $RUN (лог training/runs/${RUN}.log)"

# 5) ждём окончания обучения и появления pkl
sleep 60
while pgrep -f "ax_sft.py.*ax199-abstain-s31337-t5cv1" >/dev/null; do sleep 60; done
if [ ! -f "training/runs/${RUN}.pkl" ]; then
  say "ERROR: training/runs/${RUN}.pkl не появился (см. training/runs/${RUN}.log) — прерываю"; exit 1
fi
say "pkl готов: training/runs/${RUN}.pkl"

# 6) eval prefill против базового ax199-sft1463c-s31337 (PREFILL=1 прогоняет ax_eval, если json ещё нет)
gpu_wait
PREFILL=1 ./training/eval_abstain_seed.sh "$RUN" "$BASE" "$OUT" 2>&1 | tee -a "$LOG"
ERC=${PIPESTATUS[0]}
say "eval rc=$ERC; результат: training/results/${OUT}.json, ${RUN}-prefill-thinkevel.json"
say "chain_after_repl done $(date -u +%FT%TZ)"
echo done
