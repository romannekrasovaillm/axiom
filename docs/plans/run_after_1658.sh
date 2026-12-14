#!/usr/bin/env bash
# Сторож окна простоя: ждёт шага 1658 (или падения прогона), затем делает замер v3.
# Ничего не меняет в обучении; только читает чекпоинты и пишет результаты.
set -u
RUN=/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2
CK=$RUN/checkpoints/step-00001658
LOG=/home/roman/gb10-shared/val-batches/after1658.log
PY=/home/roman/venv-axiom-0112/bin/python
DEADLINE=$(( $(date +%s) + 60*60*42 ))   # не ждать дольше 42 ч

echo "[$(date -Is)] сторож запущен, ждём $CK" >> "$LOG"
while true; do
  if [ -d "$CK" ] && ! pgrep -f "pretrain_run.py.*domain-48k-j2" > /dev/null; then
    echo "[$(date -Is)] прогон завершён, чекпоинт 1658 на месте — старт замера" >> "$LOG"
    break
  fi
  if ! pgrep -f "pretrain_run.py.*domain-48k-j2" > /dev/null && [ ! -d "$CK" ]; then
    if [ -f "$RUN/STOP" ]; then
      echo "[$(date -Is)] плановая пауза (STOP на месте), ждём продолжения" >> "$LOG"
      sleep 600; continue
    fi
    echo "[$(date -Is)] ОШИБКА: процесс прогона ушёл, чекпоинта 1658 нет — замер не запускаю" >> "$LOG"
    exit 3
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "[$(date -Is)] ТАЙМАУТ ожидания (42 ч) — замер не запускаю" >> "$LOG"
    exit 4
  fi
  sleep 120
done

# гейт host-health не обходим: при Xid в логе ядра — стоп
if dmesg 2>/dev/null | grep -qi "Xid"; then
  echo "[$(date -Is)] host-health КРАСНЫЙ (Xid в dmesg) — замер не запускаю" >> "$LOG"; exit 5
fi

cd /home/roman/axiom-r4 || exit 6
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2
export AXIOM_KDA_CC_IMPL=jax

echo "[$(date -Is)] ВАЛИДАЦИЯ PMI на hold (923,1658)" >> "$LOG"
"$PY" /home/roman/gb10-shared/val-batches/ext_eval_v3.py hold 923,1658 923 >> "$LOG" 2>&1
echo "[$(date -Is)] hold rc=$?" >> "$LOG"

echo "[$(date -Is)] ТАБЛИЦА cal (923,1000,1080,1658)" >> "$LOG"
"$PY" /home/roman/gb10-shared/val-batches/ext_eval_v3.py cal 923,1000,1080,1658 923 >> "$LOG" 2>&1
echo "[$(date -Is)] cal rc=$?" >> "$LOG"
echo "[$(date -Is)] готово" >> "$LOG"
