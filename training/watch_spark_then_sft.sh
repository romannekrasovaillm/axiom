#!/usr/bin/env bash
# Автономная цепочка (ADR-019): дождаться финиша Spark-претрейна pretrain-199m-domain-48k-j2 (ckpt1658 — горизонт усечён 1658→1570 под бюджет; ckpt1658) → на 4080
# SFT трёх сидов на финальном ckpt (рецепт базовый + extra из ax199_abstain_final.json) → eval → сравнение 3 сидов.
# Остановка: pkill -f watch_spark_then_sft. Журнал: training/runs/watch_spark_sft.log
set -uo pipefail
cd "$(dirname "$0")/.."
RUN_DIR=/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2
FINAL="$RUN_DIR/checkpoints/step-00001658"
LOG=training/runs/watch_spark_sft.log
STATE=training/results/ax199_abstain_final.json
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
gpu_free(){ ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; }
wait_gpu(){ while ! gpu_free; do log "GPU занята — жду"; sleep 300; done; }

log "watcher запущен (pid $$): жду $FINAL; проверка каждые 10 мин, до 48 ч"
done_=0
for i in $(seq 1 288); do
  if [ -e "$FINAL/params" ]; then
    st=$(python3 -c "import json;print(json.load(open('$RUN_DIR/journal.json')).get('status'))" 2>/dev/null || echo "?")
    hb_age=$(python3 - "$RUN_DIR/heartbeat.json" <<'EOF'
import json,sys,time,datetime
try: print(int(time.time()-datetime.datetime.fromisoformat(json.load(open(sys.argv[1]))['ts']).timestamp()))
except Exception: print(99999)
EOF
)
    if [ "$st" != "running" ]; then log "финальный ckpt есть, journal.status=$st → старт цепочки"; done_=1; break; fi
    if [ "$hb_age" -gt 3600 ]; then log "финальный ckpt есть, journal.status=running, но heartbeat молчит ${hb_age}s → считаю претрейн завершённым"; done_=1; break; fi
    log "финальный ckpt есть, journal.status=running, heartbeat ${hb_age}s — жду закрытия журнала"
  fi
  sleep 600
done
[ "$done_" = 1 ] || { log "48 ч истекли, ckpt1658 нет — выход"; exit 2; }

EXTRA=$(python3 -c "import json;d=json.load(open('$STATE'));print(','.join(d.get('extra_for_final') or []))" 2>/dev/null || echo "")
TMIX=$(python3 -c "import json;d=json.load(open('$STATE'));t=d.get('think_mix_for_final');print('' if t is None or abs(float(t)-0.5)<1e-9 else t)" 2>/dev/null || echo "")
LRS=$(python3 -c "import json;d=json.load(open('$STATE'));print(d.get('lr_schedule_for_final') or '')" 2>/dev/null || echo "")   # '' = const (базовый рецепт)
run_one(){  # $1=seed $2=prefix $3=extra $4=baseline-run(без -prefill) $5=out-name
  local s="$1" pre="$2" ex="$3" base="$4" outn="$5" run="${pre}-s${1}"
  wait_gpu
  log "SFT ckpt1658 seed $s → $run (extra='${ex:-нет}', lr_schedule='${LRS:-const}', think_mix='${TMIX:-0.5}')"
  CKPT="$FINAL" EXTRA="$ex" PREFIX="$pre" THINK_MIX="$TMIX" LR_SCHED="$LRS" ./training/run_abstain_seed.sh "$s" >> "$LOG" 2>&1 || { log "запуск $run failed; стоп"; return 1; }
  sleep 90
  while pgrep -f "ax_sft.py.*/${run}( |$)" >/dev/null; do sleep 120; done
  [ -f "training/runs/${run}.pkl" ] || { log "$run: pkl нет — см. training/runs/${run}.log; стоп"; return 1; }
  PREFILL=1 ./training/eval_abstain_seed.sh "$run" "$base" "$outn" >> "$LOG" 2>&1 || log "eval $run: код $? — см. журнал"
}
for s in 1337 2027 31337; do
  run_one "$s" ax199-final "$EXTRA" "ax199-sft-$s" "ax199_final_s$s" || exit 3
  run_one "$s" ax199-ctrl "" "ax199-sft-$s" "ax199_ctrl1658_s$s" || exit 3      # парный контроль: тот же lr_schedule, без abstain-данных
done
F=ax199-final-s1337-prefill,ax199-final-s2027-prefill,ax199-final-s31337-prefill
C=ax199-ctrl-s1337-prefill,ax199-ctrl-s2027-prefill,ax199-ctrl-s31337-prefill
B=ax199-sft-s1337-prefill,ax199-sft-s2027-prefill,ax199-sft-s31337-prefill
python3 training/ax199_slices_3seed.py --runs "$F" --baseline "$C" --out ax199_compare_final_vs_ctrl1658 >/dev/null 2>&1 || true
python3 training/ax199_slices_3seed.py --runs "$F" --baseline "$B" --out ax199_compare_final_3seed >/dev/null 2>&1 || true
python3 training/ax199_slices_3seed.py --runs "$C" --baseline "$B" --out ax199_compare_ctrl1658_vs_1400 >/dev/null 2>&1 || true
log "цепочка завершена: training/results/ax199_compare_final_3seed.md"
