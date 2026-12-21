#!/usr/bin/env bash
# Автостарт CPT-ноги после перезагрузки GB10 (jev-slm ADR-027), версия 2: гейт «один GPU-прогон на загрузку»
# (host-gpu-churn) требует reboot перед КАЖДЫМ прогоном → машина состояний с перезагрузками:
#   PHASE=ladder: по одному варианту лестницы за загрузку (v0..v4), после каждого — reboot
#   PHASE=pilot : пилот 20 шагов (одна загрузка) → OK: PHASE=unit, reboot; FAIL: разрядка (ARMED снят), лог
#   PHASE=unit  : юнит 830 шагов + watchdog (Restart=on-failure), ARMED снят
# Файлы состояния в $OUT: ARMED, PHASE, LADDER_QUEUE (оставшиеся варианты, по одному в строке).
# Разрядка: rm ARMED. Логи: autostart.log, ladder_run.log, ladder/…
set -u
OUT=$HOME/gb10-shared/runs/pretrain-199m-domain-48k-cpt
SMOKE=${OUT}-smoke
cd /home/roman/axiom-r4
PY=$HOME/venv-axiom-0112/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> $OUT/autostart.log; }
cat > $OUT/cpt_pilot_check.py <<'PY2'
import json, sys, math
rows = []
for l in open(sys.argv[1]):
    if l.strip().startswith("{"):
        r = json.loads(l)
        if r.get("step", 0) > 1665:
            rows.append(r)
if len(rows) < 20 or rows[-1]["step"] < 1685:
    print("pilot: не дошёл до шага 1685", file=sys.stderr); sys.exit(1)
loss = [r["loss"] for r in rows]
base, mx = loss[0], max(loss)
ok = all(math.isfinite(x) for x in loss) and mx <= 2.0 * base
print(f"pilot: base={base:.4f} max={mx:.4f} last={loss[-1]:.4f} -> {'OK' if ok else 'SPIKE'}", file=sys.stderr)
sys.exit(0 if ok else 1)
PY2
[ -f "$OUT/ARMED" ] || { log "ARMED нет — выхожу"; exit 0; }
[ -f "$OUT/STOP" ] && { log "STOP — выхожу"; exit 0; }
log "старт: PHASE=$(cat $OUT/PHASE 2>/dev/null || echo ladder) queue=$(tr '\n' ' ' < $OUT/LADDER_QUEUE 2>/dev/null)"
while [ ! -f "$OUT/STOP" ]; do
  $PY tools/host_health_report.py --run-ref pretrain-199m-domain-48k-cpt >/dev/null 2>&1
  X=$($PY -c "import json;d=json.load(open('evidence/host-health/pretrain-199m-domain-48k-cpt.json'));print(int(d.get('xid_count', -1)))" 2>/dev/null || echo -1)
  if [ "$X" != "0" ]; then log "host-health xid=$X — жду перезагрузки"; sleep 600; continue; fi
  break
done
[ -f "$OUT/STOP" ] && exit 0
PHASE=$(cat $OUT/PHASE 2>/dev/null || echo ladder)
case "$PHASE" in
  ladder)
    V=$(head -n1 $OUT/LADDER_QUEUE 2>/dev/null)
    if [ -z "$V" ]; then echo pilot > $OUT/PHASE; PHASE=pilot; else
      log "лестница: вариант $V (один прогон на эту загрузку)"
      ./pretrain-cpt-ladder.sh "$V" >> $OUT/ladder_run.log 2>&1
      tail -n +2 $OUT/LADDER_QUEUE > $OUT/LADDER_QUEUE.tmp; mv $OUT/LADDER_QUEUE.tmp $OUT/LADDER_QUEUE
      if [ -s $OUT/LADDER_QUEUE ]; then log "вариант $V завершён — reboot для следующего"; sudo -n systemctl reboot; exit 0; fi
      log "лестница завершена: $HOME/gb10-shared/runs/pretrain-199m-domain-48k-cpt-ladder/ladder_summary.json — reboot перед пилотом"
      echo pilot > $OUT/PHASE; sudo -n systemctl reboot; exit 0
    fi ;;
esac
case "$PHASE" in
  pilot)
    log "пилот 20 шагов (fresh boot)"
    ./pretrain-cpt-smoke.sh
    if [ -f "$SMOKE/metrics.jsonl" ] && $PY $OUT/cpt_pilot_check.py "$SMOKE/metrics.jsonl" >> $OUT/autostart.log 2>&1; then
      log "пилот OK — reboot перед юнитом"; echo unit > $OUT/PHASE; sudo -n systemctl reboot; exit 0
    fi
    log "пилот не прошёл — разрядка (ARMED снят); хвост: $(grep -v 'cuda_dnn\|CuDNN' $SMOKE/pretrain.log 2>/dev/null | tail -c 300 | tr '\n' ' ')"
    rm -f "$OUT/ARMED"; exit 1 ;;
  unit)
    log "запуск юнита 830 шагов + watchdog"
    systemctl --user start cpt-unit.service
    systemd-run --user --unit=cpt-watchdog --collect --quiet $HOME/axiom-r4/pretrain-cpt-watchdog.sh
    rm -f "$OUT/ARMED"; exit 0 ;;
esac
