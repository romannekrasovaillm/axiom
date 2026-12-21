#!/usr/bin/env bash
# Watchdog CPT-ноги (jev-slm ADR-027): лосс EMA(20) > 2x стартового или NaN/Inf -> STOP; kill-switch 110 ч;
# копии чекпойнтов 1900/2100/2300 в keep/ для A/B;日志 каждые 30 мин.
OUT="$HOME/gb10-shared/runs/pretrain-199m-domain-48k-cpt"
START=$(date +%s)
BASE=""
while true; do
  sleep 600
  [ -f "$OUT/STOP" ] && { echo "$(date -u +%FT%TZ) STOP уже стоит — выхожу"; exit 0; }
  [ -f "$OUT/journal.json" ] && grep -q "\"status\": *\"\(completed\|stopped\|failed\)\"" "$OUT/journal.json" 2>/dev/null && { echo "$(date -u +%FT%TZ) журнал закрыт — выхожу"; exit 0; }
  H=$(( ($(date +%s) - START) / 3600 )); [ $H -ge 110 ] && { touch "$OUT/STOP"; echo "$(date -u +%FT%TZ) kill-switch 110 ч"; exit 0; }
  # телеметрия троттлинга (gb10-longrun-stability §4): мощность/частота/температура/причина — раз в цикл
  echo "$(date -u +%FT%TZ),$(nvidia-smi --query-gpu=power.draw.instant,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null | head -1)" >> "$OUT/watchdog_telemetry.csv"
  M="$OUT/metrics.jsonl"; [ -f "$M" ] || continue
  python3 - "$M" "$OUT" <<PY
import json, sys, math, os, time
m, out = sys.argv[1], sys.argv[2]
rows=[json.loads(l) for l in open(m) if l.strip() and l.startswith("{")]
rows=[r for r in rows if r.get("step",0) > 1665]
if len(rows) < 10: sys.exit(0)
loss=[r.get("loss") for r in rows if r.get("loss") is not None]
if not loss: sys.exit(0)
base=sum(loss[:10])/10; ema=sum(loss[-20:])/min(20,len(loss))
bad = any((isinstance(x,float) and (math.isnan(x) or math.isinf(x))) for x in loss[-5:]) or ema > 2.0*base
last=rows[-1]
print(f"{time.strftime(%FT%TZ, time.gmtime())} step={last[step]} loss={loss[-1]:.4f} ema20={ema:.4f} base={base:.4f} lr={last.get(lr)} tok/s={last.get(tokens_per_sec)} tps_med={last.get(tokens_per_sec_median)}", flush=True)
if bad:
    open(os.path.join(out,"STOP"),"w").write(f"watchdog: ema20={ema:.4f} > 2x base={base:.4f} or NaN/Inf at step {last[step]}\n")
    print("WATCHDOG -> STOP", flush=True)
PY
  # gb10-longrun-stability: зависание (heartbeat старше 40 мин при активном юните) -> kill, systemd перезапустит с чекпойнта
  HB="$OUT/heartbeat.json"
  if [ -f "$HB" ] && systemctl --user is-active --quiet cpt-unit.service; then
    age=$(( $(date +%s) - $(stat -c %Y "$HB") ))
    if [ $age -gt 2400 ]; then
      echo "$(date -u +%FT%TZ) heartbeat старше $((age/60)) мин — kill cpt-unit (restart с чекпойнта)" >> "$OUT/watchdog.log"
      systemctl --user kill --signal=KILL cpt-unit.service
    fi
  fi
  [ -f "$OUT/watchdog.log" ] || touch "$OUT/watchdog.log"
  tail -n 40 "$OUT/watchdog.log" >/dev/null 2>&1
  for S in 1900 2100 2300; do d="$OUT/checkpoints/step-$(printf %08d $S)"; [ -d "$d" ] && [ ! -d "$OUT/keep/step-$(printf %08d $S)" ] && mkdir -p "$OUT/keep" && cp -r "$d" "$OUT/keep/"; done
done
