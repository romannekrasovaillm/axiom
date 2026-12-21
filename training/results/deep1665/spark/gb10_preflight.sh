#!/usr/bin/env bash
# GB10 preflight (gb10-nvrm-storm / gb10-parallel-gpu-oom): отказ до запуска GPU-задачи, если
# buddyinfo order-9 < 100, MemAvailable < 24 ГБ, есть GPU-процесс с MEM_FRACTION > 0.35, или
# СУММА долей памяти уже запущенных XLA-процессов + своя > 0.85 (правило: ≤ 2–3 процессов по ≤ 0.35).
# Использование (свою долю задать ранее):  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.35; source gb10_preflight.sh || exit 1
mine=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.35}
o9=$(awk "/zone *Normal/{print \$NF}" /proc/buddyinfo); o9=${o9:-0}
mem_avail=$(( $(awk "/MemAvailable/{print \$2}" /proc/meminfo) / 1048576 ))
status=0
[ "$o9" -lt 100 ] && { echo "PREFLIGHT FAIL: buddyinfo order-9 = $o9 < 100 (фрагментация; см. gb10-nvrm-storm-cure)"; status=1; }
[ "$mem_avail" -lt 24 ] && { echo "PREFLIGHT FAIL: MemAvailable = ${mem_avail} ГБ < 24 ГБ"; status=1; }
sum=$(awk -v m="$mine" "BEGIN{print m}")
n=0
for pid in $(pgrep -f "python"); do
  [ "$pid" = "$$" ] && continue
  args=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null)
  case "$args" in bash*|/bin/bash*|sh\ *) continue;; esac                      # оболочки (в т.ч. обёртки ssh) не считаем
  case "$args" in /home/roman/venv-axiom-0112/bin/python*ax_sft*|*venv-axiom-0112/bin/python*probe_lint*|*venv-axiom-0112/bin/python*stream_loss*|*venv-axiom-0112/bin/python*pretrain_run*|*venv-axiom-0112/bin/python*router_margin*|*venv-axiom-0112/bin/python*ax_eval*|*venv-axiom-0112/bin/python*ax_tok_wrap*) ;; *) continue;; esac
  mf=$(tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep "^XLA_PYTHON_CLIENT_MEM_FRACTION=" | cut -d= -f2)
  [ -z "$mf" ] && mf=0.75            # дефолт jax — считается опасным
  n=$((n+1)); sum=$(awk -v a="$sum" -v b="$mf" "BEGIN{print a+b}")
done
[ "$n" -gt 0 ] && awk -v s="$sum" "BEGIN{exit !(s>0.85)}" && { echo "PREFLIGHT FAIL: сумма MEM_FRACTION ($sum с моей $mine) > 0.85 при $n GPU-процессах"; status=1; }
echo "PREFLIGHT: order-9=$o9 MemAvailable=${mem_avail}ГБ gpu_procs=$n sum_frac=$sum -> $([ $status -eq 0 ] && echo OK || echo FAIL)"
return $status 2>/dev/null || exit $status
