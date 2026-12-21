#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import os
needles=('tools/r5_preflight.py','tools/r5_mirror_generate.py','tools/r5_full_scale_parity.py','tools/run_sft_smoke.py','tools/pretrain_run.py','net/train_loop.py','tools/r5_gb10_poll.sh','looped_watchdog.sh','watch_r5.sh')
found=[]
for name in os.listdir('/proc'):
    if not name.isdigit():
        continue
    try:
        args=[x.decode(errors='replace') for x in open(f'/proc/{name}/cmdline','rb').read().split(b'\0') if x]
    except (OSError,PermissionError):
        continue
    if any(any(a==n or a.endswith('/'+n) for n in needles) for a in args):
        found.append((name,args))
if found:
    for pid,args in found:
        print('LOCAL_TRAINING_ACTIVE',pid,' '.join(args))
    raise SystemExit(1)
print('LOCAL_TRAINING_PROCESSES=0')
PY

ssh -o BatchMode=yes -o ConnectTimeout=10 spark-44c3 'bash -s' <<'REMOTE'
set -euo pipefail
for u in axiom-r5-watchdog.service looped-watchdog.service looped-unit.service looped-resume.timer; do
  active="$(systemctl --user is-active "$u" || true)"
  enabled="$(systemctl --user is-enabled "$u" || true)"
  printf '%s active=%s enabled=%s\n' "$u" "$active" "$enabled"
  [ "$active" = "inactive" ]
  case "$enabled" in disabled|not-found) ;; *) echo "AUTOSTART_STILL_ENABLED:$u" >&2; exit 1;; esac
done
active="$(systemctl --user is-active looped-resume.service || true)"
enabled="$(systemctl --user is-enabled looped-resume.service || true)"
printf 'looped-resume.service active=%s enabled=%s\n' "$active" "$enabled"
[ "$active" = "inactive" ]
case "$enabled" in static|disabled|not-found) ;; *) exit 1;; esac
python3 - <<'PY'
import os,subprocess
needles=('tools/r5_preflight.py','tools/r5_mirror_generate.py','tools/r5_full_scale_parity.py','tools/run_sft_smoke.py','tools/pretrain_run.py','net/train_loop.py','tools/r5_gb10_poll.sh','looped_watchdog.sh','watch_r5.sh')
found=[]
for name in os.listdir('/proc'):
    if not name.isdigit():
        continue
    try:
        args=[x.decode(errors='replace') for x in open(f'/proc/{name}/cmdline','rb').read().split(b'\0') if x]
    except (OSError,PermissionError):
        continue
    if any(any(a==n or a.endswith('/'+n) for n in needles) for a in args):
        found.append((name,args))
if found:
    for pid,args in found:
        print('REMOTE_TRAINING_ACTIVE',pid,' '.join(args))
    raise SystemExit(1)
print('REMOTE_TRAINING_PROCESSES=0')
timers=subprocess.run(['systemctl','--user','list-units','--type=timer','--state=active','--no-legend','--no-pager'],text=True,capture_output=True,check=True).stdout
related=[line for line in timers.splitlines() if any(x in line.lower() for x in ('axiom','looped','r5'))]
if related:
    print('RELATED_TIMERS_ACTIVE',related)
    raise SystemExit(1)
print('RELATED_ACTIVE_TIMERS=0')
PY
C="$HOME/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001840"
test -f "$C/meta.json"
test -f "$C/params/commit_success.txt"
test -f "$C/opt_state/commit_success.txt"
echo CHECKPOINT_1840_COMMIT_MARKERS=PASS
REMOTE
