#!/usr/bin/env bash
# Лестница ядра на РЕАЛЬНОЙ ноге (jev-slm, «троттлинг и ядра»), версия 2 под гейт «один GPU-прогон на загрузку»:
#   pretrain-cpt-ladder.sh            — все варианты подряд (только если гейт gpu-churn разрешает; обычно нет)
#   pretrain-cpt-ladder.sh v1_remat_none — один вариант за загрузку (так зовёт autostart с reboot между вариантами)
# Каждый вариант: 3 шага ноги от копии чекпойнта 1665 (шаг 1 — с компиляцией XLA, 2–3 — стационар), телеметрия
# nvidia-smi/thermal каждые 5 с, чекпойнты не пишутся, курсор не двигается. decay_ratio 0.05 — запиннен в курсоре (H4).
# Итог (после каждого вызова пересобирается): ladder_summary.json — step_s, tokens/s, лосс-паритет к v0, max temp / min clocks.
set -u
cd /home/roman/axiom-r4
export LD_LIBRARY_PATH=$(ls -d "$HOME"/venv-axiom-0112/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")
source ~/gb10-shared/jev-slm-sync/gb10_preflight.sh || exit 1
ONLY=${1:-}
ROOT=$HOME/gb10-shared/runs/pretrain-199m-domain-48k-cpt-ladder; mkdir -p $ROOT
RUN=pretrain-199m-domain-48k-cpt
CKPT=$HOME/gb10-shared/runs/${RUN}-smoke/checkpoints
DATA=$HOME/gb10-shared/datasets/axiom-pretrain-domain-48k
PY=$HOME/venv-axiom-0112/bin/python
BASE=(XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.72 AXIOM_MEM_CAP_GIB=88
      TF_GPU_ALLOCATOR=cuda_malloc_async XLA_FLAGS=--xla_gpu_autotune_level=1
      JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax_cc_0112_cpt
      AXIOM_ACCUM_JIT=1 AXIOM_MASTER_DTYPE=bf16 AXIOM_MASTER_COMP=kahan AXIOM_GRAD_CKPT_POLICY=per_layer_block
      AXIOM_MLA_BWD_BF16=1 AXIOM_CE_BF16=1 AXIOM_MLA_PERSIST=1 AXIOM_MLA_DENSE_FLASH=0 AXIOM_COMPUTE_DTYPE=bf16 AXIOM_GEMM_FP8=1)
rm -f $ROOT/.stop
( while [ ! -f $ROOT/.stop ]; do
    nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader >> $ROOT/telemetry_gpu.csv 2>/dev/null
    for z in /sys/class/thermal/thermal_zone*; do printf "%s %s=%s\n" "$(date +%T)" "$(cat $z/type 2>/dev/null)" "$(($(cat $z/temp 2>/dev/null || echo 0)/1000))"; done >> $ROOT/telemetry_thermal.txt 2>/dev/null
    sleep 5; done ) &
TPID=$!
run_leg() {  # name micro_batch env-overrides...
  local name=$1 mb=$2; shift 2
  echo "=== $name (micro $mb) start $(date -u +%FT%TZ) boot=$(cut -d. -f1 /proc/uptime)s" | tee -a $ROOT/ladder.log
  env "${BASE[@]}" "$@" "$PY" tools/pretrain_run.py \
    --config-path net/config-pretrain-199m-48k.json --model-preset l3-full \
    --shard-root "$DATA/raw" --tokens-root "$DATA/tokens" \
    --streams D,R,K,S,J --mix D=0.22,R=0.24,K=0.17,S=0.25,J=0.12 \
    --seq-len 8192 --accum-tokens 262144 --stage pretrain \
    --schedule cosine --lr 0.0012 --warmup-ratio 0.01 --decay-ratio 0.05 \
    --steps 3 --total-steps 2495 \
    --run-ref "$RUN" --budget-file evidence/budget/$RUN.json \
    --stop-file "$ROOT/STOP" --stop-check-every 1 \
    --checkpoint-every 1000 --keep-last 1 --resume --ckpt-dir "$CKPT" \
    --micro-batch "$mb" --log-every 1 \
    --out "$ROOT/$name" >> "$ROOT/$name.log" 2>&1
  echo "=== $name end $(date -u +%FT%TZ) rc=$?" | tee -a $ROOT/ladder.log
}
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }
want v0_base && run_leg v0_base 1
want v1_remat_none && run_leg v1_remat_none 1 AXIOM_GRAD_CKPT_POLICY=none
want v2_autotune4 && run_leg v2_autotune4 1 XLA_FLAGS=--xla_gpu_autotune_level=4
want v3_dense_flash && run_leg v3_dense_flash 1 AXIOM_MLA_DENSE_FLASH=1          # несовместимо с PERSIST=1 (отказ ядра) — оставлено как артефакт
want v3b_dense_flash_np && run_leg v3b_dense_flash_np 1 AXIOM_MLA_PERSIST=0 AXIOM_MLA_DENSE_FLASH=1   # dense flash требует неперсистентного MLA-ядра
want v4_micro2 && run_leg v4_micro2 2
touch $ROOT/.stop; wait $TPID 2>/dev/null
$PY - "$ROOT" <<'PY2'
import json, sys, statistics, csv
from pathlib import Path
root = Path(sys.argv[1]); out = {"variants": {}}
base_loss = None
for v in sorted(p for p in root.iterdir() if p.is_dir()):
    m = v / "metrics.jsonl"
    if not m.exists():
        out["variants"][v.name] = {"status": "no metrics (посмотри " + v.name + ".log)"}; continue
    rows = [json.loads(l) for l in open(m) if l.strip().startswith("{")]
    steps = [r for r in rows if r.get("step_seconds")]
    steady = [r for r in steps if r["step"] >= 1667]
    ss = statistics.median([r["step_seconds"] for r in steady]) if steady else None
    tps = statistics.median([r["tokens_per_sec"] for r in steady]) if steady else None
    loss = steady[-1]["loss"] if steady else None
    if v.name == "v0_base": base_loss = loss
    out["variants"][v.name] = {"steps": len(steps), "step1_s": round(steps[0]["step_seconds"], 1) if steps else None,
                               "steady_step_s": round(ss, 1) if ss else None, "steady_tokens_per_s": round(tps) if tps else None,
                               "loss_1668": round(loss, 4) if loss is not None else None}
for k, v in out["variants"].items():
    if v.get("loss_1668") is not None and base_loss is not None:
        v["loss_rel_vs_v0"] = round((v["loss_1668"] - base_loss) / base_loss, 5)
gpu = list(csv.reader(open(root / "telemetry_gpu.csv"))) if (root / "telemetry_gpu.csv").exists() else []
if gpu:
    temps = [float(r[3]) for r in gpu if len(r) > 3 and r[3].replace(".", "").isdigit()]
    clocks = [float(r[1]) for r in gpu if len(r) > 1 and r[1].replace(".", "").isdigit()]
    out["telemetry"] = {"n_samples": len(gpu), "gpu_temp_max": max(temps) if temps else None, "clocks_sm_min": min(clocks) if clocks else None,
                        "clocks_sm_max": max(clocks) if clocks else None,
                        "throttle_reasons_seen": sorted({r[4].strip() for r in gpu if len(r) > 4 and r[4].strip() not in ("[N/A]", "[Not Supported]")})}
th = root / "telemetry_thermal.txt"
if th.exists():
    hot = {}
    for line in open(th):
        parts = line.split()
        if len(parts) >= 2 and "=" in parts[1]:
            z, t = parts[1].split("=")
            try: hot[z] = max(hot.get(z, 0), int(t))
            except ValueError: pass
    out.setdefault("telemetry", {})["soc_zones_max_C"] = hot
(root / "ladder_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
PY2
date > $ROOT/done
