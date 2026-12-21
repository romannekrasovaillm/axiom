#!/usr/bin/env bash
# Пилот-«лестница» ядра претрейна на GB10 (jev-slm ADR-027, вопрос о троттлинге/ядрах, 2026-12-18 22:1x).
# Базовые флаги юнита владельца (pretrain-cpt-unit.sh); варианты меняют ОДИН рычаг; 2 warmup + 8 шагов (B=1×8192,
# т.е. один micro-шаг ноги), телеметрия nvidia-smi каждые 5 с рядом. Гейты pretrain_run (смета/host-health) не задеты:
# profile_step.py не создаёт run-dir/чекпойнты. Куда смотрим: device-step с, tokens/s, лосс (паритет к v0), clock/temp/power.
set -u
cd /home/roman/axiom-r4
export LD_LIBRARY_PATH=$(ls -d "$HOME"/venv-axiom-0112/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")
source ~/gb10-shared/jev-slm-sync/gb10_preflight.sh || exit 1
OUT=evidence/pilot-ladder; mkdir -p $OUT
PY=$HOME/venv-axiom-0112/bin/python
BASE=(XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.72 AXIOM_MEM_CAP_GIB=88
      TF_GPU_ALLOCATOR=cuda_malloc_async XLA_FLAGS=--xla_gpu_autotune_level=1
      JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax_cc_0112_cpt
      AXIOM_ACCUM_JIT=1 AXIOM_MASTER_DTYPE=bf16 AXIOM_MASTER_COMP=kahan AXIOM_GRAD_CKPT_POLICY=per_layer_block
      AXIOM_MLA_BWD_BF16=1 AXIOM_CE_BF16=1 AXIOM_MLA_PERSIST=1 AXIOM_MLA_DENSE_FLASH=0 AXIOM_COMPUTE_DTYPE=bf16 AXIOM_GEMM_FP8=1)
# телеметрия: clocks/power/temp/throttle reasons каждые 5 с
( while [ ! -f $OUT/.stop ]; do
    nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader >> $OUT/telemetry.csv 2>/dev/null
    for z in /sys/class/thermal/thermal_zone*; do printf "%s %s=%s\n" "$(date +%T)" "$(cat $z/type 2>/dev/null)" "$(($(cat $z/temp 2>/dev/null || echo 0)/1000))" ; done >> $OUT/telemetry_thermal.txt 2>/dev/null
    sleep 5; done ) &
TPID=$!
run_variant() {  # name, override env assignments...
  local name=$1; shift
  echo "=== $name start $(date -u +%T)"
  env "${BASE[@]}" "$@" "$PY" tools/profile_step.py --config net/config-pretrain-199m-48k.json --batch 1 --seq 8192 --steps 8 --warmup 2 --no-phase-legs --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "=== $name end $(date -u +%T) rc=$?"
}
run_variant v0_base XLA_PYTHON_CLIENT_MEM_FRACTION=0.72
run_variant v1_remat_none AXIOM_GRAD_CKPT_POLICY=none
run_variant v2_autotune4 XLA_FLAGS=--xla_gpu_autotune_level=4
run_variant v3_dense_flash AXIOM_MLA_DENSE_FLASH=1
echo "=== v4_batch2 start $(date -u +%T)"
env "${BASE[@]}" XLA_PYTHON_CLIENT_MEM_FRACTION=0.72 "$PY" tools/profile_step.py --config net/config-pretrain-199m-48k.json --batch 2 --seq 8192 --steps 8 --warmup 2 --no-phase-legs --out $OUT/v4_batch2.json > $OUT/v4_batch2.log 2>&1
echo "=== v4_batch2 end $(date -u +%T) rc=$?"
touch $OUT/.stop; wait $TPID 2>/dev/null
date > $OUT/done
