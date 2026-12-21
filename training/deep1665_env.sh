#!/usr/bin/env bash
# окружение глубокого теста: JAX на GPU (RTX 4080 SUPER) через cuDNN из miniconda
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""
for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done
export LD_LIBRARY_PATH="${LDLP#:}"
source /home/roman/venv-axiom-0112cpu-py312/bin/activate
cd /home/roman/jev-slm/training
