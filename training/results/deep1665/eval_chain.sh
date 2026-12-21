#!/usr/bin/env bash
source /home/roman/jev-slm/training/deep1665_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
cd /home/roman/jev-slm/training
python ax_deep_test.py holdout --steps 1463,1650,1665 --ntail 12 > results/deep1665/holdout.log 2>&1
python ax_deep_test.py pmi --spec hold:923,1463,1665 > results/deep1665/pmi_hold.log 2>&1
python ax_deep_test.py pmi --spec cal:923,1000,1080,1463,1665 > results/deep1665/pmi_cal.log 2>&1
python ax_deep_test.py moe --steps 1463,1665 > results/deep1665/moe.log 2>&1
echo EVAL_DONE > results/deep1665/eval_chain.done
