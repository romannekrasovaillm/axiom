#!/bin/bash
# Утренний перезапуск (после «останови обучение до утра», 2026-12-18 21:56):
#  сид 31337 — стадии 2–3 + soup + evals (стадия 1 уже есть: runs/deep1665-s31337-tune-tokDS.pkl, internal acc 0.9542)
#  → 3-сидовый скоринг v2 + гейт D7 (finalize) → статистика по сидам → mix40 (pretrain-mix A/B) → stream loss на GB10.
# Запуск: cd /home/roman/jev-slm/training/results/deep1665 && setsid nohup ./morning_resume.sh > morning_resume.log 2>&1 < /dev/null &
set -u
R=/home/roman/jev-slm/training/results/deep1665
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
SEED=31337
T=runs/deep1665-s${SEED}
C="--lr-schedule cosine --warmup-frac 0.03 --seed $SEED --bs 2 --think-mix 0.5 --skip-before"
[ -f $T-tune-tokDS.pkl ] || { echo "нет $T-tune-tokDS.pkl — сначала ./pipeline_seed.sh $SEED (стадия 1)"; exit 1; }
python ax_tok_wrap.py sft ds -- --init-pkl $T-tune-tokDS.pkl --epochs 1 --lr 0.0001 $C \
  --base-data sft_train_clean.jsonl \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl,abstain_ext_train.jsonl,abstain_ext_train_v2.jsonl \
  --out $T-extfixR-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/pipe_s${SEED}_2.log
python ax_tok_wrap.py sft ds -- --init-pkl $T-extfixR-tokDS.pkl --epochs 2 --lr 0.00005 $C \
  --base-data sft_train_clean.jsonl --extra-data abstain_hard_replay.jsonl --out $T-hard1R-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/pipe_s${SEED}_3.log
python soup.py --pkls $T-tune-tokDS.pkl $T-extfixR-tokDS.pkl $T-hard1R-tokDS.pkl --out $T-soup3-tokDS.pkl 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python ax_tok_wrap.py eval ds -- --pkl $T-tune-tokDS.pkl --out $R/eval_tune1463_s${SEED}_stage1.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python ax_tok_wrap.py eval ds -- --pkl $T-soup3-tokDS.pkl --out $R/eval_tune1463_s${SEED}_soup3.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python router_eval_dataset.py --pkl $T-soup3-tokDS.pkl --data data/abstain_eval_ext.jsonl \
  --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' \
  --out $R/eval_ext_tune1463_s${SEED}_soup3.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
date > $R/pipe_s${SEED}.done; date > $R/seeds_driver.done
# далее — те же шаги, что делали watcher'ы (finalize → stability → mix40)
cd $R && ./finalize_seeds.sh && cd /home/roman/jev-slm
python3 training/seed_stability.py --score-json training/results/hybrid_router_v2_soup3_3seed.json \
  --out training/results/seed_stability_soup3_3seed.json --md training/results/seed_stability_soup3_3seed.md > $R/stability_after_finalize.log 2>&1
cd $R && ./mix40_chain.sh
echo "$(date) morning_resume: всё запущено/завершено — смотри $R/mix40_chain.log, finalize_seeds.log" >> $R/morning_resume.log
