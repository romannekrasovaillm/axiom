#!/bin/bash
# Эксперимент по рецепту small-llm-posttrain (библиотека Ариадны): стадия 1 TUNE-6 с 40 % примеров из голов
# претрейн-потоков (loss на всех токенах окна) против забывания (stream loss 2.59 → 5.29 у tune1463).
# A/B с runs/deep1665-tune1463-tokDS.pkl (тот же ckpt/seed/эпохи/lr). Ждёт освобождения GPU после сидов.
set -u
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/seeds_driver.done ]; do sleep 60; done
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
CK=/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463
python ax_tok_wrap.py sft ds -- --ckpt "$CK" --epochs 2 --lr 0.0003 --lr-schedule cosine --warmup-frac 0.03 --seed 1337 --bs 2 --think-mix 0.5 \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl --pretrain-frac 0.4 --skip-before \
  --out runs/deep1665-tune1463-mix40-tokDS 2>&1 | grep -v "cuda_dnn\|CuDNN" | tee $R/mix40_stage1.log
python ax_tok_wrap.py eval ds -- --pkl runs/deep1665-tune1463-mix40-tokDS.pkl --out $R/eval_tune1463_mix40.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
python router_eval_dataset.py --pkl runs/deep1665-tune1463-mix40-tokDS.pkl --data data/abstain_eval_ext.jsonl \
  --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' \
  --out $R/eval_ext_tune1463_mix40.f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
# stream loss на GB10: pkl → Spark, там stream_loss_sft.py
rsync -a --quiet runs/deep1665-tune1463-mix40-tokDS.pkl spark-44c3:~/gb10-shared/jev-slm-sync/training/runs/
ssh -o BatchMode=yes -o UserKnownHostsFile=/home/roman/.ssh/known_hosts spark-44c3 'cat > ~/gb10-shared/jev-slm-sync/stream_loss_mix40.sh <<"EOS"
#!/bin/bash
cd ~/gb10-shared/jev-slm-sync/training
export AXIOM_DIR=$HOME/axiom-feat XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache
$HOME/venv-axiom-0112/bin/python stream_loss_sft.py --n-tail 6 --pkl mix40:runs/deep1665-tune1463-mix40-tokDS.pkl --pkl tune1463:runs/deep1665-tune1463-tokDS.pkl --out results/deep1665/stream_loss_mix40.json > results/deep1665/stream_loss_mix40.log 2>&1
EOS
chmod +x ~/gb10-shared/jev-slm-sync/stream_loss_mix40.sh; systemctl --user reset-failed stream-loss-mix40 2>/dev/null; systemd-run --user --unit=stream-loss-mix40 --collect --quiet ~/gb10-shared/jev-slm-sync/stream_loss_mix40.sh'
date > $R/mix40_chain.done
