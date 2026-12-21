#!/bin/bash
# R1 (библиотека: selective reversion): оценка soup3-rev{01,05,10,20} после освобождения GPU (mix40_chain.done):
# carve-out + abstain-ext (GPU, IEEE fp32), затем stream loss n-tail=1 на CPU (медленно, но GPU занят сидами/GB10).
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/mix40_chain.done ]; do sleep 60; done
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
for q in 01 05 10 20; do
  P=runs/deep1665-soup3-rev${q}-1463-tokDS.pkl
  python ax_tok_wrap.py eval ds -- --pkl $P --out $R/eval_soup3rev${q}_f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
  python router_eval_dataset.py --pkl $P --data data/abstain_eval_ext.jsonl --tokenizer /home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model --prefill $'<think>\n\n</think>\n\n' --out $R/eval_ext_soup3rev${q}_f32h.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
done
JAX_PLATFORMS=cpu python stream_loss_sft.py --n-tail 1 --base runs/deep1665-tune1463-tokDS.pkl \
  --pkl soup3:runs/deep1665-soup3-1463-tokDS.pkl --pkl rev01:runs/deep1665-soup3-rev01-1463-tokDS.pkl --pkl rev05:runs/deep1665-soup3-rev05-1463-tokDS.pkl \
  --pkl rev10:runs/deep1665-soup3-rev10-1463-tokDS.pkl --pkl rev20:runs/deep1665-soup3-rev20-1463-tokDS.pkl \
  --probe-file data/sft_carveout.jsonl --probe-n 20 --out $R/stream_loss_rev.json > $R/stream_loss_rev.log 2>&1
python3 - <<PY
import json
R="$R"; out={}
for q in ["01","05","10","20"]:
    c=json.load(open(f"{R}/eval_soup3rev{q}_f32h.json")); e=json.load(open(f"{R}/eval_ext_soup3rev{q}_f32h.json"))
    out[f"rev{q}"]={"carveout":c["acc"],"by_role":c["by_role"],"ext":e["acc"]}
sl=json.load(open(f"{R}/stream_loss_rev.json"))["by_model"]
for k,v in out.items(): v["stream_loss_vs_tune1463"]=sl.get(k.replace("rev","rev"),{}).get("_mean")
out["_stream_loss"]={k:v.get("_mean") for k,v in sl.items()}
json.dump(out,open(f"{R}/rev_eval.json","w"),ensure_ascii=False,indent=1); print(json.dumps(out,ensure_ascii=False))
PY
date > $R/rev_eval.done
