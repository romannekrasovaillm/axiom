#!/bin/bash
# После R3: (1) L3-оценка прода и кандидата (3 сида) на новых формулировках (evals/archspine-sim/l3);
#           (2) старт canary-серверов (прод 8793 hard1-s1337 + тень 8794 soup3-s1337, ADR-028).
R=/home/roman/jev-slm/training/results/deep1665
while [ ! -f $R/r3_chain.done ]; do sleep 120; done
cd /home/roman/jev-slm/training
. ./deep1665_env.sh
L3=../evals/archspine-sim/l3/tasks_l3.jsonl
V4=/home/roman/gb10-shared/datasets/axiom-pretrain-domain-48k/tokenizer-v4-48k/tokenizer.json
DS=/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python router_eval_dataset.py --pkl runs/ax199-hard1-s1337.pkl --data $L3 --tokenizer $V4 --prefill $'<think>\n\n</think>\n\n' --out $R/l3_prod_hard1_s1337.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
for s in 1337 2027 31337; do
  python router_eval_dataset.py --pkl runs/ax199-soup3-s${s}-tokDS.pkl --data $L3 --tokenizer $DS --prefill $'<think>\n\n</think>\n\n' --out $R/l3_soup3_s${s}.json 2>&1 | grep -v "cuda_dnn\|CuDNN" | tail -1
done
python3 - <<PY
import json, collections
R="$R"; out={}
for name in ["prod_hard1_s1337","soup3_s1337","soup3_s2027","soup3_s31337"]:
    d=json.load(open(f"{R}/l3_{name}.json")); by=collections.defaultdict(lambda:[0,0])
    for r in d["rows"]:
        st=r.get("subtype") or (r.get("id","").split("/")[1] if r.get("id","").startswith("l3/") else "?")
        by[st][1]+=1; by[st][0]+=int(bool(r["ok"]))
    out[name]={"acc":d["acc"],"n":d["n"],"by_subtype":{k:f"{v[0]}/{v[1]}" for k,v in sorted(by.items())},
               "fails":[r["id"] for r in d["rows"] if not r["ok"]]}
    print(name, out[name]["acc"], out[name]["by_subtype"])
json.dump(out,open(f"{R}/l3_summary.json","w"),ensure_ascii=False,indent=1)
PY
date > $R/l3_eval.done
systemctl --user reset-failed archspine-router-model.service archspine-router-model-shadow.service 2>/dev/null
systemctl --user start archspine-router-model.service archspine-router-model-shadow.service
sleep 75
for p in 8793 8794; do curl -s -m 5 http://127.0.0.1:$p/health | head -c 300; echo " <- :$p"; done > $R/canary_status.txt 2>&1
date > $R/canary_started.done
