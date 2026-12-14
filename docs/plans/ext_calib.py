"""Калибровка инструмента §1: почему CODE оказался НИЖЕ случайного.

Гипотеза: счёт «средний logprob варианта» наследует частотный приор модели
(например, модель любит токен «0» или короткие числа), поэтому на задачах,
где модель ничего не знает, она систематически выбирает частотный вариант —
и точность падает ниже 1/4.

Проверка: тот же набор, тот же чекпоинт, два счёта
  raw  = mean logp(choice | prompt)          (как в ext_eval_v2)
  pmi  = raw − mean logp(choice | <BOS>)     (вычитаем частотный приор)
и статистика выбранных значений.
"""
import sys, json, random
sys.path.insert(0, "/home/roman/axiom-r4"); sys.path.insert(0, "/home/roman/axiom-r4/tools")
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
from net import model
from net.checkpoint import load_checkpoint
from tools import ab_val_eval as T
from tokenizers import Tokenizer

TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
BOS, PAD, L = 1, 0, 192

src = open("/tmp/ext_eval_v2.py").read()
head = src.split("cfg = T.build_config")[0]
for a, b in [("import numpy as np, jax, jax.numpy as jnp", ""), ("from net import model", ""),
             ("from net.checkpoint import load_checkpoint", ""), ("from tools import ab_val_eval as T", ""),
             ('TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")', "TOK=None")]:
    head = head.replace(a, b)
g = {}
exec(head, g)
TASKS = g["TASKS"]

cfg = T.build_config(Path("net/config-pretrain-199m-48k-cc.json"), "l3-full", 2048)
structure = model.init_params(jax.random.PRNGKey(0), cfg)

@jax.jit
def _mean_logp(params, ids):
    h = model.forward(params, cfg, ids[None, :], chunk_size=32, grad_ckpt_policy="none",
                      remat_policy="none", emit_logits=False, return_hidden=True)
    logits = h[0, :-1] @ params.embedding.T
    return jax.nn.log_softmax(logits, axis=-1)

def seq_ids(prompt, choice):
    p = TOK.encode(prompt).ids
    c = TOK.encode(choice).ids
    seq = [BOS] + p + c
    ids = np.full((L,), PAD, dtype=np.int32); ids[:len(seq)] = seq[:L-1]
    return ids, len(p), c

def score_pair(params, prompt, choice, prior_cache):
    ids, start, c = seq_ids(prompt, choice)
    lp = np.asarray(_mean_logp(params, jnp.asarray(ids)))
    raw = float(lp[start:start+len(c), c].mean())
    if choice not in prior_cache:
        ids0, s0, c0 = seq_ids("", choice)
        lp0 = np.asarray(_mean_logp(params, jnp.asarray(ids0)))
        prior_cache[choice] = float(lp0[s0:s0+len(c0), c0].mean())
    return raw, raw - prior_cache[choice]

CK = {"923": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j/checkpoints/step-00000923",
      "1080": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001080"}
LABELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["923", "1080"]
TASK_NAMES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["CODE"]
out = {}
for label in LABELS:
  params = load_checkpoint(CK[label] + "/params", target=structure)
  for task in TASK_NAMES:
      items = TASKS[task]
      prior = {}
      raw_acc = pmi_acc = 0
      chosen_vals = []
      margins = []
      for prompt, ch, gold in items:
          raws, pmis = [], []
          for c in ch:
              r, p = score_pair(params, prompt, c, prior)
              raws.append(r); pmis.append(p)
          i_raw = int(np.argmax(raws)); i_pmi = int(np.argmax(pmis))
          srt = sorted(raws, reverse=True)
          margins.append(srt[0] - srt[1])
          raw_acc += int(i_raw == gold); pmi_acc += int(i_pmi == gold)
          chosen_vals.append(ch[i_raw])
      n = len(items)
      nums = [float(v) for v in chosen_vals if v.replace("-", "").replace(".", "").isdigit()]
      out[label+":"+task] = {"n": n, "raw_acc": raw_acc/n, "pmi_acc": pmi_acc/n,
                   "chosen_zero_share": sum(1 for v in chosen_vals if v == "0")/n,
                   "chosen_numeric_share": len(nums)/n,
                   "chosen_mean_value": (sum(nums)/len(nums)) if nums else None,
                   "gold_mean_value": None,
                   "mean_margin_nats": sum(margins)/len(margins),
                   "median_margin_nats": float(np.median(np.asarray(margins)))}
      print(label, task, json.dumps(out[label+":"+task], ensure_ascii=False), flush=True)

json.dump(out, open("/home/roman/gb10-shared/val-batches/ext_calib_%s_%s.json" % ("-".join(LABELS), "-".join(TASK_NAMES)), "w"), indent=1)
print("ГОТОВО")
