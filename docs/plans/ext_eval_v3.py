"""Замороженный внешний замер v3: PMI-счёт, батч по вариантам, отчёт по подчастям.

Формулы и пороги ФИКСИРОВАНЫ (см. docs/plans/EXT-EVAL-v3-SPEC.md):
  raw(c|p) = mean_t log p(t | p, t_<)
  prior(c) = mean_t log p(t | <BOS>)
  pmi(c|p) = raw(c|p) − prior(c)
  ответ = argmax_c pmi(c|p)
  точность ± SE(доля); сравнение чекпоинтов — точный McNemar по одним и тем же задачам.
  «способность есть»: accuracy − 2·SE > 0,25 на обоих чекпоинтах и McNemar p < 0,01, Δ ≥ 5 п.п.

Запуск: python ext_eval_v3.py <half:cal|hold> <ckpt1,ckpt2,...> [база]
"""
import sys, json, math
from math import comb
import numpy as np, jax, jax.numpy as jnp
from pathlib import Path

sys.path.insert(0, "/home/roman/axiom-r4"); sys.path.insert(0, "/home/roman/axiom-r4/tools")
from net import model
from net.checkpoint import load_checkpoint
from tools import ab_val_eval as T
from tokenizers import Tokenizer

ITEMS = "/home/roman/gb10-shared/val-batches/ext_items_v3.json"
TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
BOS, PAD, L = 1, 0, 192
CK = {"923": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j/checkpoints/step-00000923",
      "1000": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001000",
      "1080": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001080",
      "1658": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001658"}

half = sys.argv[1] if len(sys.argv) > 1 else "cal"
labels = sys.argv[2].split(",") if len(sys.argv) > 2 else ["923", "1080"]
base_label = sys.argv[3] if len(sys.argv) > 3 else labels[0]

data = json.load(open(ITEMS))
items = data[half]

cfg = T.build_config(Path("net/config-pretrain-199m-48k-cc.json"), "l3-full", 2048)
structure = model.init_params(jax.random.PRNGKey(0), cfg)

@jax.jit
def _logp_batch(params, ids):
    """ids: (B, L) -> log p по позициям для каждого элемента батча."""
    h = model.forward(params, cfg, ids, chunk_size=32, grad_ckpt_policy="none",
                      remat_policy="none", emit_logits=False, return_hidden=True)
    logits = h @ params.embedding.T          # (B, L, V)
    return jax.nn.log_softmax(logits, axis=-1)

def pack(prompt_ids, choice_ids):
    seq = [BOS] + prompt_ids + choice_ids
    ids = np.full((L,), PAD, dtype=np.int32)
    ids[:len(seq)] = seq[:L - 1]
    return ids, len(prompt_ids), choice_ids

def mean_logp(params, prompt_ids, choice_ids):
    ids, start, c = pack(prompt_ids, choice_ids)
    lp = np.asarray(_logp_batch(params, jnp.asarray(ids[None, :])))[0]
    return float(lp[start:start + len(c), c].mean())

def item_scores(params, prompt, choices, prior):
    p = TOK.encode(prompt).ids
    raws = [mean_logp(params, p, TOK.encode(c).ids) for c in choices]
    return raws, [r - prior[c] for r, c in zip(raws, choices)]

def build_priors(params, items):
    vocab = sorted({c for x in items for c in x["choices"]})
    prior = {}
    for i in range(0, len(vocab), 8):
        for c in vocab[i:i + 8]:
            prior[c] = mean_logp(params, [], TOK.encode(c).ids)
    return prior

def acc(v):
    return sum(v) / len(v)

def se(v):
    a = acc(v)
    return math.sqrt(max(a * (1 - a), 1e-9) / len(v))

def mcnemar(a, b):
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    k = n01 + n10
    if k == 0:
        return 1.0, 0, 0
    p = min(1.0, 2 * sum(comb(k, i) for i in range(0, min(n01, n10) + 1)) / 2 ** k)
    return p, n01, n10

per_item, res = {}, {}
for label in labels:
    params = load_checkpoint(CK[label] + "/params", target=structure)
    prior = build_priors(params, items)
    vec, margins, chosen_zero, pos_hist = [], [], 0, [0, 0, 0, 0]
    for x in items:
        raws, pmis = item_scores(params, x["prompt"], x["choices"], prior)
        i = int(np.argmax(pmis))
        vec.append(int(i == x["gold"]))
        s = sorted(pmis, reverse=True)
        margins.append(s[0] - s[1])
        pos_hist[i] += 1
        if x["choices"][i] == "0":
            chosen_zero += 1
    per_item[label] = vec
    by_task, by_part = {}, {}
    for task in sorted({x["task"] for x in items}):
        idx = [k for k, x in enumerate(items) if x["task"] == task]
        v = [vec[k] for k in idx]
        by_task[task] = {"acc": acc(v), "se": se(v), "n": len(v)}
    for part in sorted({(x["task"], x["part"]) for x in items}):
        idx = [k for k, x in enumerate(items) if (x["task"], x["part"]) == part]
        v = [vec[k] for k in idx]
        by_part["%s/%s" % part] = {"acc": acc(v), "se": se(v), "n": len(v)}
    res[label] = {"by_task": by_task, "by_part": by_part,
                  "mean_margin": float(np.mean(margins)), "median_margin": float(np.median(margins)),
                  "chosen_zero_share": chosen_zero / len(items), "chosen_position": pos_hist}
    print("%s %s: " % (half, label) + "  ".join(
        "%s=%.3f±%.3f" % (t, v["acc"], v["se"]) for t, v in by_task.items()), flush=True)

pairs = {}
for label in labels:
    if label == base_label:
        continue
    for task in sorted({x["task"] for x in items}):
        idx = [k for k, x in enumerate(items) if x["task"] == task]
        a = [per_item[base_label][k] for k in idx]
        b = [per_item[label][k] for k in idx]
        d = (sum(b) - sum(a)) / len(a)
        diff = [y - x for x, y in zip(a, b)]
        sd = (sum((v - d) ** 2 for v in diff) / max(len(diff) - 1, 1)) ** 0.5
        p, n01, n10 = mcnemar(a, b)
        pairs["%s->%s:%s" % (base_label, label, task)] = {
            "delta": d, "se": sd / len(diff) ** 0.5, "mcnemar_p": p, "gain": n10, "loss": n01}
        print("PAIR %s→%s %-11s Δ=%+.3f p=%.4f (+%d/-%d)" % (base_label, label, task, d, p, n10, n01), flush=True)

out = "/home/roman/gb10-shared/val-batches/ext_eval_v3_%s_%s.json" % (half, "-".join(labels))
json.dump({"half": half, "labels": labels, "base": base_label, "summary": res,
           "pairs": pairs, "per_item": per_item}, open(out, "w"))
print("ГОТОВО", out)
