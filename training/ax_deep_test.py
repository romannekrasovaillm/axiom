#!/usr/bin/env python
"""Глубокий тест претрейн-чекпойнта arch195m (199,5M total / 42,8M active).

Стадии (запуск по одной, результат — JSON в OUT):
  integrity  — целостность: конечность весов, счёт параметров, dtype, сравнение 1650/1660/1665/1463
  tokenizer  — проверка идентичности токенизатора: loss одного текста под tokenizer.model (датасет)
               против tokenizer-v4-48k/tokenizer.json (SFT-контура jev-slm)
  dynamics   — анализ metrics.jsonl прогона (EMA, наклон, точки смены конфига, grad_norm)
  holdout    — NTP-loss на хвосте потоков D/J/K/R/S (best-effort holdout) против головного (in-sample)
               сечения 1463/1650/1665; потери по бакетам позиции (использование контекста 8192)
  pmi        — замороженный внешний eval v3 (PMI, hold/cal) по чекпойнтам 923/1000/1080/1463/1665
  generate   — свободная генерация (greedy/temp 0.8): деградация, повторы, EOS; P(eos) на границе документов
  moe        — нагрузка экспертов LatentMoE (top-1, 64 эксперта) по слоям через jax.debug.callback
  pkl        — выгрузка params чекпойнта в .pkl для ax_eval.py

Окружение: venv-axiom-0112cpu-py312 + LD_LIBRARY_PATH (nvidia/*/lib) → JAX на RTX 4080 SUPER.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.35")
os.environ.setdefault("JAX_TRACEBACK_FILTERING", "off")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path("~/axiom").expanduser()))
import ax_sft as A  # noqa: E402  (load_cfg, load_params, tok_load, TOKENIZER)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from net import model as model_mod  # noqa: E402
from net import moe as moe_mod  # noqa: E402

ROOT = Path("~/gb10-shared").expanduser()
RUN = ROOT / "runs/pretrain-199m-domain-48k-j2"
RUN_J = ROOT / "runs/pretrain-199m-domain-48k-j"
SHARED = ROOT / "checkpoints/pretrain-199m-domain-48k-j2"
DS = ROOT / "datasets/axiom-pretrain-domain-48k/tokens"
VAL = ROOT / "val-batches"
OUT = HERE / "results/deep1665"
OUT.mkdir(parents=True, exist_ok=True)
TOK_DATASET = str(ROOT / "datasets/axiom-slice-v1/tokenizer/tokenizer.model")
TOK_SFT = A.TOKENIZER

CK: dict[str, Path] = {
    "1665": RUN / "checkpoints/step-00001665",
    "1660": RUN / "checkpoints/step-00001660",
    "1650": RUN / "checkpoints/step-00001650",
    "1463": SHARED / "step-00001463",
    "1080": RUN_J / "checkpoints/step-00001080",
    "1000": RUN_J / "checkpoints/step-00001000",
    "923": RUN_J / "checkpoints/step-00000923",
}
PAD, BOS, EOS = 0, 1, 2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(name, obj):
    p = OUT / name
    json.dump(obj, open(p, "w"), ensure_ascii=False, indent=1)
    log("saved", p)


def resolve(step: str) -> Path:
    p = CK[step]
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def load(step: str, cfg=None):
    t = time.time()
    cfg = cfg or A.load_cfg()
    params = A.load_params(resolve(step), cfg)
    log(f"loaded step {step} in {time.time()-t:.1f}s")
    return params


def tree_leaves(pytree):
    return jax.tree_util.tree_leaves(pytree)


def num_params(params) -> int:
    return int(sum(int(np.prod(l.shape)) for l in tree_leaves(params)))


# --------------------------------------------------------------------------- integrity
def stage_integrity(steps: list[str]):
    cfg = A.load_cfg()
    leaves_cfg = jax.tree_util.tree_leaves(model_mod.init_params(jax.random.PRNGKey(0), cfg))
    expect = int(sum(int(np.prod(l.shape)) for l in leaves_cfg))
    res = {"param_count_expected": expect, "checkpoint": {}}
    trees: dict[str, dict] = {}
    flat_info = {}
    for s in steps:
        p = load(s)
        flat = jax.tree_util.tree_flatten_with_path(p)[0]
        info = {"n_arrays": len(flat), "n_params": num_params(p), "dtypes": {}, "nonfinite": {},
                "nan_arrays": 0, "inf_arrays": 0, "max_abs": 0.0, "zeros_arrays": 0}
        for path, leaf in flat:
            a = np.asarray(leaf)
            kname = jax.tree_util.keystr(path)
            d = str(a.dtype)
            info["dtypes"][d] = info["dtypes"].get(d, 0) + 1
            if not np.isfinite(a).all():
                info["nonfinite"][kname] = int((~np.isfinite(a)).sum())
            info["nan_arrays"] += int(np.isnan(a).any())
            info["inf_arrays"] += int(np.isinf(a).any())
            m = float(np.nanmax(np.abs(a))) if a.size else 0.0
            info["max_abs"] = max(info["max_abs"], m)
            if a.size and not np.any(a):
                info["zeros_arrays"] += 1
            flat_info[(s, kname)] = a
        info["param_count_matches_config"] = (info["n_params"] == expect)
        res["checkpoint"][s] = info
        trees[s] = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(p)[0]}
        log(f"{s}: n_params={info['n_params']} dtypes={info['dtypes']} nan_arrays={info['nan_arrays']} "
            f"inf_arrays={info['inf_arrays']} max_abs={info['max_abs']:.3g}")
    # попарные сравнения: max|Δ|, относительная норма Δ, доля изменившихся массивов
    res["pairwise"] = {}
    pairs = [(steps[i], steps[j]) for i in range(len(steps)) for j in range(i + 1, len(steps))]
    for a, b in pairs:
        ta, tb = trees[a], trees[b]
        assert set(ta) == set(tb), "разные структуры параметров"
        tot_a = tot_d = 0.0
        max_d = 0.0
        changed = 0
        n = 0
        per_group: dict[str, list[float]] = {}
        for k in ta:
            x = ta[k].astype(np.float64)
            y = tb[k].astype(np.float64)
            d = float(np.linalg.norm((x - y).ravel()))
            na = float(np.linalg.norm(x.ravel()))
            tot_d += d * d
            tot_a += na * na
            max_d = max(max_d, float(np.max(np.abs(x - y))) if x.size else 0.0)
            changed += int(d > 0)
            n += 1
            g = k.split(".")[-1] if "." in k else k
            gg = per_group.setdefault(g, [0.0, 0.0])
            gg[0] += d * d
            gg[1] += na * na
        res["pairwise"][f"{a}->{b}"] = {
            "rel_l2": float(np.sqrt(tot_d / max(tot_a, 1e-30))),
            "cosine": float(1 - tot_d / max(2 * tot_a, 1e-30)) if tot_d < 2 * tot_a else None,
            "max_abs_diff": max_d,
            "changed_arrays": changed,
            "total_arrays": n,
            "per_group_rel_l2": {g: float(np.sqrt(v[0] / max(v[1], 1e-30))) for g, v in per_group.items()},
        }
        log(f"{a}->{b}: rel_l2={res['pairwise'][f'{a}->{b}']['rel_l2']:.3e} "
            f"max|d|={max_d:.3e} changed={changed}/{n}")
    save("integrity.json", res)


# --------------------------------------------------------------------------- loss helpers
CHUNK = 1024


def _ce_scan(h, tgt, emb, nbuckets: int, want_pos: bool):
    """Память O(CHUNK·V): lax.scan по чанкам позиции. want_pos=False → только суммы (num, den, бакеты);
    want_pos=True → дополнительно (T,3): [ce, acc(top1==tgt), log p(eos)]."""
    T, H = h.shape
    pad = (-T) % CHUNK
    h_ = jnp.pad(h, ((0, pad), (0, 0)))
    t_ = jnp.pad(tgt, ((0, pad),), constant_values=PAD)
    hc = h_.reshape(-1, CHUNK, H)
    tc = t_.reshape(-1, CHUNK)
    pos0 = jnp.arange(hc.shape[0]) * CHUNK

    def chunk(carry, xin):
        num, den, bnum, bden, ci = carry
        hh, tt = xin
        lg = (hh @ emb.T).astype(jnp.float32)
        lse = jax.nn.logsumexp(lg, axis=-1)
        gt = jnp.take_along_axis(lg, tt[:, None], axis=-1)[:, 0]
        ce = lse - gt
        mask = (tt != PAD).astype(jnp.float32)
        pos = pos0[ci] + jnp.arange(CHUNK)
        b = pos * nbuckets // T
        num += (ce * mask).sum()
        den += mask.sum()
        bnum += jnp.zeros((nbuckets,)).at[b].add(ce * mask)
        bden += jnp.zeros((nbuckets,)).at[b].add(mask)
        out = jnp.stack([ce, (jnp.argmax(lg, axis=-1) == tt).astype(jnp.float32), lg[:, EOS] - lse], axis=-1)
        return (num, den, bnum, bden, ci + 1), out

    (num, den, bnum, bden, _), outs = jax.lax.scan(chunk, (jnp.zeros(()), jnp.zeros(()), jnp.zeros((nbuckets,)), jnp.zeros((nbuckets,)),
                                                      jnp.zeros((), jnp.int32)), (hc, tc))
    pos = outs.reshape(-1, 3)[:T] if want_pos else None
    return num, den, bnum, bden, pos


def make_loss_fn(cfg):
    @jax.jit
    def loss_tokens(params, ids):
        """ids (T,) — loss по всем не-PAD позициям."""
        h = model_mod.forward(params, cfg, ids[None, :], chunk_size=64, grad_ckpt_policy="none",
                              remat_policy="none", emit_logits=False, return_hidden=True)
        h = h[0, :-1]
        num, den, _, _, _ = _ce_scan(h, ids[1:], params.embedding, 1, False)
        return num / jnp.maximum(den, 1), den

    @jax.jit(static_argnames="nbuckets")
    def loss_tokens_pos(params, ids, nbuckets):
        h = model_mod.forward(params, cfg, ids[None, :], chunk_size=64, grad_ckpt_policy="none",
                              remat_policy="none", emit_logits=False, return_hidden=True)
        h = h[0, :-1]
        _, _, bnum, bden, _ = _ce_scan(h, ids[1:], params.embedding, nbuckets, False)
        return bnum, bden

    @jax.jit
    def logprobs_next(params, ids):
        """(T-1,3): [nll(ids[t+1]), top1==ids[t+1], log p(eos | ids[:t+1])] для t=0..T-2."""
        h = model_mod.forward(params, cfg, ids[None, :], chunk_size=64, grad_ckpt_policy="none",
                              remat_policy="none", emit_logits=False, return_hidden=True)
        h = h[0, :-1]
        return _ce_scan(h, ids[1:], params.embedding, 1, True)[4]

    return loss_tokens, loss_tokens_pos, logprobs_next


def text_loss(loss_tokens, params, tok, text: str, max_tokens: int = 2048) -> tuple[float, int]:
    ids = [BOS] + tok.encode(text).ids[:max_tokens]
    ids = np.asarray(ids, dtype=np.int32)
    loss, n = loss_tokens(params, ids)
    return float(loss), int(n)


# --------------------------------------------------------------------------- tokenizer identity
SFT_SAMPLE = (
    "<|user|>\nКакие NFR нужно зафиксировать для шлюза LLM? Ответь кратко.<eos><|assistant|>\n"
    "<think>\nНужны latency, доступность, лимиты запросов и аудит.\n</think>\n"
    "Для шлюза LLM зафиксируй: P95 latency ≤ 2 с на префилл, доступность 99,9%, "
    "лимит 60 запросов в минуту на клиента и обязательный аудит-лог каждого вызова.<eos>"
)
CODE_SAMPLE = "def quicksort(a):\n    if len(a) <= 1:\n        return a\n    p = a[len(a)//2]\n    l = [x for x in a if x < p]\n    m = [x for x in a if x == p]\n    r = [x for x in a if x > p]\n    return quicksort(l) + m + quicksort(r)\n"
RU_SAMPLE = ("Архитектурное решение фиксирует выбор вместе с отвергнутыми альтернативами и последствиями. "
             "Спайн связывает решение с инвариантами: то, что решение обязано обеспечить, и то, чего оно "
             "должно не допустить. Проверяемое правило превращает инвариант в автоматическую проверку, "
             "которая запускается на каждом изменении конфигурации и на каждом запросе на слияние.")


def stage_tokenizer(steps: list[str]):
    from tokenizers import Tokenizer
    tok_ds = Tokenizer.from_file(TOK_DATASET)
    tok_sft = Tokenizer.from_file(TOK_SFT)
    cfg = A.load_cfg()
    loss_tokens, _, _ = make_loss_fn(cfg)
    res = {"tokenizer_dataset": TOK_DATASET, "tokenizer_sft": TOK_SFT, "samples": {}}
    va, vb = tok_ds.get_vocab(), tok_sft.get_vocab()
    res["vocab_size"] = [len(va), len(vb)]
    res["same_id_tokens"] = int(sum(1 for k in va if k in vb and va[k] == vb[k]))
    texts = {"sft_turn": SFT_SAMPLE, "code": CODE_SAMPLE, "ru_prose": RU_SAMPLE}
    for s in steps:
        p = load(s)
        res["samples"][s] = {}
        for name, txt in texts.items():
            a, na = text_loss(loss_tokens, p, tok_ds, txt)
            b, nb = text_loss(loss_tokens, p, tok_sft, txt)
            res["samples"][s][name] = {"loss_tokenizer_model": a, "n_tok_model": na,
                                       "loss_tokenizer_v4json": b, "n_tok_v4json": nb}
            log(f"{s} {name}: loss(tokenizer.model)={a:.3f} n={na} | loss(v4 tokenizer.json)={b:.3f} n={nb}")
    save("tokenizer_identity.json", res)


# --------------------------------------------------------------------------- dynamics
def stage_dynamics():
    rows = [json.loads(l) for l in open(RUN / "metrics.jsonl") if l.strip()]
    keys = sorted(rows[-1].keys())
    res = {"n_rows": len(rows), "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
           "tokens_first": rows[0].get("tokens_seen"), "tokens_last": rows[-1].get("tokens_seen"), "keys": keys}
    # точки смены дискретных полей конфига
    discrete = ["master_dtype", "grad_ckpt_policy", "mla_bwd_bf16", "ce_bf16", "phase", "seq_len", "batch", "microbatches", "kda_backend"]
    switches = []
    prev = {}
    for r in rows:
        for k in discrete:
            if k in r and k in prev and r[k] != prev[k]:
                switches.append({"step": r["step"], "field": k, "from": prev[k], "to": r[k]})
            if k in r:
                prev[k] = r[k]
    res["config_switches"] = switches
    # окна вокруг смен (loss до/после по 40 шагов)
    by_step = {r["step"]: r for r in rows}
    for sw in switches:
        st = sw["step"]
        before = [by_step[s]["loss"] for s in range(st - 40, st) if s in by_step and by_step[s].get("loss")]
        after = [by_step[s]["loss"] for s in range(st, st + 40) if s in by_step and by_step[s].get("loss")]
        sw["loss_mean_before40"] = float(np.mean(before)) if before else None
        sw["loss_mean_after40"] = float(np.mean(after)) if after else None
        sw["delta"] = (float(np.mean(after)) - float(np.mean(before))) if before and after else None
    steps = np.array([r["step"] for r in rows])
    loss = np.array([r.get("loss", np.nan) for r in rows], dtype=np.float64)
    valid = np.isfinite(loss) & (loss > 0)
    steps, loss = steps[valid], loss[valid]
    res["loss_steps_without_loss"] = int((~valid).sum())
    ema = {}
    e = None
    for s, l in zip(steps, loss):
        e = l if e is None else 0.98 * e + 0.02 * l
        ema[s] = e
    for w in (100, 300, 700):
        tail = loss[steps >= steps[-1] - w]
        res[f"loss_tail_{w}"] = {"mean": float(tail.mean()), "std": float(tail.std()), "min": float(tail.min()), "max": float(tail.max())}
    # наклон EMA за последние 300 шагов (линейная регрессия)
    ss = np.array([s for s in steps if s >= steps[-1] - 300])
    ee = np.array([ema[s] for s in ss])
    slope = float(np.polyfit(ss, ee, 1)[0]) if len(ss) > 2 else None
    res["ema_slope_per_step_last300"] = slope
    res["ema_last"] = float(ee[-1]) if len(ee) else None
    res["ema_at_minus300"] = float(ee[0]) if len(ee) else None
    res["loss_first_rows_mean"] = float(loss[:100].mean())
    # grad_norm
    for k in ("grad_norm", "step_seconds", "tokens_per_sec", "lr", "moe_aux", "qb", "mtp"):
        v = np.array([r.get(k, np.nan) for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        if len(v):
            res[k] = {"mean_last300": float(v[-300:].mean()), "max": float(v.max()), "min": float(v.min()),
                      "last": float(v[-1])}
    # Spike detection: loss jumps > 0.25 above EMA
    spikes = [{"step": int(s), "loss": float(l), "ema": float(ema[s])} for s, l in zip(steps, loss) if l - ema[s] > 0.25]
    res["loss_spikes_gt025"] = spikes[-20:]
    res["n_loss_spikes_gt025"] = len(spikes)
    save("dynamics.json", res)
    log(json.dumps({k: res[k] for k in ("n_rows", "loss_tail_100", "loss_tail_300", "ema_slope_per_step_last300", "ema_last", "n_loss_spikes_gt025")}, ensure_ascii=False))
    for sw in switches:
        log("switch", sw)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["integrity", "tokenizer", "dynamics", "holdout", "pmi", "generate", "moe", "pkl"])
    ap.add_argument("--steps", default="1665,1660,1650,1463")
    ap.add_argument("--out", default=None)
    ap.add_argument("--spec", default=None, help="для pmi: hold:923,1463,1665 | cal:923,1000,1080,1463,1665")
    ap.add_argument("--ntail", type=int, default=16)
    a = ap.parse_args()
    steps = [s for s in a.steps.split(",") if s]
    if a.stage == "dynamics":
        stage_dynamics()
    elif a.stage == "pkl":
        for s in steps:
            p = load(s)
            outp = OUT / f"ax199-base{s}.pkl"
            pickle.dump(jax.tree_util.tree_map(np.asarray, p), open(outp, "wb"))
            log("pkl saved", outp, outp.stat().st_size)
    elif a.stage == "pmi":
        stage_pmi(a.spec or "hold:923,1463,1665")
    elif a.stage == "holdout":
        stage_holdout(steps, n_tail=a.ntail, n_head=a.ntail)
    else:
        globals()[f"stage_{a.stage}"](steps)




# --------------------------------------------------------------------------- holdout (NTP loss)
STREAMS = ("D", "J", "K", "R", "S")
SEQ = 8192


def stream_files(s: str) -> list[Path]:
    return sorted(DS.glob(f"{s}/{s}-*.bin"))


def read_records(s: str, tail: int, head: int = 0) -> dict[str, np.ndarray]:
    """Записи по 8192 uint32 из последнего шарда потока: tail — последние N записей (holdout, best-effort),
    head — первые N записей первого шарда (точно in-sample)."""
    out = {}
    last = stream_files(s)[-1]
    mm = np.memmap(last, dtype=np.uint32, mode="r")
    n_rec = mm.size // SEQ
    out["tail"] = np.array(mm[-tail * SEQ:]).reshape(tail, SEQ).astype(np.int32)
    if head:
        first = stream_files(s)[0]
        m0 = np.memmap(first, dtype=np.uint32, mode="r")
        out["head"] = np.array(m0[:head * SEQ]).reshape(head, SEQ).astype(np.int32)
    return out


def stage_holdout(steps: list[str], n_tail=16, n_head=16, nbuckets=8):
    cfg = A.load_cfg()
    loss_tokens, loss_tokens_pos, _ = make_loss_fn(cfg)
    res = {"n_tail": n_tail, "n_head": n_head, "seq": SEQ, "buckets": nbuckets, "by_step": {}}
    data = {s: read_records(s, n_tail, n_head) for s in STREAMS}
    for s in STREAMS:
        for part in ("tail", "head"):
            x = data[s][part]
            res.setdefault("data", {})[f"{s}/{part}"] = {"shape": list(x.shape), "pad_frac": float((x == PAD).mean()),
                                                          "n_docs_eos": int((x == EOS).sum())}
    # разогрев JIT
    for s in steps:
        p = load(s, cfg)
        loss_tokens(p, data["D"]["tail"][0])
        per = {}
        for sname in STREAMS:
            for part in ("tail", "head"):
                x = data[sname][part]
                num = den = 0.0
                bnum = np.zeros(nbuckets)
                bden = np.zeros(nbuckets)
                for i in range(x.shape[0]):
                    l, n = loss_tokens(p, x[i])
                    num += float(l) * int(n)
                    den += int(n)
                    bn, bd = loss_tokens_pos(p, x[i], nbuckets)
                    bnum += np.asarray(bn)
                    bden += np.asarray(bd)
                per[f"{sname}/{part}"] = {"loss": num / max(den, 1), "n_tok": int(den),
                                          "pos_bucket_loss": (bnum / np.maximum(bden, 1)).round(4).tolist(),
                                          "pos_bucket_n": bden.astype(int).tolist()}
                log(f"{s} {sname}/{part}: loss={num/max(den,1):.4f} n={int(den)}")
        # агрегаты: holdout (tail) по потокам, in-sample (head), зазор
        tail_losses = {k.split('/')[0]: v["loss"] for k, v in per.items() if k.endswith("/tail")}
        head_losses = {k.split('/')[0]: v["loss"] for k, v in per.items() if k.endswith("/head")}
        per["_summary"] = {"tail_mean": float(np.mean(list(tail_losses.values()))),
                           "head_mean": float(np.mean(list(head_losses.values()))),
                           "gap_head_minus_tail": float(np.mean(list(head_losses.values())) - np.mean(list(tail_losses.values()))),
                           "tail_by_stream": tail_losses, "head_by_stream": head_losses}
        res["by_step"][s] = per
        log(f"{s} SUMMARY tail_mean={per['_summary']['tail_mean']:.4f} head_mean={per['_summary']['head_mean']:.4f} "
            f"gap={per['_summary']['gap_head_minus_tail']:+.4f}")
        save("holdout.json", res)


# --------------------------------------------------------------------------- PMI v3 (замороженный внешний eval)
def stage_pmi(spec: str, nb: int = 64):
    """spec: 'hold:923,1463,1665' или 'cal:923,1000,1080,1463,1665'. Протокол ext_eval_v3.py (val-batches):
    PMI = mean_logp(choice|BOS+prompt) - mean_logp(choice|BOS); argmax; acc/se по задачам; McNемар против base."""
    from tokenizers import Tokenizer
    from math import comb, sqrt
    mode, steps = spec.split(":")
    steps = steps.split(",")
    tok = Tokenizer.from_file(TOK_DATASET)
    cfg = A.load_cfg()
    items = json.load(open(VAL / "ext_items_v3.json"))[mode]
    L = 192
    res = {"mode": mode, "n_items": len(items), "spec": spec, "protocol": "ext_eval_v3 (PMI, L=192, BOS=1, PAD=0, chunk 32)", "by_step": {}}

    @jax.jit
    def logp_batch(params, ids):
        h = model_mod.forward(params, cfg, ids, chunk_size=32, grad_ckpt_policy="none", remat_policy="none",
                              emit_logits=False, return_hidden=True)[0]
        lg = (h @ params.embedding.T).astype(jnp.float32)
        lp = jax.nn.log_softmax(lg, axis=-1)
        return lp  # (B, L-1): lp[b, t] = logp(ids[t+1] | ids[:t+1])

    def pack(prompt_ids, choice_ids):
        seq = [BOS] + list(prompt_ids) + list(choice_ids)
        ids = np.full((L,), PAD, dtype=np.int32)
        ids[:len(seq)] = seq[:L - 1]
        return ids, len(prompt_ids), list(choice_ids)

    def mean_logp_batch(p, packs):
        out = []
        for i in range(0, len(packs), nb):
            lp = np.asarray(logp_batch(p, jnp.asarray(np.stack([x[0] for x in packs[i:i + nb]]))))
            for j, (_, start, c) in enumerate(packs[i:i + nb]):
                out.append(float(lp[j, start:start + len(c)].mean()))  # logp ids[t+1] для t=start..start+len(c)-1
        return out

    def acc(v):
        return sum(v) / len(v)

    def se(v):
        a = acc(v)
        return sqrt(max(a * (1 - a), 1e-9) / len(v))

    def mcnemar(a, b):
        n01 = sum(1 for x, y in zip(a, b) if x and not y)
        n10 = sum(1 for x, y in zip(a, b) if y and not x)
        k = n01 + n10
        if k == 0:
            return 1.0, 0, 0
        return min(1.0, 2 * sum(comb(k, i) for i in range(0, min(n01, n10) + 1)) / 2 ** k), n01, n10

    vecs = {}
    for s in steps:
        p = load(s, cfg)
        t0 = time.time()
        logp_batch(p, jnp.asarray(np.zeros((nb, L), dtype=np.int32)))  # прогрев JIT
        vocab = sorted({c for x in items for c in x["choices"]})
        priors = dict(zip(vocab, mean_logp_batch(p, [pack([], tok.encode(c).ids) for c in vocab])))
        vec, rows, margins, pos_hist = [], [], [], [0, 0, 0, 0]
        packs, meta = [], []
        for x in items:
            pids = tok.encode(x["prompt"]).ids
            for c in x["choices"]:
                packs.append(pack(pids, tok.encode(c).ids))
                meta.append((x, c))
        raws_all = mean_logp_batch(p, packs)
        k = 0
        for x in items:
            raws, pmis = [], []
            for c in x["choices"]:
                r = raws_all[k]
                k += 1
                raws.append(r)
                pmis.append(r - priors[c])
            i = int(np.argmax(pmis))
            vec.append(int(i == x["gold"]))
            pos_hist[i] += 1
            ss = sorted(pmis, reverse=True)
            margins.append(ss[0] - ss[1])
            rows.append({"id": len(rows), "task": x["task"], "part": x["part"], "pred": i, "gold": x["gold"], "ok": bool(i == x["gold"]),
                         "pmi": [round(float(v), 3) for v in pmis]})
        vecs[s] = vec
        by_task, by_part = {}, {}
        for task in sorted({x["task"] for x in items}):
            idx = [k for k, x in enumerate(items) if x["task"] == task]
            v = [vec[k] for k in idx]
            by_task[task] = {"acc": round(acc(v), 4), "se": round(se(v), 4), "n": len(v)}
        for part in sorted({(x["task"], x["part"]) for x in items}):
            idx = [k for k, x in enumerate(items) if (x["task"], x["part"]) == part]
            by_part["/".join(part)] = {"acc": round(acc([vec[k] for k in idx]), 4), "n": len(idx)}
        res["by_step"][s] = {"acc": round(acc(vec), 4), "se": round(se(vec), 4), "by_task": by_task, "by_part": by_part,
                             "mean_margin": round(float(np.mean(margins)), 4), "pos_hist": pos_hist, "wall_s": round(time.time() - t0, 1)}
        json.dump({"res": res, "rows": rows}, open(OUT / f"pmi_{mode}_rows_{s}.json", "w"), ensure_ascii=False)
        log(f"{s}: acc={res['by_step'][s]['acc']}±{res['by_step'][s]['se']} by_task={by_task} wall={res['by_step'][s]['wall_s']}s")
    base = steps[0]
    res["pairs_vs_base"] = {}
    for s in steps[1:]:
        pval, n01, n10 = mcnemar(vecs[base], vecs[s])
        res["pairs_vs_base"][s] = {"delta_acc": round(res["by_step"][s]["acc"] - res["by_step"][base]["acc"], 4),
                                   "mcnemar_p": round(pval, 4), "base_only_right": n01, "cand_only_right": n10,
                                   "by_task_delta": {t: round(res["by_step"][s]["by_task"][t]["acc"] - res["by_step"][base]["by_task"][t]["acc"], 4)
                                                     for t in res["by_step"][base]["by_task"]}}
        log(f"{base}->{s}: {res['pairs_vs_base'][s]}")
    save(f"pmi_{mode}.json", res)




# --------------------------------------------------------------------------- generation sanity + EOS-boundary
PROMPTS = {
    "ru_nfr": "Нефункциональные требования к шлюзу LLM: ",
    "ru_adr": "## Контекст\n\nШлюз LLM принимает запросы от приложений банка и должен ограничивать ",
    "ru_prose": "Москва — город, где ",
    "en_prose": "The quick brown fox jumps over the lazy dog. The dog ",
    "en_tech": "In a transformer architecture, the attention mechanism allows the model to ",
    "py_sort": "def merge_sort(arr):\n    ",
    "py_http": "import httpx\n\ndef fetch(url: str) -> dict:\n    \"\"\"GET url и вернуть JSON.\"\"\"\n",
    "sql": "SELECT department, COUNT(*) AS n\nFROM employees\nWHERE hired_at >= '2020-01-01'\nGROUP BY ",
    "json": '{"component": "llm-gateway", "nfr": {"latency_p95_ms": 2000, "availability": "99.9%", "limits": ',
    "yaml": "version: \"3.1\"\nrules:\n  - id: RQ-001\n    severity: high\n    pattern: ",
    "dlg": "<|user|>\nКакие NFR нужно зафиксировать для шлюза LLM?<eos><|assistant|>\n<think>\n",
    "dlg_nothink": "<|user|>\nЧто такое ADR?<eos><|assistant|>\n<think>\n\n</think>\nADR — ",
}


def _gen_metrics(ids: list[int]) -> dict:
    n = len(ids)
    d1 = len(set(ids)) / max(n, 1)
    bg = [tuple(ids[i:i + 2]) for i in range(n - 1)]
    d2 = len(set(bg)) / max(len(bg), 1)
    # самый длинный повторяющийся цикл (период 1..40): доля хвоста, покрытая периодом
    best = 0.0
    for p in range(1, min(40, n // 2) + 1):
        tail = ids[-min(n, 60):]
        k = sum(1 for i in range(p, len(tail)) if tail[i] == tail[i - p]) / max(len(tail) - p, 1)
        if k > 0.9:
            best = max(best, k * len(tail) / n)
    return {"n": n, "distinct1": round(d1, 3), "distinct2": round(d2, 3), "loop_frac": round(best, 2)}


def stage_generate(steps: list[str], max_new: int = 120):
    from tokenizers import Tokenizer
    from net import infer
    tok = Tokenizer.from_file(TOK_DATASET)
    cfg = A.load_cfg()
    _, _, logprobs_next = make_loss_fn(cfg)
    res = {"max_new": max_new, "by_step": {}}
    for s in steps:
        p = load(s, cfg)
        out = {}
        for name, text in PROMPTS.items():
            pids = [BOS] + tok.encode(text).ids
            rec = {"prompt_tokens": len(pids)}
            for mode, temp in (("greedy", 0.0), ("sample08", 0.8)):
                try:
                    gen = list(np.asarray(infer.generate_fast(p, cfg, pids, max_new, temp, seed=7, chunk_size=64,
                                                              compile_cache_dir=str(HERE / ".jax_cache"))).tolist())
                    txt = tok.decode(gen)
                    eos = EOS in gen
                    m = _gen_metrics(gen)
                    lp = np.asarray(logprobs_next(p, np.asarray(pids + gen, dtype=np.int32)))[-len(gen):]
                    rec[mode] = {"text": txt, "eos_emitted": bool(eos), "mean_logp": round(float(lp[:, 0].mean()), 3),
                                 "teacher_forced_acc": round(float(lp[:, 1].mean()), 3), **m}
                except Exception as e:  # noqa: BLE001
                    rec[mode] = {"error": repr(e)[:300]}
            out[name] = rec
            g = rec.get("greedy", {})
            log(f"{s} {name}: greedy n={g.get('n')} eos={g.get('eos_emitted')} d2={g.get('distinct2')} loop={g.get('loop_frac')} "
                f"acc={g.get('teacher_forced_acc')} | {g.get('text', '')[:110]!r}")
        res["by_step"][s] = out
        save("generate.json", res)
    # --- EOS на границе документов: P(eos | позиция истинного EOS) против P(eos) внутри документа
    res["eos_boundary"] = {}
    for s in steps:
        p = load(s, cfg)
        per = {}
        for sname in STREAMS:
            recs = read_records(sname, tail=2)["tail"]
            at_eos, inside = [], []
            for r in recs:
                lp = np.asarray(logprobs_next(p, r))
                tgt = r[1:]
                eos_pos = tgt == EOS
                valid = tgt != PAD
                at_eos.extend(lp[eos_pos, 2].tolist())
                inside.extend(lp[valid & ~eos_pos, 2].tolist())
            a = np.exp(np.asarray(at_eos))
            b = np.exp(np.asarray(inside))
            # разделимость: доля EOS-позиций с P(eos) выше медианы внутренних позиций
            per[sname] = {"n_eos": int(len(a)), "mean_p_eos_at_boundary": round(float(a.mean()), 4),
                          "median_p_eos_at_boundary": round(float(np.median(a)), 4),
                          "mean_p_eos_inside": round(float(b.mean()), 5), "p90_p_eos_inside": round(float(np.percentile(b, 90)), 5),
                          "sep_auc_proxy": round(float((a[:, None] > np.median(b)).mean()), 4)}
            log(f"{s} EOS-boundary {sname}: {per[sname]}")
        res["eos_boundary"][s] = per
    save("generate.json", res)


# --------------------------------------------------------------------------- MoE expert load
def stage_moe(steps: list[str], n_windows: int = 2):
    """Нагрузка маршрутизируемых экспертов (top-1 из 64) по MoE-слоям: перехват moe.apply + jax.debug.callback
    (в отличие от прошлой пробы не сохраняет трассировщики и не падает внутри lax.scan)."""
    cfg = A.load_cfg()
    n_exp = cfg.moe_num_routed
    k = cfg.moe_top_k
    res = {"n_experts": n_exp, "top_k": k, "n_windows": n_windows, "by_step": {}}
    orig_apply = moe_mod.apply
    state = {"hist": [], "cur": None}

    def cb(topk):
        if state["cur"] is None:
            return
        t = np.asarray(topk).reshape(-1, k)
        h = np.bincount(t[:, 0], minlength=n_exp)
        state["cur"].append(h)

    def wrapped(params, cfg_, x, want_qb=False):
        jax.debug.callback(cb, moe_mod.routing_indices(params, cfg_, x), ordered=True)
        return orig_apply(params, cfg_, x, want_qb)

    moe_mod.apply = wrapped
    try:
        fwd = jax.jit(lambda params, ids: model_mod.forward(params, cfg, ids[None, :], chunk_size=64, grad_ckpt_policy="none",
                                                             remat_policy="none", emit_logits=False, return_hidden=True))
        for s in steps:
            p = load(s, cfg)
            windows = {sname: read_records(sname, tail=n_windows)["tail"] for sname in STREAMS}
            state["cur"] = []
            fwd(p, windows["D"][0])  # прогрев (колбэк игнорирует)
            per_layer_acc = None
            per_stream = {}
            for sname, w in windows.items():
                hists = []
                for i in range(w.shape[0]):
                    state["cur"] = []
                    fwd(p, w[i])
                    hists.append(np.stack(state["cur"]))  # (n_moe_layers, n_exp)
                h = np.stack(hists).sum(0)  # (n_moe_layers, n_exp)
                per_stream[sname] = h
                per_layer_acc = h if per_layer_acc is None else per_layer_acc + h
            layers = []
            for li in range(per_layer_acc.shape[0]):
                tot = per_layer_acc[li].sum()
                frac = per_layer_acc[li] / tot
                ps = frac[frac > 0]
                ent = float(-(ps * np.log(ps)).sum())
                layers.append({"layer_moe_idx": li, "tokens": int(tot), "dead_experts": int((per_layer_acc[li] == 0).sum()),
                               "top1_share": round(float(frac.max()), 4), "top4_share": round(float(np.sort(frac)[-4:].sum()), 4),
                               "entropy": round(ent, 3), "entropy_norm": round(ent / np.log(n_exp), 3),
                               "experts_covering_80pct": int(np.searchsorted(np.cumsum(np.sort(frac)[::-1]), 0.8) + 1),
                               "by_stream_top1_share": {sn: round(float(per_stream[sn][li].max() / per_stream[sn][li].sum()), 4) for sn in STREAMS}})
            res["by_step"][s] = {"n_moe_layers": per_layer_acc.shape[0], "layers": layers,
                                 "dead_experts_total": int(sum(l["dead_experts"] for l in layers)),
                                 "mean_entropy_norm": round(float(np.mean([l["entropy_norm"] for l in layers])), 3),
                                 "hist": per_layer_acc.astype(int).tolist()}
            log(f"{s}: moe_layers={per_layer_acc.shape[0]} dead={res['by_step'][s]['dead_experts_total']} "
                f"entropy_norm={res['by_step'][s]['mean_entropy_norm']} top1 per layer={[l['top1_share'] for l in layers]}")
            save("moe.json", res)
    finally:
        moe_mod.apply = orig_apply


if __name__ == "__main__":
    main()
