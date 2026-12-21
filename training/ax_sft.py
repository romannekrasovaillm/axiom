#!/usr/bin/env python3
"""SFT Axiom-чекпойнта Spark (arch195m, vocab 48k) на чистом sim-наборе + eval на carve-out.

Зачем: взять последний претрейн-чекпойнт Spark и на нём провести то же переобучение,
что и для 32M (data = clean A, think-mix 0.5, 2 эпохи, lr 3e-4), затем сравнить с 32M и правилами.

  python3 training/ax_sft.py --ckpt <spark ckpt dir> --eval-only
  python3 training/ax_sft.py --ckpt <dir> --epochs 2 --lr 3e-4 --seed 1337 --out training/runs/ax199-...

Требует GPU-JAX (`pip install "jax[cuda12]==0.11.2"` в venv-axiom-0112cpu-py312) и ~/axiom.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AXIOM = Path(os.environ.get("AXIOM_DIR", "/home/roman/axiom"))
sys.path.insert(0, str(AXIOM))
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))

# ADR-022: датасет претрейна domain-48k токенизирован этим файлом (вариант B, sha 03277bf1…); v4-json (91bc1f07…) даёт
# на чекпойнтах arch195m лосс ≈ ln V (чужие id). Старые pkl, обученные с v4-json, оценивать через ax_tok_wrap.py eval v4.
TOKENIZER = "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
BOS, EOS, PAD = 1, 2, 0
MAX_SEQ = 640           # Axiom 48k BPE: p95=322, max=580 (измерено)
CE_CHUNK = 256
THINK_MIX = 0.5  # доля строк с <think>; --think-mix переопределяет (ADR-019, обновление 15.12: 0 → без аттрактора <think>)
TARGET_STOP = "\n\n"
PROMPT_TMPL = "### User\n{p}\n### Assistant\n"


def load_cfg():
    from net.config import load_config
    cfg = load_config(str(AXIOM / "net/config-arch195m.json"))
    return dataclasses.replace(cfg, grad_ckpt_policy="per_layer")


def _nm(p):
    for a in ("name", "key", "idx"):
        if hasattr(p, a):
            return getattr(p, a)
    return str(p)


def load_params(ckpt_dir: str | Path, cfg):
    """orbax OCDBT-чекпойнт (fp32 master) → ModelParams, с шардингом на текущее устройство."""
    import jax
    import orbax.checkpoint as ocp
    from orbax.checkpoint import type_handlers as th
    from net import model

    params_dir = str(Path(ckpt_dir) / "params")
    cp = ocp.PyTreeCheckpointer()
    md = cp.metadata(params_dir)
    sh = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    ra = jax.tree_util.tree_map(lambda m: th.ArrayRestoreArgs(sharding=sh), md.item_metadata.tree)
    t = cp.restore(params_dir, args=ocp.args.PyTreeRestore(item=None, restore_args=ra))
    structure = model.init_params(jax.random.PRNGKey(0), cfg)
    sp = [(tuple(_nm(x) for x in p), v) for p, v in jax.tree_util.tree_flatten_with_path(structure)[0]]
    rp = {tuple(_nm(x) for x in p): v for p, v in jax.tree_util.tree_flatten_with_path(t)[0]}
    miss = [k for k, _ in sp if k not in rp]
    if miss:
        raise RuntimeError(f"leaf paths not found in checkpoint: {miss[:5]}")
    bad = [(k, v.shape, rp[k].shape) for k, v in sp if v.shape != rp[k].shape]
    if bad:
        raise RuntimeError(f"shape mismatch: {bad[:3]}")
    _, tds = jax.tree_util.tree_flatten(structure)
    return jax.tree_util.tree_unflatten(tds, [rp[k] for k, _ in sp])


def _tree_all_finite(tree):
    """True, если все листья дерева конечны (пустое дерево — True)."""
    import jax
    import jax.numpy as jnp
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(True)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in leaves]))


def guarded_apply(opt, p, s, g, l):
    """Один шаг оптимизатора под NaN-защитой — контракт `opt.update` / `apply_updates`.

    Фон (abstain-s31337-t5c, 15.12): loss 0.0092 → nan на шаге ~3480 (LR ~6e-6 косинуса, clip 1.0),
    после NaN веса испорчены и eval 0/131. nonfinite = NOT (isfinite(l) AND все листья g конечны):
    одной проверки loss мало — переполнение в backward даёт КОНЕЧНЫЙ loss и NaN-градиент.
    Если шаг негодный, не меняем НИ параметры, НИ состояние оптимизатора: `opt.update` успевает
    записать NaN в моменты AdamW (mu/nu), после чего NaN идут все следующие шаги и обнуление
    updates уже не спасает. Поэтому s2 маскируется обратно к s.
    Возвращает (p_new, s_new, skipped): skipped — булев скаляр (счётчик ведётся под jit).
    """
    import jax
    import jax.numpy as jnp
    import optax
    u, s2 = opt.update(g, s, p)
    ok = jnp.logical_and(jnp.isfinite(l), _tree_all_finite(g))
    p_new = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), optax.apply_updates(p, u), p)
    s_new = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), s2, s)
    return p_new, s_new, jnp.logical_not(ok)


def _peak_mem_gb():
    """Пиковая память устройства в ГиБ; None, если API недоступен (CPU / другой jax)."""
    try:
        import jax
        st = None
        if hasattr(jax, "device_memory_info"):
            info = jax.device_memory_info()
            st = info if isinstance(info, dict) else None
        if st is None:
            dev = jax.local_devices()[0]
            st = dev.memory_stats() if hasattr(dev, "memory_stats") else None
        if not isinstance(st, dict) or st.get("peak_bytes_in_use") is None:
            return None
        return round(float(st["peak_bytes_in_use"]) / 2 ** 30, 2)
    except Exception:
        return None


class TokWrap:
    """Обёртка HF-токенизатора под интерфейс, который ждёт net.data."""
    bos_id, eos_id, pad_id = 1, 2, 0

    def __init__(self, hf):
        self.hf = hf

    def encode(self, text: str):
        return self.hf.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.hf.decode(list(ids), skip_special_tokens=False)


def tok_load():
    from tokenizers import Tokenizer
    return TokWrap(Tokenizer.from_file(TOKENIZER))


DATA_DIR = ROOT / "training/data"
sys.path.insert(0, str(ROOT / "training"))
import data_manifest_guard as DMG  # noqa: E402  (stdlib-only: fail-fast сверка манифестов, finding-43)
READ_FINGERPRINTS = DMG.READ_FINGERPRINTS


def read_rows(extra=(), verify: bool = True, base=None):
    """Обёртка над data_manifest_guard.read_rows (тот же контракт; см. docstring модуля)."""
    rows = DMG.read_rows(extra, verify=verify, base=base)
    globals()["READ_FINGERPRINTS"] = DMG.READ_FINGERPRINTS
    return rows


def answer_text(row):
    # пустой thought → строка без <think> (для синтетических позитивов-близнецов abstain-набора; базовый набор мыслей не меняет)
    use_thought = bool(row.get("thought")) and (int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % 1000) < THINK_MIX * 1000
    return (f"<think>{row['thought']}</think>\n" if use_thought else "") + row["target"]


def encode(tok, row):
    """Родной формат Axiom: <|user|>…<eos><|assistant|>…<eos>+BOS; маска — только ассистент."""
    import jax.numpy as jnp
    from net.data import message_token_mask, pack_sequence_masked
    msgs = [{"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": answer_text(row)}]
    ids, mask = message_token_mask(tok, msgs, eos_id=EOS)
    x, lab, mk = pack_sequence_masked(ids, mask, MAX_SEQ, pad_id=PAD, bos_id=BOS, eos_id=EOS)
    return x, lab, mk


PRETRAIN_FRAC = 0.0          # доля примеров батча из претрейн-потоков (small-llm-posttrain: ~0.4 против забывания)
_PRETRAIN_POOL = []         # окна токенов претрейна (ids), заполняется один раз
PRETRAIN_USED = 0


def pretrain_pool(n_head_per_stream: int = 120, seed: int = 0):
    """Пул окон претрейна из ГОЛОВ потоков (J,S,D,K,R): хвосты заняты под holdout-метрику (stream_loss).

    Токены берутся как есть (без decode/encode): окно = срез длины MAX_SEQ-2 случайной позиции окна 8192.
    """
    global _PRETRAIN_POOL
    if _PRETRAIN_POOL:
        return _PRETRAIN_POOL
    import ax_deep_test as T
    import numpy as np
    rng = random.Random(seed)
    for sname in T.STREAMS:
        head = T.read_records(sname, 1, n_head_per_stream)["head"]  # tail=0 ломает reshape в read_records; 1 окно не используется
        for w in np.asarray(head):
            L = len(w) - (MAX_SEQ - 2) + 1
            for _ in range(6):                       # 6 случайных срезов из каждого окна 8192
                st = rng.randrange(max(L, 1))
                _PRETRAIN_POOL.append([int(t) for t in w[st:st + MAX_SEQ - 2]])
    return _PRETRAIN_POOL


def pretrain_example(rng):
    """Пример претрейна: loss на всех реальных токенах окна (искусственные EOS/pad не обучаются)."""
    global PRETRAIN_USED
    from net.data import pack_sequence_masked
    pool = pretrain_pool()
    ids = pool[rng.randrange(len(pool))]
    PRETRAIN_USED += 1
    return pack_sequence_masked(ids, [1] * len(ids), MAX_SEQ, pad_id=PAD, bos_id=BOS, eos_id=EOS)


def make_batch(tok, rows, bs, rng):
    idx = rng.sample(range(len(rows)), min(bs, len(rows)))
    ex = [encode(tok, rows[i]) for i in idx]
    if PRETRAIN_FRAC > 0:
        ex = [pretrain_example(rng) if rng.random() < PRETRAIN_FRAC else e for e in ex]
    # NaN-защита 1 (15.12, abstain-s31337: loss 0.009→nan на шаге ~3450): строка без токенов-целей после обрезки MAX_SEQ
    # даёт 0/0 в masked CE. Такие примеры в батч не берём (если не осталось ни одного — шаг пропустит защита 2).
    kept = [e for e in ex if float(e[2].sum()) > 0]
    if kept:
        ex = kept
    x = np.stack([np.asarray(a, np.int32) for a, _, _ in ex])
    lab = np.stack([np.asarray(b, np.int32) for _, b, _ in ex])
    mk = np.stack([np.asarray(c, np.float32) for _, _, c in ex])
    return x, lab, mk


def train(params, tok, cfg, rows, lr, seed, epochs, bs, log=print, schedule="const", warmup_frac=0.03):
    import jax
    import jax.numpy as jnp
    import optax
    from net import model as M
    from net.data import masked_chunked_cross_entropy

    def loss_fn(p, x, lab, mk):
        h = M.forward(p, cfg, x, chunk_size=CE_CHUNK, grad_ckpt_policy=cfg.grad_ckpt_policy,
                      remat_policy="none", emit_logits=False, return_hidden=True)
        return masked_chunked_cross_entropy(h, lab, mk, p.embedding, CE_CHUNK)

    # Расписание LR (ADR-019, обновление 15.12): const = снимок на пиковой LR (лотерея сидов/базы: abstain 0/0/13, r9 15/0);
    # cosine = warmup 3 % + косинус к 1 % пика — стандартный способ получить устойчивый итог.
    total = epochs * ((len(rows) + bs - 1) // bs)
    if schedule == "cosine":
        lr_or_sched = optax.warmup_cosine_decay_schedule(init_value=0.0, peak_value=lr, warmup_steps=max(1, int(warmup_frac * total)),
                                                          decay_steps=total, end_value=lr * 0.01)
    else:
        lr_or_sched = lr
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(lr_or_sched, b1=0.9, b2=0.95, weight_decay=0.01))

    @jax.jit
    def step(p, s, x, lab, mk):
        l, g = jax.value_and_grad(loss_fn)(p, x, lab, mk)
        # NaN-защита 2: non-finite loss ИЛИ non-finite градиент → шаг пропущен (p и state без изменений)
        p2, s2, skipped = guarded_apply(opt, p, s, g, l)
        return p2, s2, l, skipped

    state = opt.init(params)
    rng = random.Random(seed)
    t0 = time.time(); nstep = 0; n_skipped = 0
    # Атрибуция шага (gb10-jax-step-attribution): AX_SFT_PHASE_TIMERS=1 → в логе data/gpu секунды на окно из 20 шагов
    timers = os.environ.get("AX_SFT_PHASE_TIMERS", "0") == "1"
    acc_data = acc_gpu = 0.0; first_step = True
    for ep in range(epochs):
        rng.shuffle(rows)
        for b in range(0, len(rows), bs):
            chunk = rows[b:b + bs]
            td = time.time()
            x, lab, mk = make_batch(tok, chunk, bs, random.Random(seed * 10 + ep * 1000 + b))
            acc_data += time.time() - td
            tg = time.time()
            params, state, loss, skipped = step(params, state, jnp.asarray(x), jnp.asarray(lab), jnp.asarray(mk))
            if timers:
                float(loss); float(skipped)                   # синхронизация: время шага без буферизации очереди
                acc_gpu += time.time() - tg
            nstep += 1
            if timers and first_step:
                log(f"step 1 (вкл. компиляцию XLA) {acc_gpu:.1f}s")
                first_step = False
            if bool(skipped):
                n_skipped += 1
                log(f"step {nstep} ep {ep+1} loss {float(loss)} NON-FINITE loss/grad — шаг пропущен "
                    f"(параметры и состояние оптимизатора не менялись)")
            if nstep % 20 == 0 or nstep == 1:
                pm = _peak_mem_gb()
                log(f"step {nstep} ep {ep+1} loss {float(loss):.4f} elapsed {time.time()-t0:.0f}s"
                    + (f" peak_mem {pm:.2f}GiB" if pm is not None else "")
                    + (f" | окно 20 шагов: data {acc_data:.2f}s gpu {acc_gpu:.2f}s ({acc_gpu/20:.2f} s/шаг)" if timers else ""))
                acc_data = acc_gpu = 0.0
    return params, {"steps": nstep, "loss_last": float(loss), "duration_s": round(time.time() - t0, 1), "steps_skipped_nonfinite": n_skipped}


def eval_carveout(params, tok, cfg, log=print):
    """carve-out (131 non-dns): greedy generate -> sim.verify (тот же verifier, что у 32M)."""
    import jax
    from net import infer
    import sim as S

    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    cv = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    rows = [r for r in cv if r["role"] != "decide_next_step"]
    out, n_ok = [], 0
    for i, r in enumerate(rows):
        pids = tok.encode("<|user|>") + tok.encode(r["prompt"]) + [EOS] + tok.encode("<|assistant|>")
        gen = infer.generate_fast(params, cfg, [BOS] + pids, max_new_tokens=320, temperature=0.0, seed=0,
                                  chunk_size=CE_CHUNK, compile_cache_dir=str(ROOT / "training/.jax_cache"))
        raw = tok.decode(gen)[:400]
        ans = raw.split("</think>", 1)[1].lstrip() if "</think>" in raw else raw  # как training/sft.py: think не входит в ответ
        v = S.verify(r["task"], ans, grammar, None)
        out.append({"id": r["id"], "role": r["role"], "ok": bool(v["ok"]), "raw": raw[:1000]})
        n_ok += int(v["ok"])
        if i % 20 == 0:
            log(f"eval {i}/{len(rows)} ok={n_ok}")
    by = {}
    for r in out:
        s = by.setdefault(r["role"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
    return {"n": len(out), "acc": round(n_ok / max(1, len(out)), 4), "by_role": {k: f"{v[0]}/{v[1]}" for k, v in by.items()}, "rows": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="orbax OCDBT-чекпойнт (или задайте --init-pkl)")
    ap.add_argument("--init-pkl", default="", help="продолжить SFT с .pkl (например, кандидата), без orbax-чекпойнта")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-schedule", choices=("const", "cosine"), default="const", help="cosine = warmup 3 % + косинус к 1 % пика")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="training/runs/ax199-sft")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-before", action="store_true")
    ap.add_argument("--think-mix", type=float, default=0.5, help="доля обучающих строк с <think> (0 — без think вообще)")
    ap.add_argument("--pretrain-frac", type=float, default=0.0,
                    help="доля примеров батча из голов претрейн-потоков J,S,D,K,R (small-llm-posttrain: ~0.4 против забывания; "
                         "holdout-метрика stream_loss считается на хвостах и не contaminated)")
    ap.add_argument("--extra-data", default="", help="доп. файлы training/data (через запятую), напр. abstain_train_clean.jsonl")
    ap.add_argument("--base-data", default="sft_train_clean.jsonl,aug1_clean.jsonl,aug2_clean.jsonl",
                    help="базовые clean-файлы (через запятую); пустая строка — только extra")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    import jax
    log(f"devices: {jax.devices()}")
    cfg = load_cfg(); tok = tok_load()
    if not a.ckpt and not a.init_pkl:
        ap.error("нужен --ckpt или --init-pkl")
    t0 = time.time()
    if a.init_pkl:
        with open(a.init_pkl, "rb") as f:
            params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))
        log(f"loaded init-pkl {a.init_pkl} in {time.time()-t0:.1f}s")
    else:
        params = load_params(a.ckpt, cfg); log(f"loaded params in {time.time()-t0:.1f}s")

    extra = tuple(x.strip() for x in a.extra_data.split(",") if x.strip())
    base_data = tuple(x.strip() for x in a.base_data.split(",") if x.strip())
    global THINK_MIX
    THINK_MIX = a.think_mix
    global PRETRAIN_FRAC
    PRETRAIN_FRAC = max(0.0, min(0.9, a.pretrain_frac))
    res = {"ckpt": a.ckpt, "init_pkl": a.init_pkl or None, "epochs": a.epochs, "lr": a.lr, "seed": a.seed, "bs": a.bs, "max_seq": MAX_SEQ, "base_data": list(base_data), "extra_data": list(extra), "think_mix": a.think_mix, "lr_schedule": a.lr_schedule, "warmup_frac": a.warmup_frac, "pretrain_frac": PRETRAIN_FRAC, "pretrain_examples_used": PRETRAIN_USED}
    if a.skip_before:
        res["eval_before"] = "skipped (см. ax199-ckpt1400-zeroshot.json: 0/131)"
    else:
        t0 = time.time(); ev0 = eval_carveout(params, tok, cfg, log); res["eval_before"] = ev0
        log(f"eval_before {ev0['acc']} {ev0['by_role']} in {time.time()-t0:.0f}s")
    if not a.eval_only:
        rows = read_rows(extra, base=base_data); log(f"n_train {len(rows)} (base_data={list(base_data)}, extra_data={list(extra)})")
        res["data_files"] = dict(READ_FINGERPRINTS)
        res["n_train"] = len(rows)
        res["n_null_target"] = sum(1 for r in rows if r["target"].strip() == "null")
        params, tr = train(params, tok, cfg, rows, a.lr, a.seed, a.epochs, a.bs, log, a.lr_schedule, a.warmup_frac)
        res["train"] = tr
        ev1 = eval_carveout(params, tok, cfg, log); res["eval_after"] = ev1
        log(f"eval_after {ev1['acc']} {ev1['by_role']}")
        out = Path(a.out + ".pkl")
        with open(out, "wb") as f:
            pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
        log(f"saved {out}")
        # Манифест артефакта (finding-44 / component-model.md:58-63): артефакт без манифеста не существует.
        try:
            import artifact_manifest as AM
            mp, man = AM.write_artifact_manifest(
                out, res, tokenizer_path=TOKENIZER, config_path=str(AXIOM / "net/config-arch195m.json"),
                data_dir=DATA_DIR, extra=extra, created_at=res.get("created_at"))
            res["artifact_manifest"] = str(mp)
            res["weights_sha256"] = man["weights_sha256"]
            log(f"wrote manifest {mp} weights_sha256={man['weights_sha256'][:12]}…")
        except Exception as e:  # noqa: BLE001
            res["artifact_manifest_error"] = str(e)
            log(f"WARNING: манифест артефакта не записан: {e}")
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(f"wrote {a.out}.json")


if __name__ == "__main__":
    main()
