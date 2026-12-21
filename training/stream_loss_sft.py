#!/usr/bin/env python3
"""Loss SFT-моделей на holdout-потоках претрейна (J,S,D,K,R) — сколько общего LM-навыка потеряли стадии.

Библиотечный вопрос (small-llm-posttrain / sparse-token-forgetting): забывание r2 в abstain-стадиях — это
сдвиг к SFT-распределению? Меряем NTP-loss на хвостах потоков (те же окна, что ax_deep_test stage_holdout)
для базы (orbax ckpt) и SFT-pkl. GPU/GB10: правый паддинг не нужен (окна фиксированной длины 8192).

  XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 python stream_loss_sft.py --base ~/gb10-shared/checkpoints/.../step-00001463 \
      --pkl tune1463:runs/deep1665-tune1463-tokDS.pkl --pkl soup3:runs/deep1665-soup3-1463-tokDS.pkl --n-tail 6
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import ax_deep_test as T  # noqa: E402
A = T.A


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/roman/gb10-shared/checkpoints/pretrain-199m-domain-48k-j2/step-00001463")
    ap.add_argument("--pkl", action="append", default=[], help="name:path.pkl")
    ap.add_argument("--n-tail", type=int, default=6)
    ap.add_argument("--out", default="results/deep1665/stream_loss_sft.json")
    ap.add_argument("--probe-file", default="/home/roman/gb10-shared/jev-slm-sync/training/data/sft_carveout.jsonl",
                    help="пробы (finetune-gates): teacher-forced NTP-loss таргетов строк роутера (prompt+target), 0 — выкл")
    ap.add_argument("--probe-n", type=int, default=40)
    a = ap.parse_args()
    import jax
    cfg = A.load_cfg()
    loss_tokens, _, _ = T.make_loss_fn(cfg)
    probe_ids = []
    if a.probe_file and Path(a.probe_file).exists():
        from tokenizers import Tokenizer
        tokp = Tokenizer.from_file(T.TOK_DATASET)
        import ax_sft as S
        for i, line in enumerate(open(a.probe_file, encoding="utf-8")):
            if i >= a.probe_n:
                break
            r = json.loads(line)
            text = "<|user|>" + r["prompt"] + "<|eos|><|assistant|><think>\n\n</think>\n\n"
            head = tokp.encode(text).ids
            tail = tokp.encode(r["target"]).ids + [S.EOS]
            ids = head + tail
            if 4 < len(ids) < T.SEQ:
                probe_ids.append(([S.BOS] + ids, 1 + len(head)))   # (последовательность, индекс начала таргета)
    data = {s: T.read_records(s, a.n_tail, 0)["tail"] for s in T.STREAMS}
    models = {"base1463": A.load_params(a.base, cfg)}
    for spec in a.pkl:
        name, path = spec.split(":", 1)
        with open(path, "rb") as f:
            models[name] = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))
    out = {"n_tail": a.n_tail, "seq": T.SEQ, "streams": list(T.STREAMS), "by_model": {}}
    first = True
    for name, p in models.items():
        t0 = time.time()
        per = {}
        for sname in T.STREAMS:
            num = den = 0.0
            for i in range(data[sname].shape[0]):
                l, n = loss_tokens(p, data[sname][i])
                num += float(l) * int(n); den += int(n)
            per[sname] = round(num / max(den, 1), 4)
            print(f"{name:10s} {sname}: loss={per[sname]:.4f}", flush=True)
        per["_mean"] = round(float(np.mean([per[s] for s in T.STREAMS])), 4)
        if probe_ids:
            from net import model as MM
            import jax.numpy as jnp
            num_all = num_tgt = 0.0; den_all = den_tgt = 0
            for ids, t0i in probe_ids:                   # пробы (finetune-gates): loss на всех токенах и только на таргете
                x = np.array(ids + [S.PAD] * (T.SEQ - len(ids)), dtype=np.int32)   # правый PAD: без рекомпиляции
                l, n = loss_tokens(p, x)
                num_all += float(l) * int(n); den_all += int(n)
                lg = np.asarray(MM.forward(p, cfg, jnp.asarray(x)[None, :], chunk_size=64, grad_ckpt_policy="none", remat_policy="none"))[0]  # (SEQ, V)
                tgt = x[1:]; lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True) + 1e-9)   # log_softmax
                pos = np.arange(len(tgt)); sel = (pos >= t0i) & (tgt != S.PAD)
                num_tgt += float(-lp[pos[sel], tgt[sel]].sum()); den_tgt += int(sel.sum())
            per["_probe_router_rows_nll_all_tokens"] = round(num_all / max(den_all, 1), 4)
            per["_probe_router_rows_nll_target"] = round(num_tgt / max(den_tgt, 1), 4)
        out["by_model"][name] = per
        print(f"{name:10s} MEAN={per['_mean']:.4f} probe_nll_target={per.get('_probe_router_rows_nll_target')} all={per.get('_probe_router_rows_nll_all_tokens')}  ({time.time()-t0:.0f}s{'', ' + compile' if first else ''})", flush=True)
        first = False
    base = out["by_model"]["base1463"]
    for name, per in out["by_model"].items():
        per["_delta_vs_base"] = round(per["_mean"] - base["_mean"], 4)
        per["_delta_by_stream"] = {s: round(per[s] - base[s], 4) for s in T.STREAMS}
        print(f"{name:10s} Δ vs base: {per['_delta_vs_base']:+.4f}  by stream {per['_delta_by_stream']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
