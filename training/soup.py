#!/usr/bin/env python3
"""Model soup: усреднение весов нескольких SFT-прогонов от одной базы (разные сиды/данные).

Зачем: SFT 199M при lr 3e-4 чувствителен к сиду (база 0,710 / 0,695 / 0,672; abstain — лотерея 0/0/13). Усреднение весов
(Averaging Weights Leads to Wider Optima, Wortsman et al. 2022) обычно даёт не хуже лучшего сида и убирает лотерею.
Требование: одинаковая архитектура и база инициализации (иначе среднее бессмысленно).

  python3 training/soup.py --pkls a.pkl b.pkl c.pkl --out training/runs/soup.pkl
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import sys
from pathlib import Path  # noqa: E402  (sys.path до unpickle: pkl содержит классы пакета net из axiom)

sys.path.insert(0, "/home/roman/axiom")
import jax
import jax.numpy as jnp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkls", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    trees = []
    for p in a.pkls:
        with open(p, "rb") as f:
            trees.append(pickle.load(f))
    def avg(*xs):
        return jnp.mean(jnp.stack([x.astype(jnp.float32) for x in xs]), axis=0).astype(xs[0].dtype)
    soup = jax.tree_util.tree_map(avg, *trees)
    n = sum(x.size for x in jax.tree_util.tree_leaves(soup))
    with open(a.out, "wb") as f:
        pickle.dump(soup, f)
    print(f"soup of {len(trees)} pkls → {a.out} ({n/1e6:.0f}M params, {time.time()-t0:.0f}s): {a.pkls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
