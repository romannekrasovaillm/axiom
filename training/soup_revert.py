#!/usr/bin/env python3
"""R1: selective reversion координат дрейфа в soup трёх стадий (библиотека: «Merging RL experts: skills add,
drifts compound», 2612.24751 — дрейф слияния сосредоточен в небольшом наборе общих чувствительных координат;
возврат их к базовым значениям режет дрейф на 60–80 %, сохраняя навыки).

База для возврата — стадия 1 (TUNE-6: stream loss 5,29 против 5,45/5,54 у стадий 2R/3R — забывает меньше всех).
Маска: координаты с наибольшей суммой |Δ2R|+|Δ3R| относительно стадии 1 (топ-q % глобально по всем листьям);
вариант «shared»: топ по min(|Δ2R|,|Δ3R|) (обновление велико у обеих стадий).soup = mean(s1,s2,s3); rev = soup, mask → s1.

  JAX_PLATFORMS=cpu python soup_revert.py --s1 runs/deep1665-tune1463-tokDS.pkl --s2 runs/deep1665-tune1463-extfixR-tokDS.pkl \
      --s3 runs/deep1665-tune1463-hard1R-tokDS.pkl --q 0.01 0.05 0.10 0.20 --out-prefix runs/deep1665-soup3-rev
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/home/roman/axiom")
sys.path.insert(0, str(REPO / "training"))
import ax_sft as A  # noqa: E402  (регистрирует класс ModelParams для pickle)


def load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def flat(tree):
    """листья pytree в каноническом порядке jax + treedef (для tree_unflatten)."""
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return [np.asarray(l) for l in leaves], treedef


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", required=True); ap.add_argument("--s2", required=True); ap.add_argument("--s3", required=True)
    ap.add_argument("--q", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.20])
    ap.add_argument("--mode", default="sum", choices=["sum", "shared"], help="sum: |Δ2|+|Δ3|; shared: min(|Δ2|,|Δ3|)")
    ap.add_argument("--out-prefix", default=str(REPO / "training/runs/deep1665-soup3-rev"))
    a = ap.parse_args()
    t1, t2, t3 = load(REPO / "training" / a.s1 if not Path(a.s1).is_absolute() else a.s1), load(REPO / "training" / a.s2 if not Path(a.s2).is_absolute() else a.s2), load(REPO / "training" / a.s3 if not Path(a.s3).is_absolute() else a.s3)
    import jax
    L1, treedef = flat(t1); L2, _ = flat(t2); L3, _ = flat(t3)
    assert len(L1) == len(L2) == len(L3), (len(L1), len(L2), len(L3))
    d2 = np.concatenate([np.abs(b.astype(np.float32) - x.astype(np.float32)).ravel() for x, b in zip(L1, L2)])
    d3 = np.concatenate([np.abs(c.astype(np.float32) - x.astype(np.float32)).ravel() for x, c in zip(L1, L3)])
    score = d2 + d3 if a.mode == "sum" else np.minimum(d2, d3)
    n = score.size
    print(f"листьев {len(L1)}, параметров {n}; Δ2 норма {np.linalg.norm(d2):.3f}, Δ3 {np.linalg.norm(d3):.3f}")
    for q in a.q:
        k = max(1, int(round(q * n)))
        thr = np.partition(score, n - k)[n - k]
        mask = score >= thr
        # доля энергии дрейфа, убираемая возвратом (по |Δ| к стадии 1)
        removed = (d2[mask].sum() + d3[mask].sum()) / max(d2.sum() + d3.sum(), 1e-9)
        rev_leaves, off = [], 0
        for x, b, c in zip(L1, L2, L3):
            m = mask[off:off + x.size].reshape(x.shape); off += x.size
            soup = (x.astype(np.float32) + b.astype(np.float32) + c.astype(np.float32)) / 3
            rev_leaves.append(jax.numpy.asarray(np.where(m, x.astype(np.float32), soup)).astype(x.dtype))
        out = jax.tree_util.tree_unflatten(treedef, rev_leaves)
        dst = Path(f"{a.out_prefix}{int(q*100):02d}-1463-tokDS.pkl")
        with open(dst, "wb") as f:
            pickle.dump(out, f)
        print(f"q={q:.2f}: координат {k} ({k/n*100:.1f} %), убрано дрейфа {removed*100:.1f}% → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
