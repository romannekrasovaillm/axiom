#!/usr/bin/env python3
"""Юнит-тест NaN-защиты шага из training/ax_sft.py (guarded_apply) на toy-модели, CPU.

Зачем: в прогоне abstain-s31337-t5c loss 0.0092 → nan на шаге ~3480, после чего веса испорчены
и eval 0/131. Защита обязана: (1) ловить не только non-finite loss, но и конечный loss с
non-finite градиентом (переполнение в backward); (2) не пускать NaN в состояние оптимизатора
(моменты AdamW), иначе все следующие шаги NaN даже при обнулении updates.

  /home/roman/venv-axiom-0112cpu-py312/bin/python training/test_nan_guard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ax_sft import _peak_mem_gb, guarded_apply  # noqa: E402

LR, WD = 1e-2, 0.01


def make_opt():
    return optax.chain(optax.clip_by_global_norm(1.0),
                       optax.adamw(LR, b1=0.9, b2=0.95, weight_decay=WD))


def make_params():
    return {"w": jnp.asarray(np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(4, 3)),
            "b": jnp.asarray(np.full((3,), 0.25, np.float32))}


def make_grad(scale=1.0):
    return {"w": jnp.asarray(np.linspace(0.5, -0.5, 12, dtype=np.float32).reshape(4, 3) * scale),
            "b": jnp.asarray(np.full((3,), 0.1 * scale, np.float32))}


def leaves(t):
    return jax.tree_util.tree_leaves(t)


def assert_tree_equal(a, b, msg):
    la, lb = leaves(a), leaves(b)
    assert len(la) == len(lb), f"{msg}: разное число листьев"
    for i, (x, y) in enumerate(zip(la, lb)):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype, f"{msg}: лист {i} {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
        # бит-в-бит (NaN тут не ожидается: сравниваем состояние до/после пропущенного шага)
        assert np.array_equal(x, y), f"{msg}: лист {i} отличается — max|d|={np.nanmax(np.abs(x - y))}"


def warm(p, s, n=3):
    """Несколько нормальных шагов, чтобы состояние AdamW (mu/nu/count) стало ненулевым."""
    for _ in range(n):
        p, s, _ = guarded_apply(make_opt(), p, s, make_grad(0.7), jnp.asarray(0.9))
    return p, s


def main():
    opt = make_opt()
    p0, s0 = warm(make_params(), opt.init(make_params()))
    # состояние точно не пустое: моменты AdamW ненулевые
    assert any(float(jnp.sum(jnp.abs(jnp.asarray(x)))) > 0 for x in leaves(s0)), "state пустой"

    # (а) нормальный loss/grad — параметры и состояние меняются
    pa, sa, sk = guarded_apply(opt, p0, s0, make_grad(1.0), jnp.asarray(0.42))
    assert not bool(sk), "(а) finite шаг не должен помечаться skipped"
    assert any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(leaves(pa), leaves(p0))), \
        "(а) ни один лист параметров не изменился"
    assert any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(leaves(sa), leaves(s0))), \
        "(а) состояние оптимизатора не изменилось (счётчик/моменты)"
    print("(а) finite loss/grad   → params changed, skipped=False  OK")

    # (б) loss = nan (градиенты конечные)
    pb, sb, sk = guarded_apply(opt, p0, s0, make_grad(1.0), jnp.asarray(jnp.nan))
    assert bool(sk), "(б) nan loss должен дать skipped=True"
    assert_tree_equal(pb, p0, "(б) параметры")
    assert_tree_equal(sb, s0, "(б) state")
    print("(б) loss=nan, grad ok  → params и state бит-в-бит как было, skipped=True  OK")

    # (в) loss конечный, один лист градиента nan (переполнение в backward)
    g = make_grad(1.0)
    g["b"] = jnp.asarray(np.full((3,), np.nan, np.float32))
    pc, sc, sk = guarded_apply(opt, p0, s0, g, jnp.asarray(0.42))
    assert bool(sk), "(в) nan в градиенте при конечном loss должен дать skipped=True"
    assert_tree_equal(pc, p0, "(в) параметры")
    assert_tree_equal(sc, s0, "(в) state")
    print("(в) loss=0.42, g.b=nan → params и state бит-в-бит как было, skipped=True  OK")

    # (г) inf в градиенте
    g = make_grad(1.0)
    g["w"] = g["w"].at[0, 0].set(jnp.inf)
    pd, sd, sk = guarded_apply(opt, p0, s0, g, jnp.asarray(0.42))
    assert bool(sk), "(г) inf в градиенте должен дать skipped=True"
    assert_tree_equal(pd, p0, "(г) параметры")
    assert_tree_equal(sd, s0, "(г) state")
    print("(г) loss=0.42, g.w[0,0]=inf → params и state бит-в-бит как было, skipped=True  OK")

    # (д) ГЛАВНОЕ: пропущенный шаг не портит будущее. Последовательность [finite, skip(nan grad), finite]
    # должна дать ТО ЖЕ, что [finite, finite] — моменты AdamW не отравлены.
    ref_p, ref_s, _ = guarded_apply(opt, p0, s0, make_grad(0.5), jnp.asarray(1.0))
    ref_p, ref_s, _ = guarded_apply(opt, ref_p, ref_s, make_grad(0.5), jnp.asarray(0.8))
    gnan = make_grad(0.5)
    gnan["b"] = jnp.asarray(np.full((3,), np.nan, np.float32))
    x_p, x_s, _ = guarded_apply(opt, p0, s0, make_grad(0.5), jnp.asarray(1.0))   # finite
    x_p, x_s, sk0 = guarded_apply(opt, x_p, x_s, gnan, jnp.asarray(0.8))        # пропущен
    assert bool(sk0)
    x_p, x_s, sk1 = guarded_apply(opt, x_p, x_s, make_grad(0.5), jnp.asarray(0.8))  # finite
    assert not bool(sk1)
    assert_tree_equal(x_p, ref_p, "(д) params после skip+finite vs finite+finite")
    assert_tree_equal(x_s, ref_s, "(д) state после skip+finite vs finite+finite")
    print("(д) [finite, skip(nan), finite] == [finite, finite] бит-в-бит — моменты AdamW не отравлены  OK")

    # (е) то же под jit (в train() guarded_apply живёт внутри @jax.jit step)
    step_jit = jax.jit(lambda p, s, g, l: guarded_apply(opt, p, s, g, l))
    pj, sj, skj = step_jit(p0, s0, gnan, jnp.asarray(0.8))
    assert bool(skj)
    assert_tree_equal(pj, p0, "(е) jit params")
    assert_tree_equal(sj, s0, "(е) jit state")
    pj2, sj2, skj2 = step_jit(p0, s0, make_grad(1.0), jnp.asarray(0.42))
    assert not bool(skj2)
    assert_tree_equal(pj2, pa, "(е) jit finite == eager finite")
    print("(е) под jax.jit поведение совпадает с eager  OK")

    # (ж) пиковая память — необязательный лог-хелпер, не должен падать
    print(f"(ж) _peak_mem_gb() на этой машине = {_peak_mem_gb()!r} (None — API недоступен, это норма для CPU)")
    print("ALL OK")


if __name__ == "__main__":
    main()
