"""Чанковый маскированный CE SFT-стадии (ADR-062): эквивалентность и память.

``net.data.masked_chunked_cross_entropy`` обязан считать ровно ту же свёртку
``sum(CE * mask) / sum(mask)``, что референс ``masked_cross_entropy`` на полных
логитах, но материализовать логиты только чанком ``chunk_tokens``.  Тесты
фиксируют:

1. совпадение с референсом ≤1e-6 на fp32 (tiny-конфиг, фиксированный батч);
2. независимость значения от размера чанка (включая хвостовой чанк);
3. ошибку ``sum(mask)==0``, а не тихий ``0/0``;
4. jit-путь тренировочного цикла (маска под jit — трассер);
5. форму трассированного графа: ни одного тензора ``(B, T, vocab)`` и
   remat-граница на каждый чанк (backward не копит логиты всех чанков).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from conftest import tiny_config

from net import compute_dtype
from net import data as net_data
from net import model

#: Батч фиксирован: tiny-конфиг, seq 24 — хвостовой чанк при ширине 5/7.
BATCH, SEQ = 2, 24

#: Допуск задачи: fp32-эквивалентность чанкового пути и полных логитов.
TOL = 1e-6


@pytest.fixture(scope="module")
def batch():
    """``(cfg, embedding, hidden, full_logits, labels, mask)`` — один на модуль."""
    cfg = tiny_config()
    params = model.init_params(jr.PRNGKey(0), cfg)
    key = jr.PRNGKey(1)
    ids = jr.randint(key, (BATCH, SEQ), 1, cfg.vocab_size)
    full_logits, hidden = model.forward(
        params, cfg, ids, chunk_size=8, return_hidden=True
    )
    hidden_only = model.forward(
        params, cfg, ids, chunk_size=8, return_hidden=True, emit_logits=False
    )
    assert jnp.array_equal(hidden_only, hidden)
    labels = jr.randint(key, (BATCH, SEQ), 1, cfg.vocab_size)
    # Рваная маска ассистента: единицы и нули, невырожденная.
    mask = jnp.ones((BATCH, SEQ), jnp.float32).at[:, 3::5].set(0.0)
    return cfg, params.embedding, hidden, full_logits, labels, mask


# ---------------------------------------------------------------------------
# 1–2. Значение: эталон ADR-062 и независимость от ширины чанка
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_tokens", [1, 5, 7, SEQ, 1024])
def test_value_matches_full_logits_reference(batch, chunk_tokens):
    """Чанковый путь равен ``sum(CE*mask)/sum(mask)`` по полным логитам.

    Ширины включают 1 (каждый токен — чанк), 5 и 7 (хвостовой чанк короче
    полного), SEQ (один чанк) и 1024 (шире T) — свёртка глобальная, поэтому
    размер чанка не меняет ни числитель, ни знаменатель.
    """
    _, embedding, hidden, full_logits, labels, mask = batch
    reference = net_data.masked_cross_entropy(full_logits, labels, mask)
    got = net_data.masked_chunked_cross_entropy(
        hidden, labels, mask, embedding, chunk_tokens
    )
    assert abs(float(got) - float(reference)) <= TOL


def test_chunk_widths_agree_with_each_other(batch):
    """Две разные ширины дают один и тот же лосс (нет среднего средних)."""
    _, embedding, hidden, _, labels, mask = batch
    five = net_data.masked_chunked_cross_entropy(
        hidden, labels, mask, embedding, 5
    )
    seven = net_data.masked_chunked_cross_entropy(
        hidden, labels, mask, embedding, 7
    )
    assert abs(float(five) - float(seven)) <= TOL


# ---------------------------------------------------------------------------
# 3. Пустая маска — ошибка, не тихий ноль
# ---------------------------------------------------------------------------


def test_zero_mask_raises_eagerly(batch):
    _, embedding, hidden, _, labels, mask = batch
    with pytest.raises(ValueError, match=r"sum\(mask\)==0"):
        net_data.masked_chunked_cross_entropy(
            hidden, labels, jnp.zeros_like(mask), embedding, 7
        )


@pytest.mark.parametrize("chunk_tokens", [0, -3])
def test_nonpositive_chunk_tokens_raises(batch, chunk_tokens):
    _, embedding, hidden, _, labels, mask = batch
    with pytest.raises(ValueError, match="chunk_tokens"):
        net_data.masked_chunked_cross_entropy(
            hidden, labels, mask, embedding, chunk_tokens
        )


# ---------------------------------------------------------------------------
# 4. jit / grad: тренировочный путь раннера
# ---------------------------------------------------------------------------


def test_jit_path_matches_reference(batch):
    """Под jit маска — трассер: проверка нуля не должна ломать трейс."""
    _, embedding, hidden, full_logits, labels, mask = batch
    jitted = jax.jit(
        lambda h, y, m: net_data.masked_chunked_cross_entropy(
            h, y, m, embedding, 7
        )
    )
    reference = net_data.masked_cross_entropy(full_logits, labels, mask)
    assert abs(float(jitted(hidden, labels, mask)) - float(reference)) <= TOL


def test_embedding_gradient_matches_reference(batch):
    """Градиент эмбеддинга тот же: ремат не меняет производную свёртки."""
    _, embedding, hidden, _, labels, mask = batch

    def chunked(emb):
        return net_data.masked_chunked_cross_entropy(
            hidden, labels, mask, emb, 7
        )

    def reference(emb):
        return net_data.masked_cross_entropy(
            compute_dtype.gemm(hidden, emb.T), labels, mask
        )

    g_chunked = jax.grad(chunked)(embedding)
    g_reference = jax.grad(reference)(embedding)
    assert jnp.allclose(g_chunked, g_reference, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Память: в графе нет тензора (B, T, vocab), чанки — remat-границы
# ---------------------------------------------------------------------------


def _peak_elements(obj) -> int:
    """Наибольший массив в элементах, материализуемый в дереве jaxpr.

    Обходим выходы уравнений и спускаемся в ``params`` (``remat``/``scan``
    несут тело вложенным jaxpr'ом).  Величина — форма трассированного графа,
    а не замер памяти: на CPU remat без backward вырожден.
    """
    inner = getattr(obj, "jaxpr", None)
    if (
        inner is not None
        and inner is not obj
        and not isinstance(obj, (dict, list, tuple))
    ):
        return _peak_elements(inner)
    eqns = getattr(obj, "eqns", None)
    if eqns is not None:
        peak = 0
        for eqn in eqns:
            for var in eqn.outvars:
                shape = getattr(getattr(var, "aval", None), "shape", None)
                if shape is not None:
                    peak = max(peak, math.prod(shape))
            for value in eqn.params.values():
                peak = max(peak, _peak_elements(value))
        return peak
    if isinstance(obj, dict):
        return max((_peak_elements(v) for v in obj.values()), default=0)
    if isinstance(obj, (list, tuple)):
        return max((_peak_elements(v) for v in obj), default=0)
    return 0


def test_traced_graph_has_no_full_vocab_logits(batch):
    """Пик графа — чанк, а не ``B*T*vocab``; чанков ровно ceil(T/width)."""
    cfg, embedding, hidden, _, labels, mask = batch
    chunk_tokens = 5
    closed = jax.make_jaxpr(
        lambda h: net_data.masked_chunked_cross_entropy(
            h, labels, mask, embedding, chunk_tokens
        )
    )(hidden)

    peak = _peak_elements(closed)
    full_vocab = BATCH * SEQ * cfg.vocab_size
    chunk_vocab = BATCH * chunk_tokens * cfg.vocab_size
    other = max(BATCH * SEQ * cfg.hidden, cfg.vocab_size * cfg.hidden)
    assert peak <= max(chunk_vocab, other)
    assert peak < full_vocab

    remats = [
        eqn for eqn in closed.jaxpr.eqns
        if str(eqn.primitive.name).startswith("remat")
    ]
    assert len(remats) == math.ceil(SEQ / chunk_tokens)
