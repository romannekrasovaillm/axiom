"""Deterministic inference loop — NTP head only.

The MTP head is training-only and is dropped at inference (``model.py``
docstring, ``active_params_per_token`` definition); generation reads the
next-token logits of the backbone's tied-embedding head.

``generate(params, cfg, token_ids, max_new_tokens, temperature, seed)``:

* ``temperature <= 0`` — greedy argmax;
* ``temperature > 0`` — sampling from ``jax.random.PRNGKey(seed)`` with an
  optional top-p (nucleus) filter;
* stops at the EOS token or after ``max_new_tokens`` steps.

Determinism (pinned in the run manifest): the same ``(params, token_ids,
temperature, seed, top_p)`` produces an identical token sequence — routing
is seed-pinned by ``cfg.routing_seed`` and sampling by ``seed``.  No KV
cache at skeleton scale: each step re-runs the forward over the grown
sequence.

``generate_fast(...)`` (ADR-061 stages A/A2) is the stateful decode path added
next to the reference ``generate``: KDA carries its ``KDAState`` (recurrent
state + ShortConv buffers) between steps, MLA keeps a fixed-shape cache of the
up-projected keys/values per layer (``net/mla.py:MlaCache``/``stream_step``,
stage A2), and the whole one-token step is ``jax.jit``-ed with the state as the
donated carry.  Prefill runs the *same* step through ``jax.lax.scan`` over
prompt chunks, so there is no second forward path.  ``generate`` itself is
untouched — it is the parity reference.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import jax
import jax.numpy as jnp

from .config import ModelConfig
from . import attnres as attnres_mod
from . import compute_dtype
from . import kda as kda_mod
from . import mla as mla_mod
from . import mlp as mlp_mod
from . import moe as moe_mod
from . import model as model_mod
from .norm import rms_norm
from .tokenizer import BPETokenizer, SPECIAL_TOKENS

PAD_ID = SPECIAL_TOKENS.index("<pad>")
BOS_ID = SPECIAL_TOKENS.index("<bos>")
EOS_ID = SPECIAL_TOKENS.index("<eos>")


def _top_p_filter(probs: jnp.ndarray, top_p: float) -> jnp.ndarray:
    """Keep the smallest token set whose cumulative probability reaches ``top_p``.

    The top token is always kept; the filtered distribution is renormalised.
    """
    order = jnp.argsort(probs)[::-1]
    sorted_probs = probs[order]
    cum = jnp.cumsum(sorted_probs)
    keep = (cum - sorted_probs) < top_p
    sorted_probs = jnp.where(keep, sorted_probs, 0.0)
    filtered = jnp.zeros_like(probs).at[order].set(sorted_probs)
    return filtered / filtered.sum()


def _next_token(
    logits: jnp.ndarray,
    temperature: float,
    top_p: float,
    key,
) -> jnp.ndarray:
    """One token from the last-position logits (greedy or seeded sampling)."""
    if temperature <= 0.0:
        return jnp.argmax(logits)
    scaled = logits / temperature
    probs = jax.nn.softmax(scaled)
    if top_p < 1.0:
        probs = _top_p_filter(probs, top_p)
    return jax.random.choice(key, logits.shape[0], shape=(), p=probs)


def generate(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    token_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    seed: int,
    *,
    top_p: float = 1.0,
    eos_token_id: int = EOS_ID,
    chunk_size: int = 64,
) -> list[int]:
    """Autoregressive generation from ``token_ids`` (prompt, without BOS/EOS).

    Returns the generated ids (EOS excluded).  The prompt ids must lie inside
    ``cfg.vocab_size`` — the tokenizer's vocabulary has to match the config's.
    """
    ids = [int(t) for t in token_ids]
    if not ids or max_new_tokens <= 0:
        return []
    if min(ids) < 0 or max(ids) >= cfg.vocab_size:
        raise ValueError(
            f"token id outside cfg.vocab_size={cfg.vocab_size} "
            f"(tokenizer vocabulary must match the config)"
        )
    key = jax.random.PRNGKey(seed)
    out: list[int] = []
    for _ in range(max_new_tokens):
        x = jnp.asarray(ids, dtype=jnp.int32)[None, :]
        logits = model_mod.forward(params, cfg, x, chunk_size=chunk_size)
        key, sub = jax.random.split(key)
        nxt = int(_next_token(logits[0, -1], float(temperature), float(top_p), sub))
        if nxt == eos_token_id:
            break
        out.append(nxt)
        ids.append(nxt)
    return out


def generate_text(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    *,
    top_p: float = 1.0,
    chunk_size: int = 64,
) -> tuple[str, list[int]]:
    """Tokenise ``prompt`` → generate → detokenise.  Returns ``(text, ids)``."""
    token_ids = tokenizer.encode(prompt)
    out_ids = generate(
        params, cfg, token_ids, max_new_tokens, temperature, seed,
        top_p=top_p, chunk_size=chunk_size,
    )
    return tokenizer.decode(out_ids), out_ids


# ---------------------------------------------------------------------------
# Stateful decode — ADR-061 stage A (native JAX fast path)
# ---------------------------------------------------------------------------
#
# The reference ``generate`` above re-runs the full forward over the grown
# sequence on every token.  The fast path below carries the per-layer decode
# state instead:
#
# * KDA — ``KDAState`` (S + ShortConv buffers) via ``kda.recurrent_step``;
# * MLA — a fixed-shape ``(max_len, num_heads * mla_head_dim)`` fp32 cache of
#   the up-projected k/v per layer, written at the dynamic position
#   (``mla.stream_step``); k/v are computed once, at write time (ADR-061
#   stage A2), instead of being rebuilt from the latent on every step
#   (NoPE — no positional encoding);
# * MoE / dense MLP — the ordinary layer call on one token (T = 1);
# * AttnRes — depth attention over the deltas of *this* token, so it needs no
#   carried state beyond the 24 deltas collected inside one step.
#
# Everything is one traced graph: the prefill scan and the decode step share
# ``_decode_step``, and the state is the donated carry of the ``jax.jit``.

#: Env gates that change the *traced* graph of a decode step.  They are part of
#: the jitted-function cache key: ``net/compute_dtype.py`` documents that the
#: ``jax.jit`` cache is not keyed on the environment, so a gate flipped between
#: two calls must not silently reuse the graph traced under the old value.
_STEP_ENV_GATES = (
    "AXIOM_COMPUTE_DTYPE",
    "AXIOM_GEMM_FP8",
    "AXIOM_GEMM_FP8_BWD",
    "AXIOM_FP8_ROW_SCALE",
    "AXIOM_MOE_DISPATCH",
    "AXIOM_MOE_TOPK",
    "AXIOM_MOE_BWD",
    "AXIOM_KDA_SOLVE",
    "AXIOM_KDA_CC_IMPL",
    "AXIOM_MLA_PERSIST",
    "AXIOM_MLA_DENSE_FLASH",
    "AXIOM_MLA_BWD_BF16",
    "AXIOM_CE_BF16",
    "AXIOM_MASTER_DTYPE",
    "AXIOM_MASTER_COMP",
)


class DecodeState(NamedTuple):
    """Carried state of the stateful decoder.

    ``kda`` — one :class:`net.kda.KDAState` per KDA layer, in depth order;
    ``mla`` — one :class:`net.mla.MlaCache` per MLA layer, in depth order: the
    fp32 ``k``/``v`` of ``(max_len, num_heads * mla_head_dim)`` (ADR-061
    stage A2);
    ``pos`` — int32 scalar, the position of the current token (the row the
    MLA caches are written at).
    """

    kda: tuple
    mla: tuple
    pos: jnp.ndarray


def _env_gates() -> tuple[str, ...]:
    """Current values of the trace-time env gates (part of the cache key)."""
    return tuple(os.environ.get(name, "") for name in _STEP_ENV_GATES)


def _init_decode_state(cfg: ModelConfig, *, max_len: int) -> DecodeState:
    """Zero decode state for ``cfg``: KDA states, k/v caches, position 0."""
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")
    kinds = tuple(model_mod.layer_kind(cfg, i) for i in range(cfg.num_layers))
    kda_states = tuple(kda_mod.init_state(cfg) for kind in kinds if kind == "kda")
    # ``dense-standard`` (the diagnostic VERIFICATION-LEG block) reads its
    # MLAParams through the same dense oracle as ``mla``, so it shares the
    # streaming step and gets the same k/v cache (ADR-061 stage A2: fp32,
    # ``(max_len, num_heads * mla_head_dim)`` per layer).
    width = cfg.num_heads * cfg.mla_head_dim
    caches = tuple(
        mla_mod.MlaCache(
            k=jnp.zeros((max_len, width), dtype=jnp.float32),
            v=jnp.zeros((max_len, width), dtype=jnp.float32),
        )
        for kind in kinds
        if kind != "kda"
    )
    return DecodeState(kda=kda_states, mla=caches, pos=jnp.zeros((), dtype=jnp.int32))


def _decode_step(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    state: DecodeState,
    token: jnp.ndarray,
) -> tuple[DecodeState, jnp.ndarray]:
    """One token through the whole backbone: (state, logits of that token).

    The body is traced inside :func:`net.compute_dtype.decode_no_fp8`
    (ADR-061 stage A): the FP8 leg quantises its operands with a per-tensor
    scale, and at batch 1 the first operand is ``(1, hidden)`` while in
    training it is ``(B·T, hidden)`` — the decode would not reproduce the
    batched quantisation by construction, and FP8 buys no decode speed
    (memory-bound step).  The scope is a ``contextvars`` token local to this
    trace, so training and any other trace are untouched; the compiled graph
    carries the branch it was traced with, not an env read.
    """
    with compute_dtype.decode_no_fp8():
        h = params.embedding[token]  # (hidden,)
        embed_src = h
        deltas: list[jnp.ndarray] = []
        next_kda: list = []
        next_mla: list = []
        kda_i = 0
        mla_i = 0
        pos = state.pos
        for i, block in enumerate(params.layers):
            kind = model_mod.layer_kind(cfg, i)
            hn = rms_norm(h, block.norm_attn)
            if kind == "kda":
                kda_state, attn_out = kda_mod.recurrent_step(
                    block.attn, cfg, state.kda[kda_i], hn
                )
                next_kda.append(kda_state)
                kda_i += 1
            else:
                cache, attn_out = mla_mod.stream_step(
                    block.attn, cfg, state.mla[mla_i], pos, hn
                )
                next_mla.append(cache)
                mla_i += 1
            h1 = h + attn_out
            mlp_in = rms_norm(h1, block.norm_mlp)
            if isinstance(block.mlp, moe_mod.LatentMoEParams):
                mlp_out = moe_mod.apply(block.mlp, cfg, mlp_in)
            else:
                mlp_out = mlp_mod.apply(block.mlp, cfg, mlp_in)
            delta = attn_out + mlp_out
            if i > 0:
                # AttnRes is depth attention over this token's embedding and
                # prior layer deltas — no per-time state is involved.
                sources = jnp.stack([embed_src, *deltas], axis=0)  # (N, hidden)
                corr = attnres_mod.apply_layer(
                    params.attnres.w[i], sources[:, None, None, :]
                )[0, 0]
            else:
                corr = 0.0
            deltas.append(delta)
            h = h + delta + corr
        h = rms_norm(h, params.norm_final)
        logits = compute_dtype.gemm(h[None, :], params.embedding.T)[0]  # (vocab,)
        new_state = DecodeState(
            kda=tuple(next_kda),
            mla=tuple(next_mla),
            pos=pos + jnp.asarray(1, jnp.int32),
        )
        return new_state, logits


def _build_step_fns(
    cfg: ModelConfig, max_len: int, chunk_size: int, gates: tuple[str, ...]
):
    """``(step, chunk)`` jitted callables over the same ``_decode_step`` body.

    ``step(params, state, token) -> (state, logits)`` — one token (decode);
    ``chunk(params, state, tokens[chunk_size]) -> (state, logits)`` — the
    prompt prefill, ``lax.scan`` over a fixed-width block.  Both donate the
    state: the caller must not reuse a state passed in.
    """
    del gates  # part of the cache key only

    def step_body(params, state, token):
        return _decode_step(params, cfg, state, token)

    step = jax.jit(step_body, donate_argnums=(1,))

    def chunk_body(params, state, tokens):
        def body(carry, tok):
            st, logits = _decode_step(params, cfg, carry[0], tok)
            return (st, logits), None

        (final_state, last_logits), _ = jax.lax.scan(
            body,
            (state, jnp.zeros((cfg.vocab_size,), dtype=jnp.float32)),
            tokens,
        )
        return final_state, last_logits

    chunk = jax.jit(chunk_body, donate_argnums=(1,))
    return step, chunk


@functools.lru_cache(maxsize=8)
def _step_fns_cached(cfg: ModelConfig, max_len: int, chunk_size: int, gates):
    return _build_step_fns(cfg, max_len, chunk_size, gates)


def _get_step_fns(cfg: ModelConfig, *, max_len: int, chunk_size: int):
    """Cached ``(step, chunk)`` pair for ``(cfg, shapes, trace-time env)``."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    return _step_fns_cached(cfg, int(max_len), int(chunk_size), _env_gates())


def _prefill(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    state: DecodeState,
    token_ids: list[int],
    *,
    chunk_size: int,
    step,
    chunk,
) -> tuple[DecodeState, jnp.ndarray]:
    """Run the prompt through the decode step; return the last token's logits.

    Full ``chunk_size`` blocks go through the ``lax.scan`` chunk (one compiled
    program for any prompt length); the ``< chunk_size`` remainder reuses the
    single-token program.  No separate prefill path exists: both are
    ``_decode_step``.
    """
    ids = [int(t) for t in token_ids]
    if not ids:
        return state, jnp.zeros((cfg.vocab_size,), dtype=jnp.float32)
    n_full = (len(ids) // chunk_size) * chunk_size
    logits = None
    for start in range(0, n_full, chunk_size):
        block = jnp.asarray(ids[start : start + chunk_size], dtype=jnp.int32)
        state, logits = chunk(params, state, block)
    for token in ids[n_full:]:
        state, logits = step(params, state, jnp.asarray(token, dtype=jnp.int32))
    return state, logits


@functools.partial(jax.jit, static_argnums=(1, 2))
def _sample_token(logits: jnp.ndarray, temperature: float, top_p: float, key):
    """One token from the step's logits — the reference sampler, on device."""
    return _next_token(logits, temperature, top_p, key)


def _enable_compilation_cache(directory) -> None:
    """Persistent XLA compilation cache (ADR-061 stage A, criterion 2).

    Same two knobs as ``tools/profile_step.py``: a directory and
    ``min_compile_time = 0`` so small graphs are cached too.  The directory is
    an argument, not a module constant — two runs cannot silently share (or
    fail to share) a cache.
    """
    if directory is None:
        return
    path = Path(directory).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def _mask_banned_logits(
    logits: jnp.ndarray, banned_ids: Iterable[int], vocab_size: int
) -> jnp.ndarray:
    """Mask ``banned_ids`` in ``logits`` before token selection (ADR-061 hook).

    ``-inf`` makes a token both unreachable for ``argmax`` and zero-probability
    for sampling (``softmax`` maps it to exactly 0), which is the rule the
    adapter's legacy no-repeat loop applied.  Ids outside ``[0, vocab_size)``
    are ignored — the same silent bound ``_banned_next_tokens`` applies; an
    empty ban set returns ``logits`` untouched, so ``ban_fn=None`` (or an empty
    result) adds no op and no copy.
    """
    ids = sorted({t for t in (int(x) for x in banned_ids) if 0 <= t < vocab_size})
    if not ids:
        return logits
    if len(ids) >= vocab_size:
        raise ValueError(
            f"ban_fn banned every token of the vocabulary ({vocab_size} ids)"
        )
    return logits.at[jnp.asarray(ids, dtype=jnp.int32)].set(-jnp.inf)


def generate_fast(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    token_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    seed: int,
    *,
    top_p: float = 1.0,
    eos_token_id: int = EOS_ID,
    chunk_size: int = 64,
    max_len: int = 8192,
    compile_cache_dir: str | os.PathLike | None = "~/.cache/axiom-jax",
    ban_fn: Callable[[list[int]], Iterable[int]] | None = None,
) -> list[int]:
    """Stateful autoregressive generation (ADR-061 stage A).

    Same contract as :func:`generate` — prompt ids without BOS/EOS, greedy at
    ``temperature <= 0``, seeded sampling otherwise, stop at EOS or after
    ``max_new_tokens`` — but the decode carries per-layer state instead of
    re-running the forward:

    * ``jax.jit`` on the one-token step, state donated (no D2D copies);
    * the prompt is prefilled by the *same* step through ``lax.scan``;
    * MLA caches the up-projected k/v in fixed ``(max_len, H*dq)`` fp32
      buffers per layer (ADR-061 stage A2), so the shapes never change and the
      step never recompiles with context length;
    * ``compile_cache_dir`` enables the persistent XLA cache (``None``
      disables it) — a second process with the same graph compiles from disk.

    ``ban_fn`` — optional token-ban hook, called on every step with the current
    prefix (prompt + already generated ids).  The returned ids are masked in
    the logits *before* selection (``-inf``: zero probability for sampling and
    never the argmax), i.e. the same rule the adapter's no-repeat generation
    used to apply in its own forward loop.  ``ban_fn=None`` (the default) is
    the previous path bit-for-bit: no mask, no extra dispatch.

    Supported configuration: the dense oracle (``attn_dense_reference=True``)
    — the sparse indexer / SWA / candidate pool are not part of the decode
    path by construction (task scope, ADR-061 stage A).  A config that selects
    the sparse path raises instead of silently decoding different numbers.
    """
    ids = [int(t) for t in token_ids]
    max_new_tokens = int(max_new_tokens)
    if not ids or max_new_tokens <= 0:
        return []
    if min(ids) < 0 or max(ids) >= cfg.vocab_size:
        raise ValueError(
            f"token id outside cfg.vocab_size={cfg.vocab_size} "
            f"(tokenizer vocabulary must match the config)"
        )
    if not bool(cfg.attn_dense_reference):
        raise NotImplementedError(
            "generate_fast implements the dense MLA oracle only "
            "(attn_dense_reference=True): the sparse indexer/SWA/pool decode "
            "is out of scope for ADR-061 stage A"
        )
    # The last generated token needs no forward, so the highest row written is
    # ``len(ids) + max_new_tokens - 2``; one more row (0-based) fits in max_len.
    if len(ids) + max_new_tokens - 1 > max_len:
        raise ValueError(
            f"context needs {len(ids) + max_new_tokens - 1} rows "
            f"but max_len={max_len}"
        )

    _enable_compilation_cache(compile_cache_dir)
    state = _init_decode_state(cfg, max_len=max_len)
    step, chunk = _get_step_fns(cfg, max_len=max_len, chunk_size=chunk_size)
    state, logits = _prefill(
        params, cfg, state, ids, chunk_size=chunk_size, step=step, chunk=chunk
    )

    key = jax.random.PRNGKey(seed)
    out: list[int] = []
    for i in range(max_new_tokens):
        key, sub = jax.random.split(key)
        step_logits = logits
        if ban_fn is not None:
            step_logits = _mask_banned_logits(
                logits, ban_fn(list(ids)), int(cfg.vocab_size)
            )
        nxt = int(_sample_token(step_logits, float(temperature), float(top_p), sub))
        if nxt == eos_token_id:
            break
        out.append(nxt)
        ids.append(nxt)
        if i == max_new_tokens - 1:
            break  # the last token needs no further forward
        state, logits = step(params, state, jnp.asarray(nxt, dtype=jnp.int32))
    return out


def _stream_logits(
    params: model_mod.ModelParams,
    cfg: ModelConfig,
    token_ids: list[int],
    *,
    max_len: int = 8192,
    chunk_size: int = 64,
    compile_cache_dir: str | os.PathLike | None = "~/.cache/axiom-jax",
) -> jnp.ndarray:
    """Teacher-forced logits of the streaming decoder — the parity oracle.

    Feeds ``token_ids`` one at a time through the *jitted decode step* and
    stacks the per-position logits ``(T, vocab)``.  ``model.forward`` over the
    same ids is the reference (ADR-061 stage A, criterion 3); the single-token
    step is used deliberately — every position's logits must be observed, so
    the chunked prefill (which keeps only the last one) is not the right tool.
    """
    ids = [int(t) for t in token_ids]
    if not ids:
        raise ValueError("token_ids must not be empty")
    if len(ids) > max_len:
        raise ValueError(f"prompt of {len(ids)} tokens exceeds max_len={max_len}")
    _enable_compilation_cache(compile_cache_dir)
    state = _init_decode_state(cfg, max_len=max_len)
    step, _chunk = _get_step_fns(cfg, max_len=max_len, chunk_size=chunk_size)
    out = []
    for token in ids:
        state, logits = step(params, state, jnp.asarray(token, dtype=jnp.int32))
        out.append(logits)
    return jnp.stack(out, axis=0)
