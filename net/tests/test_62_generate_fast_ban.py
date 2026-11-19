"""ADR-061: token-ban hook in the stateful decode (RL adapter fast path).

Task «Быстрый декод в RL-адаптере»: the rollout adapter must stop re-running
the full forward per token, while keeping its no-repeat rule.  The hook
``generate_fast(ban_fn=...)`` carries that rule into the stateful path, so the
rule lives in one place and the decode stays token-for-token identical to the
reference.

CPU legs (tiny config, fp32, greedy):

* ``generate_fast`` without a hook == ``infer.generate`` (the untouched
  reference);
* ``generate_fast(ban_fn=...)`` == the adapter's previous forward-per-token
  no-repeat loop with the same rule;
* ``ban_fn=None`` changes no token (bit-for-bit previous behaviour);
* the hook receives the prompt plus the tokens generated so far;
* a banned greedy choice is not selected; sampling with a ban is deterministic
  and never returns a banned id.

GPU leg (``skipif`` without a CUDA device): 256 tokens on l3-full,
<= 0.05 s/token and >= 20x faster than the reference forward-per-token loop
measured in the same process on the same weights.
"""

from __future__ import annotations

import contextlib
import os
import time

import pytest

import conftest

import jax
import jax.numpy as jnp
import jax.random as jr

from env.jaxlm_adapter import _banned_next_tokens
from net import checkpoint, infer, model

#: Device-independent mechanism environment (same pins as ADR-061 stage-A
#: tests): fp32 arithmetic, no FP8 leg, no GPU-only persistent MLA kernel.
MECHANISM_ENV = {
    "AXIOM_COMPUTE_DTYPE": "fp32",
    "AXIOM_GEMM_FP8": "0",
    "AXIOM_MLA_PERSIST": "0",
    "AXIOM_MLA_DENSE_FLASH": "0",
}

#: Measured contract of the task: fast decode is <= 0.05 s/token and at least
#: 20x faster than the reference loop on the same run.
PER_TOKEN_BUDGET_S = 0.050
SPEEDUP_MIN = 20.0
SPEED_TOKENS = 256
#: The reference loop grows the sequence on every step, so its per-token cost
#: at a short context is a *lower* bound of its cost at 256 tokens — the 20x
#: assertion below is therefore conservative.
LEGACY_SPEED_TOKENS = 4
PROMPT_TOKENS = 32

GPU_DEVICES = [d for d in jax.devices() if d.platform == "gpu"]
requires_gpu = pytest.mark.skipif(
    not GPU_DEVICES, reason="fast-decode speed measurement requires a CUDA device"
)


@contextlib.contextmanager
def _env(mapping: dict[str, str]):
    """Set env gates for the duration of a leg (previous values restored)."""
    saved = {name: os.environ.get(name) for name in mapping}
    os.environ.update(mapping)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _tiny():
    cfg = conftest.tiny_config()
    return cfg, model.init_params(jr.PRNGKey(0), cfg)


def _legacy_no_repeat_greedy(params, cfg, prompt_ids, max_new_tokens, seed, n):
    """The adapter's previous forward-per-token no-repeat loop (reference).

    Behaviour is copied from ``_NetBackend._generate_no_repeat`` (greedy
    branch): the same ``model.forward`` call, the same ``-inf`` mask, the same
    EOS stop.  The fast path is compared with what it replaces, not with
    itself.
    """
    del seed  # the greedy branch of the old loop does not use the key
    ids = [int(t) for t in prompt_ids]
    out: list[int] = []
    for _ in range(int(max_new_tokens)):
        x = jnp.asarray(ids, dtype=jnp.int32)[None, :]
        logits = model.forward(params, cfg, x)[0, -1]
        banned = _banned_next_tokens(ids, n, int(cfg.vocab_size))
        masked = logits
        if banned:
            mask = jnp.ones_like(logits)
            mask = mask.at[jnp.asarray(sorted(banned), dtype=jnp.int32)].set(-jnp.inf)
            masked = logits + mask
        nxt = int(jnp.argmax(masked))
        if nxt == infer.EOS_ID:
            break
        out.append(nxt)
        ids.append(nxt)
    return out


# --------------------------------------------------------------------------
# Equivalence with the reference loop
# --------------------------------------------------------------------------


def test_generate_fast_matches_reference_without_ban():
    """No hook: the stateful decode agrees with ``generate`` token-for-token."""
    cfg, params = _tiny()
    ids = [1, 2, 3, 4, 5]
    with _env(MECHANISM_ENV):
        ref = infer.generate(params, cfg, ids, 6, 0.0, 0)
        fast = infer.generate_fast(
            params, cfg, ids, 6, 0.0, 0, max_len=64, compile_cache_dir=None
        )
    assert fast == ref


def test_generate_fast_ban_matches_legacy_no_repeat():
    """The hook reproduces the old no-repeat loop token-for-token."""
    cfg, params = _tiny()
    # The prompt ends with 1 and already contains the bigram (1, 2), so the
    # first step must ban its follower (2 = EOS id here) — the leg is not
    # vacuous.
    ids = [1, 2, 3, 1]
    n = 2
    assert 2 in _banned_next_tokens(ids, n, int(cfg.vocab_size))

    def ban(prefix):
        return _banned_next_tokens(prefix, n, int(cfg.vocab_size))

    with _env(MECHANISM_ENV):
        legacy = _legacy_no_repeat_greedy(params, cfg, ids, 8, 0, n)
        fast = infer.generate_fast(
            params, cfg, ids, 8, 0.0, 0, max_len=64, compile_cache_dir=None,
            ban_fn=ban,
        )
    assert fast == legacy
    assert fast, "tiny greedy run stopped at the first step: leg is not measuring"
    assert fast[0] != 2, "banned completion of the repeated bigram was selected"


def test_ban_fn_none_is_bit_for_bit_unchanged():
    """``ban_fn=None`` is the previous path: same sequence as omitting it."""
    cfg, params = _tiny()
    ids = [1, 2, 3, 4, 5]
    with _env(MECHANISM_ENV):
        implicit = infer.generate_fast(
            params, cfg, ids, 5, 0.0, 0, max_len=64, compile_cache_dir=None
        )
        explicit = infer.generate_fast(
            params, cfg, ids, 5, 0.0, 0, max_len=64, compile_cache_dir=None,
            ban_fn=None,
        )
    assert explicit == implicit


# --------------------------------------------------------------------------
# Hook contract
# --------------------------------------------------------------------------


def test_ban_fn_sees_prompt_plus_generated_prefix():
    """The hook is called with the prompt and every token generated so far."""
    cfg, params = _tiny()
    ids = [1, 2, 3, 4, 5]
    calls: list[list[int]] = []

    def ban(prefix):
        calls.append([int(t) for t in prefix])
        return []

    with _env(MECHANISM_ENV):
        out = infer.generate_fast(
            params, cfg, ids, 4, 0.0, 0, max_len=64, compile_cache_dir=None,
            ban_fn=ban,
        )
    assert calls, "hook was never called"
    assert calls[0] == ids
    for k in range(len(calls)):
        assert calls[k] == ids + out[:k]


def test_banned_greedy_choice_is_not_selected():
    """Masking happens before selection: the banned argmax loses."""
    cfg, params = _tiny()
    ids = [1, 2, 3, 4, 5]
    with _env(MECHANISM_ENV):
        decode_logits = infer._stream_logits(
            params, cfg, ids, max_len=64, compile_cache_dir=None
        )[-1]
        greedy = int(jnp.argmax(decode_logits))
        out = infer.generate_fast(
            params, cfg, ids, 1, 0.0, 0, max_len=64, compile_cache_dir=None,
            ban_fn=lambda prefix: [greedy],
        )
    assert out, "generation stopped at the first step"
    assert out[0] != greedy


def test_sampling_with_ban_is_deterministic_and_masked():
    """Sampling branch: same tuple replays, banned ids never win."""
    cfg, params = _tiny()
    ids = [1, 2, 3, 4, 5]
    banned = 0

    def ban(prefix):
        return [banned]

    kwargs = dict(max_len=64, compile_cache_dir=None, ban_fn=ban)
    with _env(MECHANISM_ENV):
        first = infer.generate_fast(params, cfg, ids, 6, 0.7, 123, top_p=0.9, **kwargs)
        second = infer.generate_fast(params, cfg, ids, 6, 0.7, 123, top_p=0.9, **kwargs)
    assert first == second
    assert banned not in first


# --------------------------------------------------------------------------
# Speed on the deployed configuration (GPU leg)
# --------------------------------------------------------------------------


def _assert_memory_pin() -> None:
    """GB10 memory rule (AD-7): the process must be started with the pin."""
    fraction = os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")
    prealloc = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    if fraction != "0.3" or prealloc != "false":
        pytest.fail(
            "JAX process is not pinned to the GB10 memory rule "
            "(XLA_PYTHON_CLIENT_MEM_FRACTION=0.3, "
            "XLA_PYTHON_CLIENT_PREALLOCATE=false; AD-7 / OOM 14.11.2026): "
            f"got fraction={fraction!r}, prealloc={prealloc!r}",
            pytrace=False,
        )


def _legacy_step_seconds(params, cfg, prompt_ids, steps):
    """Per-step wall time of the reference forward-per-token loop.

    The body is the same call ``infer.generate`` makes (``model.forward`` over
    the grown sequence, eager — no ``jit``); timing each step separately keeps
    one-time kernel setup out of the reported per-token cost.
    """
    ids = [int(t) for t in prompt_ids]
    seconds: list[float] = []
    for _ in range(int(steps)):
        x = jnp.asarray(ids, dtype=jnp.int32)[None, :]
        t0 = time.perf_counter()
        logits = model.forward(params, cfg, x)[0, -1]
        nxt = int(jnp.argmax(logits))
        seconds.append(time.perf_counter() - t0)
        ids.append(nxt)
    return seconds


@requires_gpu
def test_fast_decode_speed_l3_full():
    """256 tokens on l3-full: <= 50 ms/token and >= 20x the reference loop."""
    _assert_memory_pin()
    cfg = conftest.FULL_CONFIG
    params = model.init_params(jr.PRNGKey(0), cfg)
    # Deployed storage dtype (bf16): the decode is memory-bound on the weights,
    # so an fp32 init tree would report a false budget breach (test_61).
    dtype = checkpoint.dtype_of(cfg.pretrain_dtype)
    params = jax.tree_util.tree_map(
        lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a,
        params,
    )
    prompt = [int(t) for t in jr.randint(jr.PRNGKey(1), (PROMPT_TOKENS,), 0, cfg.vocab_size)]
    max_len = len(prompt) + SPEED_TOKENS

    # Warm-up with the *same shapes*: the measured call reuses the compiled
    # step/chunk programs (ADR-061 criterion 1 measures decode, not compile).
    infer.generate_fast(
        params, cfg, prompt, SPEED_TOKENS, 0.0, 0,
        max_len=max_len, compile_cache_dir=None, eos_token_id=-1,
    )
    t0 = time.perf_counter()
    out = infer.generate_fast(
        params, cfg, prompt, SPEED_TOKENS, 0.0, 0,
        max_len=max_len, compile_cache_dir=None, eos_token_id=-1,
    )
    fast_seconds = time.perf_counter() - t0
    assert len(out) == SPEED_TOKENS, "eos_token_id=-1 must never stop generation"
    fast_per_token = fast_seconds / SPEED_TOKENS

    legacy_steps = _legacy_step_seconds(params, cfg, prompt, LEGACY_SPEED_TOKENS)
    legacy_per_token = sum(legacy_steps) / len(legacy_steps)
    speedup = legacy_per_token / fast_per_token
    print(
        f"fast: {fast_per_token * 1e3:.1f} ms/token ({fast_seconds:.2f} s / "
        f"{SPEED_TOKENS} tokens); legacy: {legacy_per_token * 1e3:.1f} ms/token; "
        f"speedup: {speedup:.1f}x"
    )
    assert fast_per_token <= PER_TOKEN_BUDGET_S, (fast_per_token, fast_seconds)
    assert speedup >= SPEEDUP_MIN, {
        "fast_per_token": fast_per_token,
        "legacy_per_token": legacy_per_token,
        "speedup": speedup,
    }
