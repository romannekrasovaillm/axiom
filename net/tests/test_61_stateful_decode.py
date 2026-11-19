"""ADR-061 stage A — stateful decode (native JAX fast path).

Acceptance criteria of ADR-061 / of the stage-A task:

* **parity** — the streaming logits (latent cache + carried KDA state) against
  ``model.forward`` over the same sequence;
* **speed** — 32 generated tokens at batch 1 in <= 1.6 s (<= 50 ms/token);
* **length independence** — per-token decode time at context 512 vs 4096
  differs by <= 1.2x;
* **compilation cache** — a second process with the same graph compiles in
  <= 5 s (persistent XLA cache).

The speed/parity-on-the-pinned-env legs need a CUDA device and are skipped
without one (``pytest.mark.skipif``); the mechanism itself is additionally
pinned on CPU with the small acceptance config, so the streaming path is never
"green by absence".

Environment (spine AD-7 / the GB10 memory rule): every GPU leg asserts that the
process was started with ``XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`` and
``XLA_PYTHON_CLIENT_PREALLOCATE=false`` — the default 75 % preallocation is
forbidden (OOM incident 14.11.2026), and a JAX process that did not pin it is
not a valid measurement.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import conftest

from net import infer, model

#: The measured contracts of the task (ADR-061 stage A).
MS_PER_TOKEN_BUDGET = 0.050
SPEED_TOKENS = 32
SPEED_BUDGET_S = MS_PER_TOKEN_BUDGET * SPEED_TOKENS  # 1.6 s
LENGTH_RATIO_BUDGET = 1.2
COMPILE_BUDGET_S = 5.0
PARITY_SEQ_LEN = 256
ARGMATCH_MIN = 0.99
MAX_DLOGIT = 0.05
MAX_DCE_NATS = 0.01

#: Device-independent configuration for the *mechanism* legs (CPU included):
#: fp32 arithmetic, no FP8 leg, no GPU-only persistent MLA kernel.  The pinned
#: training environment below is what the GPU parity leg must use; this one is
#: how the same streaming equation is pinned where that environment cannot run
#: (the CPU backend has no bf16 dot and no Mosaic kernel — fail-closed paths).
MECHANISM_ENV = {
    "AXIOM_COMPUTE_DTYPE": "fp32",
    "AXIOM_GEMM_FP8": "0",
    "AXIOM_MLA_PERSIST": "0",
    "AXIOM_MLA_DENSE_FLASH": "0",
}

#: The training environment the parity leg must run under (task invariants).
TRAINING_ENV = {
    "AXIOM_KDA_SOLVE": "jax",
    "AXIOM_KDA_CC_IMPL": "jax",
    "AXIOM_MLA_DENSE_FLASH": "0",
    "AXIOM_MASTER_DTYPE": "bf16",
    "AXIOM_MASTER_COMP": "kahan",
    "AXIOM_MLA_BWD_BF16": "1",
    "AXIOM_CE_BF16": "1",
    "AXIOM_COMPUTE_DTYPE": "bf16",
    "AXIOM_MLA_PERSIST": "1",
    "AXIOM_GEMM_FP8": "1",
    "AXIOM_MOE_BWD": "fused",
    "XLA_FLAGS": "--xla_gpu_autotune_level=1",
}

GPU_DEVICES = [d for d in jax.devices() if d.platform == "gpu"]
requires_gpu = pytest.mark.skipif(
    not GPU_DEVICES, reason="stateful decode measurement requires a CUDA device"
)


# --------------------------------------------------------------------------
# Helpers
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


def _parity_metrics(params, cfg, ids, *, max_len: int, chunk_size: int = 64):
    """Streaming-logit parity against ``model.forward`` over ``ids``."""
    stream = infer._stream_logits(
        params, cfg, ids, max_len=max_len, chunk_size=chunk_size,
        compile_cache_dir=None,
    )
    ref = model.forward(params, cfg, jnp.asarray(ids, dtype=jnp.int32)[None, :])[0]
    stream = jnp.asarray(stream)
    ref = jnp.asarray(ref)

    same_argmax = jnp.mean(jnp.argmax(stream, axis=-1) == jnp.argmax(ref, axis=-1))
    max_dlogit = jnp.max(jnp.abs(stream - ref))
    # Teacher-forced cross-entropy: position t predicts token t+1.
    targets = jnp.asarray(ids[1:], dtype=jnp.int32)
    def _ce(logits):
        logp = jax.nn.log_softmax(logits[:-1].astype(jnp.float32), axis=-1)
        return -jnp.mean(logp[jnp.arange(targets.shape[0]), targets])
    dce = jnp.abs(_ce(stream) - _ce(ref))
    return {
        "argmax": float(same_argmax),
        "max_dlogit": float(max_dlogit),
        "dce": float(dce),
    }


def _decode_timing(params, cfg, prompt_len: int, steps: int, *, max_len: int,
                   chunk_size: int = 64, seed: int = 0) -> dict:
    """Per-token decode time of the jitted step after prefill (compile warm)."""
    ids = [int(t) for t in jr.randint(jr.PRNGKey(seed), (prompt_len,), 0, cfg.vocab_size)]
    state = infer._init_decode_state(cfg, max_len=max_len)
    step, chunk = infer._get_step_fns(cfg, max_len=max_len, chunk_size=chunk_size)
    state, _ = infer._prefill(
        params, cfg, state, ids, chunk_size=chunk_size, step=step, chunk=chunk
    )
    token = jnp.asarray(ids[-1], dtype=jnp.int32)
    # Warm the single-token program too (prefill may have used only chunks).
    state, logits = step(params, state, token)
    logits.block_until_ready()

    t0 = time.perf_counter()
    for _ in range(steps):
        state, logits = step(params, state, token)
    logits.block_until_ready()
    dt = time.perf_counter() - t0
    return {"seconds": dt, "per_token": dt / steps}


# --------------------------------------------------------------------------
# Parity (criterion 3)
# --------------------------------------------------------------------------


@requires_gpu
def test_logits_parity_against_forward_l3_full():
    """l3-full, 256 tokens, the pinned training env (criterion 3)."""
    _assert_memory_pin()
    cfg = conftest.FULL_CONFIG
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [int(t) for t in jr.randint(jr.PRNGKey(1), (PARITY_SEQ_LEN,), 0, cfg.vocab_size)]

    with _env(TRAINING_ENV):
        m = _parity_metrics(params, cfg, ids, max_len=512)
    assert m["argmax"] >= ARGMATCH_MIN, m
    assert m["max_dlogit"] <= MAX_DLOGIT, m
    assert m["dce"] <= MAX_DCE_NATS, m


def test_logits_parity_small_config_cpu():
    """The same mechanism on the small acceptance config (CPU-runnable)."""
    cfg = conftest.small_config()
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [int(t) for t in jr.randint(jr.PRNGKey(1), (PARITY_SEQ_LEN,), 0, cfg.vocab_size)]

    with _env(MECHANISM_ENV):
        m = _parity_metrics(params, cfg, ids, max_len=PARITY_SEQ_LEN)
    assert m["argmax"] >= ARGMATCH_MIN, m
    assert m["max_dlogit"] <= MAX_DLOGIT, m
    assert m["dce"] <= MAX_DCE_NATS, m


@pytest.mark.skipif(
    bool(GPU_DEVICES),
    reason="token-level greedy equality is pinned on the fp32 CPU reference; "
    "the GPU criterion is the logits parity above, not token identity",
)
def test_generate_fast_greedy_matches_old_generate_on_tiny_config():
    """The old ``generate`` stays a working reference (it must not be edited)."""
    cfg = conftest.tiny_config()
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [1, 2, 3, 4, 5]
    with _env(MECHANISM_ENV):
        old = infer.generate(params, cfg, ids, 4, 0.0, 0)
        new = infer.generate_fast(params, cfg, ids, 4, 0.0, 0, max_len=64,
                                  compile_cache_dir=None)
    assert isinstance(new, list) and all(isinstance(t, int) for t in new)
    assert len(new) == len(old)
    # Greedy decode must agree token-for-token with the reference loop.
    assert new == old


# --------------------------------------------------------------------------
# Speed (criterion 1) and length independence (criterion 4)
# --------------------------------------------------------------------------


@requires_gpu
def test_decode_speed_32_tokens():
    """l3-full, batch 1: 32 decode steps <= 1.6 s after warm-up."""
    _assert_memory_pin()
    cfg = conftest.FULL_CONFIG
    params = model.init_params(jr.PRNGKey(0), cfg)
    t = _decode_timing(params, cfg, prompt_len=128, steps=SPEED_TOKENS, max_len=8192)
    print(f"decode: {t['per_token'] * 1e3:.1f} ms/token "
          f"({t['seconds']:.3f} s for {SPEED_TOKENS} tokens)")
    assert t["seconds"] <= SPEED_BUDGET_S, t
    assert t["per_token"] <= MS_PER_TOKEN_BUDGET, t


@requires_gpu
def test_decode_time_independent_of_context_length():
    """Per-token decode time at T=512 vs T=4096: ratio <= 1.2 (criterion 4)."""
    _assert_memory_pin()
    cfg = conftest.FULL_CONFIG
    params = model.init_params(jr.PRNGKey(0), cfg)
    short = _decode_timing(params, cfg, prompt_len=512, steps=SPEED_TOKENS, max_len=8192)
    long = _decode_timing(params, cfg, prompt_len=4096, steps=SPEED_TOKENS, max_len=8192)
    ratio = max(short["per_token"], long["per_token"]) / min(
        short["per_token"], long["per_token"]
    )
    print(f"context 512: {short['per_token'] * 1e3:.1f} ms/token; "
          f"context 4096: {long['per_token'] * 1e3:.1f} ms/token; ratio {ratio:.2f}")
    assert ratio <= LENGTH_RATIO_BUDGET, (short, long, ratio)


# --------------------------------------------------------------------------
# Persistent compilation cache (criterion 2)
# --------------------------------------------------------------------------

#: A 24-layer graph (same depth as l3-full) at a reduced width: long enough that
#: the first compilation is measurable, small enough for an acceptance test.
CACHE_CFG = dict(
    vocab_size=2048,
    hidden=256,
    num_layers=24,
    num_kda_layers=18,
    num_mla_layers=6,
    num_heads=2,
    head_dim=128,
    kda_dk=128,
    kda_dv=128,
    kda_decay_rank=32,
    kda_short_conv_kernel=4,
    mla_latent_dim=128,
    mla_head_dim=128,
    mlp_intermediate=512,
    moe_dense_layers=1,
    moe_latent_dim=128,
    moe_num_routed=6,
    moe_num_shared=2,
    moe_top_k=2,
    moe_expert_intermediate=64,
    moe_shared_intermediate=64,
    attnres_blocks=2,
    attnres_block_size=12,
    vit_hidden=32,
    vit_depth=1,
    vit_heads=2,
    vit_mlp=64,
    image_size=56,
    scan_layers=False,  # one unrolled program, no scan-of-units ambiguity
)

_CACHE_CHILD = r"""
import json, sys, time

import jax
import jax.numpy as jnp

from net import model
from net.config import ModelConfig
from net import infer

overrides = json.loads(sys.argv[1])
cache_dir = sys.argv[2]
infer._enable_compilation_cache(cache_dir)
cfg = ModelConfig(**overrides)
params = model.init_params(jax.random.PRNGKey(0), cfg)
state = infer._init_decode_state(cfg, max_len=64)
step, chunk = infer._get_step_fns(cfg, max_len=64, chunk_size=16)
token = jnp.asarray(1, dtype=jnp.int32)

# ``lower()`` traces + lowers (that part is not what the persistent cache
# removes); ``compile()`` is the compilation the criterion measures.
t0 = time.perf_counter()
lowered = step.lower(params, state, token)
trace_step = time.perf_counter() - t0
t0 = time.perf_counter()
lowered.compile()
compile_step = time.perf_counter() - t0

t0 = time.perf_counter()
lowered2 = chunk.lower(params, state, jnp.ones((16,), jnp.int32))
trace_chunk = time.perf_counter() - t0
t0 = time.perf_counter()
lowered2.compile()
compile_chunk = time.perf_counter() - t0

print(json.dumps({
    "kind": "time",
    "trace_step": trace_step, "compile_step": compile_step,
    "trace_chunk": trace_chunk, "compile_chunk": compile_chunk,
}))
"""


def _run_cache_child(cache_dir: Path) -> dict:
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # Same env gates in both children; the persistent cache key includes them.
    # On a GPU the real training graph is cached; on CPU the mechanism env,
    # because the CPU backend cannot execute (or even lower) the bf16/FP8 leg.
    if GPU_DEVICES:
        env.update({k: v for k, v in TRAINING_ENV.items()
                    if k != "AXIOM_MLA_PERSIST"})
        env["AXIOM_MLA_PERSIST"] = "0"  # no Mosaic kernel needed to compile
    else:
        env.update(MECHANISM_ENV)
    proc = subprocess.run(
        [sys.executable, "-c", _CACHE_CHILD, json.dumps(CACHE_CFG),
         str(cache_dir)],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError(f"child produced no result: {proc.stdout[-2000:]}{proc.stderr[-2000:]}")


def test_persistent_compilation_cache_second_process(tmp_path):
    """Second process with the same graph compiles in <= 5 s (criterion 2)."""
    cache_dir = tmp_path / "xla-cache"
    cache_dir.mkdir()
    first = _run_cache_child(cache_dir)
    second = _run_cache_child(cache_dir)
    first_compile = first["compile_step"] + first["compile_chunk"]
    second_compile = second["compile_step"] + second["compile_chunk"]
    print(f"compile: first={first_compile:.2f}s second={second_compile:.2f}s "
          f"(traces: first={first['trace_step'] + first['trace_chunk']:.2f}s "
          f"second={second['trace_step'] + second['trace_chunk']:.2f}s)")
    assert second["compile_step"] <= COMPILE_BUDGET_S, second
    assert second["compile_chunk"] <= COMPILE_BUDGET_S, second
    assert second_compile <= COMPILE_BUDGET_S, second
    if first_compile > COMPILE_BUDGET_S:
        # The criterion is meaningful only when the first compile is long;
        # then the cache hit must be visible as a large drop, not just < 5 s.
        assert second_compile <= first_compile / 2, (first, second)
