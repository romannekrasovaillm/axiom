"""ADR-061 stage A — stateful decode (native JAX fast path).

Acceptance criteria of ADR-061 / of the stage-A task:

* **parity** — the streaming logits (latent cache + carried KDA state) against
  ``model.forward`` over the same sequence, in the gate profile (ADR-013
  deterministic ops) and over distribution metrics rather than argmax:
  ΔCE <= 0.01 nat (main criterion), top-5 overlap >= 0.95, argmax >= 0.98
  (sanitary), max|Δlogit| <= 1.0 on bf16 (1e-3 on the fp32 mechanism leg);
* **speed** — 32 generated tokens at batch 1 in <= 1.6 s (<= 50 ms/token);
  stage A2 (k/v cache instead of the latent rebuild) tightens the per-token
  goal to <= 20 ms under the same methodology.  Both speed legs time the
  decode on the *deployed* weight storage: the parameters come from
  ``model.init_params`` (fp32) and are cast to ``cfg.pretrain_dtype`` (bf16
  for l3-full) before the measurement, because trained checkpoints are
  stored in that dtype and the decode is memory-bound on the weights — an
  fp32 store doubles the weight-read traffic and reports a false budget
  breach (25.3 vs 14.5 ms/token on the same A2 step, 19.11.2026);
* **length independence** — per-token decode time at context 512 vs 4096
  differs by <= 1.2x;
* **compilation cache** — a second process with the same graph compiles in
  <= 5 s (persistent XLA cache).

The delta to stage A (ADR-061) pins the decode to the non-FP8 path
(``compute_dtype.decode_no_fp8``): the FP8 leg's per-tensor scale depends on
the operand shape, so batch 1 cannot reproduce the training quantisation.
The tests below guard that mechanically (``AXIOM_GEMM_FP8=0`` and ``=1`` must
produce bit-identical decode logits) and add a bf16 parity leg on a trained
checkpoint, enabled by ``AXIOM_CKPT_PARITY=<step dir>``.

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
from pathlib import Path

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import conftest

from net import checkpoint, infer, model
from net.config import CONFIG_PATH, load_config

#: The measured contracts of the task (ADR-061 stage A).
MS_PER_TOKEN_BUDGET = 0.050
#: Stage A2 (k/v cache): the per-step rebuild of k/v over the whole prefix
#: (~155 GFLOP/token over the 6 MLA layers) disappears, so the decode is
#: memory-bound on the weights — the new goal is <= 20 ms/token at the same
#: methodology (ADR-061, stage A2 criterion).
MS_PER_TOKEN_BUDGET_A2 = 0.020
SPEED_TOKENS = 32
SPEED_BUDGET_S = MS_PER_TOKEN_BUDGET * SPEED_TOKENS  # 1.6 s
LENGTH_RATIO_BUDGET = 1.2
COMPILE_BUDGET_S = 5.0
PARITY_SEQ_LEN = 256
#: Sanitary argmax agreement (ADR-061, criterion 3).  Not the contract: on the
#: 160k vocabulary a disagreement is a near-tie (top1–top2 gap 0.004 / 0.007 /
#: 0.018 in the reference), so a 0.99 bound measured tie stability rather than
#: decoder correctness.  The distribution metrics below are the criterion.
ARGMATCH_MIN = 0.98
#: Mean overlap of the reference and streaming top-5 sets (ADR-061, 3):
#: the share of the five leading tokens the two graphs agree on, averaged over
#: positions.  Measured 0.9945 on the trained checkpoint, gate profile.
TOP5_MIN = 0.95
#: fp32 mechanism parity is strict: the decoder and ``model.forward`` run the
#: same precision, so only the reduction order may differ (CPU small config:
#: max|Δlogit| ≈ 9e-7; the GB10 full-config leg holds the same bound).  The
#: former 0.05 threshold was a bf16/FP8 tolerance, not this leg's contract.
MAX_DLOGIT_FP32 = 1e-3
#: bf16 parity on a *trained* checkpoint (different quantisation paths: the
#: decode is pinned to non-FP8, ``forward`` is called with ``AXIOM_GEMM_FP8=0``
#: for the same reason; bf16 rounding still separates the two graphs).
MAX_DLOGIT_BF16_CKPT = 1.0
MAX_DCE_NATS = 0.01
#: Opt-in switch of the trained-checkpoint leg: path to the *step* directory
#: (the one containing ``params/``).  Unset → the leg skips with a reason.
CKPT_PARITY_ENV = "AXIOM_CKPT_PARITY"

#: 256 реальных токенов W-потока (W/W-00002.bin, offset 531111424) — вход
#: checkpoint-parity.  Случайные ids здесь непригодны: CE 13,17 на обученном
#: чекпоинте — уровень случайного угадывания, распределение плоское, argmax
#: неустойчив по природе, и тест мерил бы OOD-нестабильность, а не декод.
PARITY_IDS_W = (
    495, 3905, 871, 629, 36878, 1557, 12402, 1611, 17, 846, 2476, 420, 1907, 307, 3022, 629,
    36878, 496, 4336, 53472, 15, 420, 495, 6644, 2414, 6270, 13526, 31856, 409, 9679, 357, 629,
    31856, 17, 202, 16, 2538, 2083, 629, 36878, 496, 28877, 1065, 272, 16437, 15, 2057, 1352, 947,
    31856, 357, 1200, 13526, 349, 619, 483, 272, 4273, 308, 688, 483, 272, 1404, 563, 834, 640, 733,
    994, 10584, 272, 4470, 301, 629, 36878, 17, 202, 2510, 3584, 1714, 14632, 262, 39086, 300, 262,
    26670, 34, 202, 77248, 420, 964, 1043, 7862, 367, 874, 307, 2509, 262, 16437, 300, 262, 13526,
    29, 2911, 1315, 307, 662, 544, 337, 307, 866, 262, 73397, 16437, 17, 3009, 272, 5643, 2745, 301,
    272, 7154, 10688, 420, 15, 9008, 272, 16437, 856, 272, 7154, 308, 1214, 8638, 272, 1358, 301,
    272, 7646, 1020, 272, 10366, 17, 202, 14893, 15, 1631, 629, 18027, 308, 7646, 406, 1020, 272,
    7084, 367, 272, 73397, 16437, 17, 11347, 15, 52140, 272, 24269, 481, 22251, 367, 1278, 9157,
    301, 272, 7646, 17, 202, 7344, 3584, 6114, 14632, 57819, 133853, 367, 5984, 82869, 34, 202,
    2776, 397, 262, 1878, 5248, 373, 936, 1710, 2509, 11718, 31856, 367, 598, 36878, 17, 3040, 936,
    662, 406, 357, 17641, 26296, 7199, 15, 1393, 2396, 4088, 373, 406, 495, 994, 790, 9756, 3601,
    17, 2911, 4065, 337, 373, 272, 31856, 994, 307, 2083, 272, 13526, 367, 629, 1845, 300, 58825,
    2529, 17, 202, 7700, 8815, 337, 373, 617, 868, 382, 262, 5635, 301, 1523, 19396, 39361, 15,
    7132, 272, 55690,
)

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

#: Trained-checkpoint leg: the training environment with the FP8 leg off, so
#: ``model.forward`` uses the same (non-FP8) quantisation mode the decode is
#: pinned to internally.  Any other training gate stays as measured.
CKPT_PARITY_ENV_MAP = {**TRAINING_ENV, "AXIOM_GEMM_FP8": "0"}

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
    # Top-5 overlap: ``argsort`` ascending, so ``[:, -5:]`` holds the five
    # leaders.  For each streaming top-5 token, check whether it appears
    # anywhere in the reference top-5 (set intersection, order-insensitive:
    # a swap of two tokens inside the top-5 does not lower the score), then
    # average over the five slots and over positions.
    top5_stream = jnp.argsort(stream, axis=-1)[:, -5:]
    top5_ref = jnp.argsort(ref, axis=-1)[:, -5:]
    in_ref_top5 = jnp.any(
        top5_stream[:, :, None] == top5_ref[:, None, :], axis=-1
    )
    top5 = jnp.mean(in_ref_top5.astype(jnp.float32))
    max_dlogit = jnp.max(jnp.abs(stream - ref))
    # Teacher-forced cross-entropy: position t predicts token t+1.
    targets = jnp.asarray(ids[1:], dtype=jnp.int32)
    def _ce(logits):
        logp = jax.nn.log_softmax(logits[:-1].astype(jnp.float32), axis=-1)
        return -jnp.mean(logp[jnp.arange(targets.shape[0]), targets])
    dce = jnp.abs(_ce(stream) - _ce(ref))
    return {
        "argmax": float(same_argmax),
        "top5": float(top5),
        "max_dlogit": float(max_dlogit),
        "dce": float(dce),
    }


def _assert_parity_contract(m: dict, *, max_dlogit: float) -> None:
    """ADR-061 criterion 3: distribution metrics first, argmax sanitary."""
    assert m["dce"] <= MAX_DCE_NATS, m
    assert m["top5"] >= TOP5_MIN, m
    assert m["argmax"] >= ARGMATCH_MIN, m
    assert m["max_dlogit"] <= max_dlogit, m


#: Repeats per context length.  The median over three runs absorbs a single
#: noisy sample, and both lengths are measured in the *same* child: the ratio is
#: a comparison of two GPU measurements, so cross-process state (5.7 GB of
#: checkpoint parameters, allocator fragmentation) drifted it up to 1.33.
TIMING_REPEATS = 3

#: Fresh-process timing leg.  The measurement must not share a process with
#: the other legs: the trained-checkpoint parity leg leaves 5.7 GB of parameters
#: plus allocator fragmentation behind, which inflated the 512-vs-4096 ratio to
#: 1.31 in a combined run (isolated: 1.01).  The child imports the suite's
#: ``conftest`` first — the single pinning point of backend selection, the CUDA
#: preload and ``jax_default_matmul_precision`` (ADR-010) — then ``net.infer``,
#: initialises the parameters, warms the jitted step and prints the median of
#: ``repeats`` timed runs (the first run is the warm-up and is not counted).
_TIMING_CHILD = r'''
"""Decode timing on the *deployed* weight storage.

``model.init_params`` returns fp32, while trained checkpoints are stored in
``cfg.pretrain_dtype`` (bf16 for l3-full).  The batch-1 decode is memory-bound
on the weights, so an fp32 store doubles the weight-read traffic and reports a
false budget breach (25.3 vs 14.5 ms/token on the same A2 step, 19.11.2026).
The parameters are therefore cast to the checkpoint dtype before the
measurement: the decode reads the same bytes the deployed checkpoint does.
"""
import json
import statistics
import sys
import time

sys.path.insert(0, sys.argv[1])  # net/tests: import the suite's conftest
import conftest  # noqa: F401,E402 — ADR-010 backend/preload/precision pins

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402

from net import checkpoint, infer, model  # noqa: E402
from net.config import ModelConfig  # noqa: E402

spec = json.loads(sys.argv[2])
cfg = ModelConfig()
params = model.init_params(jr.PRNGKey(0), cfg)
# Deployed storage dtype (see the docstring above): a trained checkpoint is an
# Orbax restore of these dtypes, not an fp32 init tree.  ``checkpoint.dtype_of``
# is the repo's canonical storage converter (``bf16`` -> ``jnp.bfloat16``); the
# literal ``jnp.dtype("bf16")`` is not understood by numpy/ml_dtypes.  Cast only
# the floating leaves — the tree stays structurally identical for the decode.
dtype = checkpoint.dtype_of(cfg.pretrain_dtype)  # bf16 for l3-full
params = jax.tree_util.tree_map(
    lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a,
    params,
)


def measure(prompt_len, steps, max_len, repeats):
    """Median decode time over ``repeats`` runs after one warm-up run.

    The prompt is prefilled once; every run (the discarded warm-up included)
    starts from a *copy* of that state (``step`` donates its state buffers), so
    all samples start at the same position.  Re-prefilling per run would add
    minutes on the 4096-token leg without changing what is measured.
    """
    chunk_size = 64
    ids = [int(t) for t in jr.randint(jr.PRNGKey(0), (prompt_len,), 0, cfg.vocab_size)]
    step, chunk = infer._get_step_fns(cfg, max_len=max_len, chunk_size=chunk_size)
    token = jnp.asarray(ids[-1], dtype=jnp.int32)
    prefilled, _ = infer._prefill(
        params, cfg, infer._init_decode_state(cfg, max_len=max_len), ids,
        chunk_size=chunk_size, step=step, chunk=chunk,
    )
    samples = []
    for run in range(repeats + 1):
        state = jax.tree_util.tree_map(jnp.copy, prefilled)
        # Warm the single-token program too (prefill may have used only chunks).
        state, logits = step(params, state, token)
        logits.block_until_ready()

        t0 = time.perf_counter()
        for _ in range(steps):
            state, logits = step(params, state, token)
        logits.block_until_ready()
        if run:  # run 0 is the warm-up
            samples.append(time.perf_counter() - t0)
    per_token = [dt / steps for dt in samples]
    return {
        "prompt_len": prompt_len,
        "seconds": statistics.median(samples),
        "per_token": statistics.median(per_token),
        "seconds_samples": samples,
        "per_token_samples": per_token,
    }


runs = [
    measure(n, spec["steps"], spec["max_len"], spec["repeats"])
    for n in spec["prompt_lens"]
]
medians = [run["per_token"] for run in runs]
print(json.dumps({
    "kind": "timing",
    "platforms": sorted({device.platform for device in jax.devices()}),
    "devices": [repr(device) for device in jax.devices()],
    "repeats": spec["repeats"],
    "runs": runs,
    "ratio": max(medians) / min(medians),
}))
'''


def _run_timing_child(prompt_lens: list[int], *, steps: int, max_len: int) -> dict:
    """Run the decode timing in one fresh process; return medians and ratio.

    The child inherits the parent's environment (same backend selection and env
    gates) but pins the GB10 memory rule explicitly: a JAX process that did not
    pin it is not a valid measurement (AD-7 / OOM 14.11.2026).  The child also
    casts the ``init_params`` tree to ``cfg.pretrain_dtype`` (bf16 for l3-full),
    the storage dtype of trained checkpoints: timing fp32 weights would measure
    a storage artefact — the doubled weight-read traffic — rather than the
    deployed decode.  All requested lengths are measured in this single child
    (warm-up + ``TIMING_REPEATS`` timed runs each) — the parent only starts the
    child and checks thresholds, so nothing measured here depends on what ran
    earlier in the pytest process.
    """
    env = dict(os.environ)
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.3"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    spec = json.dumps({
        "prompt_lens": prompt_lens,
        "steps": steps,
        "max_len": max_len,
        "repeats": TIMING_REPEATS,
    })
    proc = subprocess.run(
        [sys.executable, "-c", _TIMING_CHILD,
         str(Path(__file__).resolve().parent), spec],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    for line in proc.stdout.splitlines():
        if not line.startswith("{"):
            continue
        payload = json.loads(line)
        if payload.get("kind") != "timing":
            continue
        assert "gpu" in payload["platforms"], (
            "timing child did not get a CUDA device: "
            f"platforms={payload['platforms']} devices={payload['devices']}"
        )
        assert [run["prompt_len"] for run in payload["runs"]] == list(prompt_lens), payload
        assert payload["repeats"] == TIMING_REPEATS, payload
        return payload
    raise AssertionError(
        f"timing child produced no result: {proc.stdout[-2000:]}{proc.stderr[-2000:]}"
    )


# --------------------------------------------------------------------------
# Parity (criterion 3)
# --------------------------------------------------------------------------


@requires_gpu
def test_logits_parity_full_config_fp32_gpu():
    """l3-full, 256 tokens, fp32 without the FP8 leg (strict mechanism leg).

    The old full-config leg compared the decode against an FP8 reference on a
    *randomly initialised* model: its logits are flat (std ≈ 0.78), so argmax
    agreement measured instability of the argmax, not correctness.  This leg
    keeps the strict fp32 thresholds and removes the FP8/trained-checkpoint
    confound from the mechanism check.
    """
    _assert_memory_pin()
    cfg = conftest.FULL_CONFIG
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [int(t) for t in jr.randint(jr.PRNGKey(1), (PARITY_SEQ_LEN,), 0, cfg.vocab_size)]

    with _env(MECHANISM_ENV):
        m = _parity_metrics(params, cfg, ids, max_len=512)
    _assert_parity_contract(m, max_dlogit=MAX_DLOGIT_FP32)


@requires_gpu
def test_logits_parity_trained_checkpoint_bf16_gpu():
    """bf16 parity on a trained checkpoint (enabled by ``AXIOM_CKPT_PARITY``).

    The mechanism leg above runs fp32; this one measures the path the decoder
    is actually used on: bf16 with the training gates, a *trained* checkpoint,
    256 teacher-forced positions.  The decode is pinned to non-FP8 internally,
    so ``model.forward`` is called under ``AXIOM_GEMM_FP8=0`` — a matched
    quantisation mode.  Without the checkpoint path the leg skips: random
    initialisation cannot carry this criterion (flat logits), and a checkpoint
    is not part of the repository.
    """
    ckpt_root = os.environ.get(CKPT_PARITY_ENV)
    if not ckpt_root:
        pytest.skip(
            f"{CKPT_PARITY_ENV} не задан: укажите каталог чекпойнта "
            "(шаг, содержащий params/), например "
            "/home/roman/gb10-shared/diag-ckpts/step-00044100"
        )
    _assert_memory_pin()
    ckpt_root = Path(ckpt_root)
    params_dir = ckpt_root / "params"
    if not params_dir.is_dir():
        pytest.fail(
            f"{CKPT_PARITY_ENV}={ckpt_root}: нет каталога params/",
            pytrace=False,
        )
    cfg = load_config(CONFIG_PATH)
    structure = model.init_params(jr.PRNGKey(0), cfg)
    params = checkpoint.load_checkpoint(params_dir, target=structure)
    # Real W-stream tokens, not random ids: on a trained checkpoint random ids
    # are OOD (CE ≈ 13.17, flat distribution) and their argmax is unstable by
    # nature — the leg would measure that, not the decode.
    ids = list(PARITY_IDS_W)

    with _env(CKPT_PARITY_ENV_MAP):
        m = _parity_metrics(params, cfg, ids, max_len=512)
    print(f"checkpoint parity ({ckpt_root.name}): {m}")
    _assert_parity_contract(m, max_dlogit=MAX_DLOGIT_BF16_CKPT)


def test_logits_parity_small_config_cpu():
    """The same mechanism on the small acceptance config (CPU-runnable)."""
    cfg = conftest.small_config()
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [int(t) for t in jr.randint(jr.PRNGKey(1), (PARITY_SEQ_LEN,), 0, cfg.vocab_size)]

    with _env(MECHANISM_ENV):
        m = _parity_metrics(params, cfg, ids, max_len=PARITY_SEQ_LEN)
    _assert_parity_contract(m, max_dlogit=MAX_DLOGIT_FP32)


def test_decode_logits_invariant_to_fp8_gate():
    """The decode step is pinned to non-FP8: ``AXIOM_GEMM_FP8`` changes no bit.

    Mechanical guard for ``compute_dtype.decode_no_fp8`` (ADR-061 stage A).
    ``_stream_logits`` traces the whole step inside the scope, so the two
    traces — one with the FP8 leg off, one with it on — must produce identical
    graphs and therefore bit-identical logits.  If the pinning is removed, the
    ``=1`` leg takes ``_gemm_fp8_forward`` and the assertion fails (on CPU the
    fp8 dot does not even lower, so the trace errors instead of silently
    passing).  Runs on any backend; the small config keeps it cheap.
    """
    cfg = conftest.small_config()
    params = model.init_params(jr.PRNGKey(0), cfg)
    ids = [int(t) for t in jr.randint(jr.PRNGKey(1), (16,), 0, cfg.vocab_size)]

    with _env({**MECHANISM_ENV, "AXIOM_GEMM_FP8": "0"}):
        off = infer._stream_logits(
            params, cfg, ids, max_len=32, compile_cache_dir=None
        )
    with _env({**MECHANISM_ENV, "AXIOM_GEMM_FP8": "1"}):
        on = infer._stream_logits(
            params, cfg, ids, max_len=32, compile_cache_dir=None
        )
    off = jnp.asarray(off)
    on = jnp.asarray(on)
    max_d = float(jnp.max(jnp.abs(off - on)))
    assert jnp.array_equal(off, on), (
        "декод не пиннится на non-FP8: логиты при AXIOM_GEMM_FP8=0 и =1 "
        f"разошлись, max|Δ|={max_d}"
    )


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
    """l3-full, batch 1: 32 decode steps <= 1.6 s after warm-up.

    Measured in one fresh process (``_run_timing_child``), median of
    ``TIMING_REPEATS`` runs after the warm-up run, so the verdict depends
    neither on which legs ran earlier in the pytest process nor on a single
    noisy sample.  The weights are the deployed storage dtype
    (``cfg.pretrain_dtype``, bf16), not the fp32 ``init_params`` tree.
    """
    _assert_memory_pin()
    payload = _run_timing_child([128], steps=SPEED_TOKENS, max_len=8192)
    t, = payload["runs"]
    print(f"decode: {t['per_token'] * 1e3:.1f} ms/token median "
          f"({t['seconds']:.3f} s for {SPEED_TOKENS} tokens; "
          f"{TIMING_REPEATS} runs: {[round(s, 4) for s in t['seconds_samples']]})")
    assert t["seconds"] <= SPEED_BUDGET_S, t
    assert t["per_token"] <= MS_PER_TOKEN_BUDGET, t


@requires_gpu
def test_decode_time_independent_of_context_length():
    """Per-token decode time at T=512 vs T=4096: ratio <= 1.2 (criterion 4).

    Both lengths are measured in one *fresh* process — warm-up plus a median of
    ``TIMING_REPEATS`` runs each.  The ratio compares two GPU measurements, so
    cross-process state (a checkpoint leg that ran earlier leaves 5.7 GB of
    parameters + allocator fragmentation) distorted it up to 1.33; the gate
    profile measures 1.017.
    """
    _assert_memory_pin()
    payload = _run_timing_child([512, 4096], steps=SPEED_TOKENS, max_len=8192)
    runs = {run["prompt_len"]: run for run in payload["runs"]}
    short, long = runs[512], runs[4096]
    ratio = payload["ratio"]
    print(f"context 512: {short['per_token'] * 1e3:.1f} ms/token; "
          f"context 4096: {long['per_token'] * 1e3:.1f} ms/token; "
          f"ratio {ratio:.3f} ({TIMING_REPEATS} runs each)")
    assert ratio <= LENGTH_RATIO_BUDGET, (short, long, ratio)


@requires_gpu
def test_decode_speed_stage_a2():
    """ADR-061 stage A2 (k/v cache): <= 20 ms/token at every measured context.

    Same methodology as the stage-A speed legs — one fresh process, one warm-up
    plus the median of ``TIMING_REPEATS`` runs, 32 decode steps at batch 1 — but
    with the stage-A2 budget: the MLA layer no longer rebuilds k/v over the
    whole ``max_len`` cache on every step (that rebuild was ~155 GFLOP/token
    over the 6 MLA layers, more than reading every weight once), so the step is
    memory-bound on the weights.  The reference context 128 is measured together
    with the length pair 512/4096; the 512-vs-4096 ratio must stay <= 1.2.
    The weights are the deployed storage dtype (``cfg.pretrain_dtype``, bf16),
    not the fp32 ``init_params`` tree: the fp32 leg measured 25.3 ms/token on
    the same A2 step and breached the budget on storage dtype alone.
    """
    _assert_memory_pin()
    payload = _run_timing_child([128, 512, 4096], steps=SPEED_TOKENS,
                                max_len=8192)
    runs = {run["prompt_len"]: run for run in payload["runs"]}
    short, long = runs[512], runs[4096]
    ratio = long["per_token"] / short["per_token"]
    print(f"stage A2 decode: 128 -> {runs[128]['per_token'] * 1e3:.1f} ms/token; "
          f"512 -> {short['per_token'] * 1e3:.1f} ms/token; "
          f"4096 -> {long['per_token'] * 1e3:.1f} ms/token; ratio {ratio:.3f} "
          f"({TIMING_REPEATS} runs each)")
    for run in payload["runs"]:
        assert run["per_token"] <= MS_PER_TOKEN_BUDGET_A2, run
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
