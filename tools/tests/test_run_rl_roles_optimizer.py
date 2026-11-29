"""Тесты шага оптимизатора RLVR (finding-34): носитель, чекпойнт, провайдеры.

Блок ``ToyBackend`` проверяет механику шага без ML-стека: батч роллаутов
(``prompt_ids``/``response_ids``/``rewards``/``logp_old``) → logp_new →
преимущества ADR-085 → клиппированный IS → градиент → обновление, а также
контракт чекпойнта (запись/чтение/``tree_hash``) и детерминизм по сиду.
Блок ``jax`` (host-only) повторяет то же на настоящем носителе ``net/``:
2 слоя, vocab 32, orbax-чекпойнт.

HTTP-провайдер проверяется локальным ``http.server``: клиент не тянет jax и
разбирает ответ фасада ``env.pocket_server``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_rl_roles as rl  # noqa: E402

HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9_.-]+/")


# --------------------------------------------------------------------------- #
# Контракт записей и игрушечный носитель шага (без jax)
# --------------------------------------------------------------------------- #


def r9_content(status: str = "complete") -> str:
    return json.dumps(
        {
            "status": status,
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
    )


def r9_record(record_id: str, expected_status: str = "complete") -> dict:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "user", "content": "Задача."},
            {"role": "assistant", "content": r9_content(expected_status), "assistant_mask": 1},
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": expected_status},
            "prompt_ids": [1, 2, 3],
            "response_ids": [4, 5, 6],
        },
    }


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


class ToyBackend:
    """Игрушечная политика: ``logits = W[prev] + b``, V=32, чистый Python.

    Реализует тот же протокол, что :class:`rl.JaxPolicyBackend`, поэтому
    общий :class:`rl.PolicyOptimizer` проверяется целиком: преимущества,
    клиппированный IS, накопление градиента, обновление, чекпойнт и
    детерминизм — без jax и без net/.  ``pad_bucket`` принимается тем же
    контрактом, что у jax-носителя, и явно игнорируется: паддинг — забота
    настоящего носителя, песочница проверяет механику шага.
    """

    name = "toy/"

    def __init__(self, vocab_size: int = 32, pad_bucket: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_bucket = max(0, int(pad_bucket))

    def init_params(self, seed: int) -> dict:
        rng = random.Random(int(seed))
        size = self.vocab_size
        return {
            "W": [[rng.uniform(-0.1, 0.1) for _ in range(size)] for _ in range(size)],
            "b": [rng.uniform(-0.1, 0.1) for _ in range(size)],
        }

    def init_state(self, params) -> dict:
        return {"steps": 0}

    @staticmethod
    def _logsumexp(values: list[float]) -> float:
        top = max(values)
        return top + math.log(sum(math.exp(value - top) for value in values))

    def _logits(self, params: dict, previous: int) -> list[float]:
        return [
            params["W"][previous][index] + params["b"][index]
            for index in range(self.vocab_size)
        ]

    def logprobs(self, params, prompt_ids, response_ids):
        logps: list[float] = []
        entropies: list[float] = []
        previous = int(prompt_ids[-1])
        for token in response_ids:
            logits = self._logits(params, previous)
            lse = self._logsumexp(logits)
            probabilities = [math.exp(value - lse) for value in logits]
            logps.append(logits[int(token)] - lse)
            entropies.append(
                -sum(p * math.log(p) for p in probabilities if p > 0.0)
            )
            previous = int(token)
        return logps, entropies

    def clone_params(self, params) -> dict:
        """Немедленная копия параметров (якорь ``ref_params``)."""
        return {"W": [row[:] for row in params["W"]], "b": list(params["b"])}

    def masked_logprobs(self, params, prompt_ids, response_ids, allowed_mask):
        """``logp_raw − logZ_allowed`` по токенам ответа (якорь ``masked_pg``)."""
        logps: list[float] = []
        previous = int(prompt_ids[-1])
        for index, token in enumerate(response_ids):
            logits = self._logits(params, previous)
            lse = self._logsumexp(logits)
            q = [value - lse for value in logits]
            row = allowed_mask[index]
            allowed_q = [q[v] for v in range(self.vocab_size) if row[v]]
            if not allowed_q:
                raise rl.StageError("toy masked_logprobs: пустая allowed-маска")
            logps.append(q[int(token)] - self._logsumexp(allowed_q))
            previous = int(token)
        return logps

    def loss_and_grad(
        self,
        params,
        prompt_ids,
        response_ids,
        logp_old,
        token_advantages,
        total_tokens,
        clip_ratio,
        loss_fn,
    ):
        size = self.vocab_size
        grad_w = [[0.0] * size for _ in range(size)]
        grad_b = [0.0] * size
        loss_sum = 0.0
        clipped = 0.0
        ratio_sum = 0.0
        entropy_sum = 0.0
        pg_sum = 0.0
        previous = int(prompt_ids[-1])
        for token, old, advantage in zip(
            response_ids, logp_old, token_advantages
        ):
            token = int(token)
            logits = self._logits(params, previous)
            lse = self._logsumexp(logits)
            logp = logits[token] - lse
            probabilities = [math.exp(value - lse) for value in logits]
            ratio = math.exp(logp - float(old))
            ratio_sum += ratio
            outside = ratio < 1.0 - clip_ratio or ratio > 1.0 + clip_ratio
            if outside:
                clipped += 1.0
            if loss_fn == "importance_sampling":
                objective = ratio * float(advantage)
                d_objective = float(advantage) * ratio
            else:
                clipped_ratio = min(
                    max(ratio, 1.0 - clip_ratio), 1.0 + clip_ratio
                )
                raw = ratio * float(advantage)
                bounded = clipped_ratio * float(advantage)
                if raw <= bounded:
                    objective = raw
                    d_objective = float(advantage) * ratio
                else:
                    objective = bounded
                    d_objective = 0.0
            loss_sum += objective
            pg_sum += float(advantage) * logp
            factor = -d_objective / float(total_tokens)
            for index in range(size):
                one_hot = 1.0 if index == token else 0.0
                gradient = factor * (one_hot - probabilities[index])
                grad_w[previous][index] += gradient
                grad_b[index] += gradient
            entropy_sum += -sum(
                p * math.log(p) for p in probabilities if p > 0.0
            )
            previous = token
        return (
            -loss_sum / float(total_tokens),
            {"W": grad_w, "b": grad_b},
            {
                "entropy_sum": entropy_sum,
                "clipped_tokens": clipped,
                "ratio_sum": ratio_sum,
                "pg_sum": pg_sum,
                "tokens": float(len(response_ids)),
            },
        )

    def masked_loss_and_grad(
        self,
        params,
        prompt_ids,
        response_ids,
        token_advantages,
        allowed_mask,
        total_tokens,
    ):
        """``masked_pg`` в песочнице: лосс и градиент по маске allowed.

        Лосс ``−(1/N) Σ A·(q_a − logZ)``, где ``q`` — лог-софтмакс по всему
        словарю, а ``logZ = logsumexp_{v∈allowed} q_v``; градиент по логитам
        выведен аналитически: ``−(A/N)·(1[v=a] − π_masked_v)``.  Маска может
        быть списком строк (n_resp × vocab); строки вне ответа не входят.
        """
        size = self.vocab_size
        grad_w = [[0.0] * size for _ in range(size)]
        grad_b = [0.0] * size
        loss_sum = 0.0
        entropy_sum = 0.0
        mask_term_sum = 0.0
        masked_logp_sum = 0.0
        pg_sum = 0.0
        previous = int(prompt_ids[-1])
        for index, (token, advantage) in enumerate(
            zip(response_ids, token_advantages)
        ):
            token = int(token)
            row = allowed_mask[index]
            logits = self._logits(params, previous)
            total_logz = self._logsumexp(logits)
            q = [value - total_logz for value in logits]
            allowed_q = [q[v] for v in range(size) if row[v]]
            if not allowed_q:
                raise rl.StageError("toy masked_pg: пустая allowed-маска")
            logz = self._logsumexp(allowed_q)
            masked_logp = q[token] - logz
            masked_probs = [
                math.exp(q[v] - logz) if row[v] else 0.0 for v in range(size)
            ]
            entropy_sum += -sum(
                probability * (q[v] - logz)
                for v, probability in enumerate(masked_probs)
                if probability > 0.0
            )
            loss_sum += float(advantage) * masked_logp
            mask_term_sum += logz
            masked_logp_sum += masked_logp
            pg_sum += float(advantage) * q[token]
            coefficient = -float(advantage) / float(total_tokens)
            for value in range(size):
                one_hot = 1.0 if value == token else 0.0
                gradient = coefficient * (one_hot - masked_probs[value])
                grad_w[previous][value] += gradient
                grad_b[value] += gradient
            previous = token
        return (
            -loss_sum / float(total_tokens),
            {"W": grad_w, "b": grad_b},
            {
                "entropy_sum": entropy_sum,
                "mask_term_sum": mask_term_sum,
                "masked_logp_sum": masked_logp_sum,
                "pg_sum": pg_sum,
                "tokens": float(len(response_ids)),
            },
        )

    def add_grads(self, total, grads):
        if total is None:
            return {
                "W": [row[:] for row in grads["W"]],
                "b": list(grads["b"]),
            }
        return {
            "W": [
                [a + b for a, b in zip(row_a, row_b)]
                for row_a, row_b in zip(total["W"], grads["W"])
            ],
            "b": [a + b for a, b in zip(total["b"], grads["b"])],
        }

    def scale_grads(self, grads, factor: float):
        return {
            "W": [[value * factor for value in row] for row in grads["W"]],
            "b": [value * factor for value in grads["b"]],
        }

    def grad_norm(self, grads) -> float:
        total = sum(value * value for row in grads["W"] for value in row)
        total += sum(value * value for value in grads["b"])
        return math.sqrt(total)

    def apply(self, params, grads, state, lr: float):
        new_w = [
            [
                params["W"][i][j] - lr * grads["W"][i][j]
                for j in range(self.vocab_size)
            ]
            for i in range(self.vocab_size)
        ]
        new_b = [
            params["b"][j] - lr * grads["b"][j]
            for j in range(self.vocab_size)
        ]
        return {"W": new_w, "b": new_b}, {"steps": state["steps"] + 1}

    def tree_hash(self, params) -> str:
        digest = hashlib.sha256()
        for row in params["W"]:
            for value in row:
                digest.update(struct.pack("<d", float(value)))
        for value in params["b"]:
            digest.update(struct.pack("<d", float(value)))
        return digest.hexdigest()

    def save(self, params, state, directory: Path, meta: dict) -> dict:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "params.json").write_text(
            json.dumps(params, sort_keys=True), encoding="utf-8"
        )
        payload = dict(meta)
        payload.update(
            {
                "tree_hash": self.tree_hash(params),
                "optimizer_tree_hash": hashlib.sha256(
                    json.dumps(state, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "format": "toy-json",
                "path": str(directory),
            }
        )
        (directory / "meta.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return payload

    def load(self, directory: Path, target):
        data = json.loads((Path(directory) / "params.json").read_text(encoding="utf-8"))
        return {"W": data["W"], "b": data["b"]}


def make_group(
    rewards: list[float],
    *,
    prompt_id: str = "p0",
    with_ids: bool = True,
    response_base: int = 4,
) -> rl.GroupResult:
    rollouts = []
    for index, reward in enumerate(rewards):
        spec = rl.RolloutSpec(
            content="",
            prompt_ids=(1, 2, 3) if with_ids else (),
            response_ids=(response_base + index, 5, 6) if with_ids else (),
        )
        rollouts.append(
            rl.Rollout(
                prompt_id=prompt_id,
                role="r9",
                content="",
                stop_reason="eos",
                expected=None,
                user_text="",
                reward=float(reward),
                spec=spec,
            )
        )
    return rl.GroupResult(
        prompt_id=prompt_id,
        rollouts=rollouts,
        attempts=1,
        constant_attempts=0,
        constant=False,
        viable=True,
        clamped=0,
        generated_rollouts=len(rollouts),
    )


class MixedProvider(rl.Provider):
    """Роллауты с токенными id; награда — из механического валидатора по контенту."""

    def __init__(self, *, with_ids: bool = True) -> None:
        self.with_ids = with_ids

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        specs = []
        for index in range(k):
            content = (
                r9_content("complete") if index % 2 == 0 else r9_content("blocked")
            )
            specs.append(
                rl.RolloutSpec(
                    content=content,
                    prompt_ids=(1, 2, 3) if self.with_ids else (),
                    response_ids=((4 + index), 5, 6) if self.with_ids else (),
                )
            )
        return specs


# --------------------------------------------------------------------------- #
# CLI и кассета
# --------------------------------------------------------------------------- #


def test_optimizer_flags_default_off_and_provider_auto():
    args = rl.parse_args([])
    assert args.optimizer == "off"
    assert args.provider == "auto"
    assert args.model_preset == "config"
    assert args.model_config == rl.DEFAULT_MODEL_CONFIG
    assert args.policy_init == "checkpoint"
    assert args.checkpoint_every == 0
    assert args.grad_clip == 0.0


def test_cassette_reads_token_ids_and_error(tmp_path):
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text(
        json.dumps(
            {
                "prompt_id": "p0",
                "attempt": 0,
                "sample_index": 0,
                "content": r9_content("complete"),
                "prompt_ids": [1, 2, 3],
                "response_ids": [4, 5, 6],
                "logprobs_old": [-0.1, -0.2, -0.3],
                "error": None,
            }
        )
        + "\n"
        + json.dumps(
            {
                "prompt_id": "p0",
                "attempt": 0,
                "sample_index": 1,
                "content": "",
                "gen_ids": [7, 8],
                "error": "HTTP 500",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    provider = rl.CassetteProvider.from_jsonl(cassette)
    prompt = rl.Prompt(
        id="p0",
        role="r9",
        messages=({"role": "user", "content": "x"},),
        user_text="x",
        expected={"status": "complete"},
    )
    specs = provider.generate(prompt, 2, seed=1, step=0, attempt=0, prompt_index=0)
    assert specs[0].prompt_ids == (1, 2, 3)
    assert specs[0].response_ids == (4, 5, 6)
    assert specs[0].logprobs_old == (-0.1, -0.2, -0.3)
    assert specs[0].error is None
    assert specs[1].response_ids == (7, 8)
    assert specs[1].error == "HTTP 500"


# --------------------------------------------------------------------------- #
# HTTP-провайдер (фасад env.pocket_server, OpenAI-совместимый)
# --------------------------------------------------------------------------- #


class _Handler(BaseHTTPRequestHandler):
    payloads: list[dict] = []
    status = 200
    content = r9_content("complete")

    def log_message(self, *args):  # тишина в выводе теста
        return

    def do_POST(self):  # noqa: N802 — имя метода HTTP
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).payloads.append(body)
        if type(self).status != 200:
            raw = b'{"error": "boom"}'
            self.send_response(type(self).status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        response = {
            "choices": [
                {
                    "message": {"content": type(self).content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        raw = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_http_provider_roundtrip_and_seed_determinism():
    _Handler.payloads = []
    _Handler.status = 200
    server, thread = _server(_Handler)
    try:
        provider = rl.HTTPProvider(
            f"http://127.0.0.1:{server.server_port}/v1",
            model="m",
            max_new_tokens=8,
            temperature=1.0,
        )
        prompt = rl.Prompt(
            id="p0",
            role="r9",
            messages=({"role": "user", "content": "x"},),
            user_text="x",
            expected={"status": "complete"},
        )
        first = provider.generate(
            prompt, 2, seed=11, step=0, attempt=0, prompt_index=0
        )
        second = provider.generate(
            prompt, 2, seed=11, step=0, attempt=0, prompt_index=0
        )
        assert [spec.content for spec in first] == [
            r9_content("complete"),
            r9_content("complete"),
        ]
        assert first[0].truncated is False
        assert first[0].context_tokens == 10
        assert first[0].tokens_per_sec and first[0].tokens_per_sec > 0
        assert first[0].error is None
        seeds_first = [item["seed"] for item in _Handler.payloads[:2]]
        seeds_second = [item["seed"] for item in _Handler.payloads[2:4]]
        assert seeds_first == seeds_second
        assert seeds_first[0] != seeds_first[1]
        assert _Handler.payloads[0]["max_tokens"] == 8
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_provider_http_error_is_parse_error():
    _Handler.payloads = []
    _Handler.status = 500
    server, thread = _server(_Handler)
    try:
        provider = rl.HTTPProvider(
            f"http://127.0.0.1:{server.server_port}/v1", model="m"
        )
        prompt = rl.Prompt(
            id="p0",
            role="r9",
            messages=({"role": "user", "content": "x"},),
            user_text="x",
            expected={"status": "complete"},
        )
        specs = provider.generate(
            prompt, 1, seed=1, step=0, attempt=0, prompt_index=0
        )
        assert specs[0].content == ""
        assert specs[0].error and "HTTP 500" in specs[0].error
        assert rl.classify_stop_reason(specs[0].content) == "parse_error"
    finally:
        _Handler.status = 200
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# --------------------------------------------------------------------------- #
# Шаг оптимизатора на игрушечном носителе
# --------------------------------------------------------------------------- #


def test_toy_optimizer_two_steps_update_checkpoint_and_determinism(tmp_path):
    backend = ToyBackend(vocab_size=32)
    optimizer = rl.PolicyOptimizer(
        backend=backend, seed=7, lr=0.5, clip_ratio=0.2, loss_fn="clipped_is"
    )
    before = optimizer.tree_hash()
    groups = [make_group([1.0, 0.0, 1.0, 0.0])]
    first = optimizer.step_groups(groups, step=0)
    second = optimizer.step_groups(groups, step=1)
    after = optimizer.tree_hash()
    for metrics in (first, second):
        assert metrics["status"] == "ok"
        assert math.isfinite(metrics["loss"])
        assert math.isfinite(metrics["grad_norm"])
        assert metrics["grad_norm"] > 0.0
        assert math.isfinite(metrics["entropy"])
        assert math.isfinite(metrics["pg_loss"])
        assert 0.0 <= metrics["clip_frac"] <= 1.0
        assert metrics["rollouts_updated"] == 4
        assert metrics["tokens"] == 12
    assert after != before

    checkpoint = tmp_path / "ckpt"
    meta = optimizer.save(checkpoint, step=2)
    assert meta["tree_hash"] == after
    assert json.loads((checkpoint / "meta.json").read_text(encoding="utf-8"))[
        "tree_hash"
    ] == after
    restored = backend.load(checkpoint, backend.init_params(7))
    assert backend.tree_hash(restored) == after

    replay = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32),
        seed=7,
        lr=0.5,
        clip_ratio=0.2,
        loss_fn="clipped_is",
    )
    replay.step_groups(groups, step=0)
    replay.step_groups(groups, step=1)
    assert replay.tree_hash() == after

    other = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32),
        seed=8,
        lr=0.5,
        clip_ratio=0.2,
        loss_fn="clipped_is",
    )
    other.step_groups(groups, step=0)
    other.step_groups(groups, step=1)
    assert other.tree_hash() != after


def test_toy_optimizer_without_ids_is_fail_closed():
    backend = ToyBackend(vocab_size=32)
    optimizer = rl.PolicyOptimizer(backend=backend, seed=7, lr=0.5)
    before = optimizer.tree_hash()
    metrics = optimizer.step_groups([make_group([1.0, 0.0], with_ids=False)], step=0)
    assert metrics["status"] == "no_token_ids"
    assert metrics["rollouts_updated"] == 0
    assert optimizer.steps_updated == 0
    assert optimizer.tree_hash() == before


# --------------------------------------------------------------------------- #
# Замороженный якорь (--beta > 0, итерация №2): ref_params/ref_logprobs
# --------------------------------------------------------------------------- #


def _tiny_anchor_optimizer(**overrides) -> "rl.PolicyOptimizer":
    """Tiny-носитель net/ (host-only) с пином сида; ``beta`` — из overrides."""
    return rl.PolicyOptimizer(
        rl.tiny_model_config(), seed=1337, lr=1e-3, **overrides
    )


def test_anchor_ref_logprobs_equal_initial_policy_logprobs():
    """(а) β>0: ref_logprobs — logp стартовых параметров (прямой вызов до шага)."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    import numpy as np

    optimizer = _tiny_anchor_optimizer(beta=0.1)
    backend = optimizer.backend
    assert optimizer.ref_params is not None
    initial = backend.clone_params(optimizer.params)
    groups = [make_group([1.0, 0.0, 1.0, 0.0])]
    expected = [
        backend.logprobs(
            initial, rollout.spec.prompt_ids, rollout.spec.response_ids
        )[0]
        for rollout in groups[0].rollouts
    ]
    metrics = optimizer.step_groups(groups, step=0)
    assert metrics["status"] == "ok"
    for rollout, want in zip(groups[0].rollouts, expected):
        assert len(rollout.spec.ref_logprobs) == len(want)
        assert len(want) == len(rollout.spec.response_ids)
        np.testing.assert_allclose(
            np.asarray(rollout.spec.ref_logprobs),
            np.asarray(want),
            rtol=1e-5,
            atol=1e-5,
        )


def test_anchor_beta_changes_second_step_update():
    """(б) шаг при β=0,1 отличается от шага при β=0 (веса после шагов).

    На первом шаге политика совпадает с якорем (KL = 0), поэтому веса
    совпадают; расхождение даёт второй шаг.
    """
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    with_beta = _tiny_anchor_optimizer(beta=0.1)
    without_beta = _tiny_anchor_optimizer(beta=0.0)
    assert with_beta.ref_params is not None
    assert without_beta.ref_params is None
    assert with_beta.ref_tree_hash == without_beta.tree_hash_before
    assert with_beta.tree_hash_before == without_beta.tree_hash_before

    with_beta.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=0)
    without_beta.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=0)
    assert with_beta.tree_hash() == without_beta.tree_hash()

    with_beta.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=1)
    without_beta.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=1)
    assert with_beta.steps_updated == without_beta.steps_updated == 2
    assert with_beta.tree_hash() != without_beta.tree_hash()


def test_anchor_ref_kl_mean_finite_and_nonnegative():
    """(в) ref_kl_mean конечен и неотрицателен (на первом шаге ровно 0)."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    optimizer = _tiny_anchor_optimizer(beta=0.1)
    first = optimizer.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=0)
    assert first["ref_kl_mean"] is not None
    assert math.isfinite(first["ref_kl_mean"])
    assert first["ref_kl_mean"] >= 0.0
    assert first["ref_kl_mean"] == pytest.approx(0.0, abs=1e-6)
    second = optimizer.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=1)
    assert second["ref_kl_mean"] is not None
    assert math.isfinite(second["ref_kl_mean"])


def test_anchor_ref_params_frozen_after_steps():
    """(г) якорь не меняется: ref_tree_hash совпадает с tree_hash_before."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    optimizer = _tiny_anchor_optimizer(beta=0.1)
    before = optimizer.tree_hash_before
    ref_hash = optimizer.ref_tree_hash
    assert ref_hash == before
    optimizer.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=0)
    optimizer.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=1)
    assert optimizer.tree_hash() != before
    assert optimizer.ref_tree_hash == before == ref_hash
    assert optimizer.backend.tree_hash(optimizer.ref_params) == before
    assert optimizer.anchor_block() == {
        "enabled": True,
        "beta": 0.1,
        "ref_tree_hash": before,
    }


def test_jax_masked_pg_anchor_ref_logprobs_match_mask():
    """masked_pg: ref_logprobs под ref_params = ``logp_raw − logZ`` (маска)."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    import numpy as np

    cfg = rl.tiny_model_config()
    optimizer = rl.PolicyOptimizer(
        cfg,
        seed=1337,
        lr=1e-3,
        beta=0.1,
        objective="masked_pg",
        mask_fn=_no_mask_penalty,
    )
    backend = optimizer.backend
    groups = [make_group([1.0, 0.0, 1.0, 0.0])]
    expected = []
    for rollout in groups[0].rollouts:
        mask = _no_mask_penalty(rollout)
        expected.append(
            backend.masked_logprobs(
                optimizer.ref_params,
                rollout.spec.prompt_ids,
                rollout.spec.response_ids,
                mask,
            )
        )
    metrics = optimizer.step_groups(groups, step=0)
    assert metrics["status"] == "ok"
    assert metrics["ref_kl_mean"] == pytest.approx(0.0, abs=1e-5)
    for rollout, want in zip(groups[0].rollouts, expected):
        assert len(rollout.spec.ref_logprobs) == len(want)
        np.testing.assert_allclose(
            np.asarray(rollout.spec.ref_logprobs),
            np.asarray(want),
            rtol=1e-5,
            atol=1e-5,
        )
    assert optimizer.ref_tree_hash == optimizer.tree_hash_before


# --------------------------------------------------------------------------- #
# Интеграция run_stage: обновление, чекпойнт, golden «до != после»
# --------------------------------------------------------------------------- #


def _stage_args(tmp_path: Path, train: Path, golden: Path) -> "rl.argparse.Namespace":
    return rl.parse_args(
        [
            "--train", str(train),
            "--golden", str(golden),
            "--repo-root", str(tmp_path),
            "--out", "out",
            "--checkpoint-dir", "checkpoint",
            "--preflight-gate", "off",
            "--group-size", "2",
            "--prompts-per-step", "1",
            "--steps", "2",
            "--eval-every", "1",
            "--optimizer", "on",
            "--policy-init", "random",
        ]
    )


def test_run_stage_optimizer_updates_and_golden_before_after(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = _stage_args(tmp_path, train, golden)
    backend = ToyBackend(vocab_size=32)
    optimizer = rl.PolicyOptimizer(
        backend=backend, seed=7, lr=0.5, clip_ratio=0.2, loss_fn="clipped_is"
    )
    journal, code = rl.run_stage(
        args, provider=MixedProvider(), optimizer=optimizer
    )
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["optimizer"]["enabled"] is True
    assert journal["optimizer"]["steps_updated"] == 2
    assert journal["optimizer"]["tree_hash_before"] != journal["optimizer"]["tree_hash_after"]
    assert journal["policy_checkpoint"]["tree_hash"] == journal["optimizer"]["tree_hash_after"]
    assert journal["policy_checkpoint"]["step"] == 2
    assert journal["policy_checkpoint"]["seed"] == 7
    assert journal["policy_eval"]["before"]["available"] is True
    assert journal["policy_eval"]["after"]["available"] is True
    assert journal["policy_eval"]["delta_mean_nll"] != 0.0
    assert (
        journal["golden_before"]["policy"]["mean_nll"]
        != journal["golden_after"]["policy"]["mean_nll"]
    )
    assert journal["golden_before"] != journal["golden_after"]
    serialized = json.dumps(journal, ensure_ascii=False)
    assert not HOME_PATH_RE.search(serialized)

    checkpoint = tmp_path / "checkpoint" / "step-000002"
    assert checkpoint.is_dir()
    restored = backend.load(checkpoint, backend.init_params(7))
    assert backend.tree_hash(restored) == journal["policy_checkpoint"]["tree_hash"]


def test_run_stage_optimizer_without_token_ids_is_fail_closed(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = rl.parse_args(
        [
            "--train", str(train),
            "--repo-root", str(tmp_path),
            "--out", "out",
            "--preflight-gate", "off",
            "--group-size", "2",
            "--prompts-per-step", "1",
            "--steps", "1",
            "--optimizer", "on",
            "--policy-init", "random",
        ]
    )
    optimizer = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32), seed=7, lr=0.5
    )
    journal, code = rl.run_stage(
        args, provider=MixedProvider(with_ids=False), optimizer=optimizer
    )
    assert code == 1
    assert journal["status"] == "optimizer_no_token_ids"
    assert journal["optimizer"]["enabled"] is True
    assert journal["optimizer"]["steps_updated"] == 0
    assert journal["policy_checkpoint"] is None


# --------------------------------------------------------------------------- #
# Host-only: настоящий носитель net/ (jax, 2 слоя, vocab 32, orbax)
# --------------------------------------------------------------------------- #


def test_jax_tiny_model_two_steps_update_and_checkpoint(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    cfg = rl.tiny_model_config()
    optimizer = rl.PolicyOptimizer(cfg, seed=1337, lr=1e-3, clip_ratio=0.2)
    before = optimizer.tree_hash()
    groups = [make_group([1.0, 0.0, 1.0, 0.0])]
    first = optimizer.step_groups(groups, step=0)
    second = optimizer.step_groups(groups, step=1)
    after = optimizer.tree_hash()
    for metrics in (first, second):
        assert metrics["status"] == "ok"
        assert math.isfinite(metrics["loss"])
        assert math.isfinite(metrics["grad_norm"])
        assert math.isfinite(metrics["entropy"])
        assert metrics["grad_norm"] > 0.0
    assert after != before

    checkpoint = tmp_path / "ckpt"
    meta = optimizer.save(checkpoint, step=2)
    assert meta["format"] == "orbax"
    assert meta["tree_hash"] == after
    params, loaded_meta, actual = rl.load_policy_checkpoint(
        checkpoint, cfg, seed=1337
    )
    assert actual == after
    assert loaded_meta["tree_hash"] == after
    assert loaded_meta["step"] == 2

    replay = rl.PolicyOptimizer(cfg, seed=1337, lr=1e-3, clip_ratio=0.2)
    replay.step_groups(groups, step=0)
    replay.step_groups(groups, step=1)
    assert replay.tree_hash() == after


def test_jax_tiny_model_run_stage_golden_before_after(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    cfg = rl.tiny_model_config()
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = _stage_args(tmp_path, train, golden)
    optimizer = rl.PolicyOptimizer(cfg, seed=1337, lr=1e-3, clip_ratio=0.2)
    journal, code = rl.run_stage(
        args, provider=MixedProvider(), optimizer=optimizer
    )
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["optimizer"]["steps_updated"] == 2
    assert journal["policy_eval"]["delta_mean_nll"] != 0.0
    assert (
        journal["golden_before"]["policy"]["mean_nll"]
        != journal["golden_after"]["policy"]["mean_nll"]
    )
    assert journal["golden_before"] != journal["golden_after"]
    checkpoint = tmp_path / "checkpoint" / "step-000002"
    assert checkpoint.is_dir()
    _params, meta, actual = rl.load_policy_checkpoint(checkpoint, cfg, seed=1337)
    assert actual == meta["tree_hash"]


# --------------------------------------------------------------------------- #
# --pad-bucket: чистая арифметика бакета и тождество на настоящем net/
# --------------------------------------------------------------------------- #


def test_pad_bucket_arithmetic_unit():
    """Чисто-Python контракт бакета: T, длина паддинга, pad_bucket=0."""
    assert rl.PAD_ID == 0
    assert rl.padded_length(0, 8) == 0
    assert rl.padded_length(5, 8) == 8
    assert rl.padded_length(8, 8) == 8
    assert rl.padded_length(9, 8) == 16
    assert rl.padded_length(17, 64) == 64
    assert rl.padded_length(65, 64) == 128
    # pad_bucket <= 0 — прежнее поведение без паддинга.
    assert rl.padded_length(5, 0) == 5
    assert rl.padded_length(5, -3) == 5

    ids, n_prompt, n_resp, total = rl.pad_token_ids([1, 2, 3], [4, 5], 8)
    assert (n_prompt, n_resp, total) == (3, 2, 8)
    assert ids == [1, 2, 3, 4, 5, 0, 0, 0]
    assert total - (n_prompt + n_resp) == 3  # длина паддинга

    ids, n_prompt, n_resp, total = rl.pad_token_ids([1, 2, 3], [4, 5], 0)
    assert (n_prompt, n_resp, total) == (3, 2, 5)
    assert ids == [1, 2, 3, 4, 5]

    # Ровно на границе бакета паддинга нет.
    ids, _n_prompt, _n_resp, total = rl.pad_token_ids([1, 2], [3, 4], 4)
    assert total == 4 and ids == [1, 2, 3, 4]


def test_toy_backend_accepts_pad_bucket_contract():
    backend = ToyBackend(vocab_size=32, pad_bucket=8)
    assert backend.pad_bucket == 8
    # Паддинг явно игнорируется: механика шага не зависит от бакета.
    optimizer = rl.PolicyOptimizer(backend=backend, seed=7, lr=0.5)
    metrics = optimizer.step_groups([make_group([1.0, 0.0])], step=0)
    assert metrics["status"] == "ok"


def _assert_tree_allclose(first, second, rtol=1e-5, atol=1e-5):
    import jax
    import numpy as np

    def compare(left, right):
        np.testing.assert_allclose(
            np.asarray(left), np.asarray(right), rtol=rtol, atol=atol
        )

    jax.tree_util.tree_map(compare, first, second)


def test_jax_pad_bucket_is_identity_on_real_positions():
    """``pad_bucket=8`` == ``pad_bucket=0`` на реальных позициях (host-only).

    Правый паддинг безопасен для причинной модели: logp/энтропия ответа,
    лосс и дерево градиентов совпадают с непаддированным входом.
    """
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    import numpy as np

    cfg = rl.tiny_model_config()
    backend = rl.JaxPolicyBackend(cfg, pad_bucket=0)
    padded = rl.JaxPolicyBackend(cfg, pad_bucket=8)
    assert backend.pad_bucket == 0 and padded.pad_bucket == 8
    params = backend.init_params(1337)

    pairs = [
        ((1, 5, 7), (9, 11, 13, 4, 6)),                  # n=8, без паддинга
        ((2, 3, 4, 5, 6, 7, 8, 9), (10, 12)),            # n=10, pad 6
        ((3,), (4, 5, 6, 7, 8, 9, 10, 11, 12)),          # n=10, pad 6
        ((2, 9, 4, 1, 7, 6, 5), (8, 3)),                 # n=9, pad 7
        ((1, 2), (3, 4, 5)),                             # n=5, pad 3
    ]
    for prompt_ids, response_ids in pairs:
        logp0, entropy0 = backend.logprobs(params, prompt_ids, response_ids)
        logp8, entropy8 = padded.logprobs(params, prompt_ids, response_ids)
        assert len(logp0) == len(response_ids)
        np.testing.assert_allclose(logp8, logp0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(entropy8, entropy0, rtol=1e-5, atol=1e-5)
        assert all(math.isfinite(value) for value in logp8 + entropy8)

        # logp_old сдвинут, чтобы отношения вышли из 1 и клип работал.
        logp_old = [value + 0.3 for value in logp0]
        advantages = [
            0.5 if index % 2 == 0 else -0.5 for index in range(len(response_ids))
        ]
        loss0, grads0, aux0 = backend.loss_and_grad(
            params, prompt_ids, response_ids, logp_old, advantages,
            len(response_ids), 0.2, "clipped_is",
        )
        loss8, grads8, aux8 = padded.loss_and_grad(
            params, prompt_ids, response_ids, logp_old, advantages,
            len(response_ids), 0.2, "clipped_is",
        )
        assert math.isfinite(loss0) and math.isfinite(loss8)
        np.testing.assert_allclose(loss8, loss0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            aux8["entropy_sum"], aux0["entropy_sum"], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            aux8["ratio_sum"], aux0["ratio_sum"], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            aux8["clipped_tokens"], aux0["clipped_tokens"], rtol=1e-5, atol=1e-5
        )
        assert aux8["tokens"] == aux0["tokens"] == float(len(response_ids))
        _assert_tree_allclose(grads0, grads8)

        import jax

        for leaf in jax.tree_util.tree_leaves(grads8):
            assert np.isfinite(np.asarray(leaf)).all(), "NaN/inf в градиенте"

    # PolicyOptimizer проксирует pad_bucket в jax-носитель.
    optimizer = rl.PolicyOptimizer(cfg, seed=1337, pad_bucket=64)
    assert optimizer.pad_bucket == 64
    assert optimizer.backend.pad_bucket == 64


# --------------------------------------------------------------------------- #
# masked_pg: точный PG политики «модель × грамматика»
# --------------------------------------------------------------------------- #


def _full_mask(rollout) -> list[list[bool]]:
    """Пустая маска (все токены allowed): logZ = 0, PG обычный."""
    return [
        [True] * 32 for _ in rollout.spec.response_ids
    ]


def _no_mask_penalty(rollout) -> list[list[bool]]:
    """Синтетическая маска: запрещены id 0 и 1 на каждой позиции."""
    rows = []
    for _token in rollout.spec.response_ids:
        row = [True] * 32
        row[0] = False
        row[1] = False
        rows.append(row)
    return rows


def test_toy_masked_pg_full_mask_equals_plain_pg():
    groups = [make_group([1.0, 0.0, 1.0, 0.0])]
    masked = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32),
        seed=7,
        lr=0.25,
        clip_ratio=0.2,
        objective="masked_pg",
        mask_fn=_full_mask,
    )
    plain = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32),
        seed=7,
        lr=0.25,
        clip_ratio=0.2,
        loss_fn="clipped_is",
    )
    masked_metrics = masked.step_groups(groups, step=0)
    plain_metrics = plain.step_groups(groups, step=0)
    assert masked_metrics["status"] == plain_metrics["status"] == "ok"
    assert masked_metrics["objective"] == "masked_pg"
    # Пустая маска (logZ = 0): masked_pg совпадает с обычным PG.  У
    # clipped_is на on-policy шаге лосс равен 0 по построению (Σa=0), поэтому
    # сверяем с диагностикой PG (−Σa·logp/N): лосс, градиент и веса совпадают.
    assert masked_metrics["loss"] == pytest.approx(
        plain_metrics["pg_loss"], abs=1e-8
    )
    assert plain_metrics["loss"] == pytest.approx(0.0, abs=1e-8)
    assert masked_metrics["grad_norm"] == pytest.approx(
        plain_metrics["grad_norm"], abs=1e-9
    )
    assert masked_metrics["logp_ratio_identity"] is True
    assert masked_metrics["ratio_mean"] == 1.0
    assert masked_metrics["mask_term_mean"] == pytest.approx(0.0, abs=1e-9)
    # Обновление одно и то же: веса совпадают численно (SHA-256 не терпит
    # разницы в последнем бите от logsumexp по полному словарю).
    for row_masked, row_plain in zip(masked.params["W"], plain.params["W"]):
        assert row_masked == pytest.approx(row_plain, abs=1e-12)
    assert masked.params["b"] == pytest.approx(plain.params["b"], abs=1e-12)


def _independent_masked_loss(params, prompt_ids, response_ids, advantages, mask):
    """Независимый расчёт лосса masked_pg (формула спеки, не код носителя)."""
    size = len(params["b"])
    loss_sum = 0.0
    total = 0.0
    previous = int(prompt_ids[-1])
    for index, (token, advantage) in enumerate(zip(response_ids, advantages)):
        logits = [
            params["W"][previous][v] + params["b"][v] for v in range(size)
        ]
        top = max(logits)
        log_z_all = top + math.log(sum(math.exp(z - top) for z in logits))
        q = [z - log_z_all for z in logits]
        allowed_q = [q[v] for v in range(size) if mask[index][v]]
        top_allowed = max(allowed_q)
        log_z_allowed = top_allowed + math.log(
            sum(math.exp(value - top_allowed) for value in allowed_q)
        )
        loss_sum += float(advantage) * (q[int(token)] - log_z_allowed)
        total += 1.0
        previous = int(token)
    return -loss_sum / total


def test_toy_masked_pg_gradient_matches_independent_formula():
    backend = ToyBackend(vocab_size=32)
    params = backend.init_params(7)
    prompt_ids = (1, 2, 3)
    response_ids = (4, 5, 6)
    advantages = (0.5, -0.3, 0.2)
    mask = []
    for index in range(len(response_ids)):
        row = [True] * 32
        for banned in (0, 1, 2, 3):
            row[(banned + index) % 32] = False
        mask.append(row)
    total = len(response_ids)
    loss, grads, aux = backend.masked_loss_and_grad(
        params, prompt_ids, response_ids, advantages, mask, total
    )
    assert loss == pytest.approx(
        _independent_masked_loss(params, prompt_ids, response_ids, advantages, mask),
        abs=1e-12,
    )
    assert aux["tokens"] == float(total)
    assert math.isfinite(aux["mask_term_sum"])

    # Аналитический градиент формулы: −(A/N)·(1[v=a] − π_masked) по логитам;
    # проверяем конечными разностями (независимо от вывода).
    eps = 1e-6
    for previous, value in ((1, 4), (4, 5), (5, 6), (1, 31)):
        bumped = {
            "W": [row[:] for row in params["W"]],
            "b": list(params["b"]),
        }
        bumped["W"][previous][value] += eps
        plus = _independent_masked_loss(
            bumped, prompt_ids, response_ids, advantages, mask
        )
        bumped["W"][previous][value] -= 2 * eps
        minus = _independent_masked_loss(
            bumped, prompt_ids, response_ids, advantages, mask
        )
        numeric = (plus - minus) / (2 * eps)
        assert grads["W"][previous][value] == pytest.approx(numeric, abs=1e-5)


def test_toy_masked_pg_single_allowed_token_has_zero_contribution():
    backend = ToyBackend(vocab_size=32)
    params = backend.init_params(7)
    prompt_ids = (1, 2, 3)
    response_ids = (4, 5, 6)
    mask = []
    for token in response_ids:
        row = [False] * 32
        row[token] = True
        mask.append(row)
    logp_raw, _entropy = backend.logprobs(params, prompt_ids, response_ids)
    loss, grads, aux = backend.masked_loss_and_grad(
        params, prompt_ids, response_ids, (1.0, 0.5, -0.5), mask, 3
    )
    # Единственный allowed-токен: logZ = logp_raw выбранного токена → вклад 0.
    assert aux["mask_term_sum"] == pytest.approx(sum(logp_raw), abs=1e-12)
    assert aux["masked_logp_sum"] == pytest.approx(0.0, abs=1e-12)
    assert loss == pytest.approx(0.0, abs=1e-12)
    assert backend.grad_norm(grads) == pytest.approx(0.0, abs=1e-12)


def test_jax_tiny_masked_pg_step_is_finite_and_updates():
    """Host-only: masked_pg на tiny net/ (CPU) — число, градиент, обновление."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    cfg = rl.tiny_model_config()
    optimizer = rl.PolicyOptimizer(
        cfg,
        seed=1337,
        lr=1e-3,
        clip_ratio=0.2,
        objective="masked_pg",
        mask_fn=_no_mask_penalty,
    )
    before = optimizer.tree_hash()
    metrics = optimizer.step_groups([make_group([1.0, 0.0, 1.0, 0.0])], step=0)
    after = optimizer.tree_hash()
    assert metrics["status"] == "ok"
    for key in ("loss", "grad_norm", "entropy_masked", "mask_term_mean",
                "logp_old_masked", "pg_loss"):
        assert metrics[key] is not None and math.isfinite(metrics[key]), key
    assert metrics["grad_norm"] > 0.0
    assert metrics["mask_term_mean"] < 0.0  # logZ лог-софтмакса по allowed
    assert metrics["logp_ratio_identity"] is True
    assert metrics["ratio_mean"] == 1.0
    assert after != before


def test_jax_tiny_masked_pg_single_token_mask_logz_equals_logp_raw():
    """Host-only: маска из одного токена — logZ = logp_raw, вклад 0."""
    pytest.importorskip("jax")
    pytest.importorskip("orbax.checkpoint")
    cfg = rl.tiny_model_config()
    backend = rl.JaxPolicyBackend(cfg)
    params = backend.init_params(1337)
    prompt_ids = (1, 2, 3)
    response_ids = (9, 11, 13)
    mask = []
    for token in response_ids:
        row = [False] * int(cfg.vocab_size)
        row[token] = True
        mask.append(row)
    logp_raw, _entropy = backend.logprobs(params, prompt_ids, response_ids)
    loss, grads, aux = backend.masked_loss_and_grad(
        params, prompt_ids, response_ids, [1.0, 1.0, 1.0], mask, 3
    )
    assert abs(loss) < 1e-5
    assert aux["mask_term_sum"] == pytest.approx(sum(logp_raw), abs=1e-5)
    assert aux["masked_logp_sum"] == pytest.approx(0.0, abs=1e-5)
    assert backend.grad_norm(grads) < 1e-5
