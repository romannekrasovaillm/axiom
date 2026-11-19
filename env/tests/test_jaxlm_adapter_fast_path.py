"""RL-адаптер декодирует через ``net.infer.generate_fast`` (ADR-061).

Проводка без ML-стека: подменяемый ``net.infer`` записывает вызовы, поэтому
тест видит, каким путём пошла генерация и с какими аргументами.

Пиннится:

* и ``no_repeat_ngram == 0``, и ``no_repeat_ngram >= 2`` идут через
  ``generate_fast`` (медленный ``generate`` не вызывается), с
  ``max_len = len(prompt) + max_new_tokens`` (кэш k/v фиксированной формы);
* правило no-repeat живёт в одном месте — передаётся хуком ``ban_fn`` и
  возвращает ровно ``_banned_next_tokens(prefix, n, vocab)``;
* ``_generate_no_repeat`` — тонкая обёртка над тем же быстрым путём;
* ``policy_version`` называет режим декода (``-nofp8``), чтобы отчёт
  калибровки называл предмет замера; явный пин ``policy_version`` побеждает.
"""

from __future__ import annotations

import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parents[2]
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from env.jaxlm_adapter import (  # noqa: E402
    JaxLMAdapter,
    _Backend,
    _NetBackend,
    _banned_next_tokens,
)


class _Cfg:
    """Минимальный конфиг: адаптеру нужен только ``vocab_size``."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = int(vocab_size)


class _RecordingInfer:
    """Подменяемый ``net.infer``: пишет вызовы ``generate_fast``.

    ``generate`` намеренно падает: медленный путь не должен вызываться.
    """

    def __init__(self, result=(7, 8, 9)) -> None:
        self.calls: list[dict] = []
        self._result = [int(t) for t in result]

    def generate_fast(self, params, cfg, token_ids, max_new_tokens, temperature, seed, **kwargs):
        self.calls.append(
            {
                "token_ids": [int(t) for t in token_ids],
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "seed": int(seed),
                **kwargs,
            }
        )
        return list(self._result)

    def generate(self, *args, **kwargs):  # pragma: no cover - должен не зваться
        raise AssertionError(
            "адаптер обязан идти через generate_fast (ADR-061), а не через "
            "forward-на-токен generate"
        )


def _backend(vocab_size: int = 64) -> _NetBackend:
    """``_NetBackend`` без загрузки чекпойнта: подменённый infer и конфиг."""
    backend = _NetBackend("/nonexistent/ckpt", _Cfg(vocab_size))
    backend._loaded = True
    backend._params = object()
    backend._cfg = _Cfg(vocab_size)
    backend._chunk_size = 16
    backend._infer = _RecordingInfer(result=[7, 8])
    return backend


# --------------------------------------------------------------------------- #
# Быстрый путь
# --------------------------------------------------------------------------- #


def test_generate_ids_without_no_repeat_uses_fast_path() -> None:
    backend = _backend()
    out = backend.generate_ids([1, 2, 3], 8, 3, 0.0, 1.0, 0)

    assert out == [7, 8]
    assert len(backend._infer.calls) == 1
    call = backend._infer.calls[0]
    assert call["token_ids"] == [1, 2, 3]
    assert call["max_new_tokens"] == 8
    assert call["temperature"] == 0.0
    assert call["seed"] == 3
    assert call["top_p"] == 1.0
    assert call["max_len"] == len([1, 2, 3]) + 8
    assert call["ban_fn"] is None


def test_generate_ids_with_no_repeat_passes_ban_fn() -> None:
    backend = _backend(vocab_size=64)
    backend.generate_ids([1, 2, 1, 2], 5, 0, 0.0, 1.0, 2)

    call = backend._infer.calls[-1]
    assert call["max_len"] == len([1, 2, 1, 2]) + 5
    ban_fn = call["ban_fn"]
    assert callable(ban_fn)
    prefix = [1, 2, 1, 2, 9]
    assert sorted(ban_fn(prefix)) == sorted(_banned_next_tokens(prefix, 2, 64))


def test_generate_no_repeat_is_thin_wrapper_over_generate_fast() -> None:
    backend = _backend()
    out = backend._generate_no_repeat([1, 2, 3], 4, 0, 0.0, 1.0, 3)

    assert out == [7, 8]
    assert len(backend._infer.calls) == 1
    call = backend._infer.calls[0]
    assert callable(call["ban_fn"])
    assert call["max_len"] == len([1, 2, 3]) + 4


def test_no_repeat_wrapper_uses_requested_ngram_and_vocab() -> None:
    backend = _backend(vocab_size=17)
    backend._generate_no_repeat([4, 5, 4, 5], 2, 0, 0.0, 1.0, 2)

    ban_fn = backend._infer.calls[0]["ban_fn"]
    assert sorted(ban_fn([4, 5, 4, 5])) == sorted(_banned_next_tokens([4, 5, 4, 5], 2, 17))


# --------------------------------------------------------------------------- #
# policy_version: режим декода назван
# --------------------------------------------------------------------------- #


class _FakeFastBackend(_Backend):
    """Подменяемый бэкенд быстрого пути: sha + режим без jax/чекпойнта."""

    decode_mode_suffix = "-nofp8"

    @property
    def checkpoint_sha256(self) -> str:
        return "a" * 64

    @property
    def tokenizer_identity(self) -> str:
        return ""

    def encode(self, text: str) -> list[int]:
        return [len(text) % 97]

    def decode(self, ids) -> str:
        return ",".join(str(int(i)) for i in ids)

    def generate_ids(self, prompt_ids, max_new_tokens, seed, temperature, top_p, no_repeat_ngram):
        return [1, 2, 3]

    def behavior_logprobs(self, prompt_ids, out_ids) -> list[float]:
        return [-0.5] * len(out_ids)


class _FakeSlowBackend(_FakeFastBackend):
    """Подменяемый бэкенд без объявленного режима (прежний формат)."""

    decode_mode_suffix = ""


def test_real_backend_declares_non_fp8_decode_mode() -> None:
    assert _NetBackend.decode_mode_suffix == "-nofp8"


def test_policy_version_names_decode_mode() -> None:
    adapter = JaxLMAdapter(backend=_FakeFastBackend())
    assert adapter.policy_version == "jax-" + "a" * 12 + "-nofp8"


def test_policy_version_without_mode_suffix_is_unchanged() -> None:
    adapter = JaxLMAdapter(backend=_FakeSlowBackend())
    assert adapter.policy_version == "jax-" + "a" * 12


def test_explicit_policy_version_wins_over_mode_suffix() -> None:
    adapter = JaxLMAdapter(backend=_FakeFastBackend(), policy_version="jax-explicit")
    assert adapter.policy_version == "jax-explicit"
