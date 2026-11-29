"""Блок мысли в фасаде (ADR-086, миссия W2-3): маска, бюджет, health.

Стандартная библиотека + pytest, без JAX/GPU: ``RoleJsonGrammar``,
``ThinkRoleGuard`` и ``_RoleGuardDecoder`` — чистый stdlib; реальный декодер
подменяется записывающей заглушкой с той же сигнатурой ``generate_fast``
(как в ``test_decode_guard.py``).

Пиннится:

* ``--think-budget`` — 0 или кратное 32 из [32, 256], иное — отказ;
* с включённым бюджетом до ``</think>`` действует свободный текст, после
  маркера — прежняя маска роли; бездумный ход (сразу контракт) валиден;
* при исчерпании бюджета без закрывающего маркера фасад принудительно
  дописывает ``</think>`` и продолжает контракт под грамматикой (второй
  проход), а не отдаёт незакрытую мысль;
* незакрытая мысль при естественном конце не ломает декод — возвращается
  частичный ответ с ``finish_reason=eos``;
* при ``think_budget=0`` путь побайтово прежний (та же маска, тот же ответ),
  а ``/health`` не приобретает поле ``think_budget``; с бюджетом — отдаёт.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.request
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
MODULE_PATH = CASE_DIR / "env" / "pocket_server.py"
SCHEMA_PATH = CASE_DIR / "docs" / "specs" / "role-sft-v1.schema.json"

_spec = importlib.util.spec_from_file_location(
    "pocket_server_think_decode", MODULE_PATH
)
assert _spec is not None and _spec.loader is not None
pocket_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pocket_server)

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

EOS_ID = 0
TOKEN_OFFSET = 16
ROLE_MAX_TOKENS = 512

VALID_R9 = (
    b'{"status":"complete","assumptions":[],"open_questions":[],'
    b'"conflicts_with_prior_decisions":[]}'
)
VALID_R9_TEXT = VALID_R9.decode("utf-8")
THINK_OPEN = b"<think>"
THINK_CLOSE = b"</think>"


# ---------------------------------------------------------------------------
# Токенизатор id ↔ байт и подменённый декодер (без JAX)
# ---------------------------------------------------------------------------


def _ids(data: bytes) -> list[int]:
    return [TOKEN_OFFSET + byte for byte in data]


def _tiny_index() -> "pocket_server._TokenIndex":
    table = {TOKEN_OFFSET + byte: bytes((byte,)) for byte in range(256)}
    return pocket_server._TokenIndex(
        table, 400, EOS_ID, exclude_ids=frozenset({EOS_ID, 1, 2})
    )


class _FakeTokenizer:
    """``encode`` — фиксированный prompt; маркер закрытия — побайтово.

    Промпт фасада кодируется одним токеном 7 (как в ``test_decode_guard``);
    принудительное закрытие кодируется реальными байтами, иначе фасад не
    смог бы дописать ``</think>`` в тесте без настоящего BPE.
    """

    eos_id = EOS_ID
    vocab_size = 400

    def encode(self, text: str) -> list[int]:
        if text == pocket_server.THINK_CLOSE + "\n":
            return _ids(THINK_CLOSE + b"\n")
        return [7]

    def decode(self, ids: list[int]) -> str:
        return bytes(int(token) - TOKEN_OFFSET for token in ids).decode(
            "utf-8", errors="replace"
        )


class _FakeCfg:
    vocab_size = 400


def _fake_generate(script: list[int], calls: list[dict]):
    """Имитация ``generate_fast``: идёт по script, уважая ban_fn и eos."""

    def generate_fast(
        params,
        cfg,
        token_ids,
        max_new_tokens,
        temperature,
        seed,
        *,
        top_p=1.0,
        max_len=8192,
        ban_fn=None,
        eos_token_id=EOS_ID,
    ):
        calls.append(
            {
                "token_ids": list(token_ids),
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "seed": int(seed),
                "ban_fn": ban_fn,
                "eos_token_id": int(eos_token_id),
            }
        )
        prefix = [int(token) for token in token_ids]
        out: list[int] = []
        cursor = 0
        for _ in range(int(max_new_tokens)):
            banned = set(ban_fn(prefix)) if ban_fn is not None else set()
            nxt = None
            while cursor < len(script):
                candidate = script[cursor]
                cursor += 1
                if candidate not in banned:
                    nxt = candidate
                    break
            if nxt is None or nxt == eos_token_id:
                break
            out.append(nxt)
            prefix.append(nxt)
        return out

    return generate_fast


def _fake_model(
    guard: str,
    script: list[int],
    *,
    think_budget: int = 0,
    role_max_tokens: int = ROLE_MAX_TOKENS,
) -> "pocket_server.PocketModel":
    model = pocket_server.PocketModel(
        seed=1,
        max_len=4096,
        stub=False,
        decode_guard=guard,
        schema_path=SCHEMA_PATH,
        think_budget=think_budget,
        role_max_tokens=role_max_tokens,
    )
    model._loaded = True
    model._tokenizer = _FakeTokenizer()
    model._cfg = _FakeCfg()
    model._params = object()
    model._eos_id = EOS_ID
    model._token_index = _tiny_index()
    model._schema_doc = SCHEMA
    model.calls = []
    model._generate_fast = _fake_generate(script, model.calls)
    return model


def _generate(model: "pocket_server.PocketModel"):
    return model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0.0,
        top_p=1.0,
        max_tokens=ROLE_MAX_TOKENS,
        seed=0,
    )


# ---------------------------------------------------------------------------
# Бюджет: значения и отказ входа
# ---------------------------------------------------------------------------


def test_think_budget_values_are_multiples_of_32_up_to_256() -> None:
    for value in (0, 32, 64, 96, 128, 160, 192, 224, 256):
        model = pocket_server.PocketModel(
            seed=1, max_len=4096, stub=True, think_budget=value
        )
        assert model.think_budget == value
    for value in (1, 31, 33, 96 + 1, 257, 512, -32):
        with pytest.raises(ValueError):
            pocket_server.PocketModel(
                seed=1, max_len=4096, stub=True, think_budget=value
            )


def test_cli_rejects_bad_think_budget_with_code_2(capsys) -> None:
    code = pocket_server.main(["--stub", "--think-budget", "33"])
    assert code == 2
    assert "--think-budget" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Свободный текст до </think>, затем прежняя маска
# ---------------------------------------------------------------------------


def test_thought_then_contract_passes_role_grammar() -> None:
    script = _ids(THINK_OPEN + b"\nabc\n" + THINK_CLOSE + b"\n") + _ids(VALID_R9)
    model = _fake_model("r9", script, think_budget=64)
    result = _generate(model)
    assert result.text == "<think>\nabc\n</think>\n" + VALID_R9_TEXT
    assert result.finish_reason == "grammar_accept"
    assert result.truncated is False
    # Второго прохода не было: маркер закрылся естественно, маска роли
    # продолжила тот же декод.
    assert len(model.calls) == 1
    thought, contract, closed, _ = pocket_server.strip_think(result.text)
    assert (thought, contract.strip(), closed) == ("abc", VALID_R9_TEXT, True)


def test_thoughtless_contract_remains_valid_with_budget() -> None:
    model = _fake_model("r9", _ids(VALID_R9), think_budget=64)
    result = _generate(model)
    assert result.text == VALID_R9_TEXT
    assert result.finish_reason == "grammar_accept"
    assert pocket_server.strip_think(result.text).thought is None


def test_budget_forces_close_then_contract() -> None:
    # 40 токенов мысли при бюджете 32: после 32-го фасад обязан дописать
    # </think> и перейти к грамматике контракта (второй проход).
    script = _ids(THINK_OPEN + b"a" * 40) + _ids(VALID_R9)
    model = _fake_model("r9", script, think_budget=32)
    result = _generate(model)
    assert len(model.calls) == 2, "принудительное закрытие — отдельный проход"
    assert result.finish_reason == "grammar_accept"
    assert result.truncated is False
    thought, contract, closed, _ = pocket_server.strip_think(result.text)
    assert closed is True
    assert thought == "a" * 32, "мысль обрезана ровно бюджетом"
    assert contract.strip() == VALID_R9_TEXT
    # Закрывающий маркер дописан один раз, незакрытой мысли в ответе нет.
    assert result.text.count("</think>") == 1


def test_unclosed_thought_does_not_break_decode() -> None:
    # Бюджет 64 не исчерпан, декодер закончил ответ: это честная незакрытая
    # мысль (не исключение и не 500), эвал/награда увидят closed=False.
    model = _fake_model("r9", _ids(THINK_OPEN + b"\nabc"), think_budget=64)
    result = _generate(model)
    assert result.text == "<think>\nabc"
    assert result.finish_reason == "eos"
    thought, contract, closed, _ = pocket_server.strip_think(result.text)
    assert thought == "abc"
    assert contract == ""
    assert closed is False


# ---------------------------------------------------------------------------
# Регресс: think_budget=0 — прежний путь побайтово
# ---------------------------------------------------------------------------


def test_budget_zero_is_byte_identical_to_previous_guard() -> None:
    legacy = _fake_model("r9", _ids(VALID_R9))
    with_budget_zero = _fake_model("r9", _ids(VALID_R9), think_budget=0)
    first = _generate(legacy)
    second = _generate(with_budget_zero)
    assert first.text == second.text == VALID_R9_TEXT
    assert first.finish_reason == second.finish_reason == "grammar_accept"
    assert len(legacy.calls) == len(with_budget_zero.calls) == 1
    assert legacy.calls[0]["max_new_tokens"] == with_budget_zero.calls[0][
        "max_new_tokens"
    ]


def test_budget_zero_still_masks_out_think_markers() -> None:
    # При выключенном бюджете <think> — не контракт роли: маска прежняя,
    # первый допустимый байт — начало JSON, блок мысли невозможен.
    script = _ids(THINK_OPEN + b"abc" + THINK_CLOSE + b"\n") + _ids(VALID_R9)
    model = _fake_model("r9", script, think_budget=0)
    result = _generate(model)
    assert result.text == VALID_R9_TEXT
    assert result.finish_reason == "grammar_accept"


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


class _RunningServer:
    def __init__(self, server) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        host, port = self.server.server_address[0], self.server.server_address[1]
        return f"http://{host}:{port}"

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _health(base_url: str) -> dict:
    with urllib.request.urlopen(base_url + "/health", timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def test_health_reports_think_budget_only_when_enabled() -> None:
    enabled = pocket_server.create_server(
        host="127.0.0.1", port=0, stub=True, think_budget=64
    )
    with _RunningServer(enabled) as base_url:
        assert _health(base_url)["think_budget"] == 64
    disabled = pocket_server.create_server(host="127.0.0.1", port=0, stub=True)
    with _RunningServer(disabled) as base_url:
        assert "think_budget" not in _health(base_url)
