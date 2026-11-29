"""Единый срез мысли ``tools/role_think.py`` (ADR-086, миссия W2-3 п. 2/4).

Пиннится:

* форма контракта ``strip_think -> (thought|None, contract_text, closed,
  think_tokens)`` и поведение на четырёх классах хода: мысль+контракт,
  незакрытая мысль, бездумный ход, маркер не в начале;
* бюджет — 0 или кратное 32 из [32, 256]; иное — ``ValueError``;
* ``think_tokens`` — точный счёт при токенизаторе и прокси len/4 без него;
* идентичность срезов: фасад, эвал и RL импортируют **тот же объект**
  функции из ``role_think`` (второй реализации нет).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for entry in (str(TOOLS_DIR), str(CASE_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import eval_roles  # noqa: E402
import role_think  # noqa: E402
import run_rl_roles  # noqa: E402
from env import pocket_server  # noqa: E402

CONTRACT = '{"status":"complete","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}'


class _CharTokenizer:
    """Игрушечный токенизатор: один токен на символ."""

    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in text]


def test_strip_think_closed_block() -> None:
    thought, contract, closed, tokens = role_think.strip_think(
        "<think>\nмысль\n</think>\n" + CONTRACT
    )
    assert thought == "мысль"
    assert contract.strip() == CONTRACT
    assert closed is True
    assert tokens == role_think.count_think_tokens("мысль")


def test_strip_think_unclosed_has_no_contract() -> None:
    thought, contract, closed, tokens = role_think.strip_think(
        "<think>\nмысль без конца\n" + CONTRACT
    )
    # Закрывающего маркера нет: всё после открывающего — мысль; контракт
    # не выделен (валидатор увидит пустой contract_text).
    assert thought.startswith("мысль без конца")
    assert contract == ""
    assert closed is False
    assert tokens > 0


def test_strip_think_thoughtless_move_is_unchanged() -> None:
    result = role_think.strip_think(CONTRACT)
    assert result == role_think.ThinkSlice(None, CONTRACT, False, 0)
    # Распаковка контракта миссии: ровно четыре поля.
    thought, contract, closed, tokens = result
    assert (thought, contract, closed, tokens) == (None, CONTRACT, False, 0)


def test_strip_think_marker_must_be_at_start() -> None:
    text = "преамбула <think>\nмысль\n</think>\n" + CONTRACT
    slice_ = role_think.strip_think(text)
    assert slice_.thought is None
    assert slice_.contract_text == text


def test_strip_think_leading_whitespace_allowed() -> None:
    slice_ = role_think.strip_think("\n  <think>\nмысль\n</think>\n" + CONTRACT)
    assert slice_.thought == "мысль"
    assert slice_.closed is True


def test_think_tokens_exact_with_tokenizer_and_proxy_without() -> None:
    text = "<think>\nabcd\n</think>" + CONTRACT
    proxy = role_think.strip_think(text)
    exact = role_think.strip_think(text, tokenizer=_CharTokenizer())
    assert proxy.think_tokens == 1  # ceil(4 / 4)
    assert exact.think_tokens == 4


@pytest.mark.parametrize("value", [0, 32, 64, 96, 128, 160, 192, 224, 256])
def test_validate_think_budget_accepts_contract_values(value: int) -> None:
    assert role_think.validate_think_budget(value) == value


@pytest.mark.parametrize("value", [-32, 1, 31, 33, 250, 257, 512])
def test_validate_think_budget_rejects_other_values(value: int) -> None:
    with pytest.raises(ValueError):
        role_think.validate_think_budget(value)


def test_within_budget_requires_closed_block() -> None:
    closed = role_think.strip_think("<think>\nabc\n</think>" + CONTRACT)
    unclosed = role_think.strip_think("<think>\nabc")
    assert role_think.within_think_budget(closed, 32) is True
    assert role_think.within_think_budget(unclosed, 32) is False
    assert role_think.within_think_budget(closed, 0) is False


def test_slice_implementation_is_single_object_for_all_consumers() -> None:
    assert eval_roles.strip_think is role_think.strip_think
    assert run_rl_roles.strip_think is role_think.strip_think
    assert pocket_server.strip_think is role_think.strip_think
    texts = (
        "<think>\nмысль\n</think>\n" + CONTRACT,
        "<think>\nнезакрыто",
        CONTRACT,
        "  <think>\nx\n</think>\n" + CONTRACT,
    )
    for text in texts:
        expected = role_think.strip_think(text)
        assert eval_roles.strip_think(text) == expected
        assert run_rl_roles.strip_think(text) == expected
        assert pocket_server.strip_think(text) == expected


def test_facade_guard_tokens_count_matches_slice_on_text() -> None:
    # Пиннинг семантики: срез текста, который вернул фасад, считает ту же
    # мысль; страж и срез не расходятся по маркерам.
    index = pocket_server._TokenIndex(
        {16 + byte: bytes((byte,)) for byte in range(256)},
        400,
        0,
        exclude_ids=frozenset({0, 1, 2}),
    )
    grammar = pocket_server.RoleJsonGrammar(
        "r9", __import__("json").loads(
            (CASE_DIR / "docs" / "specs" / "role-sft-v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
    )
    guard = pocket_server.ThinkRoleGuard(grammar, index, 32)
    text = "<think>\nabc\n</think>\n" + CONTRACT
    assert guard.feed(text.encode("utf-8")) is True
    assert guard.accepting is True
    assert role_think.strip_think(text).closed is True
