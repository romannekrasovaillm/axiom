"""Кассета роллаутов и блок мысли (ADR-086, миссия W2-3 п. 3).

``gen_rollouts.build_record`` — единственный писатель кассеты, которую читает
``run_rl_roles.CassetteProvider``.  Пиннится:

* мысль пишется **отдельным полем** ``thought`` и не меняет ``content`` /
  ``prompt_ids`` / ``response_ids`` (id остаются пригодными для шага);
* для бездумного хода запись прежняя — новых полей нет (регресс);
* ``--think-budget`` валидируется так же, как в остальных потребителях.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gen_rollouts  # noqa: E402

CONTRACT = '{"status":"complete","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}'
CONTENT = "<think>\nмысль\n</think>\n" + CONTRACT


def _result(content: str) -> dict:
    return {
        "content": content,
        "finish_reason": "stop",
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "prompt_ids": [1, 2, 3],
        "response_ids": [4, 5, 6],
    }


def test_thought_is_written_separately_ids_unchanged() -> None:
    record = gen_rollouts.build_record(
        prompt_id="p0",
        attempt=0,
        sample_index=0,
        result=_result(CONTENT),
        request_seed=7,
        think_budget=32,
    )
    assert record["content"] == CONTENT
    assert record["thought"] == "мысль"
    assert record["think_closed"] is True
    assert record["think_within_budget"] is True
    assert record["prompt_ids"] == [1, 2, 3]
    assert record["response_ids"] == [4, 5, 6]


def test_unclosed_thought_marked_closed_false() -> None:
    record = gen_rollouts.build_record(
        prompt_id="p0",
        attempt=0,
        sample_index=0,
        result=_result("<think>\nбез конца\n" + CONTRACT),
        request_seed=7,
        think_budget=32,
    )
    # Незакрытый блок: всё после маркера — мысль (контракт отдельно не
    # выделяется), поэтому хвост остаётся в thought.
    assert record["thought"].startswith("без конца")
    assert record["think_closed"] is False
    assert record["think_within_budget"] is False


def test_thoughtless_record_has_no_new_fields() -> None:
    record = gen_rollouts.build_record(
        prompt_id="p0",
        attempt=0,
        sample_index=0,
        result=_result(CONTRACT),
        request_seed=7,
        think_budget=32,
    )
    assert record["content"] == CONTRACT
    for key in ("thought", "think_closed", "think_tokens", "think_within_budget"):
        assert key not in record


def test_think_budget_flag_validation() -> None:
    base = [
        "--base-url",
        "http://127.0.0.1:1/v1",
        "--model",
        "m",
        "--prompts",
        "data/train.jsonl",
        "--role",
        "r9",
        "--gate-only",
    ]
    assert gen_rollouts.parse_args(base).think_budget == 0
    assert gen_rollouts.parse_args(base + ["--think-budget", "64"]).think_budget == 64
    with pytest.raises(SystemExit):
        gen_rollouts.parse_args(base + ["--think-budget", "33"])
