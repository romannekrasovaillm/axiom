"""RL и блок мысли (ADR-086, миссия W2-3 п. 3): срез перед наградой.

Пиннится:

* мысль + контракт — та же механическая награда, что у контракта без мысли;
* незакрытая мысль — штраф −1,0 (закрытость обязательна), stop_reason
  ``parse_error``; контракт после незакрытого маркера не засчитывается;
* закрытая мысль сверх бюджета — штраф −0,5 при неизменной остальной награде;
* при ``--think-budget 0`` поведение прежнее: сырой ход с мыслью
  невалиден, награда 0,0 (регресс);
* сквозной шаг с кассетой мыслей даёт ненулевую дисперсию награды и
  ``status=ok``; журнал (хуки W2-1) не меняется — режим мысли в него не
  дописывается.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_rl_roles as rl  # noqa: E402

EXPECTED = {
    "status": "complete",
    "assumptions": [],
    "open_questions": [],
    "conflicts_with_prior_decisions": [],
}
CONTRACT = json.dumps(EXPECTED, ensure_ascii=False, separators=(",", ":"))
USER_TEXT = '[{"step": 1, "tool": "bash", "exit_code": 0}]'


def _think(thought: str, contract: str = CONTRACT, *, closed: bool = True) -> str:
    if closed:
        return f"<think>\n{thought}\n</think>\n{contract}"
    return f"<think>\n{thought}\n{contract}"


def _record(record_id: str) -> dict:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Роль R9."},
            {"role": "user", "content": "Журнал: " + USER_TEXT},
            {"role": "assistant", "content": CONTRACT, "assistant_mask": 1},
        ],
        "meta": {
            "source": "test",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
            "expected": EXPECTED,
        },
    }


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return path


def test_reward_thought_plus_contract_unchanged() -> None:
    content = _think("мысль")
    stop = rl.classify_stop_reason(content, think_budget=32)
    reward, clamped = rl.grade_content(
        "r9", content, EXPECTED, USER_TEXT, stop, think_budget=32
    )
    assert stop == "eos"
    assert (reward, clamped) == (1.0, False)
    assert rl.has_contract_shape("r9", content, think_budget=32) is True
    assert rl.is_role_json_valid("r9", content, think_budget=32) is True


def test_reward_unclosed_thought_is_penalised_and_invalid() -> None:
    content = _think("мысль без конца", closed=False)
    stop = rl.classify_stop_reason(content, think_budget=32)
    reward, _ = rl.grade_content(
        "r9", content, EXPECTED, USER_TEXT, stop, think_budget=32
    )
    assert stop == "parse_error"
    assert reward == rl.role_think.THINK_PENALTY_UNCLOSED
    assert rl.has_contract_shape("r9", content, think_budget=32) is False
    assert rl.is_role_json_valid("r9", content, think_budget=32) is False


def test_reward_over_budget_thought_penalised_only_for_format() -> None:
    content = _think("а" * 160)  # прокси len/4 = 40 > 32
    stop = rl.classify_stop_reason(content, think_budget=32)
    reward, _ = rl.grade_content(
        "r9", content, EXPECTED, USER_TEXT, stop, think_budget=32
    )
    assert stop == "eos"
    assert reward == pytest.approx(1.0 + rl.role_think.THINK_PENALTY_OVER_BUDGET)
    assert rl.is_role_json_valid("r9", content, think_budget=32) is True


def test_reward_budget_zero_keeps_previous_behaviour() -> None:
    content = _think("мысль")
    assert rl.classify_stop_reason(content) == "parse_error"
    reward, _ = rl.grade_content("r9", content, EXPECTED, USER_TEXT, "parse_error")
    assert reward == 0.0
    assert rl.has_contract_shape("r9", content) is False


def test_think_budget_flag_validation() -> None:
    assert rl.parse_args([]).think_budget == 0
    assert rl.parse_args(["--think-budget", "64"]).think_budget == 64
    with pytest.raises(SystemExit) as exc:
        rl.parse_args(["--think-budget", "33"])
    assert exc.value.code == 2


class _ScriptedProvider(rl.Provider):
    """Первый сэмпл группы — мысль+контракт, второй — незакрытая мысль."""

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        contents = [_think("мысль"), _think("без конца", closed=False)]
        return [rl.RolloutSpec(content=contents[index % len(contents)])
                for index in range(k)]


def _run_args(tmp: Path, **overrides) -> "rl.argparse.Namespace":
    train = _write_jsonl(tmp / "train.jsonl", [_record("p0")])
    argv = [
        "--train",
        str(train),
        "--repo-root",
        str(tmp),
        "--out",
        "out",
        "--preflight-gate",
        "off",
        "--steps",
        "1",
        "--prompts-per-step",
        "1",
        "--group-size",
        "2",
        "--eval-every",
        "1",
    ]
    for flag, value in overrides.items():
        argv.extend([f"--{flag.replace('_', '-')}", str(value)])
    return rl.parse_args(argv)


def test_stage_with_think_mixed_group_is_viable(tmp_path: Path) -> None:
    args = _run_args(tmp_path, think_budget=32)
    journal, code = rl.run_stage(args, provider=_ScriptedProvider())
    assert code == 0
    assert journal["status"] == "ok"
    assert journal["reward_mean_first"] == 0.0
    assert journal["viable_share"] == 1.0
    assert journal["rollouts_generated"] == 2
    # Журнал W2-1 не расширяется полями режима мысли.
    assert "think_budget" not in journal


def test_stage_journal_default_think_budget_zero(tmp_path: Path) -> None:
    args = _run_args(tmp_path)
    journal, _ = rl.run_stage(args, provider=_ScriptedProvider())
    # Прежний журнал побайтово: поля режима мысли не добавляются.
    assert "think_budget" not in journal
    assert "think_token_counter" not in journal
