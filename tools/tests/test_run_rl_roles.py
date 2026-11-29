"""Tests of ``tools/run_rl_roles.py`` — RLVR ролей по ADR-084/ADR-085.

Базовый набор фиксирует прежние контракты инструмента (раскладка записей,
механическая награда ролей, детерминизм, гигиена путей, журнал), блок
ADR-085 — новые механики: преимущество без std, фильтр константных групп
с пересэмплированием, grade-then-clamp, T=1/KL-конфликт, клиппированное
отношение, KL в преимуществах, MinViableGroup и схему журнала.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import shlex
import sys
import threading
import types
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
# Фикстуры контракта axiom/role-sft-v1 и источники роллаутов
# --------------------------------------------------------------------------- #


def r9_content(status: str = "complete", assumptions=None, open_questions=None) -> str:
    return json.dumps(
        {
            "status": status,
            "assumptions": assumptions or [],
            "open_questions": open_questions or [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
    )


def r9_record(
    record_id: str = "r9-1", expected_status: str = "complete", user_text: str = "Задача."
) -> dict:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": r9_content(expected_status), "assistant_mask": 1},
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": expected_status},
        },
    }


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


class ScriptedProvider(rl.Provider):
    """Провайдер тестов: фабрика ``(prompt, k, attempt, calls) -> specs``."""

    def __init__(self, factory):
        self.factory = factory
        self.calls: list[dict] = []

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        self.calls.append(
            {
                "prompt_id": prompt.id,
                "k": k,
                "seed": seed,
                "step": step,
                "attempt": attempt,
                "prompt_index": prompt_index,
            }
        )
        return self.factory(prompt, k, attempt, self.calls)


def make_args(tmp_path: Path, train: Path, **overrides) -> "rl.argparse.Namespace":
    argv = [
        "--train", str(train),
        "--repo-root", str(tmp_path),
        "--out", "out",
        "--preflight-gate", "off",
    ]
    for flag, value in overrides.items():
        argv.extend([f"--{flag.replace('_', '-')}", str(value)])
    return rl.parse_args(argv)


def make_rollout(stop_reason: str, reward: float = 0.0) -> rl.Rollout:
    return rl.Rollout(
        prompt_id="p",
        role="r9",
        content="",
        stop_reason=stop_reason,
        expected=None,
        user_text="",
        reward=reward,
    )


# --------------------------------------------------------------------------- #
# Базовые контракты прежнего инструмента
# --------------------------------------------------------------------------- #


def test_defaults_match_adr085():
    args = rl.parse_args([])
    assert (args.group_size, args.prompts_per_step, args.steps) == (8, 4, 20)
    assert args.temperature == 1.0
    assert args.beta == 0.0
    assert args.kl_discount == 0.0
    assert args.loss_fn == "clipped_is"
    assert args.clip_ratio == 0.2
    assert args.drop_constant_groups == "on"
    assert args.max_group_resamples == 3
    assert args.eval_every == 10
    assert args.eval_n == 50
    assert args.seed == 1337


def test_journal_schema_constant():
    assert rl.JOURNAL_SCHEMA == "axiom-rl-roles-journal/2"


def test_group_advantages_mean_centered():
    assert rl.group_advantages([1.0, 2.0, 3.0]) == [-1.0, 0.0, 1.0]


def test_group_advantages_empty():
    assert rl.group_advantages([]) == []


def test_group_advantages_no_std_division():
    # Деление на std дало бы [-1, 1] (std = 5): это другой алгоритм (ADR-085 §1).
    assert rl.group_advantages([10.0, 20.0]) == [-5.0, 5.0]


def test_stop_reason_eos():
    assert rl.classify_stop_reason('{"status": "complete"}') == "eos"


def test_stop_reason_max_tokens():
    assert rl.classify_stop_reason("оборвано", truncated=True) == "max_tokens"


def test_stop_reason_parse_error():
    assert rl.classify_stop_reason("не json") == "parse_error"


def test_stop_reason_timeout():
    assert rl.classify_stop_reason("не json", timed_out=True) == "timeout"
    # Таймаут приоритетнее прочих фактов завершения.
    assert (
        rl.classify_stop_reason('{"a": 1}', truncated=True, timed_out=True)
        == "timeout"
    )


def test_reward_r9_match():
    parsed = {"status": "complete", "assumptions": [], "open_questions": [],
              "conflicts_with_prior_decisions": []}
    assert rl.reward_r9(parsed, True, {"status": "complete"}, "Задача.") == 1.0


def test_reward_r9_wrong_status_capped():
    parsed = {"status": "partial", "assumptions": [], "open_questions": [],
              "conflicts_with_prior_decisions": []}
    assert rl.reward_r9(parsed, True, {"status": "complete"}, "Задача.") == 0.3


def test_reward_r9_false_complete_penalty():
    parsed = {"status": "complete", "assumptions": [], "open_questions": [],
              "conflicts_with_prior_decisions": []}
    assert rl.reward_r9(parsed, True, {"status": "blocked"}, "Задача.") == -0.7


def test_reward_r9_invented_step_penalty():
    parsed = {
        "status": "complete",
        "assumptions": ["см. step:s2"],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }
    user_text = 'Журнал: {"step": "s1"}'
    assert rl.reward_r9(parsed, True, {"status": "complete"}, user_text) == 0.5


R4_USER = (
    "diff --git a/x.py b/x.py\n"
    "+++ b/x.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def foo():\n"
    "-    old line here\n"
    "+    new line here and more text\n"
    'Машинный отчёт: {"finding_id": "F-0123456789ab", "file": "x.py", "line": 2}\n'
)
R4_EXPECTED = [{"finding_id": "F-0123456789ab", "file": "x.py", "line": 2}]


def r4_item(quote: str) -> dict:
    return {
        "finding_id": "F-0123456789ab",
        "file": "x.py",
        "line": 2,
        "quote": quote,
        "ru_comment": "комментарий к находке",
        "severity": "warn",
    }


def test_reward_r4_valid_item():
    item = r4_item("new line here and more text")
    assert rl.reward_r4([item], True, R4_EXPECTED, R4_USER) == 1.0


def test_reward_r4_bad_quote_penalty():
    item = r4_item("строки которой нет в hunk")
    assert rl.reward_r4([item], True, R4_EXPECTED, R4_USER) == -0.5


R2_USER = (
    "Реплика архитектора: «прочитай файл конфига»\n"
    "Разрешённые инструменты: read_file, grep\n"
    "Схемы инструментов: read_file{path:string}, grep{pattern:string}\n"
)


def test_reward_r2_allowlist_call():
    parsed = {"name": "read_file", "arguments": {"path": "config.json"}}
    assert rl.reward_r2(parsed, True, None, R2_USER) == 1.0


def test_reward_r2_forbidden_call():
    parsed = {"name": "web_search", "arguments": {}}
    assert rl.reward_r2(parsed, True, None, R2_USER) == -1.0


def test_reward_r2_null_when_forbidden():
    assert rl.reward_r2(None, True, None, R2_USER) == 0.5


def test_constant_group_detection():
    assert rl.is_constant_group([0.5, 0.5, 0.5])
    assert not rl.is_constant_group([0.5, 0.0, 0.5])
    assert rl.is_constant_group([1.0])


def test_min_viable_group_thresholds():
    assert rl.min_valid_rollouts(8) == 4
    assert rl.min_valid_rollouts(7) == 4
    assert rl.is_viable_group([make_rollout("eos") for _ in range(4)]
                              + [make_rollout("parse_error") for _ in range(4)])
    assert not rl.is_viable_group([make_rollout("eos") for _ in range(3)]
                                  + [make_rollout("parse_error") for _ in range(5)])
    # max_tokens — валиден для MinViableGroup (кламп не делает роллаут отказом).
    assert rl.is_viable_group([make_rollout("max_tokens") for _ in range(4)]
                              + [make_rollout("timeout") for _ in range(4)])


def test_seeded_order_deterministic():
    items = [types.SimpleNamespace(id=f"p{i}") for i in range(10)]
    first = [item.id for item in rl.seeded_order(items, 1337)]
    second = [item.id for item in rl.seeded_order(items, 1337)]
    assert first == second
    assert sorted(first) == sorted(item.id for item in items)
    assert first != [item.id for item in rl.seeded_order(items, 7)]


def test_attempt_seed_deterministic_and_stable():
    value = rl.attempt_seed(1337, 3, 1, 2)
    assert value == rl.attempt_seed(1337, 3, 1, 2)
    assert value != rl.attempt_seed(1337, 4, 1, 2)
    assert value != rl.attempt_seed(1337, 3, 1, 1)
    assert 0 <= value < 2**31 - 1


def test_sanitize_path_relative_and_home(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    assert rl.sanitize_path(root / "data" / "train.jsonl", root) == "data/train.jsonl"
    home_path = Path.home() / "gb10-shared" / "checkpoints" / "sft"
    sanitized_home = rl.sanitize_path(home_path, root)
    assert sanitized_home.startswith("~/")
    assert not HOME_PATH_RE.search(sanitized_home)
    assert not HOME_PATH_RE.search(rl.sanitize_path("/etc/hosts", root))


def test_load_prompts_filters_roles_and_requires_oracle(tmp_path):
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [r9_record("r9-1"), r9_record("r9-2")])
    prompts = rl.load_prompts(path, ["r9"])
    assert [prompt.id for prompt in prompts] == ["r9-1", "r9-2"]
    assert rl.load_prompts(path, ["r4"]) == []

    broken = r9_record("r9-3")
    broken["meta"] = {"role_contract": "axiom/role-sft-v1"}
    broken_path = tmp_path / "broken.jsonl"
    write_jsonl(broken_path, [broken])
    with pytest.raises(Exception):
        rl.load_prompts(broken_path, ["r9"])


# --------------------------------------------------------------------------- #
# ADR-085: преимущество без std
# --------------------------------------------------------------------------- #


def test_advantage_mean_centered_without_std():
    advantages = rl.group_advantages([1.0, 1.0, 0.0, 0.0])
    assert advantages == [0.5, 0.5, -0.5, -0.5]  # не [1, 1, -1, -1]
    assert math.isclose(sum(advantages), 0.0, abs_tol=1e-12)


# --------------------------------------------------------------------------- #
# ADR-085 §2: константная группа отбрасывается и пересэмплируется
# --------------------------------------------------------------------------- #


def constant_then_mixed(prompt, k, attempt, calls):
    if attempt == 0:
        # Все награды равны (0.3: валидная структура при неверном статусе) → константа.
        return [rl.RolloutSpec(content=r9_content("blocked")) for _ in range(k)]
    # Замена: смесь «верно» (+1) и невалидного JSON (0) → непустая дисперсия.
    return [
        rl.RolloutSpec(content=r9_content("complete") if index % 2 == 0 else "битый")
        for index in range(k)
    ]


def test_constant_group_dropped_and_resampled(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0"), r9_record("p1")])
    args = make_args(
        tmp_path,
        train,
        group_size=8,
        prompts_per_step=1,
        steps=1,
        max_group_resamples=3,
    )
    provider = ScriptedProvider(constant_then_mixed)
    journal, code = rl.run_stage(args, provider=provider)
    assert code == 0
    assert journal["status"] == "ok"
    # Одна константная попытка + одна успешная замена = 1/2 сгенерированных групп.
    assert journal["constant_group_share"] == 0.5
    assert journal["viable_share"] == 1.0
    step_calls = [call for call in provider.calls if call["step"] >= 0]
    assert [call["attempt"] for call in step_calls] == [0, 1]
    assert step_calls[0]["seed"] == rl.attempt_seed(args.seed, 0, 0, 0)
    assert step_calls[1]["seed"] == rl.attempt_seed(args.seed, 0, 0, 1)

    # Детерминизм пересэмплирования: повтор с тем же сидом даёт те же вызовы.
    replay = ScriptedProvider(constant_then_mixed)
    journal_replay, _ = rl.run_stage(args, provider=replay)
    signature = lambda provider: [  # noqa: E731
        (call["prompt_id"], call["attempt"], call["seed"])
        for call in provider.calls
        if call["step"] >= 0
    ]
    assert signature(provider) == signature(replay)
    assert journal["constant_group_share"] == journal_replay["constant_group_share"]


# --------------------------------------------------------------------------- #
# ADR-085 §3: grade-then-clamp по stop_reason
# --------------------------------------------------------------------------- #


def test_grade_then_clamp_on_max_tokens():
    # Оценка выполнена (валидный контракт + верный статус = +1), затем кламп в 0.
    reward, clamped = rl.grade_content(
        "r9", r9_content("complete"), {"status": "complete"}, "Задача.", "max_tokens"
    )
    assert (reward, clamped) == (0.0, True)
    # Отрицательная награда сохраняется: плоского нуля за обрезку нет.
    reward_neg, clamped_neg = rl.grade_content(
        "r9", r9_content("complete"), {"status": "blocked"}, "Задача.", "timeout"
    )
    assert (reward_neg, clamped_neg) == (-0.7, True)
    # eos не клампится.
    reward_eos, clamped_eos = rl.grade_content(
        "r9", r9_content("complete"), {"status": "complete"}, "Задача.", "eos"
    )
    assert (reward_eos, clamped_eos) == (1.0, False)


def test_clamped_share_counter(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = make_args(
        tmp_path, train, group_size=4, prompts_per_step=1, steps=1,
        drop_constant_groups="off",
    )

    def truncated_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(content=r9_content("complete"), truncated=True)
            for _ in range(k)
        ]

    journal, code = rl.run_stage(args, provider=ScriptedProvider(truncated_provider))
    assert code == 0
    assert journal["clamped_share"] == 1.0
    # drop-constant off: константная группа не «отбрасывается» и не пересэмплируется.
    assert journal["constant_group_share"] == 0.0


# --------------------------------------------------------------------------- #
# ADR-085 §4: температура 1.0 и конфликт с KL
# --------------------------------------------------------------------------- #


def test_temperature_non_one_with_beta_rejected(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        rl.parse_args(["--temperature", "0.7", "--beta", "1e-3"])
    assert excinfo.value.code == 2
    # При beta 0 отклонение температуры допустимо.
    args = rl.parse_args(["--temperature", "0.7", "--beta", "0"])
    assert args.temperature == 0.7
    # T=1 с beta > 0 допустима.
    args = rl.parse_args(["--temperature", "1.0", "--beta", "1e-3"])
    assert args.beta == 1e-3


# --------------------------------------------------------------------------- #
# ADR-085 §5: клиппированное отношение
# --------------------------------------------------------------------------- #


def test_clipped_ratio_at_rho_three():
    assert rl.ratio_objective(
        3.0, 1.0, clip_ratio=0.2, loss_fn="clipped_is"
    ) == pytest.approx(1.2)
    assert rl.token_objective(
        math.log(3.0), 0.0, 1.0, clip_ratio=0.2, loss_fn="clipped_is"
    ) == pytest.approx(1.2)
    # Отрицательное преимущество: min выбирает непрерывную (неклипованную) ветвь.
    assert rl.ratio_objective(
        3.0, -1.0, clip_ratio=0.2, loss_fn="clipped_is"
    ) == pytest.approx(-3.0)
    # importance_sampling — прежнее поведение (диагностика).
    assert rl.ratio_objective(
        3.0, 1.0, clip_ratio=0.2, loss_fn="importance_sampling"
    ) == pytest.approx(3.0)
    stats = rl.compute_rollout_loss(
        [math.log(3.0)], [0.0], [1.0], clip_ratio=0.2, loss_fn="clipped_is"
    )
    assert stats["clipped"] == 1
    assert stats["objective_sum"] == pytest.approx(1.2)


# --------------------------------------------------------------------------- #
# ADR-085 §6: KL в преимуществах, не в лоссе
# --------------------------------------------------------------------------- #


def test_kl_in_advantages_not_in_loss():
    assert rl.kl_adjusted_token_advantages(
        1.0, [0.1, 0.3], beta=0.5
    ) == pytest.approx([1.05, 0.95])
    assert rl.kl_adjusted_token_advantages(1.0, [0.1, 0.3], beta=0.0) == [1.0, 1.0]
    # Дисконт KL: будущие суммы при γ=0.5 — [0.1+0.15, 0.3] = [0.25, 0.3].
    assert rl.kl_adjusted_token_advantages(
        0.0, [0.1, 0.3], beta=0.0, kl_discount=0.5
    ) == [0.0, 0.0]
    assert rl.discounted_future_sums([0.1, 0.3], 0.5) == pytest.approx([0.25, 0.3])
    # Отдельного KL-члена лосса нет: сигнатуры объектива не знают beta/kl.
    for function in (rl.compute_rollout_loss, rl.token_objective, rl.ratio_objective):
        parameters = inspect.signature(function).parameters
        assert "beta" not in parameters
        assert "kl" not in parameters
    assert set(inspect.signature(rl.compute_rollout_loss).parameters) == {
        "logp_new", "logp_old", "token_advantages", "clip_ratio", "loss_fn"
    }


# --------------------------------------------------------------------------- #
# ADR-085 §8: MinViableGroup и viable_share
# --------------------------------------------------------------------------- #


def test_viable_share_two_of_eight(tmp_path):
    assert rl.min_valid_rollouts(8) == 4
    assert not rl.is_viable_group(
        [make_rollout("eos"), make_rollout("eos")]
        + [make_rollout("parse_error") for _ in range(6)]
    )

    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = make_args(tmp_path, train, group_size=8, prompts_per_step=1, steps=1)

    def two_valid_provider(prompt, k, attempt, calls):
        specs = [
            rl.RolloutSpec(content=r9_content("complete")),  # валидный, +1
            rl.RolloutSpec(content="не json"),               # parse_error, 0
        ]
        specs.extend(
            rl.RolloutSpec(content=r9_content("complete"), timed_out=True)
            for _ in range(k - 2)
        )
        return specs[:k]

    journal, code = rl.run_stage(args, provider=ScriptedProvider(two_valid_provider))
    assert code == 0
    assert journal["status"] == "no_viable_groups"
    assert journal["viable_share"] == 0.0
    assert journal["steps"] == 1
    assert journal["step_history"][0]["rollouts_used"] == 0


# --------------------------------------------------------------------------- #
# ADR-085 §9–§10: журнал, golden-эвал и стоп-правило
# --------------------------------------------------------------------------- #


def stable_provider(prompt, k, attempt, calls):
    if k == 1:  # golden-замер
        return [rl.RolloutSpec(content=r9_content("complete"))]
    return [
        rl.RolloutSpec(content=r9_content("complete") if index % 2 == 0 else "не json")
        for index in range(k)
    ]


def test_journal_schema_and_no_home_paths(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = make_args(
        tmp_path,
        train,
        golden=golden,
        group_size=4,
        prompts_per_step=1,
        steps=2,
        eval_every=1,
        temperature=0.7,
        beta=0.0,
        tokenizer_hash="tok-sha",
        sft_tree_hash="tree-sha",
        sft_checkpoint=str(Path.home() / "gb10-shared" / "sft"),
    )

    def kl_provider(prompt, k, attempt, calls):
        specs = stable_provider(prompt, k, attempt, calls)
        for spec in specs:
            spec.logprobs_old = [0.0]
            spec.logprobs_new = [0.1]
            spec.ref_logprobs = [0.0]
        return specs

    journal, code = rl.run_stage(args, provider=ScriptedProvider(kl_provider))
    assert code == 0
    assert journal["status"] == "ok"

    required = (
        "schema", "status", "pre_rl_gate", "reward_mean_first", "reward_mean_last",
        "constant_group_share", "clamped_share", "viable_share", "clip_frac",
        "kl_sample_train_mean", "golden_before", "golden_after", "golden_history",
        "budget", "tokenizer", "sft_checkpoint", "seed", "stop_rule",
        "rollouts_total",
    )
    for key in required:
        assert key in journal, f"нет поля журнала {key}"
    assert journal["schema"] == "axiom-rl-roles-journal/2"
    assert set(("contract_shape", "reward_std", "overflow_p95", "decode_toks")) <= set(
        journal["pre_rl_gate"]
    )
    assert journal["tokenizer"] == {"source": "--tokenizer-hash", "hash": "tok-sha"}
    assert journal["sft_checkpoint"]["tree_hash"] == "tree-sha"
    assert journal["temperature_deviation"]["temperature"] == 0.7
    assert journal["kl_sample_train_mean"] == pytest.approx(0.1)
    assert journal["rollouts_total"] == 2 * 1 * 4
    assert journal["golden_before"]["n"] == 1
    assert journal["golden_after"]["step"] == 2
    assert journal["budget"]["within_limit"] is True

    serialized = json.dumps(journal, ensure_ascii=False)
    assert not HOME_PATH_RE.search(serialized), "в журнале абсолютный домашний путь"
    assert journal["sft_checkpoint"]["path"].startswith("~/")
    assert journal["inputs"]["train"] == "train.jsonl"
    assert journal["inputs"]["golden"] == "golden.jsonl"


def test_golden_inline_eval_and_stop_rule(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = make_args(
        tmp_path, train, golden=golden, group_size=2, prompts_per_step=1,
        steps=20, eval_every=10,
    )
    journal, code = rl.run_stage(args, provider=ScriptedProvider(stable_provider))
    assert code == 0
    # Возможности не выросли (тот же источник ответов) → после 20 шагов стоп.
    assert journal["status"] == "stopped_no_delta"
    assert journal["stop_rule"]["decision"] == "stop"
    assert journal["stop_rule"]["delta"] == 0.0
    assert [entry["step"] for entry in journal["golden_history"]] == [10, 20]
    # Default-флаги стоп-правила: прежнее поведение (порог 20, допуск 0).
    assert journal["steps"] == 20
    assert journal["stop_rule"]["threshold_steps"] == 20
    assert journal["stop_rule"]["tolerance"] == 0.0


def test_stop_rule_thresholds():
    before = {"status_match": 0.5}
    same = rl.golden_stop_rule(before, {"status_match": 0.5}, steps_executed=20)
    assert same["decision"] == "stop" and same["status"] == "stopped_no_delta"
    worse = rl.golden_stop_rule(before, {"status_match": 0.4}, steps_executed=20)
    assert worse["decision"] == "stop"
    better = rl.golden_stop_rule(before, {"status_match": 0.6}, steps_executed=20)
    assert better["decision"] == "continue"
    early = rl.golden_stop_rule(before, {"status_match": 0.4}, steps_executed=19)
    assert early["decision"] == "not_applicable"
    absent = rl.golden_stop_rule(None, None, steps_executed=20)
    assert absent["decision"] == "not_evaluated"


# --------------------------------------------------------------------------- #
# Итерация №2 (29.11): флаги стоп-правила и стоп по падению golden
# --------------------------------------------------------------------------- #


def test_stop_rule_flags_defaults():
    args = rl.parse_args([])
    assert args.stop_rule_steps == 20
    assert args.stop_on_drop_tolerance == 0.0


def test_golden_stop_rule_tolerance_semantics():
    before = {"status_match": 0.5}
    dropped = rl.golden_stop_rule(
        before,
        {"status_match": 0.35},
        steps_executed=1,
        threshold_steps=1,
        tolerance=0.1,
    )
    assert dropped["decision"] == "stop"
    assert dropped["status"] == "stopped_golden_drop"
    assert dropped["step"] == 1
    assert dropped["delta"] == pytest.approx(-0.15)
    assert dropped["tolerance"] == 0.1

    # Падение в пределах допуска — продолжение, правило «дельта ≤ 0» не действует.
    within = rl.golden_stop_rule(
        before,
        {"status_match": 0.45},
        steps_executed=1,
        threshold_steps=1,
        tolerance=0.1,
    )
    assert within["decision"] == "continue"

    # tolerance = 0 — прежнее правило: дельта ≤ 0 → stopped_no_delta.
    legacy = rl.golden_stop_rule(
        before,
        {"status_match": 0.45},
        steps_executed=1,
        threshold_steps=1,
        tolerance=0.0,
    )
    assert legacy["decision"] == "stop"
    assert legacy["status"] == "stopped_no_delta"

    # До порога шагов правило не применяется и при явном допуске.
    early = rl.golden_stop_rule(
        before,
        {"status_match": 0.0},
        steps_executed=0,
        threshold_steps=1,
        tolerance=0.1,
    )
    assert early["decision"] == "not_applicable"


def _dropping_golden_provider(drop_after: int = 1):
    """Golden-замеры: первые ``drop_after`` — complete, дальше — blocked.

    Тренировочные роллауты не константны (complete / не-JSON), поэтому
    группы жизнеспособны, а падение даёт только golden.
    """
    state = {"golden": 0}

    def factory(prompt, k, attempt, calls):
        if k == 1:  # golden-замер
            state["golden"] += 1
            content = (
                r9_content("complete")
                if state["golden"] <= drop_after
                else r9_content("blocked")
            )
            return [rl.RolloutSpec(content=content)]
        return [
            rl.RolloutSpec(
                content=r9_content("complete") if index % 2 == 0 else "не json"
            )
            for index in range(k)
        ]

    return factory


def test_stop_on_drop_tolerance_stops_after_first_step(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = make_args(
        tmp_path,
        train,
        golden=golden,
        group_size=2,
        prompts_per_step=1,
        steps=5,
        eval_every=1,
        stop_rule_steps=1,
        stop_on_drop_tolerance=0.1,
    )
    journal, code = rl.run_stage(
        args, provider=ScriptedProvider(_dropping_golden_provider())
    )
    assert code == 0, journal.get("error")
    assert journal["status"] == "stopped_golden_drop"
    assert journal["steps"] == 1
    assert journal["golden_before"]["status_match"] == 1.0
    assert journal["golden_after"]["status_match"] == 0.0
    assert journal["stop_rule"]["decision"] == "stop"
    assert journal["stop_rule"]["status"] == "stopped_golden_drop"
    assert journal["stop_rule"]["step"] == 1
    assert journal["stop_rule"]["delta"] == pytest.approx(-1.0)
    assert [entry["step"] for entry in journal["golden_history"]] == [1]


def test_stop_on_drop_tolerance_runs_all_steps_without_drop(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = make_args(
        tmp_path,
        train,
        golden=golden,
        group_size=2,
        prompts_per_step=1,
        steps=3,
        eval_every=1,
        stop_rule_steps=1,
        stop_on_drop_tolerance=0.1,
    )
    journal, code = rl.run_stage(args, provider=ScriptedProvider(stable_provider))
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["steps"] == 3
    assert [entry["step"] for entry in journal["golden_history"]] == [1, 2, 3]
    assert journal["stop_rule"]["decision"] == "continue"
    assert journal["stop_rule"]["tolerance"] == 0.1


def test_journal_written_on_absence(tmp_path):
    args = make_args(tmp_path, tmp_path / "missing.jsonl")
    journal, code = rl.run_stage(args)
    assert code == 1
    assert journal["status"] in ("absent", "failed")
    assert (tmp_path / "out" / "stage-journal.json").is_file()
    assert not HOME_PATH_RE.search(json.dumps(journal, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# ADR-084 §2, F1: пятая метрика гейта входа — json_valid (тот же разбор,
# что в награде роли), порог 0,2
# --------------------------------------------------------------------------- #

#: Скелет: форму контракта r9 проходит (префикс ``{"status"``), JSON — нет.
GATE_SKELETON = '{"status":{"status":{'


def _gate_prompt() -> rl.Prompt:
    return rl.Prompt(
        id="p0",
        role="r9",
        messages=(),
        user_text="",
        expected={"status": "complete"},
    )


def _gate_args(**overrides) -> "rl.argparse.Namespace":
    argv = ["--preflight-gate", "off", "--group-size", "2", "--prompts-per-step", "1"]
    for flag, value in overrides.items():
        argv.extend([f"--{flag.replace('_', '-')}", str(value)])
    return rl.parse_args(argv)


def test_pre_rl_gate_skeleton_fails_json_valid():
    def skeleton_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=GATE_SKELETON,
                context_tokens=100,
                tokens_per_sec=120.0,
                latency_ms=100.0,
            )
            for _ in range(k)
        ]

    gate = rl.compute_pre_rl_gate(
        [_gate_prompt()], ScriptedProvider(skeleton_provider), _gate_args()
    )
    # Скелет проходит contract_shape по префиксу, но json_valid равен нулю.
    assert gate["contract_shape"] == 1.0
    assert gate["json_valid"] == 0.0
    assert gate["passed"] is False
    assert gate["thresholds"]["json_valid_min"] == rl.GATE_JSON_VALID == 0.2
    assert rl.is_role_json_valid("r9", GATE_SKELETON) is False


def test_pre_rl_gate_passes_all_five_metrics():
    def mixed_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                tokens_per_sec=120.0,
                latency_ms=100.0,
            )
            for index in range(k)
        ]

    gate = rl.compute_pre_rl_gate(
        [_gate_prompt()], ScriptedProvider(mixed_provider), _gate_args()
    )
    assert gate["contract_shape"] == 1.0
    assert gate["reward_std"] == 1.0
    assert gate["decode_toks"] == 120.0  # справочно
    assert gate["overflow_p95"] is not None and gate["overflow_p95"] <= 1.0
    assert gate["json_valid"] == 1.0
    assert gate["rollout_p95_s"] == 0.1
    # 20 шагов × 1 промпт × группа 2 × 0,1 с / 3600 = 0,0011 ч ≤ 2 ч.
    assert gate["cassette_forecast_hours"] == pytest.approx(
        20 * 1 * 2 * 0.1 / 3600.0, abs=1e-6
    )
    assert gate["probe_groups"] == 1
    assert gate["passed"] is True
    assert set(gate) >= {
        "probe_groups", "contract_shape", "reward_std", "overflow_p95",
        "decode_toks", "json_valid", "rollout_p95_s",
        "cassette_forecast_hours", "passed",
    }
    assert gate["thresholds"]["cassette_hours_max"] == rl.GATE_CASSETTE_HOURS == 2.0


def test_pre_rl_gate_v2_passes_with_slow_decode_within_cassette_budget():
    """decode_toks < 90 больше не валит гейт: бюджет кассеты в норме → PASS."""

    def slow_decode_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                tokens_per_sec=38.0,
                latency_ms=1000.0,
            )
            for index in range(k)
        ]

    gate = rl.compute_pre_rl_gate(
        [_gate_prompt()], ScriptedProvider(slow_decode_provider), _gate_args()
    )
    assert gate["decode_toks"] == 38.0
    assert gate["decode_toks"] < rl.GATE_DECODE_TOKS
    assert gate["rollout_p95_s"] == 1.0
    # 20 шагов × 1 промпт × группа 2 × 1 с = 40 с ≪ 2 ч.
    assert gate["cassette_forecast_hours"] == pytest.approx(
        40.0 / 3600.0, abs=1e-6
    )
    assert gate["cassette_forecast_hours"] <= rl.GATE_CASSETTE_HOURS
    assert gate["passed"] is True


def test_pre_rl_gate_v2_fails_when_cassette_forecast_exceeds_budget():
    def over_budget_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                tokens_per_sec=120.0,
                latency_ms=200_000.0,  # 200 с на роллаут
            )
            for index in range(k)
        ]

    gate = rl.compute_pre_rl_gate(
        [_gate_prompt()], ScriptedProvider(over_budget_provider), _gate_args()
    )
    # 20 × 1 × 2 × 200 с / 3600 = 2,22 ч > 2 ч.
    assert gate["cassette_forecast_hours"] == pytest.approx(
        20 * 1 * 2 * 200.0 / 3600.0
    )
    assert gate["cassette_forecast_hours"] > rl.GATE_CASSETTE_HOURS
    assert gate["passed"] is False


def test_gate_failure_text_lists_all_five_metrics(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = make_args(
        tmp_path, train, group_size=2, prompts_per_step=1, steps=1,
        preflight_gate="on",
    )

    def skeleton_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=GATE_SKELETON,
                context_tokens=100,
                tokens_per_sec=120.0,
                latency_ms=100.0,
            )
            for _ in range(k)
        ]

    journal, code = rl.run_stage(
        args, provider=ScriptedProvider(skeleton_provider)
    )
    assert code == 1
    assert journal["status"] == "gate_failed"
    assert journal["pre_rl_gate"]["json_valid"] == 0.0
    assert journal["pre_rl_gate"]["passed"] is False
    error = journal.get("error", "")
    for metric in (
        "probe_groups", "contract_shape", "reward_std", "overflow_p95",
        "json_valid", "rollout_p95_s", "cassette_forecast_hours", "decode_toks",
    ):
        assert metric in error, f"в отказе гейта нет метрики {metric}: {error!r}"
        assert metric in journal["pre_rl_gate"]


def test_gate_refusal_names_forecast_fields(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = make_args(
        tmp_path, train, group_size=2, prompts_per_step=1, steps=20,
        preflight_gate="on",
    )

    def over_budget_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                tokens_per_sec=120.0,
                latency_ms=200_000.0,
            )
            for index in range(k)
        ]

    journal, code = rl.run_stage(
        args, provider=ScriptedProvider(over_budget_provider)
    )
    assert code == 1
    assert journal["status"] == "gate_failed"
    assert journal["pre_rl_gate"]["passed"] is False
    assert (
        journal["pre_rl_gate"]["cassette_forecast_hours"]
        > rl.GATE_CASSETTE_HOURS
    )
    error = journal.get("error", "")
    assert "cassette_forecast_hours" in error
    assert "rollout_p95_s" in error


def _gate_prompts(count: int) -> list[rl.Prompt]:
    return [
        rl.Prompt(
            id=f"p{index}",
            role="r9",
            messages=(),
            user_text="",
            expected={"status": "complete"},
        )
        for index in range(count)
    ]


def test_gate_probe_groups_override_and_default():
    def mixed_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                latency_ms=1000.0,
            )
            for index in range(k)
        ]

    prompts = _gate_prompts(20)
    provider = ScriptedProvider(mixed_provider)
    gate = rl.compute_pre_rl_gate(
        prompts,
        provider,
        _gate_args(group_size=1, prompts_per_step=4, gate_probe_groups=16),
    )
    assert gate["probe_groups"] == 16
    assert [call["prompt_id"] for call in provider.calls] == [
        prompt.id for prompt in prompts[:16]
    ]

    # Default 0 — прежний размер пробы: prompts_per_step.
    default_provider = ScriptedProvider(mixed_provider)
    default_gate = rl.compute_pre_rl_gate(
        prompts,
        default_provider,
        _gate_args(group_size=1, prompts_per_step=4),
    )
    assert default_gate["probe_groups"] == 4
    assert [call["prompt_id"] for call in default_provider.calls] == [
        prompt.id for prompt in prompts[:4]
    ]


def test_gate_probe_groups_written_to_journal(tmp_path):
    records = [r9_record(f"p{index}") for index in range(16)]
    train = write_jsonl(tmp_path / "train.jsonl", records)
    args = make_args(
        tmp_path, train, group_size=2, prompts_per_step=4, steps=1,
        gate_probe_groups=16,
    )

    def mixed_provider(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete" if index % 2 == 0 else "blocked"),
                context_tokens=100,
                latency_ms=1000.0,
            )
            for index in range(k)
        ]

    provider = ScriptedProvider(mixed_provider)
    journal, code = rl.run_stage(args, provider=provider)
    assert code == 0
    assert journal["pre_rl_gate"]["probe_groups"] == 16
    probe_calls = [call for call in provider.calls if call["step"] == -1]
    assert len(probe_calls) == 16
    assert len({call["prompt_id"] for call in probe_calls}) == 16


# --------------------------------------------------------------------------- #
# ADR-085/finding-34: --pad-bucket — CLI-контракт (0 по умолчанию)
# --------------------------------------------------------------------------- #


def test_pad_bucket_default_off_and_explicit_value():
    assert rl.parse_args([]).pad_bucket == 0
    assert rl.parse_args(["--pad-bucket", "64"]).pad_bucket == 64
    with pytest.raises(SystemExit):
        rl.parse_args(["--pad-bucket", "-1"])


# --------------------------------------------------------------------------- #
# Честный on-policy режим: перезагрузка фасада, сверка tree_hash, masked_pg
# --------------------------------------------------------------------------- #


class _ReloadFacade:
    """Состояние фейкового фасада: /health и выдача id в ответе чата."""

    state_file: Path | None = None
    fixed_tree_hash: str | None = None
    no_repeat_ngram: int = 0
    guard_temperature: str = "request"
    initial_tree_hash: str = "0" * 16
    payloads: list[dict] = []

    @classmethod
    def reset(cls, state_file: Path | None) -> None:
        cls.state_file = state_file
        cls.fixed_tree_hash = None
        cls.no_repeat_ngram = 0
        cls.guard_temperature = "request"
        cls.payloads = []

    @classmethod
    def tree_hash(cls) -> str:
        if cls.fixed_tree_hash is not None:
            return cls.fixed_tree_hash
        if cls.state_file is not None and cls.state_file.is_file():
            value = cls.state_file.read_text(encoding="utf-8").strip()
            if value:
                return value
        return cls.initial_tree_hash


class _FacadeHandler(BaseHTTPRequestHandler):
    """GET /health + POST /v1/chat/completions кодами фасада."""

    def log_message(self, *args):  # тишина в выводе теста
        return

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802 — имя метода HTTP
        if self.path.split("?", 1)[0] != "/health":
            self._send(404, {"error": "not found"})
            return
        self._send(
            200,
            {
                "status": "ok",
                "model": "fake",
                "loaded": True,
                "tree_hash": _ReloadFacade.tree_hash(),
                "no_repeat_ngram": _ReloadFacade.no_repeat_ngram,
                "guard_temperature": _ReloadFacade.guard_temperature,
                "role_max_tokens": 256,
            },
        )

    def do_POST(self) -> None:  # noqa: N802 — имя метода HTTP
        length = int(self.headers.get("Content-Length", "0") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        _ReloadFacade.payloads.append(payload)
        # Соседние запросы группы чередуют награды: группа не константна.
        content = (
            r9_content("complete")
            if len(_ReloadFacade.payloads) % 2
            else r9_content("blocked")
        )
        self._send(
            200,
            {
                "choices": [
                    {
                        "message": {"content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "prompt_ids": [1, 2, 3],
                "response_ids": [4, 5, 6],
            },
        )


@pytest.fixture()
def reload_facade(tmp_path: Path):
    """Фейковый фасад в потоке; state_file меняется командой резагрузки."""
    state_file = tmp_path / "facade_tree_hash.txt"
    _ReloadFacade.reset(state_file)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FacadeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield base_url, state_file
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        _ReloadFacade.reset(None)


def _write_reload_script(tmp_path: Path, *, exit_code: int = 0) -> Path:
    """Скрипт перезагрузки: читает ``{ckpt}/meta.json`` и меняет tree_hash."""
    script = tmp_path / "fake_reload.py"
    script.write_text(
        "import json, sys\n"
        "ckpt, state = sys.argv[1], sys.argv[2]\n"
        "meta = json.load(open(ckpt + '/meta.json', encoding='utf-8'))\n"
        "hash_value = str(meta['tree_hash'])[:16]\n"
        "if len(sys.argv) > 3:\n"
        "    hash_value = sys.argv[3]\n"
        "open(state, 'w', encoding='utf-8').write(hash_value)\n"
        f"sys.exit({int(exit_code)})\n",
        encoding="utf-8",
    )
    return script


def _reload_command(script: Path, state_file: Path, *extra: str) -> str:
    parts = [
        shlex.quote(sys.executable),
        shlex.quote(str(script)),
        "{ckpt}",
        shlex.quote(str(state_file)),
        *extra,
    ]
    return " ".join(parts)


def _http_stage_args(
    tmp_path: Path,
    train: Path,
    base_url: str,
    *,
    golden: Path | None = None,
    steps: int = 2,
    extra: tuple[str, ...] = (),
) -> "rl.argparse.Namespace":
    argv = [
        "--train", str(train),
        "--repo-root", str(tmp_path),
        "--out", "out",
        "--preflight-gate", "off",
        "--provider", "http",
        "--base-url", base_url,
        "--group-size", "2",
        "--prompts-per-step", "1",
        "--steps", str(steps),
        "--optimizer", "on",
        "--policy-init", "random",
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--eval-every", "1",
    ]
    if golden is not None:
        argv.extend(["--golden", str(golden)])
    argv.extend(extra)
    return rl.parse_args(argv)


def _toy_optimizer() -> "rl.PolicyOptimizer":
    from test_run_rl_roles_optimizer import ToyBackend

    return rl.PolicyOptimizer(backend=ToyBackend(vocab_size=32), seed=7, lr=0.5)


def test_on_policy_reload_after_each_step(tmp_path: Path, reload_facade) -> None:
    """(а) команда вызвана каждый шаг с {ckpt}; журнал — on_policy/reload."""
    base_url, state_file = reload_facade
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    script = _write_reload_script(tmp_path)
    args = _http_stage_args(
        tmp_path,
        train,
        base_url,
        golden=golden,
        extra=(
            "--reload-cmd", _reload_command(script, state_file),
            "--reload-timeout", "10",
            "--eval-temperature", "0",
        ),
    )
    optimizer = _toy_optimizer()
    journal, code = rl.run_stage(args, optimizer=optimizer)
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["on_policy"] is True
    assert journal["reload_cmd_enabled"] is True
    assert journal["sampler"] == {
        "provider": "http",
        "base_url": base_url,
        "temperature": 1.0,
        "top_p": 0.95,
        "max_new_tokens": 160,
    }
    assert journal["golden_eval"] == {
        "provider": "http",
        "temperature": 0.0,
        "n": 1,
    }
    steps = journal["step_history"]
    assert [entry["step"] for entry in steps] == [0, 1]
    hashes = []
    for index, entry in enumerate(steps, start=1):
        reload_block = entry["reload"]
        assert reload_block["ckpt"] == f"checkpoints/step-{index:06d}"
        assert reload_block["seconds"] >= 0.0
        assert reload_block["warmup_seconds"] >= 0.0
        assert entry["policy_tree_hash"]
        hashes.append(entry["policy_tree_hash"])
        assert (
            tmp_path / "checkpoints" / f"step-{index:06d}" / "meta.json"
        ).is_file()
    assert hashes[0] != hashes[1]
    assert hashes[-1] == journal["optimizer"]["tree_hash_after"]
    # Команда перезагрузки подставляла {ckpt} и обновляла tree_hash фасада:
    # к концу прогона state_file несёт префикс последнего чекпойнта.
    assert state_file.read_text(encoding="utf-8").strip() == hashes[-1][:16]
    # Golden-оценка шла температурой замера, роллауты — температурой сэмплера.
    assert any(
        payload.get("temperature") == 0.0 and payload.get("max_tokens", 0) > 1
        for payload in _ReloadFacade.payloads
    )
    assert any(
        payload.get("temperature") == 1.0 for payload in _ReloadFacade.payloads
    )
    assert any(
        payload.get("max_tokens") == 1 for payload in _ReloadFacade.payloads
    ), "тёплый запрос перезагрузки не отправлен"
    serialized = json.dumps(journal, ensure_ascii=False)
    assert not HOME_PATH_RE.search(serialized)


def test_reload_nonzero_exit_is_reload_failed(tmp_path: Path, reload_facade) -> None:
    """(б) ненулевой код команды перезагрузки → reload_failed."""
    base_url, state_file = reload_facade
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    script = _write_reload_script(tmp_path, exit_code=3)
    args = _http_stage_args(
        tmp_path,
        train,
        base_url,
        steps=1,
        extra=(
            "--reload-cmd", _reload_command(script, state_file),
            "--reload-timeout", "10",
        ),
    )
    journal, code = rl.run_stage(args, optimizer=_toy_optimizer())
    assert code == 1
    assert journal["status"] == "reload_failed"
    assert "reload_failed" in journal["error"]
    assert "код 3" in journal["error"]


def test_reload_foreign_tree_hash_is_mismatch(tmp_path: Path, reload_facade) -> None:
    """(в) фасад отдаёт чужой tree_hash → reload_mismatch (fail-closed)."""
    base_url, state_file = reload_facade
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    script = _write_reload_script(tmp_path)
    foreign = "f" * 16
    args = _http_stage_args(
        tmp_path,
        train,
        base_url,
        steps=1,
        extra=(
            "--reload-cmd", _reload_command(script, state_file, foreign),
            "--reload-timeout", "10",
        ),
    )
    journal, code = rl.run_stage(args, optimizer=_toy_optimizer())
    assert code == 1
    assert journal["status"] == "reload_mismatch"
    assert "reload_mismatch" in journal["error"]


def test_http_without_reload_marks_off_policy(tmp_path: Path, reload_facade) -> None:
    """(г) http без --reload-cmd: стадия идёт, но помечена off-policy."""
    base_url, _state_file = reload_facade
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = _http_stage_args(tmp_path, train, base_url, steps=1)
    journal, code = rl.run_stage(args, optimizer=_toy_optimizer())
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["on_policy"] is False
    assert "off_policy_rollouts" in journal["warnings"]
    assert journal["reload_cmd_enabled"] is False


def test_masked_pg_http_requests_force_top_p_one(
    tmp_path: Path, reload_facade
) -> None:
    """(д) masked_pg: запросы HTTPProvider несут top_p=1.0 и T=1.0."""
    base_url, _state_file = reload_facade
    args = rl.parse_args(
        [
            "--train", "unused.jsonl",
            "--repo-root", str(tmp_path),
            "--provider", "http",
            "--base-url", base_url,
            "--objective", "masked_pg",
        ]
    )
    provider = rl.build_provider(args, tmp_path)
    assert isinstance(provider, rl.HTTPProvider)
    assert provider.masked_pg is True
    prompt = rl.Prompt(
        id="p0",
        role="r9",
        messages=({"role": "user", "content": "x"},),
        user_text="x",
        expected={"status": "complete"},
    )
    specs = provider.generate(prompt, 1, seed=1, step=0, attempt=0, prompt_index=0)
    assert specs[0].response_ids == (4, 5, 6)
    payload = _ReloadFacade.payloads[-1]
    assert payload["top_p"] == 1.0
    assert payload["temperature"] == 1.0


def test_masked_pg_sampler_mismatch_on_no_repeat(
    tmp_path: Path, reload_facade
) -> None:
    """(д) фасад с no_repeat_ngram ≠ 0 → sampler_mismatch с флагами подъёма."""
    base_url, _state_file = reload_facade
    _ReloadFacade.no_repeat_ngram = 2
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = rl.parse_args(
        [
            "--train", str(train),
            "--repo-root", str(tmp_path),
            "--out", "out",
            "--preflight-gate", "off",
            "--provider", "http",
            "--base-url", base_url,
            "--objective", "masked_pg",
            "--role", "r9",
            "--steps", "1",
        ]
    )
    journal, code = rl.run_stage(args)
    assert code == 1
    assert journal["status"] == "sampler_mismatch"
    assert "no_repeat_ngram=2" in journal["error"]
    assert "--decode-guard r9" in journal["error"]
    assert "--guard-temperature request" in journal["error"]
    assert "--no-repeat-ngram 0" in journal["error"]
    assert "--return-ids" in journal["error"]


def test_masked_pg_sampler_mismatch_on_guard_temperature(
    tmp_path: Path, reload_facade
) -> None:
    """(д) фасад в режиме zero → sampler_mismatch (политика T=1 не та)."""
    base_url, _state_file = reload_facade
    _ReloadFacade.guard_temperature = "zero"
    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = rl.parse_args(
        [
            "--train", str(train),
            "--repo-root", str(tmp_path),
            "--out", "out",
            "--preflight-gate", "off",
            "--provider", "http",
            "--base-url", base_url,
            "--objective", "masked_pg",
            "--steps", "1",
        ]
    )
    journal, code = rl.run_stage(args)
    assert code == 1
    assert journal["status"] == "sampler_mismatch"
    assert "guard_temperature" in journal["error"]


def test_masked_pg_requires_tokenizer_for_optimizer(tmp_path: Path) -> None:
    """masked_pg с шагом оптимизатора без --tokenizer — StageError."""
    cfg = rl.tiny_model_config()
    args = rl.parse_args(
        [
            "--train", "unused.jsonl",
            "--repo-root", str(tmp_path),
            "--objective", "masked_pg",
        ]
    )
    with pytest.raises(rl.StageError, match="tokenizer"):
        rl.build_optimizer(args, tmp_path, cfg=cfg)


# --------------------------------------------------------------------------- #
# Итерация №2: якорь ToyBackend (identity-маска) в журнале стадии
# --------------------------------------------------------------------------- #


def test_toy_anchor_masked_pg_identity_mask_journal(tmp_path: Path) -> None:
    """β>0: якорь ToyBackend с identity-маской; шапка anchor и ref_kl_mean.

    ``--beta > 0`` включает ``ref_params`` (копию стартовой политики):
    ``ref_logprobs`` считаются под ней, ``ref_kl_mean`` шага пишется в
    журнал, а ``ref_tree_hash`` совпадает с ``tree_hash_before``.
    """
    from test_run_rl_roles_optimizer import ToyBackend

    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    golden = write_jsonl(tmp_path / "golden.jsonl", [r9_record("g0")])
    args = rl.parse_args(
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
            "--objective", "masked_pg",
            "--beta", "0.1",
            "--lr", "0.1",
        ]
    )

    def identity_mask(rollout):
        return [[True] * 32 for _ in rollout.spec.response_ids]

    optimizer = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32),
        seed=7,
        lr=0.1,
        beta=0.1,
        objective="masked_pg",
        mask_fn=identity_mask,
    )

    def provider_factory(prompt, k, attempt, calls):
        specs = []
        for index in range(k):
            content = r9_content("complete") if index % 2 == 0 else "не json"
            specs.append(
                rl.RolloutSpec(
                    content=content,
                    prompt_ids=(1, 2, 3),
                    response_ids=(4 + index, 5, 6),
                )
            )
        return specs

    journal, code = rl.run_stage(
        args,
        provider=ScriptedProvider(provider_factory),
        optimizer=optimizer,
    )
    assert code == 0, journal.get("error")
    assert journal["status"] == "ok"
    assert journal["anchor"] == {
        "enabled": True,
        "beta": 0.1,
        "ref_tree_hash": journal["optimizer"]["tree_hash_before"],
    }
    metrics = optimizer.history
    assert len(metrics) == 2
    # Первый шаг: политика совпадает с якорем — KL ровно ноль.
    assert metrics[0]["ref_kl_mean"] == pytest.approx(0.0, abs=1e-9)
    for metric in metrics:
        assert metric["ref_kl_mean"] is not None
        assert math.isfinite(metric["ref_kl_mean"])
    assert [entry["ref_kl_mean"] for entry in journal["step_history"]] == [
        metric["ref_kl_mean"] for metric in metrics
    ]
    # Якорь не сдвинулся после шагов; веса политики — сдвинулись.
    assert optimizer.ref_tree_hash == journal["optimizer"]["tree_hash_before"]
    assert optimizer.backend.tree_hash(optimizer.ref_params) == (
        journal["optimizer"]["tree_hash_before"]
    )
    assert (
        journal["optimizer"]["tree_hash_after"]
        != journal["optimizer"]["tree_hash_before"]
    )


def test_anchor_disabled_without_beta(tmp_path: Path) -> None:
    """β=0: якоря нет — anchor.enabled false, ref_kl_mean шагов None."""
    from test_run_rl_roles_optimizer import ToyBackend

    train = write_jsonl(tmp_path / "train.jsonl", [r9_record("p0")])
    args = rl.parse_args(
        [
            "--train", str(train),
            "--repo-root", str(tmp_path),
            "--out", "out",
            "--checkpoint-dir", "checkpoint",
            "--preflight-gate", "off",
            "--group-size", "2",
            "--prompts-per-step", "1",
            "--steps", "1",
            "--optimizer", "on",
            "--policy-init", "random",
        ]
    )
    optimizer = rl.PolicyOptimizer(
        backend=ToyBackend(vocab_size=32), seed=7, lr=0.1
    )

    def provider_factory(prompt, k, attempt, calls):
        return [
            rl.RolloutSpec(
                content=r9_content("complete") if index % 2 == 0 else "не json",
                prompt_ids=(1, 2, 3),
                response_ids=(4 + index, 5, 6),
            )
            for index in range(k)
        ]

    journal, code = rl.run_stage(
        args,
        provider=ScriptedProvider(provider_factory),
        optimizer=optimizer,
    )
    assert code == 0, journal.get("error")
    assert journal["anchor"] == {
        "enabled": False,
        "beta": 0.0,
        "ref_tree_hash": None,
    }
    assert optimizer.ref_params is None
    assert journal["step_history"][0]["ref_kl_mean"] is None
