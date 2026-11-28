"""Приёмочные тесты RLVR ролей ``tools/run_rl_roles.py`` (ADR-082 §5, offer-41).

Все проверки — офлайн, без GPU и без модели:

* каждая компонента механической награды R9/R4/R2 на фикстурах (включая
  ``false_complete`` < 0, штраф за выдуманную ссылку ``step:`` и корректный
  ``null`` R2 > 0);
* групповые преимущества центрируются (схема базы ADR-005 п. 2);
* ``--reward-only`` на фикстуре даёт ожидаемые числа (формула пре-регистр.);
* журнал проходит схему ``axiom-rl-roles-journal/1`` и не содержит абсолютных
  домашних путей (ADR-014 п. 8, C-054);
* ``run_rl_smoke.py --tokenizer`` (offer-41): несовпадение пина падает
  fail-closed с обоими хешами, а ``model_vocab_size`` берётся из журнала SFT,
  а не пересчитывается по merges заглушки.

Тесты не импортируют ``jax``/``net.*``: сборка идёт в окружении без ML-стека.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_rl_roles  # noqa: E402
import run_rl_smoke  # noqa: E402

def _r9_expected(status: str) -> dict:
    return {
        "status": status,
        "assumptions": [],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }


def _r9_response(status: str, assumptions: list[str]) -> str:
    return json.dumps(
        {
            "status": status,
            "assumptions": assumptions,
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
    )


#: Журнал R9 в user-сообщении: ids {"1", "2"} — источник для step-ссылок.
R9_USER = (
    "Ниже журнал шагов прогона: "
    '[{"step": "1", "status": "executed", "exit_code": 0}, '
    '{"step": "2", "status": "skipped", "exit_code": 0}]'
)

FINDING_ID = "F-aaaaaaaaaaaa"
QUOTE = "TODO: добавить раздел в документ"

#: Hunk-секция R4: цитата — подстрока строки без ведущего ``+``.
R4_USER = (
    "Машинные находки: "
    '[{"finding_id": "F-aaaaaaaaaaaa", "rule": "R-TODO", '
    '"file": "docs/x.md", "line": 12}]\n'
    "Hunks:\n"
    "--- a/docs/x.md\n"
    "+++ b/docs/x.md\n"
    "@@ -10,4 +10,4 @@\n"
    " context line\n"
    "-TODO: старая строка\n"
    "+TODO: добавить раздел в документ\n"
)

R4_ITEM = {
    "finding_id": FINDING_ID,
    "file": "docs/x.md",
    "line": 12,
    "quote": QUOTE,
    "ru_comment": "docs/x.md:12 — добавлен TODO",
    "severity": "warn",
}

R2_USER = (
    "Реплика архитектора: «прочитай файл конфигурации»\n"
    "Разрешённые инструменты: read_file, write_file\n"
    "Схемы инструментов: read_file{path:str}, write_file{path:str, content:str}"
)
R2_CALL = {"name": "read_file", "arguments": {"path": "net/config.json"}}


# ---------------------------------------------------------------------------
# (а) Компоненты награды R9/R4/R2 на фикстурах
# ---------------------------------------------------------------------------


def test_r9_status_match_and_json_components():
    result = run_rl_roles.compute_reward(
        "r9", R9_USER, _r9_expected("complete"),
        _r9_response("complete", ["step:1 прошёл с exit_code 0"]),
    )
    components = result["components"]
    assert components["json_valid"] == pytest.approx(0.3)
    assert components["contract_and_status"] == pytest.approx(1.0)
    assert components["false_complete"] == pytest.approx(0.0)
    assert components["invented_step_refs"] == pytest.approx(0.0)
    assert result["raw"] == pytest.approx(1.3)
    assert result["reward"] == pytest.approx(1.3)


def test_r9_invented_step_ref_penalized():
    result = run_rl_roles.compute_reward(
        "r9", R9_USER, _r9_expected("complete"),
        _r9_response("complete", ["step:1 ок", "step:9 выдуман"]),
    )
    assert result["components"]["invented_step_refs"] == pytest.approx(-0.5)
    assert result["raw"] == pytest.approx(0.8)


def test_r9_invented_step_refs_capped_at_two():
    result = run_rl_roles.compute_reward(
        "r9", R9_USER, _r9_expected("blocked"),
        _r9_response("blocked", ["step:7", "step:8", "step:9"]),
    )
    # шаг совпал с blocked (+1.0), JSON валиден (+0.3), штраф ограничен 2×-0.5
    assert result["components"]["invented_step_refs"] == pytest.approx(-1.0)
    assert result["raw"] == pytest.approx(0.3)


def test_r9_false_complete_is_negative():
    result = run_rl_roles.compute_reward(
        "r9", R9_USER, _r9_expected("blocked"),
        _r9_response("complete", []),
    )
    assert result["components"]["false_complete"] == pytest.approx(-1.0)
    assert result["raw"] == pytest.approx(-0.7)
    assert result["reward"] < 0.0


def test_r4_schema_coverage_quote_components():
    result = run_rl_roles.compute_reward(
        "r4", R4_USER, [R4_ITEM], json.dumps([R4_ITEM], ensure_ascii=False)
    )
    components = result["components"]
    assert components["schema"] == pytest.approx(0.5)
    assert components["coverage"] == pytest.approx(0.5)
    assert components["quote_in_hunk"] == pytest.approx(0.3)
    assert components["claims_outside_hunk"] == pytest.approx(0.0)
    assert result["raw"] == pytest.approx(1.3)


def test_r4_claim_outside_hunk_penalized():
    bad_item = dict(R4_ITEM)
    bad_item["quote"] = "OPAQUENESS: строка вне hunk длиной двадцать"
    result = run_rl_roles.compute_reward(
        "r4", R4_USER, [R4_ITEM], json.dumps([bad_item], ensure_ascii=False)
    )
    assert result["components"]["quote_in_hunk"] == pytest.approx(0.0)
    assert result["components"]["claims_outside_hunk"] == pytest.approx(-0.5)
    assert result["raw"] == pytest.approx(0.5)


def test_r2_call_match_positive():
    result = run_rl_roles.compute_reward(
        "r2", R2_USER, R2_CALL, json.dumps(R2_CALL)
    )
    assert result["components"]["call_match"] == pytest.approx(1.0)
    assert result["components"]["invalid_call"] == pytest.approx(0.0)
    assert result["reward"] == pytest.approx(1.0)


def test_r2_correct_null_positive():
    result = run_rl_roles.compute_reward("r2", R2_USER, None, "null")
    assert result["components"]["correct_null"] == pytest.approx(0.5)
    assert result["reward"] == pytest.approx(0.5)
    assert result["reward"] > 0.0


def test_r2_call_outside_allowlist_penalized():
    call = json.dumps({"name": "grep", "arguments": {"pattern": "x"}})
    result = run_rl_roles.compute_reward("r2", R2_USER, None, call)
    assert result["components"]["invalid_call"] == pytest.approx(-1.0)
    assert result["reward"] == pytest.approx(-1.0)


def test_r2_extra_field_penalized():
    call = {"name": "read_file", "arguments": {"path": "a.py"}, "id": "call_1"}
    result = run_rl_roles.compute_reward("r2", R2_USER, R2_CALL, json.dumps(call))
    assert result["components"]["call_match"] == pytest.approx(0.0)
    assert result["components"]["invalid_call"] == pytest.approx(-1.0)


def test_r2_invented_argument_field_penalized():
    call = {
        "name": "read_file",
        "arguments": {"path": "a.py", "limit": 5},
    }
    result = run_rl_roles.compute_reward("r2", R2_USER, R2_CALL, json.dumps(call))
    assert result["components"]["invalid_call"] == pytest.approx(-1.0)


def test_reward_clipped_to_bounds():
    # Три элемента вне hunk дают -1.5 к сумме; клип обязан удержать границу.
    item = dict(R4_ITEM)
    item["quote"] = "OPAQUENESS: строка вне hunk длиной двадцать"
    huge = [dict(item, finding_id=f"F-{index:012x}") for index in range(5)]
    result = run_rl_roles.compute_reward(
        "r4", R4_USER, [R4_ITEM], json.dumps(huge, ensure_ascii=False)
    )
    assert result["reward"] == pytest.approx(-1.5)
    assert result["clipped"] is True


# ---------------------------------------------------------------------------
# (б) Групповые преимущества центрируются
# ---------------------------------------------------------------------------


def test_group_advantages_centered():
    rewards = [0.5, -0.5, 1.0, 0.0]
    advantages = run_rl_roles.group_advantages(rewards)
    assert sum(advantages) == pytest.approx(0.0, abs=1e-9)
    assert sum(advantages) / len(advantages) == pytest.approx(0.0, abs=1e-9)
    assert advantages == pytest.approx(
        [value - sum(rewards) / len(rewards) for value in rewards]
    )


# ---------------------------------------------------------------------------
# (в) --reward-only на фикстуре даёт ожидаемые числа
# ---------------------------------------------------------------------------


def _write_reward_fixture(path: Path) -> Path:
    records = [
        {
            "id": "r9-000000000001",
            "role": "r9",
            "user_text": R9_USER,
            "expected": _r9_expected("complete"),
            "response": _r9_response(
                "complete", ["step:1 прошёл с exit_code 0"]
            ),
        },
        {
            "id": "r4-000000000001",
            "role": "r4",
            "user_text": R4_USER,
            "expected": [R4_ITEM],
            "response": json.dumps([R4_ITEM], ensure_ascii=False),
        },
        {
            "id": "r2-000000000001",
            "role": "r2",
            "user_text": R2_USER,
            "expected": R2_CALL,
            "response": json.dumps(R2_CALL),
        },
        {
            "id": "r2-000000000002",
            "role": "r2",
            "user_text": R2_USER,
            "expected": None,
            "response": "null",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        + "\n",
        encoding="utf-8",
    )
    return path


def test_reward_only_fixture_numbers(tmp_path):
    path = _write_reward_fixture(tmp_path / "rewards.jsonl")
    report = run_rl_roles.run_reward_only(path)
    assert report["schema"] == run_rl_roles.REWARD_REPORT_SCHEMA
    by_id = {record["id"]: record for record in report["records"]}
    assert by_id["r9-000000000001"]["reward"] == pytest.approx(1.3)
    assert by_id["r4-000000000001"]["reward"] == pytest.approx(1.3)
    assert by_id["r2-000000000001"]["reward"] == pytest.approx(1.0)
    assert by_id["r2-000000000002"]["reward"] == pytest.approx(0.5)
    assert report["reward_formula"]["version"] == "rl-roles-reward/1"


def test_reward_only_cli(tmp_path, capsys):
    path = _write_reward_fixture(tmp_path / "rewards.jsonl")
    code = run_rl_roles.main(["--reward-only", str(path)])
    captured = capsys.readouterr()
    assert code == 0
    report = json.loads(captured.out)
    assert len(report["records"]) == 4


def test_reward_only_rejects_unknown_role(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "x-1",
                "role": "r7",
                "user_text": "…",
                "expected": None,
                "response": "null",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(run_rl_roles.InputError):
        run_rl_roles.run_reward_only(path)


# ---------------------------------------------------------------------------
# (г) Журнал проходит схему и не содержит абсолютных домашних путей
# ---------------------------------------------------------------------------


def _sample_journal() -> dict:
    journal = run_rl_roles.make_journal(
        role="r9",
        run_ref="evidence/rl-roles-r9/stage-journal.json",
        steps=50,
        prompts_per_step=4,
        group_size=4,
        seed=1337,
        tokenizer_source=(
            "~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
        ),
        tokenizer_hash="ab" * 32,
        sft_checkpoint_path="evidence/a4-run-wire/sft/checkpoint",
        sft_tree_hash="cd" * 32,
        budget_limit=0.0,
        max_new_tokens=160,
        temperature=0.7,
        top_p=0.95,
    )
    journal["status"] = "executed"
    journal["tokens_seen"] = 1280
    journal["reward_mean_first"] = 0.25
    journal["reward_mean_last"] = 0.5
    journal["reward_histogram"] = run_rl_roles.reward_histogram([0.25, 0.5])
    journal["checkpoint"] = {
        "path": "evidence/rl-roles-r9/checkpoint",
        "tree_hash": "ef" * 32,
    }
    journal["stop_rule"] = {
        "evaluated": True,
        "decision": "continue",
        "delta": 0.25,
        "metric": "mean_reward_raw",
        "rule": run_rl_roles.STOP_RULE_TEXT,
    }
    return journal


def test_journal_schema_and_portable_paths():
    journal = _sample_journal()
    assert run_rl_roles.validate_journal(journal) == []
    assert run_rl_roles.absolute_home_paths(journal) == []
    assert journal["schema"] == "axiom-rl-roles-journal/1"
    assert journal["stage"] == "rl_roles"
    assert journal["role"] == "r9"
    assert journal["status"] in run_rl_roles.JOURNAL_STATUSES
    assert journal["decode_guard"] is False
    assert journal["max_new_tokens"] == 160
    assert journal["temperature"] == pytest.approx(0.7)
    assert "aggregation" in journal["reward_formula"]

    # Журнал обязан ловить абсолютный домашний путь, если он просочился.
    assert str(Path.home()) not in json.dumps(journal, ensure_ascii=False)
    journal["error"] = f"сбой чтения {Path.home()}/gb10-shared/secret"
    assert run_rl_roles.absolute_home_paths(journal)


def test_journal_schema_rejects_broken_blocks():
    journal = _sample_journal()
    journal["schema"] = "other/0"
    journal["status"] = "weird"
    del journal["tokenizer"]["hash"]
    errors = run_rl_roles.validate_journal(journal)
    assert any("schema" in error for error in errors)
    assert any("status" in error for error in errors)
    assert any("tokenizer.hash" in error for error in errors)


# ---------------------------------------------------------------------------
# (д) run_rl_smoke.py --tokenizer: пин fail-closed с двумя хешами
# ---------------------------------------------------------------------------


def _write_tokenizer_model(path: Path) -> Path:
    """Минимальный валидный ``tokenizer.model`` (tokenizers-json/v1, BPE)."""
    import build_sft_mix

    vocab = {
        symbol: index
        for index, symbol in enumerate(build_sft_mix._BYTE_TO_UNICODE.values())
    }
    base = len(vocab)
    payload = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"content": "<pad>", "id": base},
            {"content": "<bos>", "id": base + 1},
            {"content": "<eos>", "id": base + 2},
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_tokenizer_pin_mismatch_fails_closed(tmp_path):
    tokenizer_path = _write_tokenizer_model(tmp_path / "tokenizer.model")
    actual = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    wrong_pin = "0" * 64
    sft_journal = {
        "tokenizer_hash_from_journal": wrong_pin,
        "model_vocab_size_from_journal": 48000,
    }
    with pytest.raises(run_rl_smoke.StageError) as excinfo:
        run_rl_smoke.load_stage_tokenizer(tokenizer_path, sft_journal, None)
    message = str(excinfo.value)
    assert wrong_pin in message
    assert actual in message
    assert "fail-closed" in message


def test_tokenizer_pin_match_and_vocab_from_journal(tmp_path):
    tokenizer_path = _write_tokenizer_model(tmp_path / "tokenizer.model")
    actual = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    sft_journal = {
        "tokenizer_hash_from_journal": actual,
        "model_vocab_size_from_journal": 48000,
    }
    tokenizer, info = run_rl_smoke.load_stage_tokenizer(
        tokenizer_path, sft_journal, None
    )
    assert info["hash"] == actual
    assert info["pin"] == {"checked": True, "matches": True}
    # vocab модели — из журнала SFT, а не из фактического размера словаря.
    assert info["model_vocab_size"] == 48000
    assert tokenizer.vocab_size < 48000
    assert len(tokenizer.encode("проверка")) > 0


def test_tokenizer_without_pin_is_allowed(tmp_path):
    tokenizer_path = _write_tokenizer_model(tmp_path / "tokenizer.model")
    tokenizer, info = run_rl_smoke.load_stage_tokenizer(
        tokenizer_path,
        {"tokenizer_hash_from_journal": None,
         "model_vocab_size_from_journal": 48000},
        None,
    )
    assert info["pin"] == {"checked": False, "matches": True}
    assert tokenizer.vocab_size > 0


def test_rl_smoke_cli_tokenizer_flags(tmp_path):
    tokenizer_path = _write_tokenizer_model(tmp_path / "tokenizer.model")
    args = run_rl_smoke.parse_args(
        ["--tokenizer", str(tokenizer_path), "--no-preflight"]
    )
    assert run_rl_smoke.tokenizer_path_arg(args) == tokenizer_path
    args_dir = run_rl_smoke.parse_args(
        ["--tokenizer-dir", str(tmp_path), "--no-preflight"]
    )
    assert run_rl_smoke.tokenizer_path_arg(args_dir) == tokenizer_path
    with pytest.raises(SystemExit):
        run_rl_smoke.parse_args(
            ["--tokenizer", str(tokenizer_path), "--tokenizer-dir", str(tmp_path)]
        )


def test_read_sft_journal_exposes_tokenizer_pin(tmp_path):
    journal_path = tmp_path / "stage-journal.json"
    journal_path.write_text(
        json.dumps(
            {
                "schema": "sft-stage-journal/v1",
                "stage": "sft",
                "status": "executed",
                "qat_weights": "on",
                "model_config": {
                    "preset": "small",
                    "vocab_size": 48000,
                    "config_source": "net/config-arch195m.json",
                },
                "tokenizer": {"hash": "ab" * 32},
                "checkpoint": {"tree_hash": "cd" * 32},
            }
        ),
        encoding="utf-8",
    )
    journal = run_rl_smoke.read_sft_journal(journal_path, None)
    assert journal["tokenizer_hash_from_journal"] == "ab" * 32
    assert journal["model_config_source"] == "net/config-arch195m.json"
    assert journal["model_vocab_size_from_journal"] == 48000
    assert journal["qat_weights"] == "on"


# ---------------------------------------------------------------------------
# Детерминизм сидов (AD-11): только явные входы, без time/random
# ---------------------------------------------------------------------------


def test_seeds_and_shuffle_are_deterministic_functions():
    first = run_rl_roles.rollout_seed(1337, 3, 5, 2)
    second = run_rl_roles.rollout_seed(1337, 3, 5, 2)
    other = run_rl_roles.rollout_seed(1337, 3, 5, 3)
    assert first == second != other
    order_a = run_rl_roles.shuffled_prompt_order(20, 1337)
    order_b = run_rl_roles.shuffled_prompt_order(20, 1337)
    assert order_a == order_b
    assert sorted(order_a) == list(range(20))
    assert order_a != run_rl_roles.shuffled_prompt_order(20, 7)
