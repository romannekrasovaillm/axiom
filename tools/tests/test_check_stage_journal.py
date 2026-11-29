"""Контрактные тесты проверки журнала стадии ролевого пайпа
(`tools/check_stage_journal.py`).

Источник истины — `docs/specs/SFT-ROLES-STAGE.delta.md` §3 (обязательные поля
журнала `sft_roles`), `axiom-rl-roles-journal/2` (ADR-085 п. 9) и находка
finding-40: текущие журналы `evidence/runs/axiom-sft-r9-v2e` и
`evidence/runs/rl3-onpolicy-r9-v2d-full` обязаны FAIL с поимённым перечнем
полей, а не проходить «по общему виду».

Сценарии:
* полная фикстура `sft_roles` -> PASS;
* отсутствие обязательных полей -> FAIL, каждое поле названо;
* чужая версия `stage_set` -> FAIL;
* полная фикстура `rl_roles` -> PASS; нулевые GPU-часы при ненулевом
  wall-clock и вход без sha256 -> FAIL (`budget.gpu_hours_used`,
  `inputs.train`);
* текущие журналы v2e/rl3 -> FAIL с полями из finding-40;
* `--selftest` и `--json` — машинный контракт;
* журнал не читается -> код 2, а не ложный PASS.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
SCRIPT = TOOLS_DIR / "check_stage_journal.py"

V2E_JOURNAL = CASE_DIR / "evidence" / "runs" / "axiom-sft-r9-v2e" / "stage-journal.json"
RL3_JOURNAL = (
    CASE_DIR
    / "evidence"
    / "runs"
    / "rl3-onpolicy-r9-v2d-full"
    / "stage-journal.json"
)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(CASE_DIR),
    )


def _write(path: Path, obj: dict) -> Path:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sft_roles_journal() -> dict:
    """Полная фикстура §3: все обязательные поля, относительные пути."""
    return {
        "run_ref": "sft-roles-r2-v2-fixture",
        "stage": "sft_roles",
        "stage_set_version": "v2",
        "status": "executed",
        "variant": "V2",
        "roles": ["r2"],
        "dataset_card": {
            "sha256": "a" * 64,
            "train": 1202,
            "golden_excluded": 150,
            "licenses": ["private-corpus"],
        },
        "tokens_seen": 8000000,
        "loss_first": 1.5,
        "loss_last": 0.9,
        "seed": 1337,
        "qat_weights": "off",
        "checkpoint": {"path": "checkpoints/sft-roles-r2", "tree_hash": "b" * 64},
        "gpu_hours": 5.5,
        "budget_hours": 24,
        "wall_clock_s": 19800,
    }


def _rl_roles_journal() -> dict:
    """Полная фикстура `axiom-rl-roles-journal/2` (ADR-085 п. 9)."""
    return {
        "schema": "axiom-rl-roles-journal/2",
        "stage": "rl_roles",
        "stage_set_version": "v2",
        "status": "executed",
        "role": "r9",
        "seed": 1337,
        "steps": 20,
        "pre_rl_gate": {"passed": True},
        "golden_before": {"step": 0, "n": 50},
        "golden_after": {"step": 20, "n": 50},
        "budget": {
            "gpu_hours_limit": 10.0,
            "gpu_hours_used": 1.4,
            "within_limit": True,
            "wall_clock_s": 5066.8,
        },
        "tokenizer": {"hash": "c" * 64},
        "sft_checkpoint": {"path": "checkpoints/sft_step_4000", "tree_hash": "d" * 64},
        "policy_checkpoint": {"path": "checkpoints/rl-step-20", "tree_hash": "e" * 64},
        "stop_rule": {"decision": "stop"},
        "inputs": {
            "train": {"path": "data/train.jsonl", "sha256": "f" * 64},
            "golden": {"path": "data/golden.jsonl", "sha256": "0" * 64},
        },
    }


# --- sft_roles: спека §3 ------------------------------------------------------


def test_sft_roles_full_fixture_passes(tmp_path: Path) -> None:
    path = _write(tmp_path / "journal.json", _sft_roles_journal())
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "verdict: PASS" in result.stdout
    assert "finding:" not in result.stdout


@pytest.mark.parametrize(
    "key",
    [
        "run_ref",
        "stage_set_version",
        "status",
        "variant",
        "roles",
        "dataset_card",
        "tokens_seen",
        "loss_first",
        "loss_last",
        "seed",
        "qat_weights",
        "checkpoint",
        "gpu_hours",
        "budget_hours",
        "wall_clock_s",
    ],
)
def test_missing_sft_roles_field_is_named(tmp_path: Path, key: str) -> None:
    """Отсутствие любого обязательного поля §3 -> FAIL с именем поля."""
    journal = _sft_roles_journal()
    journal.pop(key)
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "verdict: FAIL" in result.stdout
    assert f"finding: {key}" in result.stdout, result.stdout


def test_sft_roles_wrong_stage_and_dataset_card_are_named(tmp_path: Path) -> None:
    """Журнал доменной стадии (`stage: sft`) и карточка без сплитов — FAIL:
    именно эти поля названы в finding-40 у v2e."""
    journal = _sft_roles_journal()
    journal["stage"] = "sft"
    journal["dataset_card"] = {"sha256": "a" * 64, "lines": 9379}
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    for field in (
        "stage",
        "dataset_card.train",
        "dataset_card.golden_excluded",
        "dataset_card.licenses",
    ):
        assert f"finding: {field}" in result.stdout, result.stdout


def test_sft_roles_foreign_stage_set_version_fails(tmp_path: Path) -> None:
    journal = _sft_roles_journal()
    journal["stage_set_version"] = "v1"
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "finding: stage_set_version" in result.stdout


def test_sft_roles_loss_not_falling_fails(tmp_path: Path) -> None:
    """Спека §4 п. 5: у исполненной стадии loss_first > loss_last."""
    journal = _sft_roles_journal()
    journal["loss_first"] = 0.5
    journal["loss_last"] = 0.9
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "finding: loss_first/loss_last" in result.stdout


def test_sft_roles_budget_exceeded_fails(tmp_path: Path) -> None:
    journal = _sft_roles_journal()
    journal["gpu_hours"] = 30
    journal["budget_hours"] = 24
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "finding: gpu_hours" in result.stdout


def test_absolute_paths_are_findings(tmp_path: Path) -> None:
    journal = _sft_roles_journal()
    journal["checkpoint"]["path"] = "/home/builder/checkpoints/sft-roles-r2"
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "абсолютный путь запрещён" in result.stdout
    assert "checkpoint.path" in result.stdout


def test_budget_estimate_missing_is_named(tmp_path: Path) -> None:
    """AD-8/C-041 + finding-40: budget.estimate_present=false -> FAIL."""
    journal = _sft_roles_journal()
    journal["budget"] = {"estimate_present": False, "run_ref": "sft-smoke"}
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 1
    assert "finding: budget.estimate_present" in result.stdout


# --- rl_roles: axiom-rl-roles-journal/2 + finding-40 ------------------------


def test_rl_roles_full_fixture_passes(tmp_path: Path) -> None:
    path = _write(tmp_path / "journal.json", _rl_roles_journal())
    result = _run("--stage", "rl_roles", str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "verdict: PASS" in result.stdout


def test_rl_roles_zero_gpu_hours_and_unpinned_input_fail(tmp_path: Path) -> None:
    """finding-40: 0.0 GPU-ч при 5066 с и `inputs.train` строкой без sha —
    обе находки обязаны быть названы полями."""
    journal = _rl_roles_journal()
    journal["budget"]["gpu_hours_used"] = 0.0
    journal["budget"]["wall_clock_s"] = 5066.834
    journal["inputs"]["train"] = "data/train.jsonl"
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "rl_roles", str(path))
    assert result.returncode == 1
    assert "finding: budget.gpu_hours_used" in result.stdout
    assert "finding: inputs.train" in result.stdout


def test_rl_roles_missing_stage_fields_are_named(tmp_path: Path) -> None:
    journal = _rl_roles_journal()
    journal.pop("stage")
    journal.pop("stage_set_version")
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "rl_roles", str(path))
    assert result.returncode == 1
    assert "finding: stage" in result.stdout
    assert "finding: stage_set_version" in result.stdout


# --- Текущие журналы (факт, не правим): ожидаем FAIL по finding-40 ----------


@pytest.mark.skipif(not V2E_JOURNAL.is_file(), reason="журнал v2e отсутствует")
def test_current_v2e_journal_fails_naming_finding_fields() -> None:
    result = _run("--stage", "sft_roles", str(V2E_JOURNAL))
    assert result.returncode == 1
    for field in (
        "stage",
        "stage_set_version",
        "variant",
        "roles",
        "gpu_hours",
        "budget_hours",
    ):
        assert f"finding: {field}" in result.stdout, result.stdout


@pytest.mark.skipif(not RL3_JOURNAL.is_file(), reason="журнал rl3 отсутствует")
def test_current_rl3_journal_fails_naming_finding_fields() -> None:
    result = _run("--stage", "rl_roles", str(RL3_JOURNAL))
    assert result.returncode == 1
    assert "finding: budget.gpu_hours_used" in result.stdout
    assert "finding: inputs.train" in result.stdout


# --- CLI-контракт ------------------------------------------------------------


def test_missing_journal_is_error_not_pass(tmp_path: Path) -> None:
    result = _run("--stage", "sft_roles", str(tmp_path / "absent.json"))
    assert result.returncode == 2
    assert "не найден" in result.stderr
    assert "PASS" not in result.stdout


def test_broken_json_is_error_not_pass(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{ это не JSON", encoding="utf-8")
    result = _run("--stage", "sft_roles", str(path))
    assert result.returncode == 2
    assert "не является валидным JSON" in result.stderr
    assert "PASS" not in result.stdout


def test_unknown_stage_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "journal.json", _sft_roles_journal())
    result = _run("--stage", "pretrain_checkpoint", str(path))
    assert result.returncode == 2


def test_json_output_contract(tmp_path: Path) -> None:
    journal = _sft_roles_journal()
    journal.pop("variant")
    path = _write(tmp_path / "journal.json", journal)
    result = _run("--stage", "sft_roles", "--json", str(path))
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["stage"] == "sft_roles"
    assert payload["verdict"] == "FAIL"
    assert any(item["field"] == "variant" for item in payload["findings"])


def test_selftest_reports_all_scenarios() -> None:
    result = _run("--selftest")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "selftest: 7/7" in result.stdout
