"""Тесты плана прогона эксперимента B (``run_sft_r9_oracle.sh``).

Скрипт обязан:

* по умолчанию печатать план и не запускать модель/обучение (AD-7: GPU в
  волне 3 запрещён);
* проверять смету AD-8 до плана: отсутствие файла или чужой ``run_ref`` —
  отказ (код 2), а не «план без сметы»;
* перечислять пять шагов в фиксированном порядке: build → verify → SFT →
  журнал стадии → страж журнала;
* в ``--json`` отдавать машинный план с числом GPU-часов и ``gpu_used=false``;
* требовать ``--allow-gpu`` и ``NET_JAX_BACKEND`` для исполнения.

Скрипт запускается через ``bash`` из корня репозитория; GPU и сеть не трогаются.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "run_sft_r9_oracle.sh"


def _budget(tmp_path: Path, run_ref: str = "axiom-sft-r9-v3-oracle", gpu_hours: float = 2.1) -> Path:
    path = tmp_path / "budget.json"
    path.write_text(
        json.dumps(
            {
                "schema": "budget-estimate/v1",
                "run_ref": run_ref,
                "gpu_type": "GB10",
                "gpu_hours_estimate": gpu_hours,
                "usd_estimate": 0.0,
                "limit_usd": 0.0,
                "budget_method": "ADR-072: 6·N·D с recompute; эмпирическая цена шага v2e",
                "stop_rule": "фиксированные 4000 шагов; превышение сметы — стоп",
                "approved_by": "architect — ADR-086 п. 6, offer-74",
                "created_at": "2026-11-29T20:40:00+03:00",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _run(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged.pop("NET_JAX_BACKEND", None)
    if env:
        merged.update(env)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=merged,
        check=False,
    )


def test_plan_exits_zero_and_prints_run_ref(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--plan", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    assert result.returncode == 0, result.stderr
    assert "[plan] run_ref=axiom-sft-r9-v3-oracle" in result.stdout
    assert "[plan] done" in result.stdout


def test_plan_prints_all_five_commands(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--plan", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    assert result.returncode == 0
    for marker in ("1/5 build", "2/5 verify", "3/5 sft", "4/5 journal", "5/5 check"):
        assert marker in result.stdout
    assert "tools/build_r9_oracle_sft.py build" in result.stdout
    assert "tools/build_r9_oracle_sft.py verify" in result.stdout
    assert "tools/run_sft_smoke.py" in result.stdout
    assert "tools/write_sft_roles_journal.py" in result.stdout
    assert "tools/check_stage_journal.py --stage sft_roles" in result.stdout


def test_plan_json_parses(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--plan", "--json", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["run_ref"] == "axiom-sft-r9-v3-oracle"
    assert payload["mode"] == "plan"
    assert payload["gpu_used"] is False


def test_plan_json_lists_five_commands(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--plan", "--json", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    payload = json.loads(result.stdout)
    assert len(payload["commands"]) == 5
    assert payload["steps"] == 4000
    assert payload["variant"] == "V2"


def test_missing_budget_fails(tmp_path: Path) -> None:
    result = _run(["--plan", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(tmp_path / "nope.json")])
    assert result.returncode == 2
    assert "смета отсутствует" in result.stderr
    assert "[plan]" not in result.stdout


def test_budget_run_ref_mismatch_fails(tmp_path: Path) -> None:
    budget = _budget(tmp_path, run_ref="другой-прогон")
    result = _run(["--plan", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    assert result.returncode == 2
    assert "run_ref" in result.stderr


def test_unknown_argument_fails(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--plan", "--budget", str(budget), "--nonsense"])
    assert result.returncode == 2
    assert "неизвестный аргумент" in result.stderr


def test_execute_requires_allow_gpu(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(["--execute", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)])
    assert result.returncode == 2
    assert "allow-gpu" in result.stderr


def test_execute_requires_backend(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    result = _run(
        ["--execute", "--allow-gpu", "--run-ref", "axiom-sft-r9-v3-oracle", "--budget", str(budget)]
    )
    assert result.returncode == 2
    assert "NET_JAX_BACKEND" in result.stderr


def test_plan_reports_gpu_hours_and_custom_paths(tmp_path: Path) -> None:
    budget = _budget(tmp_path, gpu_hours=2.4)
    result = _run(
        [
            "--plan",
            "--json",
            "--run-ref",
            "axiom-sft-r9-v3-oracle",
            "--budget",
            str(budget),
            "--data",
            "data/datasets/custom-oracle",
            "--out",
            "evidence/runs/custom-oracle",
        ]
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["gpu_hours_estimate"] == 2.4
    assert payload["data_dir"] == "data/datasets/custom-oracle"
    assert payload["out_dir"] == "evidence/runs/custom-oracle"
