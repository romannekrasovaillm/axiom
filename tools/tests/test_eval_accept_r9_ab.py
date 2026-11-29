"""Тесты скрипта-плана A/B приёмки R9 (``tools/eval_accept_r9_ab.sh``).

Проверяется без GPU и без сети:

* ``bash -n`` и (если установлен) ``shellcheck -x`` — статика;
* ``--dry-run`` печатает команды и **не вызывает** nvidia-smi/curl/flock
  (фиктивный ``nvidia-smi`` в PATH не должен создать маркер);
* выбор шага по журналу: срабатывание стоп-правила → шаг перед триггером;
  провал на шаге 1 → шаг 0 и честный отказ «остаётся SFT» (выход 1);
  отсутствие чекпойнта A → выход 5 до проверки карты.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
SCRIPT = TOOLS_DIR / "eval_accept_r9_ab.sh"


def _run(
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def _journal(path: Path, history: list[dict], trees: list[str]) -> None:
    payload = {
        "golden_history": history,
        "step_history": [
            {"step": index, "policy_tree_hash": tree}
            for index, tree in enumerate(trees)
        ],
        "stop_rule": {"tolerance": 0.10, "threshold_steps": 1},
        "policy_checkpoint": {"tree_hash": trees[-1] if trees else ""},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_bash_syntax() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_shellcheck_if_available() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        return
    result = subprocess.run(
        [shellcheck, "-x", str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dry_run_does_not_call_gpu_tools(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "called"
    for tool in ("nvidia-smi", "curl", "flock"):
        fake = fake_bin / tool
        fake.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n", encoding="utf-8")
        fake.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = str(fake_bin) + os.pathsep + env.get("PATH", "")
    result = _run(
        "--dry-run",
        "--stage-journal",
        str(tmp_path / "missing-journal.json"),
        "--out-dir",
        str(tmp_path / "out"),
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "режим: dry-run" in result.stdout
    assert "nvidia-smi" in result.stdout
    assert "tools/eval_roles.py" in result.stdout
    assert not marker.exists(), "dry-run вызвал GPU/сетевой инструмент"


def test_step_selection_takes_checkpoint_before_stop(tmp_path: Path) -> None:
    journal = tmp_path / "journal.json"
    _journal(
        journal,
        [
            {"step": 0, "status_match": 0.90},
            {"step": 1, "status_match": 0.91},
            {"step": 2, "status_match": 0.95},
            {"step": 3, "status_match": 0.79},
        ],
        ["t0", "t1", "t2", "t3"],
    )
    result = _run(
        "--python",
        sys.executable,
        "--stage-journal",
        str(journal),
        "--baseline-ckpt",
        str(tmp_path / "missing-ckpt"),
    )
    assert result.returncode == 5
    assert "шаг B: 2" in result.stdout
    assert "стоп на шаге 3" in result.stdout


def test_step_selection_sft_only_is_honest_fail(tmp_path: Path) -> None:
    journal = tmp_path / "journal.json"
    _journal(
        journal,
        [{"step": 0, "status_match": 0.90}, {"step": 1, "status_match": 0.70}],
        ["t0", "t1"],
    )
    result = _run(
        "--python",
        sys.executable,
        "--stage-journal",
        str(journal),
        "--baseline-ckpt",
        str(tmp_path / "missing-ckpt"),
    )
    assert result.returncode == 1
    assert "остаётся SFT" in result.stderr


def test_missing_journal_is_refused(tmp_path: Path) -> None:
    result = _run(
        "--python",
        sys.executable,
        "--stage-journal",
        str(tmp_path / "absent.json"),
        "--baseline-ckpt",
        str(tmp_path / "missing-ckpt"),
    )
    assert result.returncode == 5
    assert "журнал стадии не найден" in result.stderr
