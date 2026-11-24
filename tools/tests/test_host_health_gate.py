"""Fail-closed host-health гейт ``pretrain_run`` (CHAL-024, H8).

Гейт вызывается после создания ``out_dir`` и записи журнала ``running/start``,
но **до** ``build_tokenizer_and_config``: прогон на непроверенном узле не
начинается, а отказ честно фиксируется в журнале (``status=refused``, причина
``host-health: …``).  Тесты подменяют ``subprocess.run`` — валидатор не
запускается как процесс, тяжёлые JAX-пути не импортируются.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent

for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pretrain_run  # noqa: E402


def _fake_run(
    monkeypatch, *, returncode: int = 0, stdout: str = "", stderr: str = ""
) -> list[dict]:
    """Подменить ``subprocess.run`` и вернуть записанные вызовы (cmd + kwargs)."""
    calls: list[dict] = []

    def fake(cmd, **kwargs):
        calls.append({"cmd": list(cmd), "kwargs": kwargs})
        return subprocess.CompletedProcess(
            cmd, returncode, stdout=stdout, stderr=stderr
        )

    monkeypatch.setattr(pretrain_run.subprocess, "run", fake)
    return calls


def _run_args(tmp_path: Path) -> argparse.Namespace:
    """Минимальный argv-набор: всё, что читается до host-health гейта."""
    return argparse.Namespace(
        run_ref="slice-h8",
        streams="W,C",
        seed=1337,
        decay_ratio=None,
        stage="pretrain",
        lr=1e-2,
        out=str(tmp_path / "out"),
        journal=None,
        metrics=None,
        ckpt_dir=None,
        shard_root=str(tmp_path / "shards"),
        decay_shard_root=None,
        tokens_root=None,
        budget_file=str(tmp_path / "budget.json"),
        json=False,
    )


# ---------------------------------------------------------------------------
# host_health_gate: вердикт и аргументы валидатора
# ---------------------------------------------------------------------------


def test_gate_passes_on_zero_exit(monkeypatch, tmp_path):
    """Код 0 — прогон разрешён: ok=True, причина пустая, код 0."""
    calls = _fake_run(monkeypatch, returncode=0)
    verdict = pretrain_run.host_health_gate("slice-h8", tmp_path)

    assert verdict["ok"] is True
    assert verdict["returncode"] == 0
    assert verdict["reason"] == ""
    assert len(calls) == 1
    assert calls[0]["kwargs"].get("check") is False
    assert calls[0]["kwargs"].get("capture_output") is True
    assert calls[0]["kwargs"].get("text") is True


def test_gate_refuses_on_nonzero_exit(monkeypatch, tmp_path):
    """Ненулевой код — отказ: находки валидатора попадают в причину."""
    findings = "[host-xid] evidence/host-health/slice-h8.json: xid_count=2 > 0\n"
    _fake_run(monkeypatch, returncode=1, stdout=findings)
    verdict = pretrain_run.host_health_gate("slice-h8", tmp_path)

    assert verdict["ok"] is False
    assert verdict["returncode"] == 1
    assert verdict["reason"].startswith("host-health:")
    assert "host-xid" in verdict["reason"]


def test_gate_refuses_on_input_error_stderr(monkeypatch, tmp_path):
    """Код 2 (ошибка входа) — тоже отказ, stderr не теряется."""
    _fake_run(monkeypatch, returncode=2, stderr="ОШИБКА ВХОДА: --dir не каталог\n")
    verdict = pretrain_run.host_health_gate("slice-h8", tmp_path)

    assert verdict["ok"] is False
    assert verdict["returncode"] == 2
    assert "host-health" in verdict["reason"]
    assert "ОШИБКА ВХОДА" in verdict["reason"]


def test_gate_fails_closed_when_process_cannot_start(monkeypatch, tmp_path):
    """Валидатор не запустился (OSError) — отказ, а не молчаливый пропуск."""

    def boom(cmd, **kwargs):  # noqa: ARG001 — сигнатура subprocess.run
        raise OSError("нет интерпретатора")

    monkeypatch.setattr(pretrain_run.subprocess, "run", boom)
    verdict = pretrain_run.host_health_gate("slice-h8", tmp_path)

    assert verdict["ok"] is False
    assert verdict["returncode"] is None
    assert "host-health" in verdict["reason"]


def test_gate_command_contains_run_ref_and_repo_paths(monkeypatch, tmp_path):
    """Команда гейта: sys.executable, <repo>/tools/check_host_health.py,
    --dir <repo>/evidence/host-health, --run-ref <run-ref>, --quiet."""
    calls = _fake_run(monkeypatch, returncode=0)
    pretrain_run.host_health_gate("slice-h8-unique", tmp_path)

    cmd = calls[0]["cmd"]
    assert cmd[0] == sys.executable
    assert cmd[1] == str(tmp_path / "tools" / "check_host_health.py")
    assert cmd[cmd.index("--dir") + 1] == str(tmp_path / "evidence" / "host-health")
    assert "--run-ref" in cmd
    assert cmd[cmd.index("--run-ref") + 1] == "slice-h8-unique"
    assert "--quiet" in cmd


# ---------------------------------------------------------------------------
# Встраивание в execute(): отказ до тяжёлой работы
# ---------------------------------------------------------------------------


def test_execute_refuses_before_tokenizer_build(monkeypatch, tmp_path):
    """Гейт красный → журнал refused с причиной host-health, токенизатор не
    собирается (стало быть, тяжёлая работа не начиналась)."""
    _fake_run(
        monkeypatch,
        returncode=1,
        stdout="[host-hard-reset] evidence/host-health/slice-h8.json: "
        "загрузка -1 без systemd-shutdown\n",
    )
    monkeypatch.setattr(
        pretrain_run.sft_stage, "detect_repo_root", lambda *a, **k: tmp_path
    )

    def _must_not_build(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("build_tokenizer_and_config вызван после отказа гейта")

    monkeypatch.setattr(pretrain_run, "build_tokenizer_and_config", _must_not_build)

    journal, ok = pretrain_run.execute(_run_args(tmp_path))

    assert ok is False
    assert journal["status"] == "refused"
    assert "host-health" in journal["refusal"]
    assert journal["host_health"]["gate"] == "refused"
    assert journal["host_health"]["run_ref"] == "slice-h8"

    written = json.loads(
        (tmp_path / "out" / "journal.json").read_text(encoding="utf-8")
    )
    assert written["status"] == "refused"
    assert "host-hard-reset" in written["refusal"]
