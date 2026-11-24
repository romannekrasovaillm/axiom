"""T-C066 — след прогона: heartbeat с фазой, а не «упал и ничего».

Класс: 24.11 два прогона S1 на GB10 погибли вместе с узлом; probe1 оставил
journal.json со статусом absent и больше ничего, probe2 — пустой каталог. Между
стартом и первым шагом лежит JAX-компиляция в десятки минут, и отличить
«компилируется» от «повесился» было нечем. Правило требует heartbeat с phase,
пока журнал не в терминальном статусе.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_run_heartbeat as guard  # noqa: E402


def _run(root: Path, *, status: str | None, hb_age: float | None, phase: str = "compile") -> Path:
    return guard._write_run(root, status=status, heartbeat_age=hb_age, phase=phase)


def test_crashed_run_without_trace_is_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="absent", hb_age=None)
    report = guard.run(root / "runs", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NO_TERMINAL}


def test_live_run_with_fresh_heartbeat_passes(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="running", hb_age=10)
    assert guard.run(root / "runs", now=time.time())["status"] == "pass"


def test_stale_heartbeat_is_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="running", hb_age=10_000)
    report = guard.run(root / "runs", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_STALE}


def test_allow_stopped_relaxes_only_staleness(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="running", hb_age=10_000)
    assert guard.run(root / "runs", now=time.time(), allow_stopped=True)["status"] == "pass"


def test_empty_run_dir_is_a_finding(tmp_path: Path) -> None:
    (tmp_path / "runs" / "probe2").mkdir(parents=True)
    report = guard.run(tmp_path / "runs", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NO_JOURNAL}


def test_heartbeat_without_phase_is_malformed(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="running", hb_age=10, phase="")
    report = guard.run(root / "runs", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MALFORMED}


def test_selftest_covers_all_scenarios() -> None:
    assert guard.selftest() == 0


def _done_run_with_backend(tmp_path: Path, backend: dict) -> Path:
    root = tmp_path / "case"
    root.mkdir()
    run_dir = guard._write_run(root, status="done", heartbeat_age=None)
    journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
    journal["backend"] = backend
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    return root


def test_permit_cap_requires_declared_limit(tmp_path: Path) -> None:
    """Permit требует mem_cap_gib=40, а прогон предел не объявил — находка."""
    root = _done_run_with_backend(tmp_path, {"platform": "gpu"})
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root / "runs", now=time.time(), permit=permit)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_CAP_UNKNOWN}


def test_permit_cap_exceeded_is_a_finding(tmp_path: Path) -> None:
    """Объявлено 0.43 доли (≈52 ГиБ) при разрешённых 40 — находка."""
    root = _done_run_with_backend(tmp_path, {"xla_mem_fraction": 0.43})
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root / "runs", now=time.time(), permit=permit)
    assert guard.CLASS_CAP_NOT_ENFORCED in {f["class"] for f in report["findings"]}


def test_permit_cap_within_limit_passes(tmp_path: Path) -> None:
    root = _done_run_with_backend(tmp_path, {"mem_cap_gib": 30})
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    assert guard.run(root / "runs", now=time.time(), permit=permit)["status"] == "pass"


def test_fresh_heartbeat_does_not_hide_missing_cap(tmp_path: Path) -> None:
    """Свежий heartbeat не отменяет проверку permit: кэп обязан быть объявлен."""
    root = tmp_path / "runs"
    run = root / "r1"
    run.mkdir(parents=True)
    (run / "journal.json").write_text(
        json.dumps({"schema": "x", "status": "running", "backend": {}}), encoding="utf-8"
    )
    (run / "heartbeat.json").write_text(
        json.dumps({"phase": "compile", "step": 0, "ts": "2026-11-24T21:00:00Z"}), encoding="utf-8"
    )
    permit = tmp_path / "p.allow"
    permit.write_text("scope: co-run; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root, permit=permit)
    assert guard.CLASS_CAP_UNKNOWN in {f["class"] for f in report["findings"]}


def test_fresh_heartbeat_does_not_hide_cap_overflow(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    run = root / "r1"
    run.mkdir(parents=True)
    (run / "journal.json").write_text(
        json.dumps({"schema": "x", "status": "running", "backend": {"mem_cap_gib": 52}}),
        encoding="utf-8",
    )
    (run / "heartbeat.json").write_text(
        json.dumps({"phase": "step", "step": 1, "ts": "2026-11-24T21:00:00Z"}), encoding="utf-8"
    )
    permit = tmp_path / "p.allow"
    permit.write_text("scope: co-run; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root, permit=permit)
    assert guard.CLASS_CAP_NOT_ENFORCED in {f["class"] for f in report["findings"]}
