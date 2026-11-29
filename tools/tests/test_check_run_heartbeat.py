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

import pytest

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


# --- W2-1: словарь статусов продюсера run_journal.py ----------------------


@pytest.mark.parametrize(
    "status",
    ["completed", "not_measured", "stopped_no_delta", "stopped_golden_drop"],
)
def test_producer_terminal_statuses_need_no_heartbeat(tmp_path: Path, status: str) -> None:
    """Терминальный словарь продюсера (W2-1) снимает требование heartbeat."""
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status=status, hb_age=None)
    assert guard.run(root / "runs", now=time.time())["status"] == "pass"


# --- W2-1: заморозка --legacy ---------------------------------------------


def _empty_run(root: Path) -> Path:
    run_dir = root / "runs" / "probe"
    run_dir.mkdir(parents=True)
    return run_dir


def test_legacy_with_terminal_artifact_is_legal(tmp_path: Path) -> None:
    """Каталог из списка без журнала, но с артефактом результата — законен."""
    root = tmp_path / "case"
    run_dir = _empty_run(root)
    (run_dir / "stage-journal.json").write_text(
        json.dumps({"status": "executed"}), encoding="utf-8"
    )
    report = guard.run(
        root / "runs", now=time.time(), legacy={"probe": None}, repo_root=root
    )
    assert report["status"] == "pass"
    assert report["legacy_entries"] == 1


def test_legacy_with_explicit_artifact_path_is_legal(tmp_path: Path) -> None:
    """Явная ссылка списка на внешний артефакт (evidence/facts/…)."""
    root = tmp_path / "case"
    _empty_run(root)
    facts = root / "evidence" / "facts"
    facts.mkdir(parents=True)
    (facts / "run.json").write_text(
        json.dumps({"schema": "axiom-independent-recount/1"}), encoding="utf-8"
    )
    report = guard.run(
        root / "runs",
        now=time.time(),
        legacy={"probe": "evidence/facts/run.json"},
        repo_root=root,
    )
    assert report["status"] == "pass"


def test_legacy_without_terminal_artifact_is_a_finding(tmp_path: Path) -> None:
    """Список не может спрятать мёртвый прогон: пустой каталог — находка."""
    root = tmp_path / "case"
    _empty_run(root)
    report = guard.run(
        root / "runs", now=time.time(), legacy={"probe": None}, repo_root=root
    )
    assert {f["class"] for f in report["findings"]} == {
        guard.CLASS_LEGACY_UNVERIFIED
    }


def test_legacy_missing_explicit_artifact_is_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    _empty_run(root)
    report = guard.run(
        root / "runs",
        now=time.time(),
        legacy={"probe": "evidence/facts/missing.json"},
        repo_root=root,
    )
    assert {f["class"] for f in report["findings"]} == {
        guard.CLASS_LEGACY_UNVERIFIED
    }


def test_run_outside_legacy_without_journal_is_still_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    _empty_run(root)
    report = guard.run(
        root / "runs", now=time.time(), legacy={}, repo_root=root
    )
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NO_JOURNAL}


def test_legacy_entry_without_directory_is_a_finding(tmp_path: Path) -> None:
    """Список не может сослаться на несуществующий прогон."""
    root = tmp_path / "case"
    (root / "runs").mkdir(parents=True)
    report = guard.run(
        root / "runs", now=time.time(), legacy={"probe": None}, repo_root=root
    )
    assert {f["class"] for f in report["findings"]} == {
        guard.CLASS_LEGACY_UNVERIFIED
    }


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


def test_healthy_run_keeps_cap_findings(tmp_path: Path) -> None:
    """Свежий heartbeat не должен «съедать» находку об отсутствии кэпа (дефект C-066)."""
    root = tmp_path / "case"
    root.mkdir()
    _run(root, status="running", hb_age=10)  # здоровый: свежий heartbeat, backend без кэпа
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root / "runs", now=time.time(), permit=permit)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_CAP_UNKNOWN}


def test_healthy_run_reports_exceeded_cap(tmp_path: Path) -> None:
    """Свежий heartbeat + объявлено 0.43 доли (>40 ГиБ) — находка не теряется."""
    root = tmp_path / "case"
    root.mkdir()
    run_dir = _run(root, status="running", hb_age=10)
    journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
    journal["backend"] = {"xla_mem_fraction": 0.43}
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    report = guard.run(root / "runs", now=time.time(), permit=permit)
    assert guard.CLASS_CAP_NOT_ENFORCED in {f["class"] for f in report["findings"]}


def test_healthy_run_within_cap_passes(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    run_dir = _run(root, status="running", hb_age=10)
    journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
    journal["backend"] = {"mem_cap_gib": 30}
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    permit = root / "p.allow"
    permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
    assert guard.run(root / "runs", now=time.time(), permit=permit)["status"] == "pass"
