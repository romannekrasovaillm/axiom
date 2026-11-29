"""T-C071 — журнал прогона объявляет XLA-окружение.

Класс: пять отказов GB10 24.11 шли с разными XLA-настройками (4 — дефолт, 1 —
PREALLOCATE=false+autotune=0), и единственный выживший прогон дал 402 ток/с.
Без записи фактических флагов ни «упал», ни «выжил», ни темп не приписать
конфигурации.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_run_env_pin as guard  # noqa: E402


def _case(tmp_path: Path, backend: dict | None) -> Path:
    return guard._journal(tmp_path / "case", backend)


def test_full_env_passes(tmp_path: Path) -> None:
    _case(tmp_path, guard._FULL)
    assert guard.run(tmp_path / "case" / "runs")["status"] == "pass"


def test_missing_preallocate_is_a_finding(tmp_path: Path) -> None:
    _case(tmp_path, {k: v for k, v in guard._FULL.items() if k != "xla_preallocate"})
    report = guard.run(tmp_path / "case" / "runs")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_UNPINNED}


def test_autotune_must_be_int(tmp_path: Path) -> None:
    _case(tmp_path, {**guard._FULL, "xla_autotune_level": "0"})
    report = guard.run(tmp_path / "case" / "runs")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_UNPINNED}


def test_no_backend_is_a_finding(tmp_path: Path) -> None:
    _case(tmp_path, None)
    report = guard.run(tmp_path / "case" / "runs")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_UNPINNED}


def test_unparsable_journal(tmp_path: Path) -> None:
    run_dir = tmp_path / "case" / "runs" / "probe"
    run_dir.mkdir(parents=True)
    (run_dir / "journal.json").write_text("{битый", encoding="utf-8")
    report = guard.run(tmp_path / "case" / "runs")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_UNPARSABLE}


def test_selftest_covers_scenarios() -> None:
    assert guard.selftest() == 0


# --- W2-1: заморозка --legacy ---------------------------------------------


def _empty_run(root: Path) -> Path:
    run_dir = root / "runs" / "probe"
    run_dir.mkdir(parents=True)
    return run_dir


def test_legacy_with_terminal_artifact_is_legal(tmp_path: Path) -> None:
    """Каталог из списка без журнала, но с результатом — не находка."""
    root = tmp_path / "case"
    run_dir = _empty_run(root)
    (run_dir / "acceptance-1.json").write_text(
        json.dumps({"verdict": "FAIL"}), encoding="utf-8"
    )
    report = guard.run(
        root / "runs", legacy={"probe": None}, repo_root=root
    )
    assert report["status"] == "pass"
    assert report["legacy_entries"] == 1


def test_legacy_without_terminal_artifact_is_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    _empty_run(root)
    report = guard.run(
        root / "runs", legacy={"probe": None}, repo_root=root
    )
    assert {f["class"] for f in report["findings"]} == {
        guard.CLASS_LEGACY_UNVERIFIED
    }


def test_run_outside_legacy_without_journal_is_still_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    _empty_run(root)
    report = guard.run(root / "runs", legacy={}, repo_root=root)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NO_JOURNAL}


def test_legacy_entry_without_directory_is_a_finding(tmp_path: Path) -> None:
    root = tmp_path / "case"
    (root / "runs").mkdir(parents=True)
    report = guard.run(root / "runs", legacy={"probe": None}, repo_root=root)
    assert {f["class"] for f in report["findings"]} == {
        guard.CLASS_LEGACY_UNVERIFIED
    }
