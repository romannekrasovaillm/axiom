"""T-C067 — телеметрия прогона обязана переживать отказ узла.

Класс: 24.11 GB10 трижды падал под нагрузкой; в третьем прогоне телеметрия
писалась на сам узел и исчезла вместе с ним (у ревью остались только отдельные
ssh-снимки). Правило требует внешнего зеркала для нетерминальных прогонов.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_telemetry_offhost as guard  # noqa: E402


def _case(tmp_path: Path, status: str = "running", mirror_age: float | None = 10, lines: int = 2) -> Path:
    root = tmp_path / "case"
    guard._mk_run(root, "probe", status)
    if mirror_age is not None:
        guard._mk_mirror(root, "probe", mirror_age, lines)
    return root


def test_run_without_offhost_mirror_is_a_finding(tmp_path: Path) -> None:
    root = _case(tmp_path, mirror_age=None)
    report = guard.run(root / "runs", root / "mirror", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MISSING}


def test_fresh_mirror_passes(tmp_path: Path) -> None:
    root = _case(tmp_path, mirror_age=10)
    assert guard.run(root / "runs", root / "mirror", now=time.time())["status"] == "pass"


def test_stale_mirror_is_a_finding(tmp_path: Path) -> None:
    root = _case(tmp_path, mirror_age=10_000)
    report = guard.run(root / "runs", root / "mirror", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_STALE}


def test_empty_mirror_is_a_finding(tmp_path: Path) -> None:
    root = _case(tmp_path, mirror_age=10, lines=0)
    report = guard.run(root / "runs", root / "mirror", now=time.time())
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_EMPTY}


def test_terminal_run_needs_no_mirror(tmp_path: Path) -> None:
    root = _case(tmp_path, status="done", mirror_age=None)
    assert guard.run(root / "runs", root / "mirror", now=time.time())["status"] == "pass"


def test_selftest_covers_all_scenarios() -> None:
    assert guard.selftest() == 0
