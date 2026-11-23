"""T-C064 — обещанный решением артефакт существует или объявлен долгом.

Класс, который правило закрывает: решение ссылается на тест/генератор/ранбук,
которого нет («будет в следующем коммите»), и выглядит подкреплённым. Трижды в
кейсе: ADR-074 (5 путей), AD-14 (3 теста), пиннинг счётчиков до появления
test_config_arch195m.py.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_referenced_paths as guard  # noqa: E402


def _fixture(tmp_path: Path) -> Path:
    root = tmp_path / "case"
    root.mkdir()
    guard._write_fixture(root)
    return root


def test_consistent_case_passes(tmp_path: Path) -> None:
    assert guard.run(_fixture(tmp_path))["status"] == "pass"


def test_missing_artifact_is_a_finding(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    adr = root / "docs" / "adr" / "ADR-900-refs.md"
    adr.write_text(adr.read_text(encoding="utf-8") + "\nПроверка: `tools/tests/test_missing.py`.\n", encoding="utf-8")
    report = guard.run(root)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MISSING}


def test_declared_debt_is_not_a_finding_until_expiry(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    adr = root / "docs" / "adr" / "ADR-900-refs.md"
    adr.write_text(adr.read_text(encoding="utf-8") + "\nПроверка: `tools/tests/test_missing.py`.\n", encoding="utf-8")
    reg = root / "tools" / "adr_refs_known_red.txt"
    reg.write_text("tools/tests/test_missing.py\tбудет в пакете H1\t2099-01-01\n", encoding="utf-8")
    assert guard.run(root)["status"] == "pass"
    reg.write_text("tools/tests/test_missing.py\tпросрочено\t2000-01-01\n", encoding="utf-8")
    report = guard.run(root, today=date(2026, 11, 23))
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_EXPIRED}


def test_debt_without_deadline_is_malformed(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    (root / "tools" / "adr_refs_known_red.txt").write_text("tools/x.py\tбез срока\n", encoding="utf-8")
    report = guard.run(root)
    assert guard.CLASS_MALFORMED in {f["class"] for f in report["findings"]}


def test_selftest_kills_every_mutant() -> None:
    assert guard.selftest() == 0


def test_real_case_changed_mode_names_planned_artifacts() -> None:
    """На кейсе режим «только добавленные строки» не падает и указывает источник."""
    report = guard.run(CASE_DIR, changed_since="cf494a79")
    for finding in report["findings"]:
        assert finding["where"].endswith((".md", "ARCHITECTURE-SPINE.md")), finding
