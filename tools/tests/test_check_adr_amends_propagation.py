"""T-C063 — правка инварианта доходит до карточки модели (tools/check_adr_amends_propagation.py).

Класс: ADR объявляет «Правит: AD-n» (меняет ратифицированное правило), но
карточка ``model/AD-n-*.md`` об этом не знает и продолжает утверждать
отменённое — так после ADR-072 (запрет аренды) спайн AD-7/AD-8 был переписан, а
карточки остались с «обучение идёт на аренде» и «смета в H800-часах».
"""

from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_adr_amends_propagation as guard  # noqa: E402


def _fixture(tmp_path: Path) -> Path:
    root = tmp_path / "case"
    root.mkdir()
    guard._write_fixture(root)
    return root


def test_consistent_case_passes(tmp_path: Path) -> None:
    report = guard.run(_fixture(tmp_path))
    assert report["status"] == "pass", report["findings"]


def test_missing_reference_is_a_finding(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    card = root / "model" / "AD-7-resurs.md"
    card.write_text(card.read_text(encoding="utf-8").replace(" Amended by ADR-900.", ""), encoding="utf-8")
    report = guard.run(root)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NOT_PROPAGATED}


def test_missing_card_is_a_finding(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    (root / "model" / "AD-7-resurs.md").unlink()
    report = guard.run(root)
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MISSING}


def test_superseded_adr_does_not_bind(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    adr = root / "docs" / "adr" / "ADR-900-amends.md"
    adr.write_text(adr.read_text(encoding="utf-8").replace("**Accepted**", "**Superseded**"), encoding="utf-8")
    assert guard.run(root)["status"] == "pass"


def test_no_status_is_fail_closed(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    adr = root / "docs" / "adr" / "ADR-900-amends.md"
    adr.write_text(
        adr.read_text(encoding="utf-8").replace("- Status: **Accepted**\n", ""), encoding="utf-8"
    )
    report = guard.run(root)
    assert report["status"] == "fail"


def test_selftest_kills_every_mutant() -> None:
    assert guard.selftest() == 0


def test_real_case_every_finding_names_a_file() -> None:
    report = guard.run(CASE_DIR)
    for finding in report["findings"]:
        assert finding["where"].endswith(".md"), finding
