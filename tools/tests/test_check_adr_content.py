"""T-C062 — страж «ADR обязан быть решением, а не шаблоном» (tools/check_adr_content.py).

Фиксируется главный класс, который пропускают документарные правила C-001…C-003:
файл, созданный по шаблону ``adr_new``, содержит все обязательные заголовки и ни
одного утверждения — для проверки «заголовок есть» он зелёный, для решения —
пустой. Тесты держат обе стороны: шаблон обязан краснеть, содержательный ADR
(включая русские заголовки «## Решение») — проходить.
"""

from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_adr_content as guard  # noqa: E402


def _case(tmp_path: Path, body: str, name: str = "ADR-900-x.md") -> Path:
    root = tmp_path / "case"
    (root / "docs" / "adr").mkdir(parents=True)
    (root / "docs" / "adr" / name).write_text(body, encoding="utf-8")
    return root


def test_template_adr_is_a_finding(tmp_path: Path) -> None:
    root = _case(tmp_path, guard._TEMPLATE_ADR)
    report = guard.run(root)
    assert report["status"] == "fail"
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_TEMPLATE, guard.CLASS_SHORT}


def test_filled_adr_passes(tmp_path: Path) -> None:
    root = _case(tmp_path, guard._FILLED_ADR)
    report = guard.run(root)
    assert report["status"] == "pass", report["findings"]


def test_russian_headings_are_accepted(tmp_path: Path) -> None:
    body = (
        guard._FILLED_ADR.replace("## Decision", "## Решение")
        .replace("## Alternatives Considered", "## Альтернативы")
        .replace("### Negative", "### Отрицательные последствия")
        .replace("## Reversibility", "## Обратимость")
    )
    report = guard.run(_case(tmp_path, body))
    assert report["status"] == "pass", report["findings"]


def test_no_adrs_is_fail_closed(tmp_path: Path) -> None:
    report = guard.run(tmp_path)
    assert report["status"] == "fail"
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MISSING}


def test_selftest_kills_every_mutant() -> None:
    assert guard.selftest() == 0


def test_real_corpus_findings_name_files() -> None:
    """На реальном корпусе страж не падает и каждая находка указывает файл."""
    report = guard.run(CASE_DIR)
    assert report["adrs"] > 0
    for finding in report["findings"]:
        assert finding["where"].endswith(".md"), finding
