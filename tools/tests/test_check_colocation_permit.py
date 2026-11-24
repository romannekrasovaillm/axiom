"""T-C065 — разрешение на колокацию GPU выдаёт владелец, а не исполнитель.

Класс: 24.11.2026 сессия-исполнитель создала permit сама («Created: by builder
session», «owner delegated … to automation») и страж AD-7 (C-040) пропустил
запуск рядом с чужим root-процессом. Правило требует: approved_by из списка
владельцев, срок, scope, отсутствие признаков самовыдачи и коммит владельца.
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

import check_colocation_permit as guard  # noqa: E402


def test_no_permits_is_pass(tmp_path: Path) -> None:
    assert guard.run(tmp_path / "permits")["status"] == "pass"


def test_self_issued_permit_is_a_finding(tmp_path: Path) -> None:
    d = tmp_path / "permits"
    d.mkdir()
    (d / "p.allow").write_text(guard._SELF_ISSUED, encoding="utf-8")
    report = guard.run(d, tmp_path, today=date(2026, 11, 24))
    assert guard.CLASS_SELF_ISSUED in {f["class"] for f in report["findings"]}


def test_owner_permit_passes(tmp_path: Path) -> None:
    d = tmp_path / "permits"
    d.mkdir()
    (d / "p.allow").write_text(guard._GOOD, encoding="utf-8")
    report = guard.run(d, tmp_path, today=date(2026, 11, 24))
    assert report["status"] == "pass", report["findings"]


def test_expired_permit_is_a_finding(tmp_path: Path) -> None:
    d = tmp_path / "permits"
    d.mkdir()
    (d / "p.permit").write_text(guard._GOOD.replace("2099-12-31", "2000-01-01"), encoding="utf-8")
    report = guard.run(d, tmp_path, today=date(2026, 11, 24))
    assert guard.CLASS_EXPIRED in {f["class"] for f in report["findings"]}


def test_selftest_kills_every_mutant() -> None:
    assert guard.selftest() == 0


def test_harness_journal_origin_user_is_owner(tmp_path: Path) -> None:
    """Журнал харнесса: авторство в origin, текст — в display_text/text."""
    d = tmp_path / "permits"
    d.mkdir()
    (d / "p.permit").write_text(guard._GOOD, encoding="utf-8")
    log = tmp_path / "session.jsonl"
    log.write_text(
        '{"kind": "queue_operation", "origin": "user", "display_text": "разрешаю коллокацию"}\n',
        encoding="utf-8",
    )
    report = guard.run(d, tmp_path, today=date(2026, 11, 24), session_log=log)
    assert report["status"] == "pass", report["findings"]


def test_harness_journal_origin_assistant_is_not_owner(tmp_path: Path) -> None:
    d = tmp_path / "permits"
    d.mkdir()
    (d / "p.permit").write_text(guard._GOOD, encoding="utf-8")
    log = tmp_path / "session.jsonl"
    log.write_text(
        '{"kind": "queue_operation", "origin": "assistant", "text": "разрешаю коллокацию"}\n',
        encoding="utf-8",
    )
    report = guard.run(d, tmp_path, today=date(2026, 11, 24), session_log=log)
    assert guard.CLASS_RECEIPT_NOT_OWNER in {f["class"] for f in report["findings"]}
