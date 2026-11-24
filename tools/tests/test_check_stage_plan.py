"""T-C070 — план стадии исполни́м и однозначен.

Класс: внешний разбор 24.11 заметил, что окно S1 (2 ч) меньше, чем нужно его же
цели (40M/2000 ≈ 5,6 ч) и чем требует G5 (наблюдение 6 ч); проверка по
репозиторию добавила третье объявление S1 — 10M токенов в RUNBOOK. Три
документа, три размера, ни один не даёт 6 часов.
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

import check_stage_plan as guard  # noqa: E402


def _map(tmp_path: Path, spec: dict) -> Path:
    path = tmp_path / "map.yaml"
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return path


def _ok() -> dict:
    return {
        "stages": [{"id": "S1", "window_hours": 6, "rate_min": 2000,
                    "declarations": [{"source": "a", "target_tokens": 30_000_000}]}],
        "gates": [{"id": "G5", "stage": "S1", "observe_hours": 6}],
    }


def test_consistent_plan_passes(tmp_path: Path) -> None:
    assert guard.run(_map(tmp_path, _ok()))["status"] == "pass"


def test_target_does_not_fit_window(tmp_path: Path) -> None:
    spec = _ok()
    spec["stages"][0]["window_hours"] = 2
    report = guard.run(_map(tmp_path, spec))
    assert guard.CLASS_INFEASIBLE in {f["class"] for f in report["findings"]}


def test_gate_longer_than_stage(tmp_path: Path) -> None:
    spec = _ok()
    spec["stages"][0]["window_hours"] = 2
    report = guard.run(_map(tmp_path, spec))
    assert guard.CLASS_GATE in {f["class"] for f in report["findings"]}


def test_two_documents_disagree(tmp_path: Path) -> None:
    spec = _ok()
    spec["stages"][0]["declarations"] = [
        {"source": "adr", "target_tokens": 40_000_000},
        {"source": "runbook", "target_tokens": 10_000_000},
    ]
    report = guard.run(_map(tmp_path, spec))
    assert guard.CLASS_DISAGREE in {f["class"] for f in report["findings"]}


def test_missing_map_is_fail_closed(tmp_path: Path) -> None:
    report = guard.run(tmp_path / "нет.yaml")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MAP}


def test_selftest_covers_scenarios() -> None:
    assert guard.selftest() == 0
