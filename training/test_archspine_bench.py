#!/usr/bin/env python3
"""Тесты раннера ArchSpine bench (training/eval_archspine_bench.py, finding-45).

  pytest training/test_archspine_bench.py -q
  (без pytest — локальный runner: вызвать test_*-функции)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import eval_archspine_bench as E  # noqa: E402


def _bench():
    meta, tasks, sha = E.load_bench(str(ROOT / "docs/plans/archspine_bench.json"))
    return meta, tasks, sha


def test_gold_selftest_67_of_67():
    meta, tasks, sha = _bench()
    assert meta["n"] == 67 and len(tasks) == 67
    items = E.evaluate(tasks, None, repo=str(ROOT), gold=True)
    bad = [it["id"] for it in items if not it["ok"]]
    assert not bad, bad
    s = E.summarize(tasks, items, repo=str(ROOT))
    assert s["overall"] == {"n": 67, "ok": 67, "acc": 1.0}
    assert s["milestones"]["M1"]["passed"] and s["milestones"]["M2"]["passed"]
    assert s["milestones"]["M3_measured_A_recall"]["passed"]


def test_bench_defects_are_normalized():
    _, tasks, _ = _bench()
    g = next(t for t in tasks if t["id"] == "G-01")
    assert g["expected"]["file"].startswith("docs/plans/")  # дефект bench
    ok, det = E.check_file_line(g, {"file": "packages/eval/src/eval/reports.py", "line": 44}, repo=str(ROOT))
    assert ok and det["expected_file"] == "packages/eval/src/eval/reports.py"
    assert det["expected_file_normalized_from"].startswith("docs/plans/")
    # строка вне допуска ±3 — fail
    ok2, _ = E.check_file_line(g, {"file": "packages/eval/src/eval/reports.py", "line": 60}, repo=str(ROOT))
    assert not ok2
    # C-01: |expected.related|=1 при min_match=2 — зажим делает эталон выполнимым
    c = next(t for t in tasks if t["id"] == "C-01")
    assert len(c["expected"]["related"]) == 1 and c["checker"]["min_match"] == 2
    ok3, det3 = E.check_json_fields_and_set(c, c["expected"])
    assert ok3 and det3["min_match_effective"] == 1


def test_checkers_negative_paths():
    # set_match: min_match / jaccard
    t = {"id": "X-1", "family": "impact", "expected": {"affected": ["CMP-001", "CMP-002", "CMP-003"]},
         "checker": {"type": "set_match", "field": "affected", "min_jaccard": 0.6}}
    ok, det = E.check_set_match(t, {"affected": ["CMP-001", "CMP-002"]})
    assert ok and abs(det["jaccard"] - 2 / 3) < 1e-3  # пересечение 2, объединение 3
    ok2, det2 = E.check_set_match(t, {"affected": ["CMP-001"]})
    assert not ok2 and abs(det2["jaccard"] - 1 / 3) < 1e-3
    # fields_match
    b = {"id": "B-x", "family": "rule_explain", "expected": {"rule_id": "r", "type": "must_contain", "severity": "critical"},
         "checker": {"type": "fields_match", "required": ["type", "severity"]}}
    assert E.check_fields_match(b, {"type": "must_contain", "severity": "critical"})[0]
    assert not E.check_fields_match(b, {"type": "must_contain", "severity": "warn"})[0]
    assert not E.check_fields_match(b, "не JSON")[0]
    # exact_field: casefold + plain string
    f = {"id": "F-x", "family": "significance", "expected": {"route": "Standard", "score": "2"},
         "checker": {"type": "exact_field", "field": "route"}}
    assert E.check_exact_field(f, {"route": "standard"})[0]
    assert E.check_exact_field(f, "маршрут Standard")[0]
    assert not E.check_exact_field(f, {"route": "Fast"})[0]
    # run_and_compare: префикс команды
    d = {"id": "D-x", "family": "cli_pick", "expected": {"command_prefix": "spine control check"},
         "checker": {"type": "run_and_compare", "command_prefix": "spine control check", "contains": "Правил"}}
    assert E.check_run_and_compare(d, "`spine control check`")[0]
    assert not E.check_run_and_compare(d, "spine gate")[0]


def test_milestone_critical_to_fast_detected():
    tasks = [
        {"id": "F-1", "family": "significance", "expected": {"route": "Critical"}, "checker": {"type": "exact_field", "field": "route"}},
        {"id": "F-2", "family": "significance", "expected": {"route": "Fast"}, "checker": {"type": "exact_field", "field": "route"}},
    ]
    preds = {"F-1": {"route": "Fast"}, "F-2": {"route": "Fast"}}
    items = E.evaluate(tasks, preds, repo=str(ROOT))
    s = E.summarize(tasks, items, repo=str(ROOT))
    assert s["milestones"]["M1"]["critical_to_fast"] == 1
    assert not s["milestones"]["M1"]["passed"]


def test_a_recall_partial():
    t = {"id": "A-x", "family": "gate_triage",
         "expected": {"failing_checks": ["fitness", "rule_weakened"]},
         "checker": {"type": "set_match", "field": "failing_checks", "min_match": 1}}
    ok, det = E.check_set_match(t, {"failing_checks": ["fitness"]})
    assert ok and det["recall"] == 0.5
    items = E.evaluate([t], {"A-x": {"failing_checks": ["fitness"]}}, repo=str(ROOT))
    s = E.summarize([t], items, repo=str(ROOT))
    assert s["milestones"]["M3_measured_A_recall"]["A_recall"] == 0.5
    assert not s["milestones"]["M3_measured_A_recall"]["passed"]


def test_load_predictions_and_md_render():
    preds = E.load_predictions('{"id":"A-01","answer":"x"}\n{"id":"B-01","prediction":{"type":"t","severity":"s"}}\n')
    assert preds == {"A-01": "x", "B-01": {"type": "t", "severity": "s"}}
    meta, tasks, _ = _bench()
    items = E.evaluate(tasks, None, repo=str(ROOT), gold=True)
    s = E.summarize(tasks, items, repo=str(ROOT))
    res = {"meta": {"created_at": "t", "bench": "b", "bench_sha256": "x", "predictions": None,
                    "predictions_sha256": None, "script_sha256": "y", "gold_selftest": True},
           "summary": s, "items": items}
    md = E.render_md(res, meta, "gold_selftest")
    assert "67/67" in md and "**M1** PASS" in md
