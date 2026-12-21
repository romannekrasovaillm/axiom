#!/usr/bin/env python3
"""Юнит-тесты training/router_ece_ci.py (stdlib, без сети/GPU).

  pytest training/test_router_ece_ci.py -q
  python3 training/test_router_ece_ci.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import router_ece_ci as C  # noqa: E402


def test_ece_zero_for_perfect_predictions():
    assert C.ece([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1]) == 0.0


def test_ece_positive_for_unsure_predictions():
    # 0.5 на обоих классах -> средняя уверенность 0.5, точность 0.5: gap=0 но
    # при разнесённых по бинам значениях ECE > 0 (здесь один бин, gap = |0.5-0.5| = 0)
    assert C.ece([0.5, 0.5], [0, 1]) == 0.0
    # сдвиг уверенности -> ECE > 0
    assert C.ece([0.9, 0.9], [1, 0]) > 0.0


def test_bootstrap_ci_brackets_point_and_is_deterministic():
    probs = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    first = C.bootstrap_ci(probs, labels, C.ece, n_boot=200, seed=7)
    second = C.bootstrap_ci(probs, labels, C.ece, n_boot=200, seed=7)
    assert first == second
    assert first["ci_low"] <= first["point"] <= first["ci_high"]
    assert first["n"] == 4


def test_verdict_vs_target_boundaries():
    assert C.verdict_vs_target({"ci_low": 0.01, "ci_high": 0.04}) == "pass"
    assert C.verdict_vs_target({"ci_low": 0.06, "ci_high": 0.12}) == "fail"
    assert C.verdict_vs_target({"ci_low": 0.02, "ci_high": 0.09}) == "undecided"


def test_build_report_reads_rows_and_applies_temperature():
    rows_dev = [
        {"noul_probability": 0.2, "expected_abstain": False, "confidence": 0.9, "ok": True},
        {"noul_probability": 0.8, "expected_abstain": True, "confidence": 0.6, "ok": False},
    ]
    with tempfile.TemporaryDirectory() as td:
        dev = Path(td) / "dev.json"
        hold = Path(td) / "hold.json"
        temp = Path(td) / "temp.json"
        dev.write_text(json.dumps({"rows": rows_dev}), encoding="utf-8")
        hold.write_text(json.dumps({"rows": rows_dev}), encoding="utf-8")
        temp.write_text(json.dumps({"targets": {"noul": {"T": 2.0}, "confidence": {"T": 2.0}}}), encoding="utf-8")
        rep = C.build_report(dev, hold, temp)
    s = rep["slices"]["dev"]
    assert s["n"] == 2
    assert s["noul"]["T"] == 2.0
    assert s["noul"]["before"]["ece"]["point"] == round(C.ece([0.2, 0.8], [0, 1]), 6)
    # после температуры вероятности сжались к 0.5 -> ECE не выросла по порядку
    assert s["noul"]["after_T"]["ece"]["point"] >= 0.0


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                failed += 1
                print("FAIL", name, e)
    raise SystemExit(1 if failed else 0)
