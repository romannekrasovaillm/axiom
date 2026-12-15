#!/usr/bin/env python3
"""Проверка арифметики training/mfu_calc.py (только stdlib, без GPU/сети)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mfu_calc as M  # noqa: E402


def eq(a, b, tol=1e-6):
    assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def test_flops_per_token():
    eq(M.flops_per_token(), 256.8e6)
    eq(M.flops_per_token(M.ACTIVE_PARAMS_43_39), 260.34e6)
    # 0.146 TFLOPS / 588 ток/с = 0.2483 GFLOP/токен
    eq(M.calibrated_flops_per_token(), 0.24829931972789115e9)


def test_step_seconds_roundtrip():
    eq(M.tok_s_from_step_seconds(446), 587.7668161434978)
    eq(M.step_seconds_from_tok_s(M.tok_s_from_step_seconds(432)), 432)
    eq(M.tok_s_from_step_seconds(462), 567.4112554112554)
    eq(M.step_seconds_from_tok_s(977.0), 268.3152507676561)


def test_tflops_and_mfu():
    r = M.report(588.0)
    eq(r["6N_42.8M"]["tflops"], 0.1509984)
    eq(r["6N_42.8M"]["mfu_percent"], 0.1509984 / 98.2 * 100)
    eq(r["logged_cal"]["tflops"], 0.146)
    eq(r["logged_cal"]["mfu_percent"], 0.146 / 98.2 * 100)
    # 98.2 TFLOPS при 6N(42.8M) — ~382.4 тыс. ток/с (ADR-019:256: ~380 тыс.)
    eq(M.tok_s_at_peak(M.flops_per_token()), 98.2e12 / 256.8e6)


def test_table_monotonic():
    rows = M.table([446, 300, 200])
    tps = [r["tok_s"] for r in rows]
    assert tps[0] < tps[1] < tps[2]
    for r in rows:
        assert 0 < r["logged_cal"]["mfu_percent"] < 1
        eq(r["logged_cal"]["tflops"] / 98.2 * 100, r["logged_cal"]["mfu_percent"])


if __name__ == "__main__":
    test_flops_per_token()
    test_step_seconds_roundtrip()
    test_tflops_and_mfu()
    test_table_monotonic()
    print("OK: mfu_calc tests passed")
