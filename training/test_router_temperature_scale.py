#!/usr/bin/env python3
"""Юнит-тесты температурной калибровки (L13)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_temperature_scale as T  # noqa: E402


class TestBasics(unittest.TestCase):
    def test_logit_sigmoid_roundtrip(self):
        for p in (0.01, 0.25, 0.5, 0.9, 0.999):
            self.assertAlmostEqual(T.sigmoid(T.logit(p)), p, places=6)

    def test_overconfident_fit_gives_t_above_one(self):
        # модель уверена в 0.99, а права в 70% случаев -> температура должна расти
        probs = [0.99] * 100
        labels = [1] * 70 + [0] * 30
        t, nl = T.fit_temperature(probs, labels)
        self.assertGreater(t, 1.0)
        self.assertLess(nl, T.nll(probs, labels))

    def test_well_calibrated_stays_near_one(self):
        probs = [0.5] * 100
        labels = [1] * 50 + [0] * 50
        t, _ = T.fit_temperature(probs, labels)
        self.assertAlmostEqual(t, 1.0, delta=0.3)

    def test_apply_t_monotone(self):
        ps = [0.1, 0.3, 0.6, 0.9]
        scaled = T.apply_t(ps, 2.0)
        self.assertTrue(all(0 < p < 1 for p in scaled))
        self.assertEqual(sorted(scaled), scaled)


if __name__ == "__main__":
    unittest.main(verbosity=1)
