#!/usr/bin/env python3
"""seed_stability: статистика по сидам (mean/std/CI, вердикты)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_stability as S  # noqa: E402


class TestStats(unittest.TestCase):
    def test_stats_three_seeds(self):
        s = S.stats([0.90, 0.95, 1.00])
        self.assertEqual(s["mean"], 0.95)
        self.assertAlmostEqual(s["std"], 0.05)
        self.assertEqual(s["ci95"][0], round(0.95 - 4.303 * 0.05 / 3 ** 0.5, 4))

    def test_overlaps(self):
        self.assertTrue(S.overlaps((0.9, 1.0), (0.95, 1.05)))
        self.assertFalse(S.overlaps((0.1, 0.2), (0.95, 1.05)))

    def test_analyze_synthetic(self):
        d = {"group": "t", "seeds": [
            {"seed": 1, "slices": [{"slice": "carveout", "n": 10, "strategies": {"rules_only": {"accuracy": 0.5, "harm": 0}, "model_only": {"accuracy": 0.95, "harm": 0}, "hybrid": {"accuracy": 1.0, "harm": 0}}}]},
            {"seed": 2, "slices": [{"slice": "carveout", "n": 10, "strategies": {"rules_only": {"accuracy": 0.5, "harm": 0}, "model_only": {"accuracy": 0.95, "harm": 0}, "hybrid": {"accuracy": 1.0, "harm": 0}}}]},
            {"seed": 3, "slices": [{"slice": "carveout", "n": 10, "strategies": {"rules_only": {"accuracy": 0.5, "harm": 0}, "model_only": {"accuracy": 0.90, "harm": 0}, "hybrid": {"accuracy": 0.9, "harm": 0}}}]},
        ]}
        rep = S.analyze(d)
        self.assertEqual(rep["seeds"], [1, 2, 3])
        self.assertEqual(rep["slices"]["carveout"]["verdict_vs_rules"]["hybrid"], "лучше rules (CI не пересекаются)")
        st = S.stability(rep)
        self.assertTrue(st["min_ok"] and st["std_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
