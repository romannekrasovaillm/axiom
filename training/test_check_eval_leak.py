#!/usr/bin/env python3
"""Юнит-тесты гейта утечки eval→претрейн (L4)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_eval_leak as L  # noqa: E402


class TestRollingHashes(unittest.TestCase):
    def test_window_count_and_determinism(self):
        arr = np.array([5, 6, 7, 8, 9, 10], dtype=np.uint64)
        w = L.weights(3)
        h = L.rolling_hashes(arr, w)
        self.assertEqual(len(h), 4)
        # одинаковые окна -> одинаковый хеш
        a = np.array([1, 2, 3, 4, 1, 2, 3], dtype=np.uint64)
        hh = L.rolling_hashes(a, w)
        self.assertEqual(int(hh[0]), int(hh[4]))
        self.assertNotEqual(int(hh[0]), int(hh[1]))

    def test_short_doc_gives_no_hashes(self):
        self.assertEqual(len(L.rolling_hashes(np.array([1, 2], dtype=np.uint64), L.weights(3))), 0)

    def test_count_hits_full_and_none(self):
        w = L.weights(4)
        corpus = L.rolling_hashes(np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.uint64), w)
        corpus.sort()
        doc = L.rolling_hashes(np.array([2, 3, 4, 5], dtype=np.uint64), w)
        self.assertEqual(L.count_hits(corpus, doc), 1)
        absent = L.rolling_hashes(np.array([90, 91, 92, 93], dtype=np.uint64), w)
        self.assertEqual(L.count_hits(corpus, absent), 0)


class TestVerdict(unittest.TestCase):
    def test_excluded_role_does_not_fail_gate(self):
        per = [{"hit_frac": 0.9}, {"hit_frac": 0.0}, {"hit_frac": 0.0}]
        rows = [{"role": "dns"}, {"role": "r2"}, {"role": "r2"}]
        s = L.summarize(per, rows, 0.2)
        ok, failed = L.gate_verdict(s, {"dns"})
        self.assertTrue(ok)
        self.assertEqual(failed, [])
        ok2, failed2 = L.gate_verdict(s, set())
        self.assertFalse(ok2)
        self.assertEqual(failed2, ["dns"])

    def test_clean_slice_passes(self):
        per = [{"hit_frac": 0.1}, {"hit_frac": 0.0}]
        rows = [{"role": "r2"}, {"role": "r2"}]
        s = L.summarize(per, rows, 0.2)
        self.assertEqual(s["n_leaked"], 0)
        self.assertEqual(s["max_hit_frac"], 0.1)
        ok, _ = L.gate_verdict(s, set())
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main(verbosity=1)
