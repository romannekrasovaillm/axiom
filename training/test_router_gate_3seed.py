#!/usr/bin/env python3
"""Гейт D7 (router_gate_3seed): проверки гигиены стенда ADR-023/024/025."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_gate_3seed as G  # noqa: E402


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


class TestEvalStandHygiene(unittest.TestCase):
    def test_clean_files_pass(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write(root / "runs/a-prefill-thinkeval.json", {"fixtures_sha256": "x", "matmul_precision": "highest"})
            _write(root / "runs/a-abstain-ext-prefill-thinkeval.json", {"matmul_precision": "highest"})
            score = {"inputs_sha256": {"model_predictions": {"runs/a-prefill-thinkeval.json": "1"},
                                       "ext_model_predictions": {"runs/a-abstain-ext-prefill-thinkeval.json": "2"}}}
            c = G.eval_stand_hygiene_check(root, score, allow_legacy=False)
            self.assertTrue(c["passed"])
            self.assertEqual(c["value"]["matmul_precision"], ["highest"])

    def test_default_precision_fails_unless_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write(root / "runs/a-prefill-thinkeval.json", {"fixtures_sha256": "x", "matmul_precision": "default"})
            score = {"inputs_sha256": {"model_predictions": {"runs/a-prefill-thinkeval.json": "1"}}}
            self.assertFalse(G.eval_stand_hygiene_check(root, score, allow_legacy=False)["passed"])
            c = G.eval_stand_hygiene_check(root, score, allow_legacy=True)
            self.assertTrue(c["passed"] and c["legacy_allowed"])

    def test_score_without_inputs_sha_is_not_verifiable(self):
        c = G.eval_stand_hygiene_check(Path("/nonexistent"), {}, allow_legacy=False)
        self.assertFalse(c["passed"])
        self.assertIn("inputs_sha256", c["note"])


class TestLeakHygiene(unittest.TestCase):
    def test_missing_leak_report_fails(self):
        with tempfile.TemporaryDirectory() as d:
            c = G.leak_hygiene_check(Path(d))
        self.assertFalse(c["passed"])
        self.assertIn("check_eval_leak.py", c["note"])

    def test_report_with_excluded_role_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write(root / "training/results/eval_leak_gate.json", {
                "passed": True, "excluded_roles": ["decide_next_step"],
                "summary": {"leak_threshold": 0.2, "n_leaked": 15,
                            "slices": {"decide_next_step": {"n_leaked": 15}, "r2_call": {"n_leaked": 0}}}})
            c = G.leak_hygiene_check(root)
        self.assertTrue(c["passed"])
        self.assertEqual(c["value"], 0)       # вне исключённых срезов
        self.assertEqual(c["value_all_slices"], 15)


if __name__ == "__main__":
    unittest.main(verbosity=1)
