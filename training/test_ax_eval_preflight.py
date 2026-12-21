#!/usr/bin/env python3
"""Preflight fixtures в training/ax_eval.py (ADR-024): без fixture-репозиториев eval падает до генерации."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))

try:
    import jax  # noqa: F401
    import ax_eval  # noqa: E402
    import build_sim as B  # noqa: E402
    HAVE = True
except Exception:  # pragma: no cover — без jax тест пропускается
    HAVE = False


@unittest.skipUnless(HAVE, "нет jax (запускать в venv-axiom-0112cpu-py312)")
class TestPreflight(unittest.TestCase):
    def _rows(self):
        return [{"task": {"fixture": "train/repo024"}}, {"task": {"fixture": "train/repo000"}}, {"task": {}}]

    def test_missing_fixture_is_system_exit(self):
        import tempfile
        old = B.SANDBOX
        with tempfile.TemporaryDirectory() as d:
            B.SANDBOX = Path(d) / "no-sandbox"
            try:
                with self.assertRaises(SystemExit) as cm:
                    ax_eval.preflight_fixtures(self._rows(), log=lambda s: None)
                self.assertIn("restore_fixtures.py", str(cm.exception))
            finally:
                B.SANDBOX = old

    def test_present_fixture_returns_sha(self):
        import tempfile
        old = B.SANDBOX
        with tempfile.TemporaryDirectory() as d:
            B.SANDBOX = Path(d)
            (B.SANDBOX / "train/repo024").mkdir(parents=True)
            (B.SANDBOX / "train/repo000").mkdir(parents=True)
            (B.SANDBOX / "train/repo024/ARCHITECTURE-SPINE.md").write_text("# x\n", encoding="utf-8")
            try:
                sha = ax_eval.preflight_fixtures(self._rows(), log=lambda s: None)
                self.assertEqual(len(sha), 64)
            finally:
                B.SANDBOX = old


@unittest.skipUnless(HAVE, "нет jax (запускать в venv-axiom-0112cpu-py312)")
class TestEvalPrecision(unittest.TestCase):
    def test_default_is_highest_and_env_disables(self):
        import jax
        import os
        old = os.environ.pop("AX_EVAL_MATMUL_PRECISION", None)
        try:
            self.assertEqual(ax_eval.eval_precision(jax, log=lambda s: None), "highest")
            os.environ["AX_EVAL_MATMUL_PRECISION"] = ""
            cur = str(jax.config.jax_default_matmul_precision)
            self.assertEqual(ax_eval.eval_precision(jax, log=lambda s: None), cur)
        finally:
            if old is not None:
                os.environ["AX_EVAL_MATMUL_PRECISION"] = old
            else:
                os.environ.pop("AX_EVAL_MATMUL_PRECISION", None)


if __name__ == "__main__":
    unittest.main(verbosity=1)
