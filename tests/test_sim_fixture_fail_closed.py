#!/usr/bin/env python3
"""Fail-closed verify_r4 без fixture (2026-12-18): стенд без /tmp-репозиториев должен падать,
а не молча ставить quotes=False эталону (r4 0/16 у модели и у gold)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
import sim as S  # noqa: E402


class TestVerifyR4Fixtures(unittest.TestCase):
    def _task(self, fixture):
        return {"expect": [{"file": "ARCHITECTURE-SPINE.md", "line": 6, "quote": "x" * 25, "severity": "high"}],
                "fixture": fixture}

    def test_missing_fixture_raises(self):
        pred = [{"finding_id": "F-0123456789ab", "file": "ARCHITECTURE-SPINE.md", "line": 6,
                 "quote": "x" * 25, "ru_comment": "c", "severity": "high"}]
        with self.assertRaises(RuntimeError):
            S.verify_r4(self._task("no-such-fixture-dir"), pred)

    @unittest.skipUnless((S.B.SANDBOX / "train/repo024").is_dir(), "fixtures не восстановлены (restore_fixtures.py)")
    def test_bad_pred_is_model_error_not_stand_error(self):
        # неполный список находок — обычный отказ модели (ok False), не исключение стенда
        v = S.verify_r4(self._task(str(S.B.SANDBOX / "train/repo024")), [])
        self.assertFalse(v["ok"])
        self.assertIn("set", v["checks"])

    @unittest.skipUnless((S.B.SANDBOX / "train/repo024").is_dir(), "fixtures не восстановлены (restore_fixtures.py)")
    def test_gold_passes_on_restored_fixtures(self):
        t = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1/tasks/train.jsonl", encoding="utf-8")
             if '"r4_findings"' in l][0]
        pred = [{"finding_id": "F-0123456789ab", "file": e["file"], "line": e["line"], "quote": e["quote"],
                 "ru_comment": "x", "severity": e["severity"]} for e in t["expect"]]
        self.assertTrue(S.verify_r4(t, pred)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
