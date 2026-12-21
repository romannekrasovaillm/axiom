#!/usr/bin/env python3
"""router_margin_probe: AUC (ранги со связями) и разбор кандидатов из промпта."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_margin_probe as M  # noqa: E402


class TestAuc(unittest.TestCase):
    def test_perfect_and_inverted(self):
        self.assertEqual(M.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(M.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)

    def test_random_and_ties(self):
        self.assertEqual(M.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.5)
        self.assertIsNone(M.auc([0.3, 0.4], [1, 1]))

    def test_half(self):
        self.assertEqual(M.auc([0.2, 0.6, 0.4, 0.8], [1, 0, 0, 1]), 0.5)


class TestToolsFromPrompt(unittest.TestCase):
    def test_lists_unique_in_order(self):
        p = "Доступные инструменты:\n- spine_lint(path:string); описание\n- spine_registry(path:string);\n- spine_lint(path)\n- model_query(id)\n"
        self.assertEqual(M.tools_from_prompt(p), ["spine_lint", "spine_registry", "model_query"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
