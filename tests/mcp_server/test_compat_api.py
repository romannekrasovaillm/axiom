"""Контракт совместимости run_eval с модульным mcp-server.

Фиксирует три вещи, на которые опирается канонический прогон evals:
1) payload инструмента + provenance можно получить одной функцией;
2) response_sha256 проверяется пересчётом;
3) подсказка модели не подменяет детерминированные поля (AD-3).
"""
from __future__ import annotations

import copy
import unittest

from helpers import CHECK_ARGS, CLASSIFY_ARGS, SCORE_ARGS  # noqa: E402
from mcp_server import compat  # noqa: E402
from mcp_server.contracts import validate_output  # noqa: E402
from mcp_server.provenance import (  # noqa: E402
    compute_response_sha256,
    verify_response_sha256,
)
from mcp_server.rubrics import load_rubrics  # noqa: E402


class CompatApiTest(unittest.TestCase):
    def test_call_tool_payload_returns_payload_with_verified_hash(self):
        payload = compat.call_tool_payload("classify_change_significance", CLASSIFY_ARGS)
        self.assertEqual(payload["status"], "ok", payload.get("violations"))
        self.assertIn("provenance", payload)
        self.assertTrue(verify_response_sha256(payload))
        self.assertEqual(
            payload["provenance"]["response_sha256"], compute_response_sha256(payload)
        )
        # stub — легальный транспорт под явным флагом тестового бэкенда
        self.assertEqual(payload["provenance"]["transport_mode"], "stub")
        validate_output("classify_change_significance", payload)

    def test_verify_response_sha256_rejects_tampering(self):
        payload = compat.call_tool_payload("classify_change_significance", CLASSIFY_ARGS)
        tampered = copy.deepcopy(payload)
        tampered["route"] = "critical" if payload["route"] != "critical" else "fast"
        self.assertFalse(verify_response_sha256(tampered))

    def test_model_suggestion_does_not_change_deterministic_fields(self):
        cases = (
            (
                "classify_change_significance",
                CLASSIFY_ARGS,
                {"route": "fast", "escalate": True},
                ("route", "escalate"),
            ),
            (
                "check_architecture_constraint",
                CHECK_ARGS,
                {"verdict": "fail", "findings": [], "escalate": True},
                ("verdict",),
            ),
            (
                "score_architecture_quality",
                SCORE_ARGS,
                {"total": 1.0, "escalate": True, "scores": {}},
                ("total", "escalate"),
            ),
        )
        for name, arguments, suggestion, fields in cases:
            with self.subTest(tool=name):
                base = compat.call_tool_payload(name, arguments)
                hinted = compat.call_tool_payload(name, arguments, model_suggestion=suggestion)
                self.assertEqual(base["status"], "ok", base.get("violations"))
                self.assertEqual(hinted["status"], "ok", hinted.get("violations"))
                for field in fields:
                    self.assertEqual(base[field], hinted[field], field)
                self.assertTrue(verify_response_sha256(hinted))

    def test_handoff_rubric_is_a_file_loaded_by_id(self):
        rubrics = load_rubrics()
        self.assertIn("arch-quality-v1", rubrics)
        self.assertIn("handoff_quality", rubrics)
        handoff = rubrics["handoff_quality"]
        self.assertAlmostEqual(sum(handoff.weights.values()), 1.0, places=6)
        self.assertEqual(
            set(handoff.weights),
            {
                "epic_context",
                "invariants",
                "acceptance_criteria",
                "result_contract",
                "rollback_plan",
            },
        )
        payload = compat.call_tool_payload(
            "score_architecture_quality",
            {"rubric_id": "handoff_quality", "content": "handoff " * 20},
        )
        self.assertEqual(payload["status"], "ok", payload.get("violations"))
        self.assertEqual(payload["rubric_id"], "handoff_quality")
        self.assertEqual(set(payload["weights_used"]), set(handoff.weights))


if __name__ == "__main__":
    unittest.main()
