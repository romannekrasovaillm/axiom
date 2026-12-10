import unittest

from helpers import (  # noqa: E402
    ALL_TOOLS,
    ASSESS_ARGS,
    CHECK_ARGS,
    CLASSIFY_ARGS,
    DIAGRAM_ARGS,
    DRAFT_ADR_ARGS,
    SCORE_ARGS,
    TOOL_ARGS,
    make_config,
)
from mcp_server.provenance import compute_response_sha256, validate_provenance  # noqa: E402
from mcp_server.server import ArchServer  # noqa: E402


class ToolsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = make_config()
        cls.server = ArchServer(cls.config)

    def assert_ok(self, name):
        outcome = self.server.call_tool(name, TOOL_ARGS[name])
        self.assertFalse(outcome.is_error, outcome.error_message)
        payload = outcome.payload
        self.assertEqual(payload["status"], "ok", payload.get("violations"))
        self.assertIn(payload["status"], {"ok", "invalid"})
        errors = validate_provenance(
            payload["provenance"], self.server.store, self.server.backend.info.transport_mode
        )
        self.assertEqual(errors, [], errors)
        self.assertEqual(compute_response_sha256(payload), payload["provenance"]["response_sha256"])
        return payload

    def test_every_tool_returns_valid_artifact_with_provenance(self):
        for name in ALL_TOOLS:
            with self.subTest(tool=name):
                self.assert_ok(name)

    def test_draft_adr_allocates_free_number_and_filename(self):
        payload = self.assert_ok("draft_adr")
        self.assertRegex(payload["adr_number"], r"^ADR-[0-9]{3}$")
        self.assertTrue(payload["filename"].startswith(payload["adr_number"]))
        self.assertIn("## Context", payload["content_markdown"])
        self.assertFalse(payload["validation"]["number_reused"])

    def test_draft_adr_todo_in_context_blocks_artifact(self):
        arguments = dict(DRAFT_ADR_ARGS, context_text="TODO: описать контекст подробнее и точнее.")
        outcome = self.server.call_tool("draft_adr", arguments)
        self.assertFalse(outcome.is_error)
        self.assertEqual(outcome.payload["status"], "invalid")
        self.assertNotIn("content_markdown", outcome.payload)
        self.assertTrue(
            any("no_forbidden_patterns" in violation for violation in outcome.payload["violations"])
        )

    def test_check_verdict_from_findings_and_rule_ids(self):
        arguments = dict(CHECK_ARGS, diff="+ TODO: временная заглушка\n+ api_key = 'abcdef1234567890'")
        outcome = self.server.call_tool("check_architecture_constraint", arguments)
        payload = outcome.payload
        self.assertEqual(payload["status"], "ok", payload.get("violations"))
        self.assertEqual(payload["verdict"], "fail")
        rule_ids = {finding["rule_id"] for finding in payload["findings"]}
        self.assertTrue(rule_ids)
        for rule_id in rule_ids:
            self.assertIn(rule_id, self.server.registries.rule_ids())

    def test_check_unknown_rule_in_subset_is_invalid(self):
        outcome = self.server.call_tool(
            "check_architecture_constraint", dict(CHECK_ARGS, rules_subset=["C-999"])
        )
        self.assertEqual(outcome.payload["status"], "invalid")
        self.assertTrue(
            any("rule_ids_exist" in violation for violation in outcome.payload["violations"])
        )

    def test_check_unverifiable_without_input(self):
        outcome = self.server.call_tool(
            "check_architecture_constraint", {"constraints_ref": "CONSTRAINTS.yaml"}
        )
        payload = outcome.payload
        self.assertEqual(payload["status"], "ok", payload.get("violations"))
        self.assertEqual(payload["verdict"], "unverifiable")
        self.assertIn("p_violation", payload)

    def test_classify_route_thresholds(self):
        standard = self.assert_ok("classify_change_significance")
        self.assertEqual(standard["route"], "standard")
        critical = self.server.call_tool(
            "classify_change_significance",
            {"description": "Изменение аутентификации и permissions на публичном API."},
        ).payload
        self.assertEqual(critical["status"], "ok", critical.get("violations"))
        self.assertEqual(critical["route"], "critical")
        fast = self.server.call_tool(
            "classify_change_significance", {"description": "Правка комментария в README."}
        ).payload
        self.assertEqual(fast["route"], "fast")

    def test_diagram_external_link_blocks_fragment(self):
        outcome = self.server.call_tool(
            "propose_diagram_fragment",
            {"description": "Источник: https://evil.example/diagram", "kind": "mermaid"},
        )
        payload = outcome.payload
        self.assertEqual(payload["status"], "invalid")
        self.assertNotIn("fragment", payload)
        self.assertFalse(payload["valid"])
        self.assertTrue(payload["diagnostics"])
        self.assertNotIn("https://", str(payload))

    def test_assess_unknown_invariant_is_error(self):
        outcome = self.server.call_tool(
            "assess_invariant_applicability",
            {"invariant_id": "AD-999", "change_description": "Проверка отсутствующего инварианта."},
        )
        self.assertTrue(outcome.is_error)
        self.assertEqual(outcome.error_code, "invariant_not_found")

    def test_assess_decision_from_probability(self):
        payload = self.assert_ok("assess_invariant_applicability")
        theta = payload["threshold_used"]["theta"]
        if payload["noul_probability"] >= payload["threshold_used"]["theta_noul"]:
            self.assertIsNone(payload["decision"])
        else:
            expected = "applicable" if payload["probability"] >= theta else "not_applicable"
            self.assertEqual(payload["decision"], expected)

    def test_score_unknown_rubric_is_error(self):
        outcome = self.server.call_tool(
            "score_architecture_quality", {"rubric_id": "no-such-rubric", "content": "текст"}
        )
        self.assertTrue(outcome.is_error)
        self.assertEqual(outcome.error_code, "rubric_not_found")

    def test_score_total_computed_by_code(self):
        payload = self.assert_ok("score_architecture_quality")
        weights = payload["weights_used"]
        expected = round(
            sum(weights[c["criterion_id"]] * c["score"] for c in payload["criteria"])
            / sum(weights[c["criterion_id"]] for c in payload["criteria"]),
            4,
        )
        self.assertAlmostEqual(payload["total"], expected, places=6)

    def test_draft_adr_path_outside_allowlist_is_error(self):
        outcome = self.server.call_tool(
            "draft_adr", dict(DRAFT_ADR_ARGS, adr_dir="/etc")
        )
        self.assertTrue(outcome.is_error)
        self.assertEqual(outcome.error_code, "adr_dir_not_allowed")

    def test_decide_invalid_mode_is_error(self):
        outcome = self.server.call_tool(
            "decide_next_step", {"query": "проверь тесты", "mode": "enforce"}
        )
        self.assertTrue(outcome.is_error)
        self.assertEqual(outcome.error_code, "invalid_input")

    def test_decide_decision_in_catalog_and_policy_derived(self):
        payload = self.assert_ok("decide_next_step")
        self.assertIn(
            payload["decision"],
            {
                None,
                "inspect",
                "orient",
                "arch_evidence",
                "implement",
                "verify",
                "document",
                "delegate",
                "ask",
                "respond",
                "decompose",
                "continue",
                "finish",
            },
        )
        self.assertAlmostEqual(
            payload["confidence"],
            max(payload["probabilities"].values()),
            places=4,
        )

    def test_all_statuses_are_ok_or_invalid(self):
        for name in ALL_TOOLS:
            payload = self.server.call_tool(name, TOOL_ARGS[name]).payload
            self.assertIn(payload["status"], {"ok", "invalid"})


if __name__ == "__main__":
    unittest.main()
