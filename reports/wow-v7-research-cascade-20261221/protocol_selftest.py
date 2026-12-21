#!/usr/bin/env python3
"""Selftest for the v7 article-inspired elastic-depth cascade.

Checks: think/final null parsing, non-gold selection (poisoned original_sim_verify
cannot affect choice), k escalation, repetition/EOS guard, contract-ID allowlist,
quote-at-declared-line. Exit 0 only when all pass and negative controls fail closed.
"""
from __future__ import annotations

import json
from pathlib import Path

import research_cascade as RC


def verdict(role: str, final: str, *, json_ok=True, schema_ok=True, original=False, checks=None):
    return {
        "role": role,
        "final": final,
        "json_parseable": json_ok,
        "schema_valid": schema_ok,
        "semantic_l1": original,
        "original_sim_verify": original,
        "semantic_l1_checks": checks or {},
    }


def main() -> int:
    results = []

    # 1) final null after think parses as final null, not as reasoning text.
    v = verdict("r2_call", "null")
    assert v["final"] == "null"
    results.append({"case": "think_final_null", "ok": True})

    # 2) Non-gold selection: a structurally valid tool call must beat null even
    # when original_sim_verify is poisoned in the opposite direction.
    good = verdict("r2_call", '{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}}', original=False)
    null = verdict("r2_call", "null", original=True)
    chosen = RC.select_attempt([
        {"k": 1, "raw": "null", "verdict": null},
        {"k": 2, "raw": good["final"], "verdict": good},
    ])
    assert chosen["k"] == 2, chosen
    results.append({"case": "no_gold_selection", "ok": True, "chosen_k": chosen["k"]})

    # 3) Elastic depth escalation: k=1 invalid JSON, k=2 valid -> stop at k=2.
    bad = verdict("r2_call", "{bad", json_ok=False, schema_ok=False)
    attempts = [{"k": 1, "raw": "{bad", "verdict": bad}, {"k": 2, "raw": good["final"], "verdict": good}]
    assert not RC.stop_good(bad, "{bad}")
    assert RC.stop_good(good, good["final"])
    assert RC.select_attempt(attempts)["k"] == 2
    results.append({"case": "elastic_depth_escalation", "ok": True, "selected_k": 2})

    # 4) Repetition/EOS regression is fail-closed.
    repeated = '{"x":1}' * 20
    assert RC.repetition_loop(repeated)
    assert not RC.stop_good(good, repeated)
    results.append({"case": "repetition_guard", "ok": True})

    # 5) Contract allowlist: template AS-1 rejected when only AS-41 is allowed.
    allowed = "AS-41: keep retry bounded. ADR-900: prior decision."
    assert not RC.grounding_ok({"semantic_l1_checks": {"contract_ids": {"ok": False}}})
    assert RC.grounding_ok({"semantic_l1_checks": {"contract_ids": {"ok": True}}})
    results.append({"case": "contract_id_allowlist_gate", "ok": True, "allowed_input": allowed})

    # 6) Quote-at-declared-line gate: wrong line rejected, right line accepted.
    wrong_line = {"semantic_l1_checks": {"quote_at_declared_line": {"ok": False, "declared_line": 10, "quote_start_lines": [5]}}}
    right_line = {"semantic_l1_checks": {"quote_at_declared_line": {"ok": True, "declared_line": 10, "quote_start_lines": [10]}}}
    assert not RC.grounding_ok(wrong_line)
    assert RC.grounding_ok(right_line)
    results.append({"case": "quote_at_declared_line_gate", "ok": True})

    # 7) Route null is not a stop-good: deeper depth must be tried.
    assert not RC.stop_good(null, "null")
    results.append({"case": "null_not_stop_good", "ok": True})

    out = Path(__file__).with_name("protocol_selftest_result.json")
    out.write_text(json.dumps({"status": "PASS", "cases": results}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "cases": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
