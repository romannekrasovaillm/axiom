#!/usr/bin/env python3
"""Model-free gold/negative controls for the v6 response protocol.

Exit status is zero only when every gold case passes, every negative control is
closed at its intended layer, and no unexecuted L2 check claims a pass.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402

GRAMMAR = {
    "spine_lint": {
        "inputSchema": {
            "type": "object", "required": ["path"],
            "properties": {"path": {"type": "string"}},
        }
    }
}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def at(value: dict, path: str):
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def build_cases(repo: Path) -> list[dict]:
    route_task = {
        "role": "r2_call", "fixture": "case",
        "expect": {"name": "spine_lint", "arguments": {"path": "."}},
    }
    route_value = {"name": "spine_lint", "arguments": {"path": "."}}
    null_task = {"role": "r2_call", "fixture": "case", "expect": {"name": None, "arguments": {}}}

    quote = "Binds: CMP-REAL\nRule: test -f model/CMP-REAL.yaml"
    finding = {
        "finding_id": "F-0123456789ab", "file": "ARCHITECTURE-SPINE.md", "line": 2,
        "quote": quote, "ru_comment": "Исправь привязку решения к компоненту.", "severity": "error",
    }
    findings_task = {
        "role": "r4_findings", "fixture": "case",
        "expect": [{"file": finding["file"], "line": 2, "quote": quote, "severity": "error"}],
    }

    contract_input = """# Решение D-V6

## Context
Контроль привязки идентификаторов к входу.

## Допущения
- AS-41: журнал хранит идемпотентный ключ

## Открытые вопросы
- Q-7: кто владеет ротацией ключа?

## Конфликты с прошлыми решениями
- Конфликтует с ADR-9 по сроку хранения
"""
    contract = {
        "status": "partial", "assumptions": ["AS-41"], "open_questions": ["Q-7"],
        "conflicts_with_prior_decisions": ["ADR-9"],
    }
    contract_task = {
        "role": "r9_contract", "fixture": "case",
        "expect": {
            "status": "partial", "assumptions": ["AS-41"], "open_questions": ["Q-7"],
            "conflicts": ["ADR-9"],
        },
    }

    common_gold = {
        "json_parseable": True, "schema_valid": True, "original_sim_verify": True,
        "semantic_l1": True, "executed_l2.status": "NOT_MEASURED",
        "executed_l2.passed": None,
    }
    cases = [
        {
            "name": "gold_route", "kind": "gold", "raw": compact(route_value),
            "task": route_task, "input_text": None, "expect": common_gold,
        },
        {
            "name": "gold_null_after_think", "kind": "gold",
            "raw": "<think>{" + '"name":"spine_lint","arguments":{"path":"."}' + "}</think>\nnull",
            "task": null_task, "input_text": None, "expect": common_gold,
        },
        {
            "name": "gold_findings_multiline_quote", "kind": "gold", "raw": compact([finding]),
            "task": findings_task, "input_text": None, "expect": common_gold,
        },
        {
            "name": "gold_contract_input_ids", "kind": "gold",
            "raw": "<think>template AS-1 is not final</think>\n" + compact(contract),
            "task": contract_task, "input_text": contract_input, "expect": common_gold,
        },
    ]

    truncated = '<think>{"name":"spine_lint","arguments":{"path":"."}}</think>\n' + '{"name":"spine_lint","arguments":{"path":"."}'
    cases.append({
        "name": "negative_truncated_json", "kind": "negative", "raw": truncated,
        "task": route_task, "input_text": None,
        "expect": {
            "json_parseable": False, "schema_valid": False, "semantic_l1": False,
            "original_sim_verify": False, "executed_l2.status": "NOT_MEASURED",
            "executed_l2.passed": None,
        },
    })

    schema_invalid = {key: value for key, value in contract.items() if key != "status"}
    cases.append({
        "name": "negative_schema_invalid", "kind": "negative", "raw": compact(schema_invalid),
        "task": contract_task, "input_text": contract_input,
        "expect": {
            "json_parseable": True, "schema_valid": False, "semantic_l1": False,
            "original_sim_verify": False, "executed_l2.status": "NOT_MEASURED",
            "executed_l2.passed": None,
        },
    })

    # The expected tuple deliberately matches AS-1: original sim.verify passes,
    # so this control isolates the independent input-ID allowlist gate.
    template_contract = copy.deepcopy(contract)
    template_contract["assumptions"] = ["AS-1"]
    template_task = copy.deepcopy(contract_task)
    template_task["expect"]["assumptions"] = ["AS-1"]
    cases.append({
        "name": "negative_template_AS_1_not_allowed_AS_41", "kind": "negative",
        "raw": compact(template_contract), "task": template_task, "input_text": contract_input,
        "expect": {
            "json_parseable": True, "schema_valid": True, "original_sim_verify": True,
            "semantic_l1": False, "semantic_l1_checks.contract_ids.ok": False,
            "executed_l2.status": "NOT_MEASURED", "executed_l2.passed": None,
        },
    })

    # Likewise, line=1 agrees with original sim's expected set and the quote is
    # a whole-file substring, but its actual occurrence starts on line 2.
    wrong_line = copy.deepcopy(finding)
    wrong_line["line"] = 1
    wrong_line_task = copy.deepcopy(findings_task)
    wrong_line_task["expect"][0]["line"] = 1
    cases.append({
        "name": "negative_quote_wrong_declared_line", "kind": "negative",
        "raw": compact([wrong_line]), "task": wrong_line_task, "input_text": None,
        "expect": {
            "json_parseable": True, "schema_valid": True, "original_sim_verify": True,
            "semantic_l1": False, "semantic_l1_checks.quote_at_declared_line.ok": False,
            "semantic_l1_checks.quote_at_declared_line.rows.0.quote_start_lines": [2],
            "executed_l2.status": "NOT_MEASURED", "executed_l2.passed": None,
        },
    })

    cases.append({
        "name": "negative_unclosed_think_cannot_rescue_json", "kind": "negative",
        "raw": "<think>" + compact(route_value), "task": route_task, "input_text": None,
        "expect": {
            "json_parseable": False, "schema_valid": False, "semantic_l1": False,
            "original_sim_verify": False, "executed_l2.status": "NOT_MEASURED",
            "executed_l2.passed": None,
        },
    })
    return cases


def main() -> int:
    report: dict = {"schema": "offer40/protocol-selftest/v6", "cases": []}
    try:
        with tempfile.TemporaryDirectory(prefix="wow-v6-protocol-") as temporary:
            sandbox = Path(temporary)
            repo = sandbox / "case"
            repo.mkdir()
            (repo / "ARCHITECTURE-SPINE.md").write_text(
                "# Spine\nBinds: CMP-REAL\nRule: test -f model/CMP-REAL.yaml\n",
                encoding="utf-8",
            )
            P.ORIGINAL_SIM.B.SANDBOX = sandbox
            for case in build_cases(repo):
                try:
                    evaluated = P.evaluate_response(
                        case["raw"], case["task"], GRAMMAR,
                        input_text=case["input_text"], fixture_root=repo, mcp=None,
                    )
                    observed = {path: at(evaluated, path) for path in case["expect"]}
                    mismatches = {
                        path: {"expected": case["expect"][path], "actual": actual}
                        for path, actual in observed.items() if actual != case["expect"][path]
                    }
                    case_passed = not mismatches
                    error = None
                except Exception as exc:  # a selftest crash is a failed control, never a pass
                    evaluated, observed, mismatches = {}, {}, {}
                    case_passed = False
                    error = f"{type(exc).__name__}: {exc}"
                report["cases"].append({
                    "name": case["name"], "kind": case["kind"], "passed": case_passed,
                    "expected": case["expect"], "observed": observed,
                    "mismatches": mismatches, "error": error,
                    "semantic_l1": evaluated.get("semantic_l1"),
                    "executed_l2": evaluated.get("executed_l2"),
                })
    except Exception as exc:
        report["harness_error"] = f"{type(exc).__name__}: {exc}"

    gold = [case for case in report["cases"] if case["kind"] == "gold"]
    negative = [case for case in report["cases"] if case["kind"] == "negative"]
    required_negative = {
        "negative_truncated_json", "negative_schema_invalid",
        "negative_template_AS_1_not_allowed_AS_41", "negative_quote_wrong_declared_line",
    }
    negative_names = {case["name"] for case in negative}
    source_ok = Path(P.ORIGINAL_SIM.__file__).resolve() == ROOT / "evals/archspine-sim/v1/sim.py"
    report["summary"] = {
        "gold_passed": sum(case["passed"] for case in gold), "gold_total": len(gold),
        "negative_fail_closed": sum(case["passed"] and not case["semantic_l1"] for case in negative),
        "negative_total": len(negative),
        "required_negative_present": required_negative <= negative_names,
        "original_sim_source_ok": source_ok,
        "no_l2_false_pass": all(
            case["executed_l2"] is not None and case["executed_l2"].get("passed") is not True
            for case in report["cases"]
        ),
    }
    ok = (
        "harness_error" not in report
        and len(gold) == 4 and all(case["passed"] for case in gold)
        and required_negative <= negative_names
        and all(case["passed"] and not case["semantic_l1"] for case in negative)
        and source_ok and report["summary"]["no_l2_false_pass"]
    )
    report["status"] = "PASS" if ok else "FAIL"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
