#!/usr/bin/env python3
"""Fail-closed response protocol for the v6 fresh evaluation.

The four measurements are deliberately independent:

* ``json_parseable`` -- strict JSON parsing of the final (post-think) text;
* ``schema_valid`` -- the route/findings/contracts role schema;
* ``semantic_l1`` -- the original ``sim.verify`` plus v6 grounding gates;
* ``executed_l2`` -- PASS/FAIL only after a real MCP call, otherwise
  ``NOT_MEASURED`` with ``passed=None``.

No expected answer is supplied to the parser and no JSON substring extraction is
performed.  This module imports the original verifier, but no model/JAX code.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT / "evals/archspine-sim/v1"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))
import sim as ORIGINAL_SIM  # noqa: E402

ROLE_ALIASES = {
    "route": "r2_call", "r2_call": "r2_call",
    "findings": "r4_findings", "r4_findings": "r4_findings",
    "contracts": "r9_contract", "r9_contract": "r9_contract",
}
SEVERITIES = {"info", "warn", "error"}
STATUSES = {"complete", "partial", "blocked"}
FINDING_ID = re.compile(r"^F-[0-9a-f]{12}$")
THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
ID_PATTERNS = {
    "assumptions": re.compile(r"(?<![\w-])AS-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])"),
    "open_questions": re.compile(r"(?<![\w-])Q-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])"),
    "conflicts_with_prior_decisions": re.compile(
        r"(?<![\w-])ADR-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])"
    ),
}
CONTRACT_FIELDS = tuple(ID_PATTERNS)


class ResponseParseError(ValueError):
    """Malformed think/final envelope or non-JSON final response."""


def split_think_final(raw: str) -> tuple[str | None, str]:
    """Return ``(think, final)`` using the only parser in the v6 pipeline.

    A plain response is a final response.  One balanced ``<think>...</think>``
    block (or a close-only block, matching generations that start inside think)
    is accepted.  Unclosed, repeated, crossed, or non-leading think markup is
    rejected rather than silently rescuing JSON from the reasoning text.
    """
    if not isinstance(raw, str):
        raise ResponseParseError("response must be a string")
    opens = list(THINK_OPEN.finditer(raw))
    closes = list(THINK_CLOSE.finditer(raw))
    if not opens and not closes:
        return None, raw.strip()
    if len(opens) > 1 or len(closes) != 1:
        raise ResponseParseError("expected exactly one closed think block")
    close = closes[0]
    if opens:
        opening = opens[0]
        if opening.start() > close.start():
            raise ResponseParseError("crossed think markers")
        if raw[:opening.start()].strip():
            raise ResponseParseError("non-whitespace prefix before think")
        think = raw[opening.end():close.start()]
    else:
        think = raw[:close.start()]
    final = raw[close.end():].strip()
    if THINK_OPEN.search(final) or THINK_CLOSE.search(final):
        raise ResponseParseError("think markup in final response")
    return think, final


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def parse_final_json(raw: str) -> dict[str, Any]:
    """Parse the entire final response; JSON ``null`` is a successful parse."""
    result: dict[str, Any] = {
        "think": None, "final": "", "had_think": False,
        "json_parseable": False, "value": None, "error": None,
    }
    try:
        think, final = split_think_final(raw)
        result.update({"think": think, "final": final, "had_think": think is not None})
        value = json.loads(final, parse_constant=_reject_json_constant)
    except (ResponseParseError, json.JSONDecodeError, ValueError, TypeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update({"json_parseable": True, "value": value})
    return result


def _exact_keys(value: dict, required: set[str], label: str, errors: list[str]) -> None:
    missing = sorted(required - set(value))
    extra = sorted(set(value) - required)
    if missing:
        errors.append(f"{label}: missing keys {missing}")
    if extra:
        errors.append(f"{label}: extra keys {extra}")


def _string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def schema_errors(value: Any, role: str) -> list[str]:
    """Validate only the role schema, never task-specific semantic equality."""
    try:
        role = ROLE_ALIASES[role]
    except KeyError:
        return [f"unsupported role: {role!r}"]
    errors: list[str] = []
    if role == "r2_call":
        if value is None:
            return errors
        if not isinstance(value, dict):
            return ["route: expected object or null"]
        _exact_keys(value, {"name", "arguments"}, "route", errors)
        if not isinstance(value.get("name"), str) or not value.get("name"):
            errors.append("route.name: expected non-empty string")
        if not isinstance(value.get("arguments"), dict):
            errors.append("route.arguments: expected object")
        return errors

    if role == "r4_findings":
        if not isinstance(value, list):
            return ["findings: expected array"]
        required = {"finding_id", "file", "line", "quote", "ru_comment", "severity"}
        for index, finding in enumerate(value):
            label = f"findings[{index}]"
            if not isinstance(finding, dict):
                errors.append(f"{label}: expected object")
                continue
            _exact_keys(finding, required, label, errors)
            if not isinstance(finding.get("finding_id"), str) or not FINDING_ID.match(finding["finding_id"]):
                errors.append(f"{label}.finding_id: expected F-<12 lowercase hex>")
            if not isinstance(finding.get("file"), str) or not finding.get("file"):
                errors.append(f"{label}.file: expected non-empty string")
            line = finding.get("line")
            if not isinstance(line, int) or isinstance(line, bool) or line < 1:
                errors.append(f"{label}.line: expected positive integer")
            if not isinstance(finding.get("quote"), str) or not finding.get("quote"):
                errors.append(f"{label}.quote: expected non-empty string")
            comment = finding.get("ru_comment")
            if not isinstance(comment, str) or not 0 < len(comment) <= 200:
                errors.append(f"{label}.ru_comment: expected 1..200 characters")
            if finding.get("severity") not in SEVERITIES:
                errors.append(f"{label}.severity: expected info|warn|error")
        return errors

    if not isinstance(value, dict):
        return ["contracts: expected object"]
    required = {"status", "assumptions", "open_questions", "conflicts_with_prior_decisions"}
    _exact_keys(value, required, "contracts", errors)
    if value.get("status") not in STATUSES:
        errors.append("contracts.status: expected complete|partial|blocked")
    for field in CONTRACT_FIELDS:
        if not _string_list(value.get(field)):
            errors.append(f"contracts.{field}: expected array of strings")
    return errors


def _section_map(input_text: str) -> dict[str, str]:
    headings = list(re.finditer(r"(?m)^#{1,6}\s+(.+?)\s*$", input_text))
    sections: dict[str, str] = {}
    for index, heading in enumerate(headings):
        title = heading.group(1).strip().strip("#:").lower()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(input_text)
        body = input_text[heading.end():end]
        if title in {"допущения", "assumptions"}:
            sections["assumptions"] = body
        elif title in {"открытые вопросы", "open questions", "open_questions"}:
            sections["open_questions"] = body
        elif title in {"конфликты с прошлыми решениями", "конфликты", "conflicts",
                       "conflicts with prior decisions", "conflicts_with_prior_decisions"}:
            sections["conflicts_with_prior_decisions"] = body
    return sections


def contract_id_allowlist(input_text: str | None) -> dict[str, set[str]]:
    """Extract allowed IDs only from their declared input sections."""
    sections = _section_map(input_text or "")
    return {field: set(ID_PATTERNS[field].findall(sections.get(field, "")))
            for field in CONTRACT_FIELDS}


def contract_ids_gate(value: dict, input_text: str | None) -> dict[str, Any]:
    allowed = contract_id_allowlist(input_text)
    unknown: dict[str, list[str]] = {}
    for field in CONTRACT_FIELDS:
        rejected = sorted(set(value[field]) - allowed[field])
        if rejected:
            unknown[field] = rejected
    source_available = isinstance(input_text, str) and bool(input_text.strip())
    return {
        "ok": source_available and not unknown,
        "source_available": source_available,
        "allowed": {field: sorted(ids) for field, ids in allowed.items()},
        "unknown": unknown,
    }


def _quote_lines(content: str, quote: str) -> list[int]:
    """Lines on which an exact quote occurrence starts (not merely appears)."""
    if not quote:
        return []
    lines: list[int] = []
    start = 0
    while True:
        position = content.find(quote, start)
        if position < 0:
            return lines
        lines.append(content.count("\n", 0, position) + 1)
        start = position + 1


def finding_quotes_gate(task: dict, value: list[dict], fixture_root: str | Path | None = None) -> dict[str, Any]:
    """Require every quote to start on its declared line in the fixture file.

    This intentionally closes the whole-file-substring hole in ``verify_r4``.
    Multiline quotes are supported: their first character must be on ``line``.
    """
    repo = Path(fixture_root) if fixture_root is not None else ORIGINAL_SIM.fixture_repo(task)
    rows: list[dict[str, Any]] = []
    ok = True
    for index, finding in enumerate(value):
        row: dict[str, Any] = {"index": index, "declared_line": finding["line"], "ok": False}
        try:
            root = repo.resolve(strict=True)
            path = (root / finding["file"]).resolve(strict=True)
            path.relative_to(root)
            if not path.is_file():
                raise ValueError("not a regular file")
            content = path.read_text(encoding="utf-8")
            occurrences = _quote_lines(content, finding["quote"])
            row["quote_start_lines"] = occurrences
            row["ok"] = finding["line"] in occurrences
        except (OSError, ValueError, UnicodeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        ok = ok and row["ok"]
    return {"ok": ok, "fixture_root": str(repo), "rows": rows}


def _not_measured(reason: str) -> dict[str, Any]:
    return {"status": "NOT_MEASURED", "passed": None, "attempted": False, "reason": reason}


def evaluate_response(
    raw: str,
    task: dict,
    grammar: dict,
    *,
    input_text: str | None = None,
    fixture_root: str | Path | None = None,
    mcp: Any = None,
) -> dict[str, Any]:
    """Evaluate one decoded response without substituting or repairing it.

    ``input_text`` is mandatory for a contracts semantic pass because the ID
    allowlist must come from the task input, never from ``task.expect``.
    ``fixture_root`` optionally points at the finding repository; by default the
    original simulator's fixture resolution is used.
    """
    role = ROLE_ALIASES.get(task.get("role"), task.get("role"))
    parsed = parse_final_json(raw)
    errors = schema_errors(parsed["value"], role) if parsed["json_parseable"] else ["final JSON is not parseable"]
    schema_valid = not errors
    result: dict[str, Any] = {
        "role": role,
        "had_think": parsed["had_think"],
        "think": parsed["think"],
        "final": parsed["final"],
        "json_parseable": parsed["json_parseable"],
        "json_error": parsed["error"],
        "schema_valid": schema_valid,
        "schema_errors": errors,
        "semantic_l1": False,
        "semantic_l1_checks": {},
        "original_sim_verify": False,
        "original_sim_verdict": None,
        "original_sim_error": None,
        "executed_l2": _not_measured("real MCP was not provided"),
    }
    if not schema_valid:
        result["original_sim_error"] = "not run: schema_valid=false"
        return result

    value = parsed["value"]
    gates: dict[str, Any] = {}
    if role == "r9_contract":
        gates["contract_ids"] = contract_ids_gate(value, input_text)
    elif role == "r4_findings":
        gates["quote_at_declared_line"] = finding_quotes_gate(task, value, fixture_root)
    result["semantic_l1_checks"] = gates

    # Use the exact same final text for the original verifier.  In particular,
    # raw reasoning cannot become a prediction through sim.parse_json_pred.
    try:
        verdict = ORIGINAL_SIM.verify(task, parsed["final"], grammar, None)
        result["original_sim_verdict"] = verdict
        result["original_sim_verify"] = bool(verdict.get("ok"))
    except Exception as exc:  # verifier/harness failures are fail-closed evidence
        result["original_sim_error"] = f"{type(exc).__name__}: {exc}"
        return result

    gates_ok = all(gate.get("ok") is True for gate in gates.values())
    result["semantic_l1"] = result["original_sim_verify"] and gates_ok

    if mcp is None:
        return result
    if role != "r2_call":
        result["executed_l2"] = _not_measured(f"original sim has no executed-L2 protocol for {role}")
    elif not task.get("exec"):
        result["executed_l2"] = _not_measured("task has no executable L2 expectation")
    elif not result["semantic_l1"]:
        result["executed_l2"] = _not_measured("semantic L1 failed; MCP execution was not attempted")
    else:
        try:
            executed = ORIGINAL_SIM.verify(task, parsed["final"], grammar, mcp)
            attempted = executed.get("level") == "L2"
            if attempted:
                passed = bool(executed.get("ok"))
                result["executed_l2"] = {
                    "status": "PASS" if passed else "FAIL", "passed": passed,
                    "attempted": True, "reason": None, "verdict": executed,
                }
            else:
                result["executed_l2"] = _not_measured("original verifier did not enter its L2 branch")
        except Exception as exc:
            result["executed_l2"] = {
                "status": "FAIL", "passed": False, "attempted": True,
                "reason": f"{type(exc).__name__}: {exc}",
            }
    return result


# Short, explicit alias for runners and external negative-control tests.
evaluate = evaluate_response
