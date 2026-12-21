"""Article-inspired selection for the v7 elastic-depth cascade.

Selection never uses expected answers, ``original_sim_verify`` or ``semantic_l1``.
Only input-grounded checks (schema, contract-ID allowlist, quote-at-line), decode
hygiene (repetition/cap) and compute budget k are used.
"""
from __future__ import annotations

import json
import re
from typing import Any

LEVELS = ("json_parseable", "schema_valid", "semantic_l1")
DEPTHS = (1, 2, 4)


def repetition_loop(text: str) -> bool:
    """Cheap EOS/repetition regression: long periodic fragments or line loops."""
    if not isinstance(text, str) or not text.strip():
        return False
    compact = re.sub(r"\s+", " ", text)
    for size in (16, 24, 32, 48):
        for start in range(0, min(len(compact) - size * 4, 160), 4):
            fragment = compact[start:start + size]
            if len(fragment) == size and compact.count(fragment) >= 4:
                return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    counts: dict[str, int] = {}
    for line in lines:
        if len(line) >= 12:
            counts[line] = counts.get(line, 0) + 1
            if counts[line] >= 3:
                return True
    return False


def grounding_ok(verdict: dict[str, Any]) -> bool:
    checks = verdict.get("semantic_l1_checks") or {}
    return all(gate.get("ok") is True for gate in checks.values())


def non_null_route(verdict: dict[str, Any]) -> bool:
    if verdict.get("role") != "r2_call":
        return False
    final = verdict.get("final", "")
    try:
        value = json.loads(final)
    except Exception:
        return False
    return value is not None


def selection_score(verdict: dict[str, Any], raw: str, k: int) -> tuple:
    """Non-gold score. No expected answers or original_sim_verify fields."""
    json_ok = bool(verdict.get("json_parseable"))
    schema_ok = bool(verdict.get("schema_valid"))
    grounded = grounding_ok(verdict)
    clean = not repetition_loop(raw)
    non_null = non_null_route(verdict)
    # A real route is preferred to null at equal hygiene; otherwise null remains
    # a valid abstain. Lower k and fewer generated tokens break ties.
    return (
        int(json_ok),
        int(schema_ok),
        int(grounded),
        int(clean),       # clean output always beats repetitive output, even null
        int(non_null),    # then prefer an actual route over abstain
        -int(k),          # then cheaper depth
        -len(raw),
    )


def select_attempt(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    if not attempts:
        raise ValueError("empty attempts")
    return max(attempts, key=lambda a: selection_score(a["verdict"], a["raw"], a["k"]))


def stop_good(verdict: dict[str, Any], raw: str) -> bool:
    """Stop escalation when the output is structurally good and input-grounded."""
    if not verdict.get("json_parseable") or not verdict.get("schema_valid"):
        return False
    if repetition_loop(raw):
        return False
    if not grounding_ok(verdict):
        return False
    # For route, null is a low-information answer: try deeper depths first.
    if verdict.get("role") == "r2_call" and not non_null_route(verdict):
        return False
    return True


def evaluate_without_gold(verdict: dict[str, Any], raw: str, k: int) -> dict[str, Any]:
    return {
        "k": k,
        "score": selection_score(verdict, raw, k),
        "stop_good": stop_good(verdict, raw),
        "repetition_loop": repetition_loop(raw),
        "grounding_ok": grounding_ok(verdict),
        "non_null_route": non_null_route(verdict),
    }
