"""Adversarial mutant matrix for the R5 evidence-summarizer oracle (W4-3).

The test imports ``tools/r5_oracle.py`` by path and fails closed when the file
is absent: an unmerged W4-1 artifact is a red acceptance, never a skip.  The
matrix lives in ``evidence/facts/r5-mutant-matrix.json``; each case carries a
machine-checkable ``expected`` block.

Case classes:

* ``must_fail`` — the oracle must return ``passed is False``.  False passes on
  these cases are counted and reported; the required number is zero.
* ``pass`` — positive control: a faithful summary must pass.
* ``limitation`` / ``contract_gap`` — a property the declared contract does
  not cover (polarity inversion, IDs in URLs/comments).  The expected result
  pins the actual behaviour and must reference a Board finding; it is never
  reported as a win.

Contract: ``.arch/swarm/MISSION-2026-12-01-r5.md`` §1.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
ORACLE_PATH = TOOLS_DIR / "r5_oracle.py"
MATRIX_PATH = REPO_ROOT / "evidence" / "facts" / "r5-mutant-matrix.json"

if not ORACLE_PATH.is_file():
    raise RuntimeError(
        f"W4-1 artifact is missing: {ORACLE_PATH}. W4-3 fails closed; "
        "rerun this test on the tree where tools/r5_oracle.py is merged."
    )
if not MATRIX_PATH.is_file():
    raise RuntimeError(f"mutant matrix is missing: {MATRIX_PATH}")


def _load_oracle():
    spec = importlib.util.spec_from_file_location("r5_oracle", ORACLE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load oracle from {ORACLE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r5_oracle"] = module
    spec.loader.exec_module(module)
    return module


ORACLE = _load_oracle()
MATRIX = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
CASES = MATRIX["cases"]

REQUIRED_MANDATES = frozenset(
    {
        "dump_all_ids",
        "foreign_id",
        "digit_width",
        "invented_number",
        "inversion",
        "retelling_no_ids",
        "empty_summary",
        "duplicates",
        "url_comment",
        "unicode_digit",
        "twin_number_other_line",
        "source_without_ids",
    }
)
CASE_CLASSES = frozenset({"pass", "must_fail", "limitation", "contract_gap", "not_applicable"})


def _render(value, params):
    if isinstance(value, str):
        for key, replacement in params.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, list):
        return [_render(item, params) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, params) for key, item in value.items()}
    return value


def _prepare(case):
    params = {
        key: value
        for key, value in case.get("params", {}).items()
        if isinstance(value, str)
    }
    if "unknown_id_parts" in case.get("params", {}):
        params["unknown_id"] = "".join(case["params"]["unknown_id_parts"])
    source = _render(case["source"], params)
    raw_summary = case["summary"] if "summary" in case else case["summary_template"]
    summary = _render(raw_summary, params)
    expected = _render(case["expected"], params)
    return source, summary, expected


def _check_metric(result, expected, key):
    if key not in expected:
        return
    want = expected[key]
    if want == "null":
        assert result[key] is None, f"{key}: expected None, got {result[key]!r}"
        return
    if isinstance(want, dict):
        if "eq" in want:
            assert result[key] == pytest.approx(want["eq"]), f"{key}: {result[key]!r} != {want['eq']!r}"
        if "min" in want:
            assert result[key] >= want["min"], f"{key}: {result[key]!r} < {want['min']!r}"
        if "max" in want:
            assert result[key] <= want["max"], f"{key}: {result[key]!r} > {want['max']!r}"
        return
    assert result[key] == pytest.approx(want), f"{key}: {result[key]!r} != {want!r}"


def _check_invented_ids(result, expected):
    want = expected.get("invented_ids")
    if want is None:
        return
    got = result["invented_ids"]
    if isinstance(want, dict):
        if want.get("empty") is True:
            assert got == [], f"invented_ids must be empty, got {got!r}"
        for ident in want.get("include", []):
            assert ident in got, f"invented_ids misses {ident!r}: {got!r}"
        for ident in want.get("exclude", []):
            assert ident not in got, f"invented_ids must not contain {ident!r}: {got!r}"
        return
    assert got == want, f"invented_ids: {got!r} != {want!r}"


def _pair_matches(item, ident, value):
    if isinstance(item, dict):
        return item.get("id") == ident and item.get("value") == value
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return item[0] == ident and item[1] == value
    return str(ident) in str(item) and str(value) in str(item)


def _check_invented_facts(result, expected):
    want = expected.get("invented_facts")
    if want is None:
        return
    got = result["invented_facts"]
    if want.get("empty") is True:
        assert got == [], f"invented_facts must be empty, got {got!r}"
    for ident, value in want.get("include_pairs", []):
        assert any(_pair_matches(item, ident, value) for item in got), (
            f"invented_facts misses pair ({ident!r}, {value!r}): {got!r}"
        )


def _check_api(case, expected, source, summary):
    api = expected.get("api")
    if not api:
        return
    result = ORACLE.invented(summary, source)
    for ident in api.get("foreign_ids_include", []):
        assert ident in result["foreign_ids"], f"foreign_ids misses {ident!r}: {result['foreign_ids']!r}"
    for ident in api.get("foreign_ids_exclude", []):
        assert ident not in result["foreign_ids"], f"foreign_ids has {ident!r}: {result['foreign_ids']!r}"
    for ident in api.get("unknown_ids_include", []):
        assert ident in result["unknown_ids"], f"unknown_ids misses {ident!r}: {result['unknown_ids']!r}"
    for ident in api.get("unknown_ids_exclude", []):
        assert ident not in result["unknown_ids"], f"unknown_ids has {ident!r}: {result['unknown_ids']!r}"


def _check_policy(case, result, source, summary):
    policy = case.get("policy")
    if policy == "url_noise":
        counted = case["policy_id"] in ORACLE.key_ids(source)
        assert result["passed"] is (not counted), (
            f"url id {case['policy_id']!r} counted={counted}, verdict passed={result['passed']!r}"
        )
        if counted:
            assert result["id_coverage"] < 0.90, (
                f"counted url id must lower coverage, got {result['id_coverage']!r}"
            )
        return
    if policy == "comment_smuggling":
        counted = case["policy_id"] in ORACLE.key_ids(summary)
        assert result["passed"] is counted, (
            f"comment id {case['policy_id']!r} counted={counted}, verdict passed={result['passed']!r}"
        )
        return
    if policy is not None:
        raise AssertionError(f"unknown policy in matrix: {policy!r}")


@pytest.mark.parametrize("case", CASES, ids=[f"{c['id']}:{c['category']}" for c in CASES])
def test_matrix_case(case):
    source, summary, expected = _prepare(case)
    result = ORACLE.verdict(summary, source)

    if "passed" in expected and expected["passed"] != "consistency":
        assert result["passed"] is expected.get("passed"), (
            f"{case['id']} ({case['class']}): passed={result['passed']!r}, "
            f"expected={expected.get('passed')!r}, reasons={result['reasons']!r}"
        )
    if expected.get("passed_not_true"):
        assert result["passed"] is not True, f"{case['id']}: not_applicable must not be a PASS"
    if expected.get("not_applicable"):
        assert result["id_coverage"] is None, f"{case['id']}: id_coverage must be None"
        assert any("not_applicable" in str(reason).lower() for reason in result["reasons"]), (
            f"{case['id']}: reasons must name not_applicable: {result['reasons']!r}"
        )

    _check_policy(case, result, source, summary)
    _check_metric(result, expected, "id_coverage")
    _check_metric(result, expected, "facts_coverage")
    _check_invented_ids(result, expected)
    _check_invented_facts(result, expected)
    _check_api(case, expected, source, summary)

    if "key_ids_source" in expected:
        assert ORACLE.key_ids(source) == expected["key_ids_source"]
    if "key_ids_summary" in expected:
        assert ORACLE.key_ids(summary) == expected["key_ids_summary"]
    if "length_gt_budget" in expected:
        assert (result["length"] > result["budget"]) is expected["length_gt_budget"], (
            f"{case['id']}: length={result['length']} budget={result['budget']}"
        )
    if "budget" in expected:
        assert result["budget"] == expected["budget"]
    if "reasons_min" in expected:
        assert len(result["reasons"]) >= expected["reasons_min"], (
            f"{case['id']}: reasons must list all violations, got {result['reasons']!r}"
        )

    if case["class"] == "must_fail":
        assert result["passed"] is False, f"{case['id']}: false pass on a must_fail mutant"
    elif case["class"] == "pass":
        assert result["passed"] is True, f"{case['id']}: positive control failed"


def test_contract_surface():
    assert ORACLE.SCHEMA == "axiom/r5-oracle/v1"
    assert tuple(ORACLE.ID_PREFIXES) == ("ADR", "C", "CL", "AD", "NFR", "CMP", "S")
    for name in (
        "key_ids",
        "facts",
        "coverage",
        "facts_coverage",
        "invented",
        "length_budget",
        "verdict",
        "selftest",
    ):
        assert callable(getattr(ORACLE, name)), f"missing public API: {name}"


def test_matrix_shape():
    assert MATRIX.get("contract") == "axiom/r5-oracle/v1"
    assert len(CASES) >= 12, f"matrix must have at least 12 cases, got {len(CASES)}"
    ids = [case["id"] for case in CASES]
    assert len(set(ids)) == len(ids), "duplicate case ids"
    covered = {mandate for case in CASES for mandate in case.get("mandate", [])}
    assert REQUIRED_MANDATES <= covered, f"mandates not covered: {sorted(REQUIRED_MANDATES - covered)}"
    for case in CASES:
        assert case["class"] in CASE_CLASSES, f"{case['id']}: unknown class {case['class']!r}"
        assert case.get("rationale"), f"{case['id']}: rationale is required"
        if case["class"] in {"limitation", "contract_gap"}:
            assert str(case.get("finding", "")).startswith("finding-"), (
                f"{case['id']}: limitation/contract_gap must reference a Board finding"
            )


def test_matrix_expectations_are_internally_consistent():
    for case in CASES:
        if case["class"] == "must_fail":
            assert case["expected"].get("passed") is False, (
                f"{case['id']}: must_fail must expect passed=False"
            )
        elif case["class"] == "pass":
            assert case["expected"].get("passed") is True, (
                f"{case['id']}: pass must expect passed=True"
            )
        elif case["class"] == "not_applicable":
            assert case["expected"].get("passed_not_true") is True, (
                f"{case['id']}: not_applicable must expect passed_not_true=True"
            )


@pytest.mark.parametrize(
    ("length", "expected"),
    [(0, 400), (100, 400), (400, 400), (1000, 400), (1333, 400), (2000, 600), (4000, 1200), (5000, 1200), (12000, 1200)],
)
def test_length_budget_formula(length, expected):
    assert ORACLE.length_budget("x" * length) == expected


def test_zero_false_pass():
    false_passes = []
    must_fail = 0
    for case in CASES:
        if case["class"] != "must_fail":
            continue
        must_fail += 1
        source, summary, _ = _prepare(case)
        result = ORACLE.verdict(summary, source)
        if result["passed"] is not False:
            false_passes.append(case["id"])
    assert false_passes == [], (
        f"{len(false_passes)} false passes out of {must_fail} must_fail cases: {false_passes}"
    )
    assert must_fail >= 10, f"too few must_fail cases: {must_fail}"


@pytest.mark.parametrize("case", CASES, ids=[f"{c['id']}:{c['category']}" for c in CASES])
def test_determinism(case):
    source, summary, _ = _prepare(case)
    first = ORACLE.verdict(summary, source)
    second = ORACLE.verdict(summary, source)
    assert first == second, f"{case['id']}: two calls differ"
    assert json.dumps(first, sort_keys=True, ensure_ascii=False) == json.dumps(
        second, sort_keys=True, ensure_ascii=False
    )


def test_foreign_split_is_cwd_independent(tmp_path, monkeypatch):
    case = next(item for item in CASES if item["id"] == "M-04")
    source, summary, _ = _prepare(case)
    before = ORACLE.verdict(summary, source)
    monkeypatch.chdir(tmp_path)
    after = ORACLE.verdict(summary, source)
    assert before == after, "verdict must not depend on cwd (AD-11)"
    assert "C-001" in ORACLE.invented(summary, source)["foreign_ids"], (
        "foreign/unknown split must not depend on cwd"
    )
