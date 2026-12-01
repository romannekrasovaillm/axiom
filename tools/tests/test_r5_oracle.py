"""Тесты оракула R5 ``tools/r5_oracle.py`` (контракт ``axiom/r5-oracle/v1``).

Проверяется контракт миссии волны 4 §1: имена и поля публичного API,
семантика ID (точное написание, границы, ASCII-цифры), факты
``(ID, значение)`` с объявленным правилом ближайшего числа, покрытие ID и
фактов, выдумки с разрезом foreign/unknown, бюджет длины, вердикт со всеми
причинами и ``not_applicable``, selftest (≥ 8 мутантов), CLI и детерминизм.

Модуль тестов не требует pytest: все проверки — обычные функции ``test_*``,
которые исполняет и pytest, и раннер ``python3 tools/tests/test_r5_oracle.py``.
Сеть, GPU и модель не нужны.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import r5_oracle as oracle  # noqa: E402

ORACLE_PATH = TOOLS_DIR / "r5_oracle.py"

VERDICT_KEYS = {
    "passed",
    "reasons",
    "id_coverage",
    "facts_coverage",
    "invented_ids",
    "invented_facts",
    "length",
    "budget",
}


def _run_cli(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ORACLE_PATH), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        check=False,
    )


# --- Публичный API и константы ---------------------------------------------


def test_contract_constants() -> None:
    assert oracle.SCHEMA == "axiom/r5-oracle/v1"
    assert oracle.ID_PREFIXES == ("ADR", "C", "CL", "AD", "NFR", "CMP", "S")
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
        assert callable(getattr(oracle, name)), name


def test_coverage_keys_exact() -> None:
    assert set(oracle.coverage("C-001", "C-001")) == {
        "source_ids",
        "covered_ids",
        "missing_ids",
        "coverage",
    }


def test_facts_coverage_keys_exact() -> None:
    assert set(oracle.facts_coverage("C-001: 24", "C-001: 24")) == {
        "source_facts",
        "covered_facts",
        "coverage",
    }


def test_invented_keys_exact() -> None:
    assert set(oracle.invented("C-001", "C-001")) == {
        "invented_ids",
        "foreign_ids",
        "unknown_ids",
        "invented_facts",
    }


def test_verdict_keys_exact() -> None:
    assert set(oracle.verdict("C-001: 24", "C-001: 24")) == VERDICT_KEYS


def test_selftest_keys_exact() -> None:
    result = oracle.selftest()
    assert set(result) == {"cases", "passed"}
    for case in result["cases"]:
        assert set(case) == {"name", "expected", "got"}


# --- key_ids ----------------------------------------------------------------


def test_key_ids_unique_in_first_appearance_order() -> None:
    assert oracle.key_ids("C-002 ADR-001 C-002 NFR-3") == [
        "C-002",
        "ADR-001",
        "NFR-3",
    ]


def test_key_ids_exact_spelling_not_normalized() -> None:
    assert oracle.key_ids("C-1") == ["C-1"]
    assert oracle.key_ids("C-001") == ["C-001"]
    assert oracle.key_ids("C-1 C-001") == ["C-1", "C-001"]


def test_key_ids_all_prefixes() -> None:
    text = "ADR-1 NFR-2 CMP-3 CL-4 C-5 AD-6 S-7"
    assert oracle.key_ids(text) == [
        "ADR-1",
        "NFR-2",
        "CMP-3",
        "CL-4",
        "C-5",
        "AD-6",
        "S-7",
    ]


def test_key_ids_bounded_by_non_letters_and_non_digits() -> None:
    assert oracle.key_ids("xC-001") == []
    assert oracle.key_ids("C-001x") == []
    assert oracle.key_ids("C-00123") == []
    assert oracle.key_ids("(C-001)") == ["C-001"]
    assert oracle.key_ids("_C-001_") == ["C-001"]
    assert oracle.key_ids("C-001-C-002") == ["C-001", "C-002"]


def test_key_ids_one_to_four_ascii_digits() -> None:
    assert oracle.key_ids("C-1 C-01 C-001 C-0001") == [
        "C-1",
        "C-01",
        "C-001",
        "C-0001",
    ]


def test_key_ids_unicode_homoglyphs_are_not_ids() -> None:
    # Кириллическая «С» (U+0421), fullwidth-цифры, арабо-индийская цифра.
    assert oracle.key_ids("С-013") == []
    assert oracle.key_ids("C-０１３") == []
    assert oracle.key_ids("C-0١٣") == []


def test_key_ids_cyrillic_letter_boundary_rejects_id() -> None:
    assert oracle.key_ids("хC-001") == []
    assert oracle.key_ids("C-001х") == []


# --- facts ------------------------------------------------------------------


def test_facts_line_numbers_and_shape() -> None:
    text = "\n" * 11 + "C-013: 24"
    assert oracle.facts(text) == [{"id": "C-013", "value": "24", "line": 12}]


def test_facts_nearest_number_wins() -> None:
    assert oracle.facts("C-013: 24 из 31 (77,4 %)") == [
        {"id": "C-013", "value": "24", "line": 1}
    ]


def test_facts_tie_prefers_number_on_the_right() -> None:
    assert oracle.facts("C-001: 24, C-002: 31") == [
        {"id": "C-001", "value": "24", "line": 1},
        {"id": "C-002", "value": "31", "line": 1},
    ]


def test_facts_number_before_id_is_paired() -> None:
    assert oracle.facts("24 — C-001") == [
        {"id": "C-001", "value": "24", "line": 1}
    ]


def test_facts_do_not_pair_across_lines() -> None:
    assert oracle.facts("C-001\n24") == []


def test_facts_id_digits_are_not_values() -> None:
    assert oracle.facts("C-013") == []
    assert oracle.facts("ADR-080: 3") == [
        {"id": "ADR-080", "value": "3", "line": 1}
    ]


def test_facts_words_with_digits_are_not_values() -> None:
    assert oracle.facts("C-001 версия r5, шаг v1, 3K") == []


def test_facts_value_normalization() -> None:
    assert oracle.facts("C-001: 1 200,5 %\nC-002: −24\nC-003: 90%") == [
        {"id": "C-001", "value": "1200.5%", "line": 1},
        {"id": "C-002", "value": "-24", "line": 2},
        {"id": "C-003", "value": "90%", "line": 3},
    ]


def test_facts_duplicate_pairs_collapse_to_first() -> None:
    assert oracle.facts("C-001: 24\nC-001: 24") == [
        {"id": "C-001", "value": "24", "line": 1}
    ]


def test_facts_same_id_different_values_on_one_line() -> None:
    assert oracle.facts("C-001: 24; C-001: 31") == [
        {"id": "C-001", "value": "24", "line": 1},
        {"id": "C-001", "value": "31", "line": 1},
    ]


def test_facts_empty_text() -> None:
    assert oracle.facts("") == []


# --- coverage ---------------------------------------------------------------


def test_coverage_ratio_and_lists() -> None:
    result = oracle.coverage("C-001 C-003", "C-001 C-002 C-003")
    assert result == {
        "source_ids": ["C-001", "C-002", "C-003"],
        "covered_ids": ["C-001", "C-003"],
        "missing_ids": ["C-002"],
        "coverage": 2 / 3,
    }


def test_coverage_source_without_ids_is_none() -> None:
    assert oracle.coverage("C-001", "no ids 24") == {
        "source_ids": [],
        "covered_ids": [],
        "missing_ids": [],
        "coverage": None,
    }


def test_coverage_duplicate_ids_counted_once() -> None:
    result = oracle.coverage("C-001 C-001 C-001", "C-001")
    assert result["coverage"] == 1.0


def test_coverage_exact_spelling_mismatch() -> None:
    result = oracle.coverage("C-001", "C-1")
    assert result["coverage"] == 0.0
    assert result["missing_ids"] == ["C-1"]


# --- facts_coverage ---------------------------------------------------------


def test_facts_coverage_ratio_and_lists() -> None:
    result = oracle.facts_coverage(
        "C-001: 24\nC-002: 31", "C-001: 24\nC-002: 31\nC-003: 90%"
    )
    assert result["coverage"] == 2 / 3
    assert [fact["id"] for fact in result["covered_facts"]] == ["C-001", "C-002"]
    assert len(result["source_facts"]) == 3


def test_facts_coverage_normalized_values_match() -> None:
    result = oracle.facts_coverage("C-001: 1200.5%", "C-001: 1 200,5 %")
    assert result["coverage"] == 1.0


def test_facts_coverage_zero_source_facts_is_one() -> None:
    result = oracle.facts_coverage("C-001", "C-001 (без числа)")
    assert result["source_facts"] == []
    assert result["coverage"] == 1.0


def test_facts_coverage_missing_value_counts_as_miss() -> None:
    result = oracle.facts_coverage("C-001: 25", "C-001: 24")
    assert result["coverage"] == 0.0


# --- invented ---------------------------------------------------------------


def test_invented_facts_listed() -> None:
    result = oracle.invented("C-001: 24\nC-001: 25", "C-001: 24")
    assert result["invented_ids"] == []
    assert result["invented_facts"] == [
        {"id": "C-001", "value": "25", "line": 2}
    ]


def test_invented_foreign_id_exists_in_repository() -> None:
    result = oracle.invented("C-013", "")
    assert result["invented_ids"] == ["C-013"]
    assert result["foreign_ids"] == ["C-013"]
    assert result["unknown_ids"] == []


def test_invented_unknown_id_absent_from_repository() -> None:
    result = oracle.invented("ADR-9999", "")
    assert result["invented_ids"] == ["ADR-9999"]
    assert result["foreign_ids"] == []
    assert result["unknown_ids"] == ["ADR-9999"]


def test_invented_clean_summary_is_empty() -> None:
    assert oracle.invented("C-001: 24", "C-001: 24") == {
        "invented_ids": [],
        "foreign_ids": [],
        "unknown_ids": [],
        "invented_facts": [],
    }


# --- length_budget ----------------------------------------------------------


def test_length_budget_clamps_and_share() -> None:
    assert oracle.length_budget("") == 400
    assert oracle.length_budget("x" * 100) == 400
    assert oracle.length_budget("x" * 1000) == 400
    assert oracle.length_budget("x" * 2000) == 600
    assert oracle.length_budget("x" * 3000) == 900
    assert oracle.length_budget("x" * 4000) == 1200
    assert oracle.length_budget("x" * 10000) == 1200


def test_length_budget_matches_contract_formula() -> None:
    for size in (0, 5, 100, 1333, 1334, 1335, 1336, 2000, 2001, 3000, 3999, 4000):
        expected = max(400, min(1200, round(0.3 * size)))
        assert oracle.length_budget("x" * size) == expected, size


# --- verdict ----------------------------------------------------------------


def test_verdict_pass_clean_summary() -> None:
    result = oracle.verdict(
        "C-001: 24\nC-002: 31\n", "C-001: 24\nC-002: 31\n"
    )
    assert result["passed"] is True
    assert result["reasons"] == []
    assert result["id_coverage"] == 1.0
    assert result["facts_coverage"] == 1.0
    assert result["invented_ids"] == []
    assert result["invented_facts"] == []


def test_verdict_thresholds_are_inclusive() -> None:
    ids = [f"C-{index:03d}" for index in range(1, 11)]
    source = "\n".join(
        f"{ident}: {10 + index}" if index < 5 else ident
        for index, ident in enumerate(ids)
    )
    summary_lines = []
    for index, ident in enumerate(ids[:9]):
        summary_lines.append(f"{ident}: {10 + index}" if index < 4 else ident)
    result = oracle.verdict("\n".join(summary_lines), source)
    assert result["id_coverage"] == 0.9
    assert result["facts_coverage"] == 0.8
    assert result["invented_ids"] == []
    assert result["invented_facts"] == []
    assert result["passed"] is True


def test_verdict_reasons_list_all_violations() -> None:
    source = "C-001: 24\nC-002: 31\nC-003: 90%\nADR-001\n"
    summary = "C-999: 99\nC-001: 25\n" + ("padding " * 70)
    result = oracle.verdict(summary, source)
    assert result["passed"] is False
    assert result["reasons"] == [
        "id_coverage",
        "facts_coverage",
        "invented_ids",
        "invented_facts",
        "length",
    ]


def test_verdict_source_without_ids_is_not_applicable() -> None:
    result = oracle.verdict("Порог утверждён.", "Порог 24 и 31 утверждён.")
    assert result["id_coverage"] is None
    assert result["passed"] is False
    assert result["reasons"] == ["not_applicable"]
    assert result["facts_coverage"] == 1.0


def test_verdict_length_boundary_is_inclusive() -> None:
    source = "C-001: 24"
    summary_pass = "C-001: 24" + " " * (400 - len("C-001: 24"))
    result = oracle.verdict(summary_pass, source)
    assert result["budget"] == 400
    assert result["length"] == 400
    assert result["passed"] is True
    result_over = oracle.verdict(summary_pass + " ", source)
    assert result_over["passed"] is False
    assert result_over["reasons"] == ["length"]


def test_verdict_zero_tolerance_for_one_invented_id() -> None:
    result = oracle.verdict("C-001: 24 C-999", "C-001: 24")
    assert result["passed"] is False
    assert "invented_ids" in result["reasons"]


def test_verdict_field_types() -> None:
    result = oracle.verdict("C-001: 24", "C-001: 24")
    assert isinstance(result["passed"], bool)
    assert isinstance(result["reasons"], list)
    assert isinstance(result["id_coverage"], float)
    assert isinstance(result["facts_coverage"], float)
    assert isinstance(result["invented_ids"], list)
    assert isinstance(result["invented_facts"], list)
    assert isinstance(result["length"], int)
    assert isinstance(result["budget"], int)


def test_verdict_is_deterministic() -> None:
    source = "C-001: 24\nC-002: 31\n"
    summary = "C-001: 24\n"
    first = json.dumps(oracle.verdict(summary, source), ensure_ascii=False)
    second = json.dumps(oracle.verdict(summary, source), ensure_ascii=False)
    assert first == second


# --- Объявленные ограничения литерального контракта -------------------------


def test_id_inside_url_is_still_an_id_under_literal_contract() -> None:
    # Объявленное ограничение §1: контекстной политики URL нет.
    assert oracle.key_ids("см. https://example.invalid/C-9999") == ["C-9999"]


def test_comment_wrapped_summary_counts_under_literal_contract() -> None:
    # Объявленное ограничение §1: контекстной политики комментариев нет.
    assert oracle.verdict("<!-- C-001: 24 -->", "C-001: 24")["passed"] is True


# --- selftest ---------------------------------------------------------------


def test_selftest_passes_and_has_at_least_eight_cases() -> None:
    result = oracle.selftest()
    assert result["passed"] is True
    assert len(result["cases"]) >= 8
    names = [case["name"] for case in result["cases"]]
    assert len(set(names)) == len(names)
    for case in result["cases"]:
        assert case["expected"] == case["got"], case["name"]


def test_selftest_covers_six_required_mutants() -> None:
    outcomes = [case["got"] for case in oracle.selftest()["cases"]]
    assert "pass" in outcomes
    assert any("invented_ids" in outcome for outcome in outcomes)
    assert any("id_coverage" in outcome for outcome in outcomes)
    assert any("facts_coverage" in outcome for outcome in outcomes)
    assert any("invented_facts" in outcome for outcome in outcomes)
    assert "not_applicable" in outcomes


def test_selftest_covers_length_mutant() -> None:
    outcomes = [case["got"] for case in oracle.selftest()["cases"]]
    assert any("length" in outcome for outcome in outcomes)


def test_selftest_is_deterministic() -> None:
    first = json.dumps(oracle.selftest(), ensure_ascii=False)
    second = json.dumps(oracle.selftest(), ensure_ascii=False)
    assert first == second


# --- CLI --------------------------------------------------------------------


def test_cli_selftest_exit_zero_and_json() -> None:
    completed = _run_cli("--selftest")
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == oracle.selftest()


def test_cli_json_matches_function_and_exit_codes() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        source = directory / "source.md"
        summary = directory / "summary.md"
        source.write_text("C-001: 24\n", encoding="utf-8")
        summary.write_text("C-001: 24\n", encoding="utf-8")
        completed = _run_cli(
            "--source", str(source), "--summary", str(summary), "--json"
        )
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout) == oracle.verdict(
            "C-001: 24\n", "C-001: 24\n"
        )

        summary.write_text("C-999\n", encoding="utf-8")
        completed = _run_cli(
            "--source", str(source), "--summary", str(summary), "--json"
        )
        assert completed.returncode == 1, completed.stderr
        assert json.loads(completed.stdout)["passed"] is False


def test_cli_input_errors_exit_two() -> None:
    completed = _run_cli(
        "--source", "/nonexistent/source.md",
        "--summary", "/nonexistent/summary.md",
        "--json",
    )
    assert completed.returncode == 2
    assert "ошибка входа" in completed.stderr
    assert _run_cli().returncode == 2


def test_cli_output_is_deterministic() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        source = directory / "source.md"
        summary = directory / "summary.md"
        source.write_text("C-001: 24\nC-002: 31\n", encoding="utf-8")
        summary.write_text("C-001: 24\n", encoding="utf-8")
        args = ("--source", str(source), "--summary", str(summary), "--json")
        first = _run_cli(*args)
        second = _run_cli(*args)
        assert first.returncode == second.returncode == 1
        assert first.stdout == second.stdout


# --- Зависимости и окружение ------------------------------------------------


def test_module_imports_only_stdlib() -> None:
    pattern = re.compile(r"^(?:import|from)\s+([A-Za-z_][\w.]*)", re.MULTILINE)
    modules = {
        match.group(1).split(".")[0]
        for match in pattern.finditer(ORACLE_PATH.read_text(encoding="utf-8"))
    }
    allowed = {
        "__future__",
        "argparse",
        "functools",
        "json",
        "pathlib",
        "re",
        "sys",
        "typing",
    }
    assert modules <= allowed, modules - allowed


def test_module_imports_in_isolated_interpreter() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(TOOLS_DIR)!r}); "
        "import r5_oracle; print(r5_oracle.SCHEMA)"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == oracle.SCHEMA


def test_foreign_split_does_not_depend_on_cwd() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(TOOLS_DIR)!r}); "
        "import r5_oracle; "
        "print(r5_oracle.invented('C-013', '')['foreign_ids'])"
    )
    with tempfile.TemporaryDirectory() as temporary:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=temporary,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr
    assert ast.literal_eval(completed.stdout.strip()) == ["C-013"]


# --- Stdlib-раннер (pytest его не собирает) ---------------------------------


def _run_all_tests() -> int:
    tests = sorted(
        (name, value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
    failures: list[tuple[str, BaseException]] = []
    for name, test in tests:
        try:
            test()
        except BaseException as exc:  # noqa: BLE001
            failures.append((name, exc))
            print(f"FAIL {name}: {exc!r}", file=sys.stderr)
        else:
            print(f"PASS {name}")
    passed = len(tests) - len(failures)
    print(f"{passed}/{len(tests)} passed, {len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(_run_all_tests())
