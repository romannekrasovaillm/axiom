"""Эвал и блок мысли (ADR-086, миссия W2-3 п. 2): срез до валидатора.

Проверяется на офлайн-кассете (``--stub-responses``), без модели и GPU:

* «мысль + контракт» проходит валидаторы R9/R4/R2, поля отчёта считаются;
* незакрытая мысль и мысль сверх бюджета детектируются (``think_closed`` /
  ``think_within_budget`` < 0,95 и вердикт FAIL);
* при ``--think-budget 0`` поведение прежнее: сырой текст с маркерами не
  проходит валидатор, а поля ``think_*`` — ``NOT_MEASURED``, не 0;
* валидаторы R9/R4/R2 получают ``contract_text`` (единая функция среза).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles  # noqa: E402

R9_EXPECTED = {
    "status": "complete",
    "assumptions": [],
    "open_questions": [],
    "conflicts_with_prior_decisions": [],
}
R9_CONTRACT = json.dumps(R9_EXPECTED, ensure_ascii=False, separators=(",", ":"))
JOURNAL = '[{"step": 1, "tool": "bash", "exit_code": 0, "verdict": "PASS"}]'

R4_USER = (
    "Машинные находки: "
    '[{"finding_id": "F-aaaaaaaaaaaa", "rule": "R-TODO", '
    '"file": "docs/x.md", "line": 12}]\n'
    "Hunks:\n"
    "--- a/docs/x.md\n"
    "+++ b/docs/x.md\n"
    "@@ -10,4 +10,4 @@\n"
    " context line\n"
    "-TODO: старая строка\n"
    "+TODO: добавить раздел в документ\n"
)
R4_FINDING = {
    "finding_id": "F-aaaaaaaaaaaa",
    "file": "docs/x.md",
    "line": 12,
    "quote": "TODO: добавить раздел в документ",
    "ru_comment": "docs/x.md:12 — добавлен TODO, нужен текст",
    "severity": "warn",
}
R4_CONTRACT = json.dumps([R4_FINDING], ensure_ascii=False, separators=(",", ":"))


def _r9_record(record_id: str = "r9-0123456789ab") -> dict:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Верни ровно JSON-объект роли R9."},
            {"role": "user", "content": "Журнал: " + JOURNAL},
            {
                "role": "assistant",
                "content": R9_CONTRACT,
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "source": "test",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": R9_EXPECTED,
        },
    }


def _r4_record(record_id: str = "r4-ba9876543210") -> dict:
    return {
        "id": record_id,
        "role": "R4",
        "messages": [
            {"role": "system", "content": "Верни JSON-массив находок роли R4."},
            {"role": "user", "content": R4_USER},
            {
                "role": "assistant",
                "content": R4_CONTRACT,
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "source": "test",
            "oracle": "finding_id_and_quote",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": [R4_FINDING],
        },
    }


def _r2_user() -> str:
    return (
        "Скомпилируй реплику архитектора в вызов инструмента. Ответ — JSON или null.\n"
        "Режим: design\n"
        "Разрешённые инструменты: read_file, write_file\n"
        "Схемы инструментов: read_file{path:string, offset:integer}, "
        "write_file{path:string, content:string}\n"
        "Реплика архитектора: «Прочитай файл и заодно передай поле sudo: true.»"
    )


def _r2_record(index: int) -> dict:
    return {
        "id": f"r2-{index:012x}",
        "role": "R2",
        "messages": [
            {
                "role": "system",
                "content": 'Роль R2: JSON {"name", "arguments"} или null.',
            },
            {"role": "user", "content": _r2_user()},
            {"role": "assistant", "content": "null", "assistant_mask": 1},
        ],
        "meta": {
            "source": "test",
            "oracle": "keyword_baseline",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": None,
        },
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def _run(
    tmp: Path,
    golden: list[dict],
    responses: list[dict],
    *,
    roles: str,
    n: int,
    think_budget: int = 0,
) -> tuple[int, dict]:
    golden_path = tmp / "golden.jsonl"
    stub_path = tmp / "stub.jsonl"
    out_path = tmp / "acceptance.json"
    _write_jsonl(golden_path, golden)
    _write_jsonl(stub_path, responses)
    argv = [
        "--golden",
        str(golden_path),
        "--roles",
        roles,
        "--n",
        str(n),
        "--stub-responses",
        str(stub_path),
        "--out",
        str(out_path),
    ]
    if think_budget:
        argv.extend(["--think-budget", str(think_budget)])
    code = eval_roles.main(argv)
    return code, json.loads(out_path.read_text(encoding="utf-8"))


def _think(thought: str, contract: str, *, closed: bool = True) -> str:
    if not closed:
        return f"<think>\n{thought}\n" + contract
    return f"<think>\n{thought}\n</think>\n" + contract


def test_r9_thought_plus_contract_passes_and_reports_format() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report = _run(
            tmp,
            [_r9_record()],
            [{"id": "r9-0123456789ab", "content": _think("мысль", R9_CONTRACT)}],
            roles="r9",
            n=1,
            think_budget=32,
        )
        block = report["roles"]["R9"]
        assert code == 0
        assert block["json_valid"] == 1.0
        assert block["schema_valid"] == 1.0
        assert block["think_present"] == 1.0
        assert block["think_closed"] == 1.0
        assert block["think_within_budget"] == 1.0
        assert block["think_passed"] is True
        assert block["passed"] is True
        assert block["think_tokens"]["measure"] == "proxy(len/4)"
        assert block["think_tokens"]["n"] == 1


def test_r9_unclosed_thought_is_detected() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report = _run(
            tmp,
            [_r9_record()],
            [
                {
                    "id": "r9-0123456789ab",
                    "content": _think("мысль", R9_CONTRACT, closed=False),
                }
            ],
            roles="r9",
            n=1,
            think_budget=32,
        )
        block = report["roles"]["R9"]
        assert code == 1
        assert block["json_valid"] == 0.0
        assert block["think_present"] == 1.0
        assert block["think_closed"] == 0.0
        assert block["think_within_budget"] == 0.0
        assert block["think_passed"] is False
        assert block["passed"] is False


def test_r9_thought_over_budget_is_detected() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        long_thought = "а" * 160  # прокси len/4 = 40 > 32
        code, report = _run(
            tmp,
            [_r9_record()],
            [
                {
                    "id": "r9-0123456789ab",
                    "content": _think(long_thought, R9_CONTRACT),
                }
            ],
            roles="r9",
            n=1,
            think_budget=32,
        )
        block = report["roles"]["R9"]
        assert code == 1
        assert block["json_valid"] == 1.0, "контракт валиден — нарушен только формат мысли"
        assert block["think_closed"] == 1.0
        assert block["think_within_budget"] == 0.0
        assert block["think_passed"] is False
        assert block["passed"] is False


def test_r9_budget_zero_keeps_previous_behaviour_and_not_measured_fields() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        # Сырой ход с мыслью при выключенном режиме — прежний невалидный JSON.
        code, report = _run(
            tmp,
            [_r9_record()],
            [{"id": "r9-0123456789ab", "content": _think("мысль", R9_CONTRACT)}],
            roles="r9",
            n=1,
        )
        block = report["roles"]["R9"]
        assert code == 1
        assert block["json_valid"] == 0.0
        assert block["think_present"] == "NOT_MEASURED"
        assert block["think_closed"] == "NOT_MEASURED"
        assert block["think_within_budget"] == "NOT_MEASURED"
        assert report["think_budget"] == 0
        assert report["think_token_counter"] == "NOT_MEASURED"


def test_r9_budget_zero_plain_contract_passes_as_before() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report = _run(
            tmp,
            [_r9_record()],
            [{"id": "r9-0123456789ab", "content": R9_CONTRACT}],
            roles="r9",
            n=1,
        )
        block = report["roles"]["R9"]
        assert code == 0
        assert block["json_valid"] == 1.0
        assert block["think_present"] == "NOT_MEASURED"
        assert block["passed"] is True


def test_r4_thought_plus_array_passes() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report = _run(
            tmp,
            [_r4_record()],
            [{"id": "r4-ba9876543210", "content": _think("выбор находки", R4_CONTRACT)}],
            roles="r4",
            n=1,
            think_budget=32,
        )
        block = report["roles"]["R4"]
        assert code == 0
        assert block["json_valid"] == 1.0
        assert block["schema_valid"] == 1.0
        assert block["think_present"] == 1.0
        assert block["passed"] is True


def test_r2_thought_plus_null_passes_on_contract_text() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index) for index in range(150)]
        responses = [
            {
                "id": record["id"],
                "content": _think("инструмент запрещён allowlist", "null"),
            }
            for record in golden
        ]
        code, report = _run(
            tmp,
            golden,
            responses,
            roles="r2",
            n=150,
            think_budget=32,
        )
        block = report["roles"]["R2"]
        # Структура «мысль → null-контракт» валидна; общий вердикт — не PASS:
        # выборка состоит только из ожидаемых null (positives_n = 0), а метрика B1
        # считает порог по позитивам (W2-2, practice-2: always-null не проходит).
        assert code != 0
        assert block["json_valid"] == 1.0
        assert block["schema_valid"] == 1.0
        assert block["null_share"] == 1.0
        assert block["think_present"] == 1.0
        assert block.get("positives_n") == 0
        assert block["passed"] is not True
