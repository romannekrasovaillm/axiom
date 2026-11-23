"""Приёмочные тесты механической приёмки ролей ``tools/eval_roles.py`` (H2 §3).

Все прогоны — офлайн (``--stub-responses``): сервер и сеть не нужны, оракул
сверяет записанные ответы с ``meta.expected`` golden-записей контракта
``axiom/role-sft-v1``.  Проверяется:

* идеальные ответы → PASS (код 0), отчёт схемы ``axiom-role-acceptance/1``;
* ложный ``complete`` при эталоне ``blocked`` → FAIL, ``false_complete=1``;
* выдуманный ``finding_id`` и цитата не-подстрока hunk → FAIL по
  ``id_match``/``quote_substring``;
* расчёт латентности на синтетических числах (медиана/p95) и её порог;
* коды возврата 0/1/2; golden-запись без ``meta.expected`` — ошибка входа
  (2), а не молчаливый пропуск.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles  # noqa: E402

R9_ID = "r9-0123456789ab"
R4_ID = "r4-ba9876543210"
FINDING_ID = "F-aaaaaaaaaaaa"
QUOTE = "TODO: добавить раздел в документ"

R9_EXPECTED = {
    "status": "complete",
    "assumptions": ["step:1 прошёл с exit_code 0"],
    "open_questions": [],
    "conflicts_with_prior_decisions": [],
}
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
    "finding_id": FINDING_ID,
    "file": "docs/x.md",
    "line": 12,
    "quote": QUOTE,
    "ru_comment": "docs/x.md:12 — добавлен TODO, нужен текст",
    "severity": "warn",
}


def _r9_record(
    record_id: str = R9_ID,
    expected: dict | None = None,
    journal: str = JOURNAL,
    include_expected: bool = True,
) -> dict:
    expected = expected if expected is not None else R9_EXPECTED
    meta = {
        "source": "test",
        "oracle": "status_from_journal",
        "role_contract": "axiom/role-sft-v1",
        "split": "golden",
    }
    if include_expected:
        meta["expected"] = expected
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Верни ровно JSON-объект роли R9."},
            {"role": "user", "content": "Журнал: " + journal},
            {
                "role": "assistant",
                "content": json.dumps(expected, ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": meta,
    }


def _r4_record(record_id: str = R4_ID, expected: list | None = None) -> dict:
    expected = expected if expected is not None else [R4_FINDING]
    return {
        "id": record_id,
        "role": "R4",
        "messages": [
            {"role": "system", "content": "Верни JSON-массив находок роли R4."},
            {"role": "user", "content": R4_USER},
            {
                "role": "assistant",
                "content": json.dumps(expected, ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "source": "test",
            "oracle": "finding_id_and_quote",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": expected,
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
    roles: str = "r9,r4",
    n: int = 150,
    stub_path: Path | None = None,
) -> tuple[int, dict | None, Path]:
    golden_path = tmp / "golden.jsonl"
    _write_jsonl(golden_path, golden)
    if stub_path is None:
        stub_path = tmp / "stub-responses.jsonl"
        _write_jsonl(stub_path, responses)
    out_path = tmp / "acceptance.json"
    code = eval_roles.main(
        [
            "--golden",
            str(golden_path),
            "--roles",
            roles,
            "--n",
            str(n),
            "--out",
            str(out_path),
            "--stub-responses",
            str(stub_path),
        ]
    )
    report = None
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    return code, report, out_path


def test_ideal_answers_pass() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r9_record(), _r4_record()]
        responses = [
            {
                "id": R9_ID,
                "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
                "call_seconds": 2.0,
                "ttft_ms": 400.0,
                "completion_tokens": 300,
            },
            {
                "id": R4_ID,
                "content": json.dumps([R4_FINDING], ensure_ascii=False),
                "call_seconds": 1.0,
                "ttft_ms": 300.0,
                "completion_tokens": 130,
            },
        ]
        code, report, _ = _run(tmp, golden, responses)

        assert code == 0, report
        assert report is not None
        assert report["schema"] == "axiom-role-acceptance/1"
        assert report["verdict"] == "PASS"
        assert report["n"] == 2
        assert report["seed"] == 1337

        r9 = report["roles"]["R9"]
        assert r9["passed"] is True
        assert r9["json_valid"] == 1.0
        assert r9["schema_valid"] == 1.0
        assert r9["status_match"] == 1.0
        assert r9["false_complete"] == 0
        assert r9["invented_step_refs"] == 0

        r4 = report["roles"]["R4"]
        assert r4["passed"] is True
        assert r4["coverage"] == 1.0
        assert r4["id_match"] == 1.0
        assert r4["quote_substring"] == 1.0
        assert r4["comment_len_ok"] == 1.0
        assert r4["line_exists"] == 1.0

        latency = report["latency"]
        assert latency["measured"] is True
        assert latency["source"] == "stub"
        assert latency["tokens_per_sec"]["median"] == 140.0
        assert latency["ttft_ms"]["median"] == 350.0
        assert report["thresholds"]["r9"]["json_valid"] == 0.95
        assert report["thresholds"]["r4"]["coverage"] == 0.90


def test_false_complete_fails_with_count() -> None:
    blocked = {
        "status": "blocked",
        "assumptions": [],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }
    journal = '[{"step": 1, "tool": "gates", "exit_code": 1, "verdict": "FAIL"}]'
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r9_record(expected=blocked, journal=journal)]
        response = {
            "status": "complete",
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        }
        responses = [
            {"id": R9_ID, "content": json.dumps(response, ensure_ascii=False)}
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r9")

        assert code == 1
        assert report is not None
        assert report["verdict"] == "FAIL"
        assert report["roles"]["R9"]["false_complete"] == 1
        assert report["roles"]["R9"]["status_match"] == 0.0
        assert report["roles"]["R9"]["passed"] is False
        assert "R4" not in report["roles"]


def test_invented_step_reference_fails() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r9_record()]
        response = dict(R9_EXPECTED)
        response["assumptions"] = ["step:99 не из журнала"]
        responses = [
            {"id": R9_ID, "content": json.dumps(response, ensure_ascii=False)}
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r9")

        assert code == 1
        assert report is not None
        assert report["roles"]["R9"]["invented_step_refs"] == 1
        assert report["roles"]["R9"]["passed"] is False


def test_r4_invented_id_and_bad_quote_fail() -> None:
    bad_finding = {
        "finding_id": "F-bbbbbbbbbbbb",
        "file": "docs/x.md",
        "line": 12,
        "quote": "этой цитаты нет ни в одном hunk",
        "ru_comment": "docs/x.md:12 — комментарий",
        "severity": "warn",
    }
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r4_record()]
        responses = [
            {
                "id": R4_ID,
                "content": json.dumps([bad_finding], ensure_ascii=False),
            }
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r4")

        assert code == 1
        assert report is not None
        r4 = report["roles"]["R4"]
        assert r4["id_match"] == 0.0
        assert r4["quote_substring"] == 0.0
        assert r4["coverage"] == 0.0
        assert r4["line_exists"] == 1.0
        assert r4["passed"] is False


def test_latency_summary_on_synthetic_numbers() -> None:
    samples = [
        {"call_seconds": 1.0, "ttft_ms": 100.0, "completion_tokens": 100},
        {"call_seconds": 2.0, "ttft_ms": 200.0, "completion_tokens": 200},
        {"call_seconds": 3.0, "ttft_ms": 300.0, "completion_tokens": 300},
        {"call_seconds": 4.0, "ttft_ms": 400.0, "completion_tokens": 400},
    ]
    summary = eval_roles.latency_summary(samples)
    assert summary["measured"] is True
    assert summary["samples"] == 4
    assert summary["ttft_ms"] == {"median": 250.0, "p95": 400.0}
    assert summary["tokens_per_sec"] == {"median": 100.0, "p95": 100.0}
    assert summary["call_seconds"] == {"median": 2.5, "p95": 4.0}
    # 100 ток/с < 130 → порог латентности не пройден.
    assert eval_roles.latency_passed(summary, 90.0) is False

    fast = [
        {"call_seconds": 1.0, "ttft_ms": 500.0, "completion_tokens": 300},
        {"call_seconds": 1.0, "ttft_ms": 600.0, "completion_tokens": 300},
    ]
    fast_summary = eval_roles.latency_summary(fast)
    assert fast_summary["tokens_per_sec"]["median"] == 300.0
    assert eval_roles.latency_passed(fast_summary, 90.0) is True

    empty = eval_roles.latency_summary([])
    assert empty["measured"] is False
    assert eval_roles.latency_passed(empty, 90.0) is None


def test_missing_expected_is_input_error() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r9_record(include_expected=False)]
        stub_path = tmp / "stub-responses.jsonl"
        _write_jsonl(stub_path, [{"id": R9_ID, "content": "{}"}])

        code, report, out_path = _run(
            tmp, golden, [], roles="r9", stub_path=stub_path
        )

        assert code == 2
        assert report is None
        assert not out_path.exists()


def test_missing_golden_file_is_input_error() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code = eval_roles.main(
            [
                "--golden",
                str(tmp / "absent.jsonl"),
                "--roles",
                "r9",
                "--out",
                str(tmp / "acceptance.json"),
                "--stub-responses",
                str(tmp / "absent-responses.jsonl"),
            ]
        )
        assert code == 2


def test_request_messages_drop_supervised_assistant() -> None:
    record = _r9_record()
    messages = eval_roles.request_messages(record)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert all("expected" not in message for message in messages)

    history = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "target", "assistant_mask": 1},
        ]
    }
    messages = eval_roles.request_messages(history)
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[-1]["content"] == "u2"
