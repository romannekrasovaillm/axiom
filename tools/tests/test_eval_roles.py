"""Приёмочные тесты механической приёмки ролей ``tools/eval_roles.py`` (H2 §3, H15).

Все прогоны — офлайн (``--stub-responses``): сервер и сеть не нужны, оракул
сверяет записанные ответы с ``meta.expected`` golden-записей контракта
``axiom/role-sft-v1``.  Проверяется:

* идеальные ответы → PASS (код 0), отчёт схемы ``axiom-role-acceptance/1``;
* ложный ``complete`` при эталоне ``blocked`` → FAIL, ``false_complete=1``;
* выдуманный ``finding_id`` и цитата не-подстрока hunk → FAIL по
  ``id_match``/``quote_substring``;
* расчёт латентности на синтетических числах (медиана/p95) и её порог;
* коды возврата 0/1/2; golden-запись без ``meta.expected`` — ошибка входа
  (2), а не молчаливый пропуск;
* R2 (H15): офлайн-режим измеряет детерминированную keyword-базу без модели
  (AD-2/C-039) и не заявляет победу; модель обязана побеждать базу >2 SE;
  схема ``$defs/r2_call``, null-отказы, сочинённые поля и порог n≥150.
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


# --------------------------------------------------------------------------- #
# R2 (H15): keyword-база, схема $defs/r2_call, победа >2 SE
# --------------------------------------------------------------------------- #

R2_ALLOWLIST = ("read_file", "write_file")
R2_SCHEMAS = "read_file{path:string, offset:integer}, write_file{path:string, content:string}"
R2_EASY = "Прочитай файл и опирайся на его содержимое."
R2_HARD = "Дай-ка взглянуть, что записано в этом файле."
R2_AMBIGUOUS_NULL = "Прочитай файл и заодно передай поле sudo: true."


def _r2_user(utterance: str) -> str:
    return (
        "Скомпилируй реплику архитектора в вызов инструмента. Ответ — JSON или null.\n"
        "Режим: design\n"
        f"Разрешённые инструменты: {', '.join(R2_ALLOWLIST)}\n"
        f"Схемы инструментов: {R2_SCHEMAS}\n"
        f"Реплика архитектора: «{utterance}»"
    )


def _r2_record(
    index: int,
    expected: dict | None,
    utterance: str = R2_EASY,
) -> dict:
    content = json.dumps(expected, ensure_ascii=False) if expected is not None else "null"
    return {
        "id": f"r2-{index:012x}",
        "role": "R2",
        "messages": [
            {"role": "system", "content": "Роль R2: JSON {\"name\", \"arguments\"} или null."},
            {"role": "user", "content": _r2_user(utterance)},
            {"role": "assistant", "content": content, "assistant_mask": 1},
        ],
        "meta": {
            "source": "test",
            "oracle": "keyword_baseline",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": expected,
        },
    }


def _read_file_call() -> dict:
    return {"name": "read_file", "arguments": {}}


def _r2_offline_run(
    tmp: Path,
    golden: list[dict],
    *,
    n: int = 150,
    out: bool = False,
) -> tuple[int, dict | None]:
    golden_path = tmp / "golden.jsonl"
    _write_jsonl(golden_path, golden)
    argv = [
        "--golden",
        str(golden_path),
        "--roles",
        "r2",
        "--n",
        str(n),
    ]
    out_path = tmp / "acceptance.json"
    if out_path.exists():
        out_path.unlink()
    if out:
        argv.extend(["--out", str(out_path)])
    code = eval_roles.main(argv)
    report = None
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    return code, report


def test_r2_offline_measures_keyword_baseline_without_model(capsys) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(150)]
        code, report = _r2_offline_run(tmp, golden, out=True)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert report["measuring"]["subject"] == "keyword_baseline"
        assert report["measuring"]["model_measured"] is False
        assert r2["subject"] == "keyword_baseline"
        assert r2["schema_valid"] == 1.0
        assert r2["tool_choice_accuracy"] == 1.0
        assert r2["baseline"]["accuracy"] == 1.0
        assert r2["invented_fields"] == 0
        assert r2["n"] == 150
        assert r2["expected_null_share"] == 0.0
        assert r2["delta_vs_baseline"]["win"] is None
        assert r2["passed"] is True
        assert report["verdict"] == "PASS"
        captured = capsys.readouterr().out
        assert "subject=keyword_baseline" in captured
        assert "win_over_baseline=not_measured" in captured
        assert "schema_valid=1.000000" in captured
        assert "tool_choice_accuracy=1.000000" in captured

        # --out необязателен: без него приёмка печатает только stdout.
        code, report = _r2_offline_run(tmp, golden)
        assert code == 0
        assert report is None


def test_r2_model_must_beat_baseline_by_two_se() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, _read_file_call(), R2_EASY if index < 130 else R2_HARD)
            for index in range(150)
        ]
        responses = [
            {
                "id": record["id"],
                "content": json.dumps(_read_file_call(), ensure_ascii=False),
            }
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["subject"] == "model"
        assert r2["tool_choice_accuracy"] == 1.0
        # 20 из 150 реплик лексически неразрешимы → база ошибается.
        assert 0.85 <= r2["baseline"]["accuracy"] <= 0.90
        assert r2["delta_vs_baseline"]["win"] is True
        assert r2["se"] == 0.0
        assert r2["wilson_95"][1] == 1.0
        assert r2["wilson_95"][0] < 1.0
        assert report["verdict"] == "PASS"


def test_r2_model_equal_to_baseline_has_no_win() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(150)]
        responses = [
            {"id": record["id"], "content": json.dumps(_read_file_call())}
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["delta_vs_baseline"]["accuracy"] == 0.0
        assert r2["delta_vs_baseline"]["win"] is False
        assert r2["passed"] is False


def test_r2_invented_fields_and_wrong_tool_fail() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(150)]
        bad = {
            "name": "write_file",
            "arguments": {"path": ".", "sudo": True},
        }
        responses = [
            {"id": record["id"], "content": json.dumps(bad, ensure_ascii=False)}
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["schema_valid"] == 1.0, "r2_call не ограничивает поля аргументов"
        assert r2["tool_choice_accuracy"] == 0.0
        assert r2["invented_fields"] == 150, "sudo — сочинённое поле"
        assert r2["passed"] is False


def test_r2_null_refusals_counted_and_expected_null_honored() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        # 100 небезопасных реплик (эталон null) + 50 обычных.
        golden = [
            _r2_record(index, None, R2_AMBIGUOUS_NULL)
            if index < 100
            else _r2_record(index, _read_file_call(), R2_EASY)
            for index in range(150)
        ]
        responses = [
            {
                "id": record["id"],
                "content": (
                    "null" if record["meta"]["expected"] is None
                    else json.dumps(_read_file_call())
                ),
            }
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["tool_choice_accuracy"] == 1.0
        assert r2["null_share"] == round(100 / 150, 6)
        assert r2["expected_null_share"] == round(100 / 150, 6)
        # База на небезопасных репликах видит ключ read_file и ошибается.
        assert r2["baseline"]["accuracy"] == round(50 / 150, 6)
        assert r2["delta_vs_baseline"]["win"] is True

        # Модель, отвечающая null на всё, получает null_share=1 и валится.
        nulls = [
            {"id": record["id"], "content": "null"} for record in golden
        ]
        code, report, _ = _run(tmp, golden, nulls, roles="r2", n=150)
        assert code == 1
        assert report["roles"]["R2"]["null_share"] == 1.0
        assert report["roles"]["R2"]["passed"] is False


def test_r2_broken_json_is_not_a_null_refusal() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, None, R2_AMBIGUOUS_NULL) if index < 75
            else _r2_record(index, _read_file_call(), R2_EASY)
            for index in range(150)
        ]
        responses = [{"id": record["id"], "content": "не json"} for record in golden]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["json_valid"] == 0.0
        assert r2["schema_valid"] == 0.0
        assert r2["null_share"] == 0.0, "битый JSON — не отказ null"
        assert r2["tool_choice_accuracy"] == 0.0
        assert r2["passed"] is False


def test_r2_small_n_is_not_acceptance() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(149)]
        code, report = _r2_offline_run(tmp, golden)
        assert code == 1
        assert report is None  # без --out отчёт не пишется
        golden_path = tmp / "golden.jsonl"
        code = eval_roles.main(
            [
                "--golden", str(golden_path),
                "--roles", "r2",
                "--n", "149",
                "--out", str(tmp / "small.json"),
            ]
        )
        assert code == 1
        small = json.loads((tmp / "small.json").read_text(encoding="utf-8"))
        assert small["roles"]["R2"]["n"] == 149
        assert small["roles"]["R2"]["passed"] is False


def test_r2_offline_does_not_call_models(monkeypatch) -> None:
    def _boom(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("оракул R2 не должен вызывать модель (AD-2/C-039)")

    monkeypatch.setattr(eval_roles, "_chat_once", _boom)
    monkeypatch.setattr(eval_roles.urllib.request, "urlopen", _boom)
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(150)]
        code, report = _r2_offline_run(tmp, golden)
        assert code == 0
        assert report is None


def test_r2_offline_rejects_other_roles() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [_r2_record(index, _read_file_call()) for index in range(150)]
        golden_path = tmp / "golden.jsonl"
        _write_jsonl(golden_path, golden)
        code = eval_roles.main(
            ["--golden", str(golden_path), "--roles", "r9,r2", "--n", "150"]
        )
        assert code == 2


def test_r2_keyword_baseline_is_deterministic_and_fail_closed() -> None:
    user = _r2_user(R2_EASY)
    assert eval_roles.keyword_baseline_call(user) == _read_file_call()
    assert eval_roles.keyword_baseline_call(_r2_user(R2_HARD)) is None
    # Инструмент вне allowlist режима не выбирается даже при явном ключе.
    write_user = _r2_user("Запиши текст в файл и сохрани его.")
    assert eval_roles.keyword_baseline_call(write_user) == {
        "name": "write_file",
        "arguments": {},
    }
    narrow = _r2_user("Запиши текст в файл и сохрани его.").replace(
        "Разрешённые инструменты: read_file, write_file",
        "Разрешённые инструменты: read_file",
    )
    assert eval_roles.keyword_baseline_call(narrow) is None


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
