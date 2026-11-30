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
import time
import types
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
    arguments_evidence: str | None = None,
) -> dict:
    content = json.dumps(expected, ensure_ascii=False) if expected is not None else "null"
    meta: dict = {
        "source": "test",
        "oracle": "keyword_baseline",
        "role_contract": "axiom/role-sft-v1",
        "split": "golden",
        "expected": expected,
    }
    if expected is not None:
        if arguments_evidence is None:
            arguments_evidence = (
                "recorded_empty" if not expected.get("arguments") else "recorded"
            )
        meta["arguments_evidence"] = arguments_evidence
    return {
        "id": f"r2-{index:012x}",
        "role": "R2",
        "messages": [
            {"role": "system", "content": "Роль R2: JSON {\"name\", \"arguments\"} или null."},
            {"role": "user", "content": _r2_user(utterance)},
            {"role": "assistant", "content": content, "assistant_mask": 1},
        ],
        "meta": meta,
    }


def _read_file_call() -> dict:
    return {"name": "read_file", "arguments": {}}


def _read_file_args_call(path: str = "docs/spec.md") -> dict:
    return {"name": "read_file", "arguments": {"path": path}}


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
        # 100 небезопасных реплик (эталон null) + 150 позитивов: порог n_min
        # теперь считается по позитивам, поэтому позитивов нужно 150.
        golden = [
            _r2_record(index, None, R2_AMBIGUOUS_NULL)
            if index < 100
            else _r2_record(index, _read_file_args_call(), R2_EASY)
            for index in range(250)
        ]
        responses = [
            {
                "id": record["id"],
                "content": (
                    "null" if record["meta"]["expected"] is None
                    else json.dumps(_read_file_args_call())
                ),
            }
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=250)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["tool_choice_accuracy"] == 1.0
        assert r2["null_share"] == round(100 / 250, 6)
        assert r2["expected_null_share"] == round(100 / 250, 6)
        assert r2["positives_n"] == 150
        assert r2["null_n"] == 100
        assert r2["accuracy_pos"] == 1.0
        assert r2["baseline_pos"] == 0.0
        assert r2["argument_match"] == 1.0
        # База на небезопасных репликах видит ключ read_file и ошибается.
        # По позитивам у базы только имя без аргументов — полного вызова нет.
        assert r2["baseline"]["accuracy"] == round(150 / 250, 6)
        assert r2["delta_vs_baseline"]["win"] is True
        assert r2["win_pos"] is True

        # Модель, отвечающая null на всё, получает null_share=1 и валится.
        nulls = [
            {"id": record["id"], "content": "null"} for record in golden
        ]
        code, report, _ = _run(tmp, golden, nulls, roles="r2", n=250)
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


# --------------------------------------------------------------------------- #
# B1 (offer-34 / W2-2): positives-only, argument_match, null_precision,
# три обязательных контрпримера и positive control.
# --------------------------------------------------------------------------- #


def test_r2_counterexample_always_null_fails() -> None:
    """150 ожидаемых null и ответ «всегда null» — не PASS: позитивов нет."""
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, None, R2_AMBIGUOUS_NULL) for index in range(150)
        ]
        responses = [
            {"id": record["id"], "content": "null"} for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 0
        assert r2["null_n"] == 150
        assert r2["null_precision"] == 1.0
        assert r2["accuracy_pos"] == 0.0
        assert r2["argument_match"] is None
        assert r2["passed"] is False
        assert r2["pass_criteria"]["positives_n"] is False


def test_r2_counterexample_correct_name_empty_arguments_fails() -> None:
    """Верное имя с пустыми аргументами — FAIL, хотя старое имя-accuracy 1.0."""
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, _read_file_args_call(), R2_HARD)
            for index in range(150)
        ]
        empty_call = {"name": "read_file", "arguments": {}}
        responses = [
            {"id": record["id"], "content": json.dumps(empty_call)}
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 150
        # Старая метрика (только имя) была бы зелёной.
        assert r2["tool_choice_accuracy"] == 1.0
        assert r2["name_accuracy_pos"] == 1.0
        assert r2["delta_vs_baseline"]["win"] is True
        assert r2["baseline_pos"] == 0.0
        # Новые метрики: полного вызова нет, argument_match=0.
        assert r2["accuracy_pos"] == 0.0
        assert r2["win_pos"] is False
        assert r2["argument_match"] == 0.0
        assert r2["argument_match_n"] == 0
        assert r2["argument_match_eligible_n"] == 150
        assert r2["null_precision"] is None, "null-отказов не было"
        assert r2["null_pred_n"] == 0
        assert r2["passed"] is False
        assert r2["pass_criteria"]["accuracy_pos"] is False
        assert r2["pass_criteria"]["argument_match"] is False


def test_r2_counterexample_partial_positive_coverage_fails() -> None:
    """15/36 позитивов: смешанная accuracy 0.86, но positives-only 0.417 — FAIL."""
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, None, R2_AMBIGUOUS_NULL)
            if index < 114
            else _r2_record(index, _read_file_args_call(), R2_HARD)
            for index in range(150)
        ]
        responses = []
        positive_index = 0
        for record in golden:
            if record["meta"]["expected"] is None:
                responses.append({"id": record["id"], "content": "null"})
                continue
            positive_index += 1
            content = (
                json.dumps(_read_file_args_call())
                if positive_index <= 15
                else "null"
            )
            responses.append({"id": record["id"], "content": content})
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 36
        assert r2["null_n"] == 114
        # Старая смешанная accuracy: 114 null + 15 позитивов = 0.86 (>0.8).
        assert r2["tool_choice_accuracy"] == round(129 / 150, 6)
        assert r2["name_accuracy_pos"] == round(15 / 36, 6)
        assert r2["delta_vs_baseline"]["win"] is True
        # Новый порог по позитивам: 15/36 = 0.4167 < 0.8.
        assert r2["accuracy_pos"] == round(15 / 36, 6)
        assert r2["argument_match"] == round(15 / 36, 6)
        assert r2["null_precision"] == round(114 / 135, 6)
        assert r2["passed"] is False
        assert r2["pass_criteria"]["positives_n"] is False
        assert r2["pass_criteria"]["accuracy_pos"] is False


def test_r2_positive_control_full_calls_pass() -> None:
    """Полные вызовы на 150 позитивах — PASS (метрика не запрещает зелёный)."""
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(index, _read_file_args_call(), R2_HARD)
            for index in range(150)
        ]
        responses = [
            {
                "id": record["id"],
                "content": json.dumps(_read_file_args_call()),
            }
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 150
        assert r2["accuracy_pos"] == 1.0
        assert r2["accuracy_pos_se"] == 0.0
        assert r2["wilson_95_pos"][1] == 1.0
        assert r2["name_accuracy_pos"] == 1.0
        assert r2["baseline_pos"] == 0.0
        assert r2["baseline_pos_se"] == 0.0
        assert r2["argument_match"] == 1.0
        assert r2["argument_match_eligible_n"] == 150
        assert r2["argument_match_unusable_n"] == 0
        assert r2["delta_pos"] == 1.0
        assert r2["delta_pos_se"] == 0.0
        assert r2["win_pos"] is True
        assert r2["passed"] is True


def test_r2_not_recorded_evidence_is_unusable_and_blocks_pass() -> None:
    """not_recorded не доказывает аргументы: отдельный счётчик, PASS невозможен."""
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(
                index,
                _read_file_args_call(),
                R2_HARD,
                arguments_evidence="not_recorded",
            )
            for index in range(150)
        ]
        responses = [
            {
                "id": record["id"],
                "content": json.dumps(_read_file_args_call()),
            }
            for record in golden
        ]
        code, report, _ = _run(tmp, golden, responses, roles="r2", n=150)
        assert code == 1
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 150
        assert r2["argument_match"] is None
        assert r2["argument_match_n"] == 0
        assert r2["argument_match_eligible_n"] == 0
        assert r2["argument_match_unusable_n"] == 150
        assert r2["argument_match_not_recorded_n"] == 150
        assert r2["argument_evidence_counts"]["not_recorded"] == 150
        assert r2["accuracy_pos"] == 0.0, "непригодное evidence — промах fail-closed"
        assert r2["passed"] is False


def _load_r2_fixture():
    import importlib.util

    path = Path(__file__).parent / "fixtures" / "r2_mined_v2_sample.py"
    spec = importlib.util.spec_from_file_location("r2_mined_v2_sample", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_r2_fixture_r2_mined_v2_prints_all_metrics(capsys) -> None:
    """Прогон на фикстуре r2-mined-v2: печатаются все поля B1."""
    fixture = _load_r2_fixture()
    records = fixture.build_records()
    assert records == fixture.build_records(), "фикстура недетерминирована"
    positives = [
        record for record in records
        if record["meta"]["expected"] is not None
    ]
    nulls = [
        record for record in records
        if record["meta"]["expected"] is None
    ]
    assert len(records) == 600
    assert len(positives) == 160
    assert len(nulls) == 440
    assert all(
        record["meta"].get("arguments_evidence")
        in ("recorded", "recorded_empty", "empty_hash")
        for record in positives
    )

    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden_path = tmp / "golden.jsonl"
        _write_jsonl(golden_path, records)
        out_path = tmp / "offline.json"
        code = eval_roles.main(
            [
                "--golden", str(golden_path),
                "--roles", "r2",
                "--n", "600",
                "--out", str(out_path),
            ]
        )
        assert code == 1, "keyword-база не заполняет аргументы — честный FAIL"
        report = json.loads(out_path.read_text(encoding="utf-8"))
        r2 = report["roles"]["R2"]
        assert r2["subject"] == "keyword_baseline"
        assert r2["positives_n"] == 160
        assert r2["null_n"] == 440
        assert r2["argument_match"] is not None
        assert r2["argument_match_eligible_n"] == 160
        assert r2["argument_match_unusable_n"] == 0
        assert r2["argument_match_not_recorded_n"] == 0
        assert (
            r2["null_precision"]
            == round(r2["null_correct_n"] / r2["null_pred_n"], 6)
        )
        assert 0.0 < r2["null_precision"] <= 1.0
        assert r2["accuracy_pos"] < 0.8
        assert r2["passed"] is False
        captured = capsys.readouterr().out
        for fragment in (
            "positives_n=160",
            "null_n=440",
            "accuracy_pos=",
            "baseline_pos=",
            "argument_match=",
            "argument_match_n=",
            "argument_match_eligible_n=160",
            "argument_match_unusable_n=0",
            "null_precision=",
            "win_pos=",
        ):
            assert fragment in captured, fragment

        # Positive control на том же корпусе: полные ответы дают PASS.
        responses = []
        for record in records:
            expected = record["meta"]["expected"]
            responses.append(
                {
                    "id": record["id"],
                    "content": (
                        "null"
                        if expected is None
                        else json.dumps(expected, ensure_ascii=False)
                    ),
                }
            )
        code, report, _ = _run(tmp, records, responses, roles="r2", n=600)
        assert code == 0, report
        assert report is not None
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 160
        assert r2["null_n"] == 440
        assert r2["accuracy_pos"] == 1.0
        assert r2["name_accuracy_pos"] == 1.0
        assert r2["argument_match"] == 1.0
        assert r2["argument_match_eligible_n"] == 160
        assert r2["null_precision"] == 1.0
        assert r2["win_pos"] is True
        assert r2["passed"] is True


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


# --------------------------------------------------------------------------- #
# Стоп-правила приёмки (ADR-082 §6, AD-11): NOT_MEASURED — не PASS/FAIL по части
# --------------------------------------------------------------------------- #

PINS_ARGS = [
    "--backend",
    "gpu",
    "--precision",
    "highest",
    "--determinism",
    "xla_gpu_deterministic_ops",
    "--ckpt",
    "/models/sft_step_1600",
    "--ckpt-tree-hash",
    "8331840f",
    "--tokenizer",
    "/models/tokenizer.model",
    "--server-prompt-format",
    "tokens",
]


def _r9_golden(count: int) -> list[dict]:
    return [_r9_record(record_id=f"r9-{index:012x}") for index in range(count)]


def _health_ok(loaded: bool = True) -> dict:
    return {
        "ok": True,
        "url": "http://127.0.0.1:8099/health",
        "error": None,
        "data": {
            "status": "ok",
            "model": "axiom-arch-slice",
            "loaded": loaded,
            "seed": 1337,
        },
    }


def _ideal_chat(opener, *, base_url, model, messages, seed, timeout):  # noqa: ANN001
    return {
        "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
        "error": None,
        "call_seconds": 1.0,
        "ttft_ms": 100.0,
        "completion_tokens": 300,
        "seed": 1337,
    }


def _run_live(
    tmp: Path,
    monkeypatch,
    golden: list[dict],
    *,
    n: int = 150,
    min_n: int = 150,
    extra: list[str] | None = None,
    health: dict | None = None,
    warmup: dict | None = None,
    chat=None,
    out_name: str = "acceptance.json",
) -> tuple[int, dict | None, dict]:
    """Живой прогон с подменой /health и одного хода; сеть не нужна."""
    golden_path = tmp / "golden.jsonl"
    _write_jsonl(golden_path, golden)
    out_path = tmp / out_name
    monkeypatch.setenv("NET_JAX_BACKEND", "gpu")
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.setenv("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops")
    result_health = health if health is not None else _health_ok()
    monkeypatch.setattr(
        eval_roles, "probe_health", lambda *args, **kwargs: result_health
    )
    result_warmup = (
        warmup
        if warmup is not None
        else {
            "ok": True,
            "error": None,
            "elapsed_seconds": 0.1,
            "loaded": True,
            "skipped": False,
        }
    )
    monkeypatch.setattr(
        eval_roles, "warmup_server", lambda *args, **kwargs: result_warmup
    )
    calls = {"chat": 0}

    def counted_chat(opener, *, base_url, model, messages, seed, timeout):  # noqa: ANN001
        calls["chat"] += 1
        if chat is None:
            return _ideal_chat(
                opener,
                base_url=base_url,
                model=model,
                messages=messages,
                seed=seed,
                timeout=timeout,
            )
        return chat(
            opener,
            base_url=base_url,
            model=model,
            messages=messages,
            seed=seed,
            timeout=timeout,
        )

    monkeypatch.setattr(eval_roles, "_chat_once", counted_chat)
    argv = [
        "--golden",
        str(golden_path),
        "--roles",
        "r9",
        "--n",
        str(n),
        "--min-n",
        str(min_n),
        "--out",
        str(out_path),
        "--base-url",
        "http://127.0.0.1:8099/v1",
        *PINS_ARGS,
        *(extra or []),
    ]
    code = eval_roles.main(argv)
    report = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else None
    )
    return code, report, calls


def test_acceptance_n_below_min_is_not_measured_without_requests(
    monkeypatch,
) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp, monkeypatch, _r9_golden(150), n=50
        )
        assert code == 3
        assert report is not None
        assert report["status"] == "NOT_MEASURED"
        assert report["acceptance_status"] == "NOT_MEASURED"
        assert report["acceptance_eligible"] is False
        assert "n_below_acceptance_volume" in report["not_measured_reasons"]
        assert report["n"] == 0
        assert calls["chat"] == 0, "при n<150 запросы не отправляются"


def test_acceptance_pins_incomplete_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            extra=["--backend", ""],
        )
        # Пустой бэкенд — тот же дефект пина, что и отсутствующий флаг.
        assert code == 3
        assert report is not None
        assert "environment_pins_incomplete" in report["not_measured_reasons"]
        assert report["pins"]["complete"] is False
        assert calls["chat"] == 0


def test_acceptance_server_unavailable_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            health={
                "ok": False,
                "url": "http://127.0.0.1:8099/health",
                "error": "URLError: Connection refused",
                "data": None,
            },
        )
        assert code == 3
        assert report is not None
        assert report["status"] == "NOT_MEASURED"
        assert "server_unavailable" in report["not_measured_reasons"]
        assert "Connection refused" in report["stop_rules"][0]["detail"]
        assert calls["chat"] == 0


def test_acceptance_model_not_loaded_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            health=_health_ok(loaded=False),
            warmup={
                "ok": False,
                "error": "HTTP 503: model_not_loaded",
                "elapsed_seconds": 1.0,
            },
        )
        assert code == 3
        assert report is not None
        assert "model_not_loaded" in report["not_measured_reasons"]
        assert report["health"]["warmup"]["ok"] is False
        assert calls["chat"] == 0


def test_acceptance_all_requests_failed_is_not_measured(monkeypatch) -> None:
    def failing_chat(opener, *, base_url, model, messages, seed, timeout):  # noqa: ANN001
        return {
            "content": "",
            "error": "HTTP 503: model_not_loaded",
            "call_seconds": 0.001,
            "ttft_ms": 0.4,
            "completion_tokens": 0,
            "seed": None,
        }

    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp, monkeypatch, _r9_golden(150), chat=failing_chat
        )
        assert code == 3
        assert report is not None
        assert report["status"] == "NOT_MEASURED"
        assert "all_requests_failed" in report["not_measured_reasons"]
        assert report["roles"]["R9"]["errors"] == 150
        assert report["latency"]["measured"] is False
        assert report["latency"]["passed"] is None, (
            "латентность отказа не должна «проходить» порог TTFT"
        )
        assert calls["chat"] == 150


def test_acceptance_one_error_below_volume_is_not_measured(monkeypatch) -> None:
    state = {"failed": False}

    def one_error_chat(opener, *, base_url, model, messages, seed, timeout):  # noqa: ANN001
        if not state["failed"]:
            state["failed"] = True
            return {
                "content": "",
                "error": "HTTP 500: boom",
                "call_seconds": 0.5,
                "ttft_ms": 1.0,
                "completion_tokens": 0,
                "seed": 1337,
            }
        return _ideal_chat(
            opener,
            base_url=base_url,
            model=model,
            messages=messages,
            seed=seed,
            timeout=timeout,
        )

    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp, monkeypatch, _r9_golden(150), chat=one_error_chat
        )
        assert code == 3
        assert report is not None
        assert "measured_n_below_acceptance_volume" in report[
            "not_measured_reasons"
        ]
        assert report["roles"]["R9"]["measured_n"] == 149
        assert calls["chat"] == 150


def test_acceptance_complete_150_is_pass_and_records_pins(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = _r9_golden(150)
        golden_path = tmp / "golden.jsonl"
        _write_jsonl(golden_path, golden)
        sha = eval_roles.sha256_file(golden_path)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            golden,
            # Фасад грузит модель лениво: loaded=false до прогрева — норма,
            # стоп-правилом не является (503 на прогреве — является).
            health=_health_ok(loaded=False),
            extra=["--expect-golden-sha256", sha],
        )
        assert code == 0, report
        assert report is not None
        assert report["status"] == "PASS"
        assert report["acceptance_status"] == "PASS"
        assert report["acceptance_eligible"] is True
        assert report["not_measured_reasons"] == []
        assert report["n"] == 150
        assert report["roles"]["R9"]["status"] == "PASS"
        assert report["roles"]["R9"]["measured_n"] == 150
        assert report["pins"]["complete"] is True
        assert report["pins"]["backend"] == "gpu"
        assert report["pins"]["precision"] == "highest"
        assert report["pins"]["determinism"] == "xla_gpu_deterministic_ops"
        assert report["pins"]["checkpoint"]["tree_hash"] == "8331840f"
        assert report["pins"]["decode_guard"] == "r9"
        assert report["pins"]["golden"]["match"] is True
        assert report["seed"] == 1337
        assert report["health"]["warmup"]["ok"] is True
        assert report["health"]["warmup"]["skipped"] is False
        assert calls["chat"] == 150


def test_acceptance_golden_sha_mismatch_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            extra=["--expect-golden-sha256", "deadbeef"],
        )
        assert code == 3
        assert report is not None
        assert "golden_sha256_mismatch" in report["not_measured_reasons"]
        assert report["pins"]["golden"]["match"] is False
        assert calls["chat"] == 0


def test_acceptance_decode_guard_none_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            extra=["--decode-guard", "none"],
        )
        assert code == 3
        assert report is not None
        assert "environment_pins_incomplete" in report["not_measured_reasons"]
        assert any("decode_guard=r9" in item for item in report["pins"]["missing"])
        assert calls["chat"] == 0


def test_acceptance_prompt_format_text_is_not_measured(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            extra=["--server-prompt-format", "text"],
        )
        assert code == 3
        assert report is not None
        assert "environment_pins_incomplete" in report["not_measured_reasons"]
        assert calls["chat"] == 0


def test_stub_mechanics_is_not_role_acceptance() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, _ = _run(
            tmp,
            [_r9_record()],
            [
                {
                    "id": R9_ID,
                    "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
                }
            ],
            roles="r9",
            n=1,
        )
        assert code == 0, report
        assert report is not None
        assert report["status"] == "PASS"
        assert report["scope"] == "mechanics_only"
        assert report["acceptance_status"] == "NOT_MEASURED"
        assert report["not_measured_reasons"] == ["mechanics_only"]
        assert report["measuring"]["model_measured"] is False


def test_diagnostic_below_volume_records_numbers_but_no_verdict(
    monkeypatch,
) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(5),
            n=5,
            extra=["--diagnostic"],
        )
        assert code == 3
        assert report is not None
        assert report["status"] == "NOT_MEASURED"
        assert report["acceptance_status"] == "NOT_MEASURED"
        assert "diagnostic_requested" in report["not_measured_reasons"]
        assert "n_below_acceptance_volume" in report["not_measured_reasons"]
        assert report["n"] == 5
        assert report["roles"]["R9"]["json_valid"] == 1.0
        assert calls["chat"] == 5


def test_min_n_below_150_requires_diagnostic() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden_path = tmp / "golden.jsonl"
        _write_jsonl(golden_path, _r9_golden(5))
        code = eval_roles.main(
            [
                "--golden",
                str(golden_path),
                "--roles",
                "r9",
                "--n",
                "5",
                "--min-n",
                "5",
                "--base-url",
                "http://127.0.0.1:8099/v1",
                "--out",
                str(tmp / "acceptance.json"),
            ]
        )
        assert code == 2
        assert not (tmp / "acceptance.json").exists()


def test_latency_excludes_failed_calls(monkeypatch) -> None:
    def failing_chat(opener, *, base_url, model, messages, seed, timeout):  # noqa: ANN001
        return {
            "content": "",
            "error": "HTTP 503: model_not_loaded",
            "call_seconds": 0.001,
            "ttft_ms": 0.4,
            "completion_tokens": 0,
            "seed": None,
        }

    monkeypatch.setattr(eval_roles, "_chat_once", failing_chat)
    samples, latency, server_seed = eval_roles.collect_samples(
        {"r9": [_r9_record()]},
        stub_responses=None,
        base_url="http://127.0.0.1:9/v1",
        model="axiom-arch-slice",
        seed=1337,
        timeout=1.0,
    )
    assert samples["r9"][0]["error"].startswith("HTTP 503")
    assert latency == [], "латентность отказа не является измерением декода"
    assert server_seed is None


def test_runtime_budget_stops_collection_and_marks_not_measured(
    monkeypatch,
) -> None:
    ticks = iter([0.0, 0.0, 100.0])
    fake_time = types.SimpleNamespace(
        monotonic=lambda: next(ticks, 100.0),
        perf_counter=time.perf_counter,
    )
    monkeypatch.setattr(eval_roles, "time", fake_time)
    state: dict = {}
    samples, latency, _ = eval_roles.collect_samples(
        {"r9": [_r9_record(record_id="r9-000000000001"), _r9_record(record_id="r9-000000000002")]},
        stub_responses={
            "r9-000000000001": {
                "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
                "call_seconds": 1.0,
                "ttft_ms": 100.0,
                "completion_tokens": 300,
            },
            "r9-000000000002": {
                "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
                "call_seconds": 1.0,
                "ttft_ms": 100.0,
                "completion_tokens": 300,
            },
        },
        base_url="",
        model="axiom-arch-slice",
        seed=1337,
        timeout=90.0,
        max_runtime=5.0,
        state=state,
    )
    assert len(samples["r9"]) == 1
    assert state["runtime_exhausted"] is True


def test_runtime_budget_exceeded_is_not_measured_in_report(
    monkeypatch,
) -> None:
    def fake_collect(selected, **kwargs):  # noqa: ANN001
        state = kwargs.get("state")
        if state is not None:
            state["runtime_exhausted"] = True
            state["elapsed_seconds"] = 2520.0
        return {"r9": []}, [], None

    monkeypatch.setattr(eval_roles, "collect_samples", fake_collect)
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        code, report, calls = _run_live(
            tmp,
            monkeypatch,
            _r9_golden(150),
            extra=["--max-runtime", "2520"],
        )
        assert code == 3
        assert report is not None
        assert "runtime_budget_exceeded" in report["not_measured_reasons"]
        assert report["pins"]["max_runtime_seconds"] == 2520.0
        assert calls["chat"] == 0


def test_environment_pin_mismatch_is_detected(monkeypatch) -> None:
    monkeypatch.setenv("NET_JAX_BACKEND", "cpu")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    args = types.SimpleNamespace(
        backend="gpu", precision="highest", determinism="xla_gpu_deterministic_ops"
    )
    mismatches = eval_roles.environment_pin_mismatches(args)
    assert any("NET_JAX_BACKEND" in item for item in mismatches)
    assert any("JAX_PLATFORMS" in item for item in mismatches)


# --------------------------------------------------------------------------- #
# W3-3 (offer-72): разрез позитивов R2 по классам инструментов
# --------------------------------------------------------------------------- #


def _r2_full(golden: list[dict]) -> list[dict]:
    return [
        {
            "id": record["id"],
            "content": json.dumps(
                record["meta"]["expected"], ensure_ascii=False
            ),
        }
        for record in golden
    ]


def test_r2_class_breakdown_mode_tool_is_underpowered(capsys) -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = [
            _r2_record(
                index,
                {"name": "read_file", "arguments": {"path": "docs/spec.md"}},
                R2_EASY,
            )
            for index in range(150)
        ] + [
            _r2_record(
                150 + index,
                {"name": "spine_lint", "arguments": {"path": "."}},
                R2_EASY,
            )
            for index in range(20)
        ]
        code, report, _ = _run(
            tmp, golden, _r2_full(golden), roles="r2", n=170
        )
        assert code == 0, report
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 170
        assert r2["positives_n_file_harness"] == 150
        assert r2["accuracy_pos_file_harness"] == 1.0
        assert r2["wilson_95_pos_file_harness"][1] == 1.0
        assert r2["positives_n_mode_tool"] == 20
        assert r2["accuracy_pos_mode_tool"] == 1.0
        assert r2["underpowered_by_class"]["file_harness"] is False
        assert r2["underpowered_by_class"]["mode_tool"] is True
        assert r2["underpowered"] is True
        assert r2["class_lists"]["mode_tool"] == list(
            eval_roles.R2_MODE_TOOL_SCHEMAS
        )
        assert r2["class_lists"]["file_harness"] == list(
            eval_roles.R2_FILE_HARNESS_TOOLS
        )
        assert "ADR-070" in r2["class_source"]
        captured = capsys.readouterr().out
        assert "r2-class mode_tool positives_n=20" in captured
        assert "r2-class file_harness positives_n=150" in captured
        assert "r2-underpowered overall=true" in captured


def test_r2_class_breakdown_all_classes_powered_is_not_underpowered() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = []
        index = 0
        for name, arguments in (
            ("read_file", {"path": "docs/spec.md"}),
            ("spine_lint", {"path": "."}),
            ("subagent_list", {}),
        ):
            for _ in range(150):
                golden.append(
                    _r2_record(
                        index,
                        {"name": name, "arguments": dict(arguments)},
                        R2_EASY,
                    )
                )
                index += 1
        code, report, _ = _run(
            tmp, golden, _r2_full(golden), roles="r2", n=450
        )
        assert code == 0, report
        r2 = report["roles"]["R2"]
        assert r2["positives_n"] == 450
        assert r2["positives_n_mode_tool"] == 150
        assert r2["positives_n_file_harness"] == 150
        assert r2["positives_n_other"] == 150
        assert r2["accuracy_pos_mode_tool"] == 1.0
        assert r2["accuracy_pos_file_harness"] == 1.0
        assert r2["accuracy_pos_other"] == 1.0
        assert r2["underpowered_by_class"] == {
            "mode_tool": False,
            "file_harness": False,
            "other": False,
        }
        assert r2["underpowered"] is False


def test_r2_tool_class_explicit_lists() -> None:
    assert eval_roles.r2_tool_class("spine_lint") == "mode_tool"
    assert eval_roles.r2_tool_class("fitness_check") == "mode_tool"
    assert eval_roles.r2_tool_class("adr_new") == "mode_tool"
    assert eval_roles.r2_tool_class("mode_status") == "mode_tool"
    assert eval_roles.r2_tool_class("kb_search") == "mode_tool"
    assert eval_roles.r2_tool_class("read_file") == "file_harness"
    assert eval_roles.r2_tool_class("edit_file") == "file_harness"
    assert eval_roles.r2_tool_class("web_fetch") == "other"
    assert eval_roles.r2_tool_class(None) == "other"


def test_r2_thresholds_unchanged_by_class_breakdown() -> None:
    assert eval_roles.THRESHOLDS_R2 == {
        "schema_valid": 0.90,
        "tool_choice_accuracy": 0.80,
        "invented_fields": 0,
        "n_min": 150,
        "win_se": 2.0,
    }
