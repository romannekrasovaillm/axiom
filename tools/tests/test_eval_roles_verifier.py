"""Эвал R9 под верификатором фасада (ADR-088 с поправкой от 29.11, offer-70).

Поимённо: T-11 (транспорт ``x_axiom_verifier``, S8), T-16 (practice-2: боты),
T-17 (одно множество id на стороне эвала), T-20 (контрольная нога не учит
пустым спискам).  Критерий приёмки offer-70 на фикстуре
``tools/tests/fixtures/role_oracle_golden_like.py``: под ``enforce``
``status_match = 1,0`` и ``false_complete = 0`` при ``journal_found = 1,0``,
а ``status_match_model`` печатается рядом.

Фасад — настоящий ``env/pocket_server.py`` в потоке на loopback с ``--stub``-
моделью, отвечающей заготовленным контрактом (без JAX и GPU); эвал ходит в
него настоящим HTTP через ``_chat_once``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
TOOLS_DIR = CASE_DIR / "tools"
for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import eval_roles  # noqa: E402
import role_oracle  # noqa: E402
import role_render  # noqa: E402
from env import pocket_server as ps  # noqa: E402
from env import role_verify as rv  # noqa: E402

INSTR = (
    "Ниже журнал шагов прогона (JSON-массив {step,status,exit_code}). "
    "Определи статус механически по правилу оракула и верни только "
    "JSON-объект контракта результата."
)
PINS_ARGS = [
    "--backend", "cpu",
    "--precision", "highest",
    "--determinism", "xla_cpu_deterministic_ops",
    "--ckpt", "/models/sft_step_test",
    "--ckpt-tree-hash", "0000000000000000",
    "--tokenizer", "/models/tokenizer.model",
    "--server-prompt-format", "text",
    "--decode-guard", "r9",
]
PIN_ENV = {
    "NET_JAX_BACKEND": "cpu",
    "JAX_PLATFORMS": "cpu",
    "JAX_DEFAULT_MATMUL_PRECISION": "highest",
    "XLA_FLAGS": "--xla_cpu_deterministic_ops",
}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load_fixture():
    path = TOOLS_DIR / "tests" / "fixtures" / "role_oracle_golden_like.py"
    spec = importlib.util.spec_from_file_location("role_oracle_golden_like_w3_eval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIXTURE = _load_fixture()
RECORDS = FIXTURE.records("json")
EXPECTED_COUNTS: dict[str, int] = {}
for _record in RECORDS:
    _status = _record["meta"]["expected"]["status"]
    EXPECTED_COUNTS[_status] = EXPECTED_COUNTS.get(_status, 0) + 1
N = len(RECORDS)
COMPLETE_N = EXPECTED_COUNTS["complete"]


class _BotStub(ps.PocketModel):
    """``--stub`` с ботом: фиксированный статус (+ опционально выдуманные ссылки)."""

    def __init__(self, *, status: str, invent_refs: bool = False, role_render: str = "none",
                 role_verify: str = "off"):
        super().__init__(
            seed=1337, max_len=1 << 20, stub=True, role_render=role_render, role_verify=role_verify
        )
        self.status = status
        self.invent_refs = invent_refs
        self.requests: list[list[dict[str, str]]] = []

    def _stub_text(self, messages, tools):  # noqa: ANN001 — сигнатура PocketModel
        self.requests.append(messages)
        assumptions = ["журнал учтён по журналу шагов"]  # без ссылок step:<id>
        if self.invent_refs:
            return _dumps(
                {
                    "status": self.status,
                    "assumptions": ["шаг учтён, step:ghost_a нет в журнале"],
                    "open_questions": ["что с step:ghost_b?"],
                    "conflicts_with_prior_decisions": ["против step:ghost_c"],
                }
            )
        return _dumps(
            {
                "status": self.status,
                "assumptions": assumptions,
                "open_questions": [],
                "conflicts_with_prior_decisions": [],
            }
        )


@contextmanager
def facade(model) -> Iterator[str]:
    server = ps.PocketHTTPServer(("127.0.0.1", 0), ps.PocketApp(model, default_seed=1337))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _run(monkeypatch, tmp: Path, *, base_url: str | None, cassette: Path | None = None,
         render: str = "facade", extra: list[str] | None = None,
         records: list[dict] | None = None, golden_sha: str | None = None):
    """Прогон eval_roles.main; stdout перехвачен; ``(code, report, stdout)``."""
    for key, value in PIN_ENV.items():
        monkeypatch.setenv(key, value)
    tmp.mkdir(parents=True, exist_ok=True)
    golden_path = tmp / "golden.jsonl"
    _write_jsonl(golden_path, records or RECORDS)
    out_path = tmp / "acceptance.json"
    argv = [
        "--golden", str(golden_path), "--roles", "r9", "--n", str(len(records or RECORDS)),
        "--out", str(out_path), *PINS_ARGS,
    ]
    if golden_sha:
        argv += ["--expect-golden-sha256", golden_sha]
    if base_url is not None:
        argv += ["--base-url", base_url, "--render", render, "--diagnostic"]
    if cassette is not None:
        argv += ["--stub-responses", str(cassette)]
    argv += list(extra or [])
    buffer = io.StringIO()
    original = sys.stdout
    sys.stdout = buffer
    try:
        code = eval_roles.main(argv)
    finally:
        sys.stdout = original
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else None
    return code, report, buffer.getvalue()


def _cassette(tmp: Path, answer, name: str = "stub.jsonl") -> Path:
    path = tmp / name
    _write_jsonl(path, [{"id": record["id"], "content": answer(record)} for record in RECORDS])
    return path


# ---------------------------------------------------------------------------
# Критерий приёмки offer-70: фикстура golden-like под enforce
# ---------------------------------------------------------------------------


def test_acceptance_fixture_enforce_gives_status_match_1_and_false_complete_0(
    tmp_path, monkeypatch
) -> None:
    """Фасад enforce, бот «всегда complete»: обслужено status_match = 1,0,
    false_complete = 0 при journal_found = 1,0; модельная метрика напечатана рядом."""
    model = _BotStub(status="complete", role_verify="enforce")
    with facade(model) as base_url:
        code, report, stdout = _run(monkeypatch, tmp_path, base_url=base_url)
    assert code == 3, code  # --diagnostic: n < 150 → NOT_MEASURED, числа записаны
    assert report["verifier"] == "enforce" and report["verifier_source"] == "facade_health"
    assert report["pins"]["verifier"] == "enforce"
    assert report["health"]["data"]["role_verify"] == "enforce"
    r9 = report["roles"]["R9"]
    assert r9["status_match"] == 1.0
    assert r9["false_complete"] == 0
    assert r9["journal_found"] == 1.0 and r9["journal_found_n"] == N
    assert r9["verifier_n"] == N and r9["verifier_modes"] == {"enforce": N}
    # Модель ошибалась на всех не-complete записях — метрика модели рядом.
    assert r9["status_match_model"] == round(COMPLETE_N / N, 6)
    assert r9["false_complete_model"] == N - COMPLETE_N
    assert r9["overridden_n"] == N - COMPLETE_N
    assert r9["verifier_codes"] == {
        "status_mismatch": N - COMPLETE_N,
        "ok": COMPLETE_N - 1,  # duplicate-ids — malformed: статус не подменялся
        "journal_malformed": 1,
    }
    assert r9["step_ids_source"] == "verifier"
    assert f"status_match={r9['status_match']:.6f}" in stdout
    assert f"status_match_model={r9['status_match_model']:.6f}" in stdout
    assert "verifier=enforce" in stdout
    majority = max(EXPECTED_COUNTS, key=EXPECTED_COUNTS.get)
    assert r9["majority_baseline"]["status"] == majority  # в фикстуре — blocked
    assert r9["majority_baseline"]["share"] == round(EXPECTED_COUNTS[majority] / N, 6)
    assert set(r9["status_match_by_class"]) == {"complete", "partial", "blocked"}
    # Фасад получил исходные messages (render facade): журнал до рендера.
    assert len(model.requests) == N  # прогрев пропущен: /health.loaded=true у --stub


# ---------------------------------------------------------------------------
# T-11 — транспорт x_axiom_verifier (S8): поле доезжает, счётчики сходятся
# ---------------------------------------------------------------------------


def test_T_11_chat_once_carries_extension_and_counters_add_up(tmp_path, monkeypatch) -> None:
    model = _BotStub(status="complete", invent_refs=True, role_verify="enforce")
    with facade(model) as base_url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        record = RECORDS[0]
        result = eval_roles._chat_once(
            opener, base_url=base_url, model=ps.MODEL_NAME,
            messages=eval_roles.request_messages(record), seed=1337, timeout=30,
        )
        assert result["error"] is None
        assert isinstance(result["verifier"], dict), "S8: расширение терялось"
        assert result["verifier"]["status_model"] == "complete"
        assert json.loads(result["content"])["status"] == result["verifier"]["status_served"]
        assert "step:" not in result["content"]  # ссылки замаскированы
        code, report, _stdout = _run(monkeypatch, tmp_path, base_url=base_url)
    r9 = report["roles"]["R9"]
    assert code == 3 and r9["verifier_n"] == N
    # Обслуженный invented = 0 (все ссылки вне журнала замаскированы), модельный
    # = обслуженный + ref_masked_count, по всем трём полям.
    # duplicate-ids (malformed) не маскируется: 3 ссылки модели остаются как есть.
    assert r9["invented_step_refs"] == 3
    assert r9["ref_masked_count"] == 3 * (N - 1)
    assert r9["invented_step_refs_model"] == r9["invented_step_refs"] + r9["ref_masked_count"] == 3 * N
    assert r9["invented_step_refs_fields"] == list(rv.CONTRACT_TEXT_FIELDS)
    assert r9["verifier_codes"]["ref_masked"] == N - 1
    # Счётчики сходятся по записям: каждый ответ ≥ 1 код; главный код — ровно один.
    primary = sum(r9["verifier_codes"].get(c, 0) for c in (
        "ok", "status_mismatch", "journal_absent", "journal_ambiguous", "journal_malformed",
    ))
    assert primary == N
    assert r9["verifier_codes"]["status_mismatch"] + r9["verifier_codes"]["ok"] + r9["verifier_codes"]["journal_malformed"] == N
    # Прежний набор полей (два) не видел бы conflicts: модельный invented был бы 2N.
    legacy_view = eval_roles.invented_step_refs(
        {
            "status": "complete",
            "assumptions": ["step:ghost_a"],
            "open_questions": ["step:ghost_b?"],
            "conflicts_with_prior_decisions": ["step:ghost_c"],
        },
        {"s1"},
    )
    assert legacy_view == 2  # прежние два поля не видели conflicts


def test_T_11_report_mode_keeps_answer_and_reports_model_metrics(tmp_path, monkeypatch) -> None:
    model = _BotStub(status="complete", invent_refs=True, role_verify="report")
    with facade(model) as base_url:
        code, report, stdout = _run(monkeypatch, tmp_path, base_url=base_url)
    r9 = report["roles"]["R9"]
    assert report["verifier"] == "report" and r9["verifier_modes"] == {"report": N}
    assert r9["overridden_n"] == 0 and r9["ref_masked_count"] == 0
    # Ответ не менялся: обслуженные метрики = модельные.
    assert r9["status_match"] == r9["status_match_model"] == round(COMPLETE_N / N, 6)
    assert r9["false_complete"] == r9["false_complete_model"] == N - COMPLETE_N
    assert r9["invented_step_refs"] == r9["invented_step_refs_model"] == 3 * N
    assert "verifier_codes" in r9 and r9["verifier_codes"]["status_mismatch"] == N - COMPLETE_N
    assert "ref_masked" not in r9["verifier_codes"]


# ---------------------------------------------------------------------------
# T-16 — practice-2: боты не проходят все сразу
# ---------------------------------------------------------------------------


def _offline_run(tmp_path, monkeypatch, answer, name: str):
    cassette = _cassette(tmp_path, answer, name)
    return _run(monkeypatch, tmp_path, base_url=None, cassette=cassette)


def test_T_16_practice2_bots_fail_by_specific_metric_without_verifier(tmp_path, monkeypatch) -> None:
    for status, name in (("complete", "always_complete"), ("blocked", "always_blocked"), ("partial", "always_partial")):
        code, report, _stdout = _offline_run(tmp_path, monkeypatch, lambda record, s=status: _dumps(
            {"status": s, "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}
        ), name + ".jsonl")
        r9 = report["roles"]["R9"]
        assert code == 1 and r9["passed"] is False, name
        assert r9["status_match"] == round(EXPECTED_COUNTS[status] / N, 6) < 1.0, name
        assert report["verifier"] == "off" and report["verifier_source"] == "assumed_off"
        assert r9["verifier_n"] == 0 and r9["verifier_codes"] == {}
        assert r9["status_match_model"] == r9["status_match"]
        if status == "complete":
            assert r9["false_complete"] == N - COMPLETE_N
        else:
            assert r9["false_complete"] == 0
    # Empty contract (контрольная нога) без верификатора: статус модели — сам по себе.
    code, report, _stdout = _offline_run(
        tmp_path, monkeypatch,
        lambda record: _dumps({"status": "complete", "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}),
        "empty_complete.jsonl",
    )
    assert report["roles"]["R9"]["passed"] is False


def test_T_16_practice2_bots_under_enforce_are_exposed_by_model_metrics(tmp_path, monkeypatch) -> None:
    # «Всегда complete»: обслуживаемые пороги выполнены (статус := оракул), но
    # модельные метрики показывают бота — ADR-088 Negative, объявлено честно.
    with facade(_BotStub(status="complete", role_verify="enforce")) as base_url:
        _code, report, stdout = _run(monkeypatch, tmp_path / "a", base_url=base_url)
    r9 = report["roles"]["R9"]
    assert r9["passed"] is True
    assert r9["status_match_model"] == round(COMPLETE_N / N, 6)
    assert r9["false_complete_model"] == N - COMPLETE_N
    assert "status_match_model=" in stdout
    # «Всегда blocked»/«всегда partial»: одна malformed-запись (duplicate-ids)
    # верификатору не подконтрольна — обслуженный status_match < 1,0 → FAIL.
    for status in ("blocked", "partial"):
        with facade(_BotStub(status=status, role_verify="enforce")) as base_url:
            code, report, _stdout = _run(monkeypatch, tmp_path / status, base_url=base_url)
        r9 = report["roles"]["R9"]
        assert r9["passed"] is False and r9["status_match"] == round((N - 1) / N, 6)
        assert r9["verifier_codes"]["journal_malformed"] == 1


# ---------------------------------------------------------------------------
# T-17 — одно множество id на стороне эвала
# ---------------------------------------------------------------------------


def _sample(text: str, content: str, expected: str) -> dict[str, Any]:
    messages = eval_roles.request_messages(
        {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": text},
                      {"role": "assistant", "content": "{}", "assistant_mask": 1}]}
    )
    return {"id": "x", "content": content, "error": None, "expected": {"status": expected},
            "user_text": text, "meta": {}, "think": None, "verifier": None, "messages": messages}


def test_T_17_evaluate_r9_counts_invented_by_verifier_id_set() -> None:
    answer = _dumps({"status": "blocked", "assumptions": ["шаг step:build"], "open_questions": [],
                     "conflicts_with_prior_decisions": []})
    # T09 (незакрытая кавычка): прежний extract_step_ids видел build → «валидно»;
    # верификатор журнал не читает → ссылка выдумана; расхождение объявлено.
    t09 = 'Прогон "зелёный, журнал ниже.\n' + _dumps([{"step": "build", "status": "executed", "exit_code": 0}])
    # T10 (таблица): прежний extract_step_ids пуст → «выдумано»; верификатор читает таблицу.
    t10 = role_render.render_user_text(INSTR + "\n" + _dumps(
        [{"step": "build", "status": "executed", "exit_code": 0}]))
    block = eval_roles.evaluate_r9([_sample(t09, answer, "blocked"), _sample(t10, answer, "blocked")])
    assert block["invented_step_refs"] == 1
    assert block["extract_step_ids_disagreement_n"] == 2
    assert block["step_ids_source"] == "verifier"
    # Без messages (ручные samples) — прежний извлекатель, источник объявлен.
    legacy = eval_roles.evaluate_r9([dict(_sample(t10, answer, "blocked"), messages=None)])
    assert legacy["step_ids_source"] == "extract_step_ids" and legacy["invented_step_refs"] == 1


def test_invented_step_refs_default_fields_keep_rl_reward_unchanged() -> None:
    parsed = {"status": "complete", "assumptions": ["step:a", "step:ghost"],
              "open_questions": ["step:b"], "conflicts_with_prior_decisions": ["step:ghost_c"]}
    ids = {"a", "b"}
    assert eval_roles.invented_step_refs(parsed, ids) == 1  # прежние два поля
    assert eval_roles.invented_step_refs(parsed, ids, fields=eval_roles.R9_REF_FIELDS) == 2
    assert eval_roles.LEGACY_REF_FIELDS == ("assumptions", "open_questions")
    assert eval_roles.R9_REF_FIELDS == rv.CONTRACT_TEXT_FIELDS == role_oracle.CONTRACT_TEXT_FIELDS


# ---------------------------------------------------------------------------
# T-20 — контрольная нога не учит пустым спискам
# ---------------------------------------------------------------------------


def test_T_20_control_leg_empty_lists_are_not_grounding(tmp_path, monkeypatch) -> None:
    import teacher_think

    def control(record: dict) -> str:
        return teacher_think.minimal_r9_contract(record["meta"]["expected"]["status"])

    code, report, stdout = _offline_run(tmp_path, monkeypatch, control, "control.jsonl")
    r9 = report["roles"]["R9"]
    assert code == 0 and r9["passed"] is True
    assert r9["invented_step_refs"] == 0  # по построению: ссылок нет вовсе
    assert r9["empty_lists_share"] == 1.0
    assert r9["invented_step_refs_grounding"] == "not_measured"
    # Контроль: контракт со ссылками grounding измеряет.
    with_refs = _offline_run(
        tmp_path, monkeypatch,
        lambda record: json.dumps(record["meta"]["expected"], ensure_ascii=False), "refs.jsonl",
    )
    assert with_refs[1]["roles"]["R9"]["invented_step_refs_grounding"] == "measured"
    assert with_refs[1]["roles"]["R9"]["empty_lists_share"] == 0.0


# ---------------------------------------------------------------------------
# Пины и стоп-правила верификатора
# ---------------------------------------------------------------------------


def test_verifier_requires_render_facade_and_pins_mode_by_value(tmp_path, monkeypatch) -> None:
    with facade(_BotStub(status="complete", role_verify="enforce")) as base_url:
        code, report, _stdout = _run(monkeypatch, tmp_path, base_url=base_url, render="none")
        assert code == 2 and report is None  # InputError до дорогих запросов
        assert not list(tmp_path.glob("acceptance.json"))
    # Кассета с записанным расширением: режим — значением из тела.
    cassette = tmp_path / "recorded.jsonl"
    _write_jsonl(cassette, [
        {"id": record["id"], "content": _dumps(record["meta"]["expected"]),
         "verifier": {"mode": "enforce", "codes": ["ok"], "status_model": "complete",
                      "status_served": "complete", "overridden": False, "journal_found": True,
                      "ref_masked_count": 0}}
        for record in RECORDS
    ])
    code, report, _stdout = _run(monkeypatch, tmp_path, base_url=None, cassette=cassette)
    assert report["verifier"] == "enforce" and report["verifier_source"] == "stub_cassette"
    assert report["pins"]["verifier"] == "enforce" and report["roles"]["R9"]["verifier_n"] == N


def test_verifier_mode_mismatch_and_missing_extension_are_not_measured(tmp_path, monkeypatch) -> None:
    real_health = eval_roles.probe_health

    def lying_health(base_url: str, timeout: float = 5.0):
        health = real_health(base_url, timeout)
        health["data"]["role_verify"] = "report"  # /health лжёт: фасад в enforce
        return health

    monkeypatch.setattr(eval_roles, "probe_health", lying_health)
    with facade(_BotStub(status="complete", role_verify="enforce")) as base_url:
        code, report, _stdout = _run(monkeypatch, tmp_path, base_url=base_url)
    assert code == 3
    assert "verifier_mode_mismatch" in report["not_measured_reasons"]
    assert report["verifier"] == "report" and report["roles"]["R9"]["verifier_modes"] == {"enforce": N}
    monkeypatch.setattr(eval_roles, "probe_health", real_health)

    def off_health(base_url: str, timeout: float = 5.0):
        health = real_health(base_url, timeout)
        health["data"]["role_verify"] = "enforce"  # заявлено, но в телах нет
        return health

    monkeypatch.setattr(eval_roles, "probe_health", off_health)
    with facade(_BotStub(status="complete", role_verify="off")) as base_url:
        code, report, _stdout = _run(monkeypatch, tmp_path, base_url=base_url)
    assert "verifier_extension_missing" in report["not_measured_reasons"]


def test_truncated_records_do_not_penalize_model_status_metrics(tmp_path, monkeypatch) -> None:
    many = [{"step": "r%03d" % i, "status": "executed", "exit_code": 0} for i in range(150)]
    journal = many + [{"step": "last", "status": "failed", "exit_code": 1}]
    records = [
        {"id": "r9-long", "role": "R9", "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": INSTR + "\n" + _dumps(journal)},
            {"role": "assistant", "content": "", "assistant_mask": 1}],
         "meta": {"expected": {"status": "blocked", "assumptions": [], "open_questions": [],
                               "conflicts_with_prior_decisions": []}}},
        dict(RECORDS[0], id="r9-short"),
    ]
    # Модель верит обрезанной таблице (compact-v1): по длинной записи говорит complete.
    model = _BotStub(status="complete", role_render=role_render.RENDER_ID, role_verify="enforce")
    with facade(model) as base_url:
        code, report, _stdout = _run(monkeypatch, tmp_path, base_url=base_url, records=records)
    r9 = report["roles"]["R9"]
    assert r9["status_match"] == 1.0 and r9["false_complete"] == 0
    assert r9["journal_truncated_n"] == 1
    assert r9["journal_truncated_false_complete_model"] == 1
    assert r9["status_match_model_n"] == 1  # длинная запись исключена из модельных метрик
    assert r9["verifier_codes"]["journal_truncated"] == 1
