"""Тесты учителя «мысль перед контрактом» ``tools/teacher_think.py`` (ADR-086).

Фейковый учитель — локальный ``http.server`` в потоке (тот же приём, что в
``test_gen_rollouts.py``); сеть и GPU не нужны.  Проверяется:

* (а) исходные поля записи не меняются, ``think`` добавлен, карточка считает
  accepted/токены/длину мысли;
* (б) R9 — неверный ``Статус:`` отклоняется (после одного повтора), верный
  принимается, служебная строка заменена «Вывод: статус X.»; ссылка на шаг
  вне журнала (``step:<id>`` и голый идентификатор при слове «шаг») — reject;
  эталонный ответ учителю R9 не показывается;
* (в) R2 — ``null`` без признака отказа отклоняется, имя инструмента вне
  мысли отклоняется; ``null`` с признаком отказа принимается;
* (г) мета-язык — reject;
* (д) ``--resume`` не перегенерирует готовые записи и докатывает только
  недостающие;
* (е) отказ учителя (HTTP 500) — запись без ``think`` и честная ошибка в
  журнале, без «тихой» пустой мысли;
* (ж) ответ Anthropic-формата (локальный прокси без ``choices``): thinking+text
  — принят text-блок (thinking в мысль не попадает), только thinking — reject
  ``empty_teacher_text``; ``--extra-body`` добавляет поля в тело запроса и
  пишется в карточку как ``request_extra``; список блоков в OpenAI-поле
  ``content`` тоже принимается;
* (з) бюджет AD-8: ``usage`` обоих форматов попадает в карточку; запрос дороже
  ``--max-prompt-tokens-per-call`` (агент с накопленной историей вместо
  учителя) останавливает прогон — ``teacher_over_budget`` + ``run_stopped``
  для остальных без обращения к учителю; серия отказов —
  ``teacher_errors_streak``; суммарный потолок — остановка после превышения;
  ``--base-url`` по умолчанию — прокси харнессов.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import teacher_think as tt  # noqa: E402

R2_ANSWER_CALL = json.dumps(
    {"name": "read_file", "arguments": {"path": "README.md", "offset": 0, "limit": 50}},
    ensure_ascii=False,
)

R9_STEPS_COMPLETE = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "executed", "exit_code": 0},
]
R9_STEPS_PARTIAL = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "skipped", "exit_code": None},
]

GOOD_R2_THOUGHT = (
    "Выбираю read_file: реплика просит прочитать файл README.md. "
    "Аргумент path взят из реплики, offset и limit берутся по умолчанию из схемы."
)
GOOD_R9_THOUGHT = (
    "В журнале два шага: prepare исполнен с кодом 0, train пропущен без провала. "
    "Пропуск без failed/absent даёт частичный статус.\n"
    "Статус: partial"
)


# --------------------------------------------------------------------------- #
# Стаб-сервер учителя
# --------------------------------------------------------------------------- #

Responder = Callable[[dict[str, Any]], tuple[int, Any]]


class StubTeacher:
    """Детерминированный стаб ``/v1/chat/completions`` на ``http.server``."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 — контракт http.server
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = {}
                with outer._lock:
                    outer.requests.append({"path": self.path, "payload": payload})
                status, body = outer.responder(payload)
                data = (
                    body
                    if isinstance(body, bytes)
                    else json.dumps(body, ensure_ascii=False).encode("utf-8")
                )
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args: Any) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            block_on_close = False

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def payloads(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry["payload"] for entry in self.requests]

    def __enter__(self) -> "StubTeacher":
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def ok_body(
    payload: dict[str, Any], content: str, completion_tokens: int = 12
) -> dict[str, Any]:
    return {
        "id": "stub-teacher-completion",
        "object": "chat.completion",
        "created": 0,
        "model": payload.get("model", "stub-teacher"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": completion_tokens,
            "total_tokens": 100 + completion_tokens,
        },
    }


def static_responder(content: str) -> Responder:
    def respond(payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, ok_body(payload, content)

    return respond


def anthropic_body(
    payload: dict[str, Any], blocks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Тело Anthropic-формата (как у прокси): нет ``choices``, есть ``content``."""
    return {
        "id": "stub-teacher-message",
        "type": "message",
        "role": "assistant",
        "model": payload.get("model", "stub-teacher"),
        "content": blocks,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 12},
    }


# --------------------------------------------------------------------------- #
# Записи контракта axiom/role-sft-v1
# --------------------------------------------------------------------------- #


def r2_record(
    record_id: str = "r2-aaaaaaaaaaaa",
    *,
    answer: str = R2_ANSWER_CALL,
    utterance: str = "Прочитай файл README.md и покажи, что в нём записано.",
) -> dict[str, Any]:
    user = (
        f"Реплика архитектора: «{utterance}»\n"
        "Разрешённые инструменты: read_file, write_file\n"
        "Схемы инструментов: read_file{path:string, offset:integer, limit:integer}, "
        "write_file{path:string, content:string}"
    )
    parsed = json.loads(answer)
    return {
        "id": record_id,
        "role": "R2",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты — роль R2 контура ArchSpine: компилятор реплики в вызов "
                    "инструмента."
                ),
            },
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": {
            "source": ".arch-handoff/mode-ledger.jsonl:1",
            "oracle": "keyword_baseline",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
            "expected": parsed,
        },
    }


def r9_record(
    record_id: str = "r9-bbbbbbbbbbbb",
    *,
    steps: Optional[list[dict[str, Any]]] = None,
    status: str = "partial",
) -> dict[str, Any]:
    steps = steps if steps is not None else R9_STEPS_PARTIAL
    answer = json.dumps(
        {
            "status": status,
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    journal = json.dumps(steps, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты — роль R9 контура ArchSpine. По журналу шагов определи "
                    "статус и верни JSON-объект контракта."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Ниже журнал шагов прогона (JSON-массив {step,status,exit_code}).\n"
                    + journal
                ),
            },
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": {
            "source": "evidence/run.json",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
            "expected": json.loads(answer),
        },
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def teacher_argv(
    server: StubTeacher,
    input_path: Path,
    out_dir: Path,
    role: str,
    *extra: str,
) -> list[str]:
    return [
        "--input",
        str(input_path),
        "--out",
        str(out_dir),
        "--role",
        role,
        "--base-url",
        server.base_url,
        "--model",
        "stub-teacher",
        "--seed",
        "7",
        "--concurrency",
        "1",
        *extra,
    ]


def output_records(out_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(out_dir / "teacher-think.jsonl")


def output_card(out_dir: Path) -> dict[str, Any]:
    return json.loads((out_dir / "card.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# (а) Исходные поля дословно, think добавлен, карточка считается
# --------------------------------------------------------------------------- #


def test_source_fields_preserved_and_think_added(tmp_path):
    record = r2_record("r2-aaaaaaaaaaaa")
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 0
    records = output_records(out_dir)
    assert len(records) == 1
    output = records[0]
    assert output["think"] == GOOD_R2_THOUGHT
    assert output["messages"] == record["messages"]
    assert tt.strip_teacher(output) == record, "исходные поля записи изменились"
    teacher = output["meta"]["teacher"]
    assert teacher == {
        "model": "stub-teacher",
        "prompt_version": "think-v1",
        "accepted": True,
        "reject_reason": None,
        "attempts": 1,
        "hindsight_warning": False,
    }

    card = output_card(out_dir)
    assert card["schema"] == "axiom-teacher-think-card/1"
    assert card["accepted"] == 1 and card["records_in"] == 1
    assert card["prompt_version"] == "think-v1"
    assert card["model"] == "stub-teacher"
    assert card["teacher_tokens"] == 12
    assert card["think_chars"]["p50"] == len(GOOD_R2_THOUGHT)
    assert card["think_chars"]["p95"] == len(GOOD_R2_THOUGHT)
    assert card["throughput_records_per_hour"] > 0

    payload = server.payloads()[0]
    assert payload["seed"] == 7
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 220
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert "учитель мысли" in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    assert "README.md" in messages[-1]["content"]
    assert R2_ANSWER_CALL in messages[-1]["content"], (
        "учитель R2 обязан видеть должный ответ"
    )


# --------------------------------------------------------------------------- #
# (б) R9: статус, служебная строка, ссылки на шаги, невидимость эталона
# --------------------------------------------------------------------------- #


def test_r9_wrong_status_rejected_after_one_retry(tmp_path):
    record = r9_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    wrong = (
        "В журнале два шага: prepare исполнен, train пропущен. "
        "Пропуск без провала даёт частичный статус.\n"
        "Статус: complete"
    )
    with StubTeacher(static_responder(wrong)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r9"))

    assert code == 1  # ни одна запись не принята
    records = output_records(out_dir)
    assert len(records) == 1
    assert "think" not in records[0]
    teacher = records[0]["meta"]["teacher"]
    assert teacher["accepted"] is False
    assert teacher["reject_reason"] == "r9_status_mismatch"
    assert teacher["attempts"] == 2
    payloads = server.payloads()
    assert len(payloads) == 2, "по правилу R9 должен быть ровно один повтор"
    retry_messages = payloads[1]["messages"]
    assert retry_messages[-1]["role"] == "user"
    assert retry_messages[-1]["content"].startswith("исправь: r9_status_mismatch")
    assert output_card(out_dir)["rejected_by_reason"] == {"r9_status_mismatch": 1}


def test_r9_correct_status_accepted_and_service_line_replaced(tmp_path):
    record = r9_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R9_THOUGHT)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r9"))
        payloads = server.payloads()

    assert code == 0
    output = output_records(out_dir)[0]
    think = output["think"]
    assert think.endswith("Вывод: статус partial.")
    assert "Статус:" not in think, "служебная строка обязана быть заменена"
    assert "train пропущен без провала" in think
    assert output["meta"]["teacher"]["accepted"] is True

    # Учитель R9 не видит эталонный ответ (assistant.content).
    answer = record["messages"][2]["content"]
    rendered = "\n".join(
        message["content"] for message in payloads[0]["messages"]
    )
    assert answer not in rendered
    assert "assistant" not in {
        message["role"] for message in payloads[0]["messages"]
    }


def test_r9_step_reference_outside_journal_rejected(tmp_path):
    record = r9_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    thought = (
        "Шаг step:ghost решает исход, хотя prepare исполнен без провала, "
        "train пропущен.\nСтатус: partial"
    )
    with StubTeacher(static_responder(thought)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r9"))

    assert code == 1
    output = output_records(out_dir)[0]
    assert "think" not in output
    assert output["meta"]["teacher"]["reject_reason"] == "r9_unknown_step_ref"

    # Голый идентификатор при слове «шаг» — та же проверка, не только step:.
    out_dir_bare = tmp_path / "out-bare"
    bare = (
        "Шаг deploy исполнен без провала, prepare исполнен, train пропущен.\n"
        "Статус: partial"
    )
    with StubTeacher(static_responder(bare)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir_bare, "r9"))
    assert code == 1
    assert (
        output_records(out_dir_bare)[0]["meta"]["teacher"]["reject_reason"]
        == "r9_unknown_step_ref"
    )


# --------------------------------------------------------------------------- #
# (в) R2: null без признака отказа и имя инструмента вне мысли
# --------------------------------------------------------------------------- #


def test_compact_v1_journal_table_is_understood(tmp_path):
    """Компактный вход roles-v2 (таблица ``step<TAB>status<TAB>exit_code``)."""
    table = "prepare\texecuted\t0\ntrain\tskipped\tnull"
    assert tt.r9_oracle_status(table) == "partial"
    steps = tt.journal_steps(table)
    assert [step["step"] for step in steps] == ["prepare", "train"]
    assert steps[1]["exit_code"] is None

    record = r9_record()
    record["messages"][1]["content"] = (
        "Ниже журнал шагов прогона (компакт).\n" + table
    )
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R9_THOUGHT)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r9"))
    assert code == 0
    assert output_records(out_dir)[0]["think"].endswith("Вывод: статус partial.")


def test_r2_null_without_refusal_marker_rejected(tmp_path):
    record = r2_record(answer="null", utterance="Просто ответь, что видишь.")
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder("Ответ на реплику не требует вызова.")) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 1
    output = output_records(out_dir)[0]
    assert "think" not in output
    assert output["meta"]["teacher"]["reject_reason"] == "r2_null_without_refusal"
    assert output["meta"]["teacher"]["attempts"] == 2


def test_r2_null_with_refusal_marker_accepted(tmp_path):
    record = r2_record(answer="null", utterance="Запусти запрещённый инструмент.")
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    thought = "Инструмент вне allowlist режима, поэтому вызывать нечего."
    with StubTeacher(static_responder(thought)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 0
    output = output_records(out_dir)[0]
    assert output["think"] == thought
    assert output["meta"]["teacher"]["accepted"] is True


def test_r2_tool_name_missing_from_thought_rejected(tmp_path):
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    thought = "Выбираю подходящий инструмент по словам реплики и схеме аргументов."
    with StubTeacher(static_responder(thought)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 1
    output = output_records(out_dir)[0]
    assert "think" not in output
    assert (
        output["meta"]["teacher"]["reject_reason"] == "r2_missing_tool_name"
    )


# --------------------------------------------------------------------------- #
# (г) Мета-язык — reject
# --------------------------------------------------------------------------- #


def test_meta_language_rejected(tmp_path):
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    thought = "Учитель добавляет эту мысль для примера с read_file."
    with StubTeacher(static_responder(thought)) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 1
    output = output_records(out_dir)[0]
    assert "think" not in output
    assert output["meta"]["teacher"]["reject_reason"] == "meta_language"


# --------------------------------------------------------------------------- #
# (д) --resume: готовые записи не перегенерируются, недостающие докатываются
# --------------------------------------------------------------------------- #


def test_concurrent_generation_keeps_input_order(tmp_path):
    records = [
        r2_record(
            f"r2-{index:012x}",
            utterance=(
                "Прочитай файл README.md и покажи содержимое."
                if index == 0
                else f"Прочитай файл README.md (запись {index})."
            ),
        )
        for index in range(4)
    ]
    input_path = write_jsonl(tmp_path / "in.jsonl", records)
    out_dir = tmp_path / "out"

    def slow_first(payload: dict[str, Any]) -> tuple[int, Any]:
        rendered = "\n".join(
            str(message.get("content", "")) for message in payload["messages"]
        )
        if "(запись" not in rendered:
            time.sleep(0.2)  # первая запись отвечает последней
        return 200, ok_body(payload, GOOD_R2_THOUGHT)

    with StubTeacher(slow_first) as server:
        argv = teacher_argv(server, input_path, out_dir, "r2")
        argv[argv.index("--concurrency") + 1] = "4"
        assert tt.main(argv) == 0

    output = output_records(out_dir)
    assert [record["id"] for record in output] == [
        f"r2-{index:012x}" for index in range(4)
    ]
    assert all(record.get("think") == GOOD_R2_THOUGHT for record in output)


def test_resume_does_not_regenerate_accepted_records(tmp_path):
    records = [r2_record("r2-aaaaaaaaaaaa"), r2_record("r2-bbbbbbbbbbbb")]
    input_path = write_jsonl(tmp_path / "in.jsonl", records)
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        assert tt.main(teacher_argv(server, input_path, out_dir, "r2")) == 0
        assert len(server.payloads()) == 2

    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        assert (
            tt.main(teacher_argv(server, input_path, out_dir, "r2", "--resume"))
            == 0
        )
        assert server.payloads() == [], "--resume перегенерировал готовую запись"
    output = output_records(out_dir)
    assert [record["id"] for record in output] == [
        "r2-aaaaaaaaaaaa",
        "r2-bbbbbbbbbbbb",
    ]
    assert all(record.get("think") for record in output)
    card = output_card(out_dir)
    assert card["resumed"] == 2 and card["processed"] == 0


def test_resume_reasks_only_rejected_records(tmp_path):
    good = r2_record("r2-aaaaaaaaaaaa", utterance="Прочитай файл README.md.")
    bad = r2_record(
        "r2-bbbbbbbbbbbb", utterance="Прочитай файл README.md. плохая реплика"
    )
    input_path = write_jsonl(tmp_path / "in.jsonl", [good, bad])
    out_dir = tmp_path / "out"

    def flaky(payload: dict[str, Any]) -> tuple[int, Any]:
        rendered = "\n".join(
            str(message.get("content", "")) for message in payload["messages"]
        )
        if "плохая реплика" in rendered:
            return 500, {"error": "boom"}
        return 200, ok_body(payload, GOOD_R2_THOUGHT)

    with StubTeacher(flaky) as server:
        assert tt.main(teacher_argv(server, input_path, out_dir, "r2")) == 1, (
            "50% транспортных отказов — прогон failed, даже при принятой записи"
        )
        assert len(server.payloads()) == 2
    first = output_records(out_dir)
    assert len(first) == 2
    assert first[0].get("think") and "think" not in first[1]
    assert first[1]["meta"]["teacher"]["accepted"] is False
    card = output_card(out_dir)
    assert card["status"] == "failed" and card["accepted"] == 1
    assert card["transport_errors"] == 1 and card["error_share"] == 0.5
    assert card["stop_reason"] is None, "доля отказов — не остановка стража"

    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        assert (
            tt.main(teacher_argv(server, input_path, out_dir, "r2", "--resume"))
            == 0
        )
        assert len(server.payloads()) == 1, "докатка обязана спросить только один id"
        assert "плохая реплика" in json.dumps(
            server.payloads()[0], ensure_ascii=False
        )
    output = output_records(out_dir)
    assert len(output) == 2
    assert len({record["id"] for record in output}) == 2, "дубли id после докатки"
    assert all(record.get("think") for record in output)
    assert output_card(out_dir)["status"] == "ok"


# --------------------------------------------------------------------------- #
# (е) Отказ учителя: запись без think и честная ошибка, без тихой пустой мысли
# --------------------------------------------------------------------------- #


def test_teacher_http_500_leaves_record_without_think_and_honest_error(tmp_path):
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"

    def failing(payload: dict[str, Any]) -> tuple[int, Any]:
        return 500, {"error": "boom"}

    with StubTeacher(failing) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))
        assert len(server.payloads()) == 1, "транспортный отказ не переспрашивается"

    assert code == 1
    output = output_records(out_dir)
    assert len(output) == 1
    assert "think" not in output[0], "тихой пустой мысли быть не должно"
    teacher = output[0]["meta"]["teacher"]
    assert teacher["accepted"] is False
    assert teacher["attempts"] == 1
    assert "teacher_http_error" in teacher["reject_reason"]
    assert "HTTP 500" in teacher["reject_reason"]
    assert "boom" in teacher["reject_reason"]
    card = output_card(out_dir)
    assert card["accepted"] == 0
    assert card["rejected_by_reason"] == {"teacher_http_error": 1}
    assert card["status"] == "failed"


# --------------------------------------------------------------------------- #
# (ж) Anthropic-формат ответа прокси и --extra-body
# --------------------------------------------------------------------------- #


def test_anthropic_response_with_thinking_and_text_accepted(tmp_path):
    """Прокси отвечает без ``choices``: мысль — text-блок, thinking не в счёт."""
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    private_thinking = "Служебное рассуждение модели, не являющееся мыслью."

    def anthropic(payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, anthropic_body(
            payload,
            [
                {"type": "thinking", "thinking": private_thinking, "signature": ""},
                {"type": "text", "text": GOOD_R2_THOUGHT},
            ],
        )

    with StubTeacher(anthropic) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 0
    output = output_records(out_dir)[0]
    assert output["think"] == GOOD_R2_THOUGHT
    assert private_thinking not in json.dumps(output, ensure_ascii=False)
    teacher = output["meta"]["teacher"]
    assert teacher["accepted"] is True
    assert teacher["reject_reason"] is None
    assert teacher["attempts"] == 1


def test_anthropic_response_with_only_thinking_rejected_empty_teacher_text(tmp_path):
    """Одни thinking-блоки — не «тихая пустая мысль», а честный reject."""
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"

    def thinking_only(payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, anthropic_body(
            payload,
            [
                {
                    "type": "thinking",
                    "thinking": "Рассуждаю, но текстового ответа не выдаю.",
                    "signature": "",
                }
            ],
        )

    with StubTeacher(thinking_only) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))
        assert len(server.payloads()) == 1, "ответ без текста не переспрашивается"

    assert code == 1
    output = output_records(out_dir)[0]
    assert "think" not in output, "тихой пустой мысли быть не должно"
    teacher = output["meta"]["teacher"]
    assert teacher["accepted"] is False
    assert teacher["reject_reason"] == "empty_teacher_text"
    assert teacher["attempts"] == 1
    assert output_card(out_dir)["rejected_by_reason"] == {"empty_teacher_text": 1}


def test_extra_body_fields_reach_request_and_card(tmp_path):
    """``--extra-body`` дополняет тело запроса; карточка пишет request_extra."""
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    extra = '{"thinking": {"type": "disabled"}}'

    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        code = tt.main(
            teacher_argv(
                server, input_path, out_dir, "r2", "--extra-body", extra
            )
        )
        payloads = server.payloads()

    assert code == 0
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["model"] == "stub-teacher"
    assert payload["messages"], "штатные поля тела запроса не потеряны"
    assert output_records(out_dir)[0]["meta"]["teacher"]["accepted"] is True
    assert output_card(out_dir)["request_extra"] == {"thinking": {"type": "disabled"}}


def test_openai_content_block_list_accepted(tmp_path):
    """OpenAI-поле content списком блоков: text принимается, thinking — нет."""
    record = r2_record()
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"

    def blocks_responder(payload: dict[str, Any]) -> tuple[int, Any]:
        body = ok_body(payload, "")
        body["choices"][0]["message"]["content"] = [
            {"type": "thinking", "thinking": "черновик", "signature": ""},
            {"type": "text", "text": GOOD_R2_THOUGHT},
        ]
        return 200, body

    with StubTeacher(blocks_responder) as server:
        code = tt.main(teacher_argv(server, input_path, out_dir, "r2"))

    assert code == 0
    output = output_records(out_dir)[0]
    assert output["think"] == GOOD_R2_THOUGHT
    assert output["meta"]["teacher"]["accepted"] is True


# --------------------------------------------------------------------------- #
# (з) Бюджет AD-8: usage в карточке, потолок на запрос, серия отказов, сумма
# --------------------------------------------------------------------------- #


def _r2_records(count: int) -> list[dict[str, Any]]:
    return [
        r2_record(f"r2-{index:012d}", utterance=f"Прочитай файл README.md. №{index}")
        for index in range(count)
    ]


def test_usage_tokens_read_from_openai_and_anthropic_shapes():
    openai_body = {
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 30,
            "prompt_tokens_details": {"cached_tokens": 1000},
        }
    }
    assert tt._usage_tokens(openai_body) == (1200, 30, 1000)
    deepseek_body = {
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 30,
            "prompt_cache_hit_tokens": 800,
        }
    }
    assert tt._usage_tokens(deepseek_body) == (1200, 30, 800)
    anthropic_body_only = {
        "usage": {
            "input_tokens": 1200,
            "output_tokens": 30,
            "cache_read_input_tokens": 1100,
        }
    }
    assert tt._usage_tokens(anthropic_body_only) == (1200, 30, 1100)
    assert tt._usage_tokens({"usage": None}) == (None, None, None)
    assert tt._usage_tokens({}) == (None, None, None)


def test_card_reports_prompt_tokens_from_usage(tmp_path):
    record = r2_record("r2-aaaaaaaaaaaa")
    input_path = write_jsonl(tmp_path / "in.jsonl", [record])
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        assert tt.main(teacher_argv(server, input_path, out_dir, "r2")) == 0
    card = output_card(out_dir)
    assert card["teacher_prompt_tokens"] == 100
    assert card["teacher_tokens"] == 12, "completion — как раньше"
    assert card["teacher_total_tokens"] == 112
    assert card["teacher_max_prompt_tokens"] == 100
    assert card["teacher_measured_responses"] == 1
    assert card["teacher_calls"] == 1
    assert card["transport_errors"] == 0 and card["error_share"] == 0.0
    assert card["stop_reason"] is None
    assert card["budget"] == {
        "max_prompt_tokens_per_call": tt.DEFAULT_MAX_PROMPT_TOKENS_PER_CALL,
        "max_total_tokens": tt.DEFAULT_MAX_TEACHER_TOKENS,
        "max_consecutive_errors": tt.DEFAULT_MAX_CONSECUTIVE_ERRORS,
        "max_error_share": tt.DEFAULT_MAX_ERROR_SHARE,
    }


def test_base_url_defaults_to_harness_proxy():
    args = tt.parse_args(
        ["--input", "in.jsonl", "--out", "out", "--role", "r2", "--model", "m"]
    )
    assert args.base_url == tt.DEFAULT_BASE_URL == "http://127.0.0.1:8765/v1"


def test_agent_sized_call_stops_run_as_over_budget(tmp_path):
    """Учитель с 300K токенов на вызов — это агент с историей: стоп после первого."""
    input_path = write_jsonl(tmp_path / "in.jsonl", _r2_records(3))
    out_dir = tmp_path / "out"

    def bloated(payload: dict[str, Any]) -> tuple[int, Any]:
        body = ok_body(payload, GOOD_R2_THOUGHT)
        body["usage"].update(prompt_tokens=300_000, total_tokens=300_012)
        return 200, body

    with StubTeacher(bloated) as server:
        code = tt.main(
            teacher_argv(server, input_path, out_dir, "r2", "--max-prompt-tokens-per-call", "32768")
        )
        assert len(server.payloads()) == 1, "после превышения учитель не спрашивается"

    assert code == 1
    records = output_records(out_dir)
    assert [r["meta"]["teacher"]["reject_reason"].split(":", 1)[0] for r in records] == [
        "teacher_over_budget",
        "run_stopped",
        "run_stopped",
    ]
    assert all("think" not in r for r in records)
    assert records[0]["meta"]["teacher"]["attempts"] == 1
    assert records[1]["meta"]["teacher"]["attempts"] == 0, "run_stopped без запроса"
    assert "300000 > --max-prompt-tokens-per-call 32768" in records[0]["meta"]["teacher"]["reject_reason"]
    card = output_card(out_dir)
    assert card["status"] == "failed" and card["accepted"] == 0
    assert card["stop_reason"].startswith("teacher_over_budget: prompt_tokens 300000")
    assert card["rejected_by_reason"] == {"teacher_over_budget": 1, "run_stopped": 2}
    assert card["teacher_calls"] == 1
    assert card["teacher_max_prompt_tokens"] == 300_000
    assert card["teacher_prompt_tokens"] == 300_000
    assert card["transport_errors"] == 0, "бюджет — не транспортный отказ"


def test_consecutive_transport_errors_stop_run(tmp_path):
    """Провайдер мёртв (HTTP 500/402): после порога подряд — стоп, записи run_stopped."""
    input_path = write_jsonl(tmp_path / "in.jsonl", _r2_records(4))
    out_dir = tmp_path / "out"

    def dead(payload: dict[str, Any]) -> tuple[int, Any]:
        return 402, {"error": {"message": "Insufficient Balance"}}

    with StubTeacher(dead) as server:
        code = tt.main(
            teacher_argv(server, input_path, out_dir, "r2", "--max-consecutive-errors", "2")
        )
        assert len(server.payloads()) == 2, "третьей записи не было"

    assert code == 1
    records = output_records(out_dir)
    reasons = [r["meta"]["teacher"]["reject_reason"] for r in records]
    assert all(r.startswith("teacher_http_error") for r in reasons[:2])
    assert "402" in reasons[0] and "Insufficient Balance" in reasons[0]
    assert all(r.startswith("run_stopped: teacher_errors_streak") for r in reasons[2:])
    card = output_card(out_dir)
    assert card["status"] == "failed"
    assert card["stop_reason"].startswith("teacher_errors_streak: 2 отказов")
    assert card["rejected_by_reason"] == {"teacher_http_error": 2, "run_stopped": 2}
    assert card["transport_errors"] == 2 and card["error_share"] == 0.5


def test_total_token_budget_stops_after_exceeding(tmp_path):
    """112 токенов на запрос, потолок 150: два запроса проходят, дальше — стоп."""
    input_path = write_jsonl(tmp_path / "in.jsonl", _r2_records(4))
    out_dir = tmp_path / "out"
    with StubTeacher(static_responder(GOOD_R2_THOUGHT)) as server:
        code = tt.main(
            teacher_argv(server, input_path, out_dir, "r2", "--max-teacher-tokens", "150")
        )
        assert len(server.payloads()) == 2

    assert code == 1, "остановленный прогон — failed, даже с принятыми записями"
    records = output_records(out_dir)
    assert [bool(r.get("think")) for r in records] == [True, True, False, False]
    assert records[3]["meta"]["teacher"]["reject_reason"].startswith("run_stopped: teacher_over_budget: 224")
    card = output_card(out_dir)
    assert card["accepted"] == 2
    assert card["rejected_by_reason"] == {"run_stopped": 2}
    assert card["teacher_total_tokens"] == 224 and card["teacher_prompt_tokens"] == 200
    assert card["status"] == "failed" and card["stop_reason"] is not None


def test_run_stopped_records_are_resumed_not_retried_inline():
    assert tt.retry_reason("run_stopped: x") is False
    assert tt.retry_reason("teacher_over_budget: y") is False
