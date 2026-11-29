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
  ``content`` тоже принимается.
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
        assert tt.main(teacher_argv(server, input_path, out_dir, "r2")) == 0
        assert len(server.payloads()) == 2
    first = output_records(out_dir)
    assert len(first) == 2
    assert first[0].get("think") and "think" not in first[1]
    assert first[1]["meta"]["teacher"]["accepted"] is False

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
