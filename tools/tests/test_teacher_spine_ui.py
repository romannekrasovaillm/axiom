"""Тесты OpenAI-совместимого шлюза к инстансу ArchSpine UI (ADR-086).

Фейковый инстанс — ``ThreadingHTTPServer`` в потоке (тот же приём, что в
``tools/tests/test_teacher_think.py``); сеть и GPU не нужны, трафик только по
loopback.  SSE-ответ собран из fixtures: ``hello`` → ``tool_start`` →
``tool_end`` → ``turn_done{answer, status:"ok"}``.  Как и живой инстанс,
фейк нумерует ходы (``turn-N`` в ответе ``POST /messages`` и в
``turn_done``) и реплеит всю историю сессии при каждой подписке на SSE.

Проверяется:

* (а) шлюз возвращает ``turn_done.answer`` в ``choices[0].message.content``;
  текст запроса — system + пустая строка + user; usage помечен оценкой;
* (б) токен уходит только заголовком ``X-Spine-Token`` и не попадает ни в
  путь/тело запросов к инстансу, ни в лог, ни в ответ шлюза;
* (в) 401 инстанса → 502 с текстом причины (без токена);
* (г) ``turn_done`` со ``status: cancelled`` → 502;
* (д) таймаут хода → ``POST /cancel`` сессии + 502, следующая сессия
  создаётся заново;
* (е) поле ``model`` запроса уходит в ``POST /api/sessions/{id}/model``;
* (ж) ``--selftest`` зелёный без сети;
* (з) ``--probe`` печатает ``models`` и пробный ответ; текст ошибки 400
  инстанса пробрасывается в отчёт;
* (и) сессия переиспользуется по умолчанию и пересоздаётся при
  ``--fresh-session-each``;
* (к) SSE реплеит историю: ``turn_done`` прошлого хода не принимается за
  ответ текущего — ответ сопоставляется с ``item.id`` принятого хода;
* (л) идентификатор хода в ``turn_done`` может быть числовым полем ``turn``;
* (м) ответ ``POST /messages`` без ``item.id`` — fail-closed (502), а не
  «первый попавшийся turn_done»;
* (н) отменённый ``turn_done`` из реплея не мешает ответу нового хода.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import teacher_spine_ui as ts  # noqa: E402

#: Заглушка токена: не секрет, в реальный контур не попадает.
TOKEN = "stub-spine-ui-to" + "ken-not-a-secret"
#: Маркер медленного хода (фейк не присылает turn_done).
SLOW_MARKER = "МЕДЛЕННО"
#: Маркер отменённого хода (фейк шлёт turn_done со status=cancelled).
CANCEL_MARKER = "ОТМЕНА"
#: Маркер хода с коротким ответом ``ОК`` (для проверки реплея).
OK_MARKER = "ПЕРВЫЙ ВОПРОС"


# --------------------------------------------------------------------------- #
# Фейковый инстанс ArchSpine UI
# --------------------------------------------------------------------------- #


class FakeSpine:
    """HTTP-инстанс с сессиями, билетами и SSE; токен — только в заголовке."""

    def __init__(
        self,
        *,
        required_token: str = TOKEN,
        create_error: Optional[str] = None,
        correlation: str = "item_id",
        announce_item: bool = True,
    ) -> None:
        self.required_token = required_token
        self.create_error = create_error
        #: Поле идентификатора хода в ``turn_done``: ``item_id`` или ``turn``.
        self.correlation = correlation
        #: Ответ ``POST /messages`` несёт ``item.id`` (False — не несёт).
        self.announce_item = announce_item
        self.cond = threading.Condition()
        self.stopping = threading.Event()
        self.requests: list[dict[str, Any]] = []
        self.sessions: list[str] = []
        self.pending: dict[str, list[tuple[str, str]]] = {}
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.turn_counts: dict[str, int] = {}
        self.epochs: dict[str, int] = {}
        self.cancelled: list[str] = []
        self._serial = 0

        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "fake-spine/1"
            sys_version = ""
            protocol_version = "HTTP/1.0"

            # -- GET --------------------------------------------------------

            def do_GET(self) -> None:  # noqa: N802 — контракт http.server
                path, query = outer._split(self.path)
                outer._record("GET", self.path, self.headers, b"", None)
                if not self._authorized():
                    self._send_json(401, {"error": "token_required"})
                    return
                if path == "/api/state":
                    self._send_json(
                        200,
                        {
                            "default_workspace": "/tmp/fake-spine",
                            "models": {
                                "default": "spine-default",
                                "models": ["spine-default", "spine-alt"],
                            },
                        },
                    )
                    return
                if path == "/api/sse-ticket":
                    self._send_json(200, {"ticket": "ticket-1"})
                    return
                match = re.fullmatch(r"/api/sessions/([^/]+)/events", path)
                if match:
                    if "ticket" not in query:
                        self._send_json(400, {"error": "ticket_required"})
                        return
                    self._stream(match.group(1))
                    return
                self._send_json(404, {"error": "not_found"})

            # -- POST -------------------------------------------------------

            def do_POST(self) -> None:  # noqa: N802 — контракт http.server
                path, _query = outer._split(self.path)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw.decode("utf-8")) if raw else {}
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = None
                outer._record("POST", self.path, self.headers, raw, payload)
                if not self._authorized():
                    self._send_json(401, {"error": "token_required"})
                    return
                if path == "/api/sessions":
                    self._create_session(payload)
                    return
                match = re.fullmatch(
                    r"/api/sessions/([^/]+)/(model|messages|cancel)", path
                )
                if not match:
                    self._send_json(404, {"error": "not_found"})
                    return
                session_id, action = match.group(1), match.group(2)
                with outer.cond:
                    known = session_id in outer.sessions
                if not known:
                    self._send_json(404, {"error": "unknown_session"})
                    return
                if action == "model":
                    name = payload.get("name") if isinstance(payload, dict) else None
                    if not isinstance(name, str) or not name:
                        self._send_json(400, {"error": "name_required"})
                        return
                    self._send_json(200, {"ok": True})
                    return
                if action == "messages":
                    text = payload.get("text") if isinstance(payload, dict) else None
                    if not isinstance(text, str):
                        self._send_json(400, {"error": "text_required"})
                        return
                    with outer.cond:
                        number = outer.turn_counts.get(session_id, 0) + 1
                        outer.turn_counts[session_id] = number
                        turn_id = f"turn-{number}"
                        outer.pending.setdefault(session_id, []).append(
                            (turn_id, text)
                        )
                        outer.cond.notify_all()
                    if outer.announce_item:
                        self._send_json(
                            200, {"accepted": True, "item": {"id": turn_id}}
                        )
                    else:
                        self._send_json(200, {"accepted": True})
                    return
                with outer.cond:
                    outer.cancelled.append(session_id)
                self._send_json(200, {"ok": True})

            # -- helpers ----------------------------------------------------

            def _create_session(self, payload: Any) -> None:
                if outer.create_error:
                    self._send_json(400, {"error": outer.create_error})
                    return
                workspace = (
                    payload.get("workspace") if isinstance(payload, dict) else None
                )
                if not workspace:
                    self._send_json(400, {"error": "workspace_required"})
                    return
                with outer.cond:
                    outer._serial += 1
                    session_id = f"sess-{outer._serial}"
                    outer.sessions.append(session_id)
                    outer.pending.setdefault(session_id, [])
                self._send_json(200, {"id": session_id})

            def _stream(self, session_id: str) -> None:
                with outer.cond:
                    epoch = outer.epochs.get(session_id, 0) + 1
                    outer.epochs[session_id] = epoch
                    outer.cond.notify_all()
                    replay = list(outer.history.get(session_id, []))
                self.send_response(200)
                self.send_header(
                    "Content-Type", "text/event-stream; charset=utf-8"
                )
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.close_connection = True
                if not self._write_event({"type": "hello", "session": session_id}):
                    return
                for event in replay:
                    if not self._write_event(event):
                        return
                while not outer.stopping.is_set():
                    with outer.cond:
                        if outer.epochs.get(session_id) != epoch:
                            return
                        pending = outer.pending.get(session_id) or []
                        if not pending:
                            outer.cond.wait(0.1)
                            continue
                        if outer.epochs.get(session_id) != epoch:
                            return
                        turn_id, text = pending.pop(0)
                    if SLOW_MARKER in text:
                        time.sleep(3.0)  # turn_done не приходит
                        return
                    cancelled = CANCEL_MARKER in text
                    events = [
                        {"type": "tool_start", "tool": "probe"},
                        {"type": "tool_end", "tool": "probe", "status": "ok"},
                        self._turn_done(
                            turn_id,
                            "" if cancelled else _answer(text),
                            "cancelled" if cancelled else "ok",
                        ),
                    ]
                    with outer.cond:
                        outer.history.setdefault(session_id, []).extend(events)
                    for event in events:
                        if not self._write_event(event):
                            return

            def _turn_done(
                self, turn_id: str, answer: str, status: str
            ) -> dict[str, Any]:
                event: dict[str, Any] = {
                    "type": "turn_done",
                    "answer": answer,
                    "status": status,
                }
                if outer.correlation == "item_id":
                    event["item_id"] = turn_id
                elif outer.correlation == "turn":
                    event["turn"] = int(turn_id.split("-", 1)[1])
                return event

            def _write_event(self, payload: dict[str, Any]) -> bool:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.wfile.write(b"data: " + data + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    return False
                return True

            def _authorized(self) -> bool:
                return self.headers.get("X-Spine-Token") == outer.required_token

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header(
                        "Content-Type", "application/json; charset=utf-8"
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            block_on_close = False

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True
        )

    # -- запись наблюдений ---------------------------------------------------

    @staticmethod
    def _split(target: str) -> tuple[str, dict[str, list[str]]]:
        parsed = urllib.parse.urlsplit(target)
        return parsed.path, urllib.parse.parse_qs(parsed.query)

    def _record(
        self,
        method: str,
        path: str,
        headers: Any,
        body: bytes,
        payload: Any,
    ) -> None:
        entry = {
            "method": method,
            "path": path,
            "headers": {str(key).lower(): str(value) for key, value in headers.items()},
            "body": body,
            "json": payload,
        }
        with self.cond:
            self.requests.append(entry)

    def snapshot(self) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        with self.cond:
            return list(self.requests), list(self.sessions), list(self.cancelled)

    def posts(self, suffix: str) -> list[dict[str, Any]]:
        with self.cond:
            return [
                entry
                for entry in self.requests
                if entry["method"] == "POST" and entry["path"].endswith(suffix)
            ]

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeSpine":
        self.thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.stopping.set()
        with self.cond:
            self.cond.notify_all()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _answer(text: str) -> str:
    if text.strip().startswith("/"):
        return "режим свободный"
    if OK_MARKER in text:
        return "ОК"
    return "ответ на: " + text


# --------------------------------------------------------------------------- #
# Шлюз в потоке (эфемерный порт)
# --------------------------------------------------------------------------- #


class GatewayHandle:
    """Запущенный шлюз: POST на ``/v1/chat/completions`` + журнал строк."""

    def __init__(
        self,
        httpd: ThreadingHTTPServer,
        thread: threading.Thread,
        logs: list[str],
    ) -> None:
        self.httpd = httpd
        self.thread = thread
        self.logs = logs
        host, port = httpd.server_address[:2]
        self.url = f"http://{host}:{port}{ts.CHAT_PATH}"

    def post(
        self, payload: dict[str, Any], timeout: float = 10.0
    ) -> tuple[int, str]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")

    def __enter__(self) -> "GatewayHandle":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _write_token(tmp_path: Path, token: str = TOKEN) -> Path:
    path = tmp_path / "spine-token"
    path.write_text(token + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def start_gateway(
    tmp_path: Path,
    fake: FakeSpine,
    *,
    timeout: float = 10.0,
    sessions: int = 1,
    model: Optional[str] = None,
    fresh: bool = False,
    token: str = TOKEN,
    mode_command: str = "/mode free",
) -> GatewayHandle:
    token_file = _write_token(tmp_path, token)
    config = ts.GatewayConfig(
        spine_url=fake.base_url,
        token_file=str(token_file),
        workspace="/tmp/spine-teacher-test",
        mode_command=mode_command,
        model=model,
        sessions=sessions,
        timeout=timeout,
        fresh_session_each=fresh,
    )
    logs: list[str] = []
    gateway = ts.SpineGateway(config, token, log=logs.append)
    httpd = ts.make_http_server(gateway, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return GatewayHandle(httpd, thread, logs)


def chat_payload(
    text: str = "Привет",
    *,
    model: Optional[str] = None,
    system: str = "Ты система.",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "temperature": 0.2,
        "max_tokens": 64,
        "seed": 7,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
    }
    if model is not None:
        payload["model"] = model
    return payload


# --------------------------------------------------------------------------- #
# (а) answer в choices[0].message.content; system + user через пустую строку
# --------------------------------------------------------------------------- #


def test_answer_returned_and_prompt_concatenated(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake) as gateway:
        status, body = gateway.post(chat_payload("Привет"))
        assert status == 200

        parsed = json.loads(body)
        assert parsed["object"] == "chat.completion"
        assert isinstance(parsed["id"], str) and parsed["id"]
        choice = parsed["choices"][0]
        assert choice["index"] == 0
        assert choice["finish_reason"] == "stop"
        assert choice["message"] == {
            "role": "assistant",
            "content": "ответ на: Ты система.\n\nПривет",
        }
        usage = parsed["usage"]
        assert usage["prompt_tokens"] == len("Ты система.\n\nПривет") // 4
        assert usage["completion_tokens"] == (
            len("ответ на: Ты система.\n\nПривет") // 4
        )
        assert usage["total_tokens"] == (
            usage["prompt_tokens"] + usage["completion_tokens"]
        )
        assert parsed["x_usage_estimated"] is True

        texts = [
            entry["json"]["text"]
            for entry in fake.posts("/messages")
            if isinstance(entry["json"], dict)
        ]
        assert texts[-1] == "Ты система.\n\nПривет"
        assert texts[0] == "/mode free", "mode-команда отправляется сообщением"
        model_calls = [
            entry["json"]["name"]
            for entry in fake.posts("/model")
            if isinstance(entry["json"], dict)
        ]
        assert model_calls[-1] == "spine-default", "модель по умолчанию из /api/state"


# --------------------------------------------------------------------------- #
# (б) токен — только заголовком; ни в путь, ни в тело, ни в лог, ни в ответ
# --------------------------------------------------------------------------- #


def test_token_only_in_header_and_never_leaked(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake) as gateway:
        status, body = gateway.post(chat_payload("Привет"))
        assert status == 200
        assert TOKEN not in body

        requests, _sessions, _cancelled = fake.snapshot()
        assert requests, "шлюз обязан сходить в инстанс"
        for entry in requests:
            assert entry["headers"].get("x-spine-token") == TOKEN
            assert TOKEN not in entry["path"]
            assert TOKEN not in entry["body"].decode("utf-8", errors="replace")
        joined_logs = "\n".join(gateway.logs)
        assert TOKEN not in joined_logs
        assert "Привет" not in joined_logs, "лог не содержит тел сообщений"
        assert "ответ на:" not in joined_logs, "лог не содержит ответа инстанса"


# --------------------------------------------------------------------------- #
# (в) 401 инстанса → 502 с причиной, без токена
# --------------------------------------------------------------------------- #


def test_instance_401_maps_to_502(tmp_path):
    gateway_token = "gateway-stub-to" + "ken-not-a-secret"
    with FakeSpine(required_token="instance-owns" + "-another-token") as fake:
        with start_gateway(tmp_path, fake, token=gateway_token) as gateway:
            status, body = gateway.post(chat_payload("Привет"))
            assert status == 502
            assert "token_required" in body
            assert gateway_token not in body
            assert gateway_token not in "\n".join(gateway.logs)


# --------------------------------------------------------------------------- #
# (г) turn_done со status=cancelled — не ответ
# --------------------------------------------------------------------------- #


def test_cancelled_turn_done_maps_to_502(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake) as gateway:
        status, body = gateway.post(chat_payload(CANCEL_MARKER))
        assert status == 502
        assert "cancelled" in body


# --------------------------------------------------------------------------- #
# (д) таймаут хода → cancel + 502, следующая сессия создаётся заново
# --------------------------------------------------------------------------- #


def test_timeout_cancels_and_recreates_session(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake, timeout=1.0) as gateway:
        status, body = gateway.post(chat_payload(SLOW_MARKER))
        assert status == 502
        assert "таймаут" in body

        _requests, sessions, cancelled = fake.snapshot()
        assert len(sessions) == 1
        assert cancelled == [sessions[0]], "таймаут обязан отменить сессию"

        status2, body2 = gateway.post(chat_payload("быстро"))
        assert status2 == 200
        assert (
            json.loads(body2)["choices"][0]["message"]["content"]
            == "ответ на: Ты система.\n\nбыстро"
        )
        _requests2, sessions2, _cancelled2 = fake.snapshot()
        assert len(sessions2) == 2, "после таймаута сессия создаётся заново"


# --------------------------------------------------------------------------- #
# (е) model из запроса уходит в POST /api/sessions/{id}/model
# --------------------------------------------------------------------------- #


def test_request_model_goes_to_model_endpoint(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake) as gateway:
        status, _body = gateway.post(chat_payload("Привет", model="spine-alt"))
        assert status == 200
        model_calls = [entry["json"] for entry in fake.posts("/model")]
        assert model_calls
        assert model_calls[-1] == {"name": "spine-alt"}


# --------------------------------------------------------------------------- #
# (ж) --selftest зелёный без сети
# --------------------------------------------------------------------------- #


def test_selftest_green_without_network(capsys):
    code = ts.main(["--selftest"])
    captured = capsys.readouterr()
    assert code == 0
    assert "selftest: ok" in captured.out


# --------------------------------------------------------------------------- #
# (з) --probe: models из /api/state + пробный ответ; 400 инстанса — в отчёт
# --------------------------------------------------------------------------- #


def test_probe_prints_models_and_trial_answer(tmp_path, capsys):
    with FakeSpine() as fake:
        token_file = _write_token(tmp_path)
        code = ts.main(
            [
                "--probe",
                "--spine-url",
                fake.base_url,
                "--token-file",
                str(token_file),
                "--timeout",
                "10",
            ]
        )
        captured = capsys.readouterr()
        assert code == 0
        assert "spine-default" in captured.out
        assert "spine-alt" in captured.out
        assert "ответ на: Ответь ровно: ОК" in captured.out
        assert TOKEN not in captured.out
        assert TOKEN not in captured.err


def test_probe_passes_instance_400_text(tmp_path, capsys):
    error = "workspace_required: field workspace is missing"
    with FakeSpine(create_error=error) as fake:
        token_file = _write_token(tmp_path)
        code = ts.main(
            [
                "--probe",
                "--spine-url",
                fake.base_url,
                "--token-file",
                str(token_file),
                "--timeout",
                "10",
            ]
        )
        captured = capsys.readouterr()
        assert code == 1
        assert "spine-default" in captured.out, "models печатаются до пробы"
        assert "workspace_required" in captured.err
        assert error in captured.err


# --------------------------------------------------------------------------- #
# (и) сессия переиспользуется; --fresh-session-each создаёт новую
# --------------------------------------------------------------------------- #


def test_session_reused_by_default(tmp_path):
    with FakeSpine() as fake, start_gateway(tmp_path, fake) as gateway:
        assert gateway.post(chat_payload("раз"))[0] == 200
        assert gateway.post(chat_payload("два"))[0] == 200
        _requests, sessions, _cancelled = fake.snapshot()
        assert len(sessions) == 1, "сессия переиспользуется, история накапливается"
        texts = [
            entry["json"]["text"]
            for entry in fake.posts("/messages")
            if isinstance(entry["json"], dict)
        ]
        assert texts.count("/mode free") == 1


def test_fresh_session_each_creates_new_session(tmp_path):
    with FakeSpine() as fake:
        with start_gateway(tmp_path, fake, fresh=True) as gateway:
            assert gateway.post(chat_payload("раз"))[0] == 200
            assert gateway.post(chat_payload("два"))[0] == 200
            _requests, sessions, _cancelled = fake.snapshot()
            assert len(sessions) == 2


# --------------------------------------------------------------------------- #
# (к) реплей истории SSE: прошлый turn_done не становится ответом текущего хода
# --------------------------------------------------------------------------- #


def test_replayed_turn_done_is_ignored(tmp_path):
    with FakeSpine() as fake:
        with start_gateway(tmp_path, fake, mode_command="") as gateway:
            status1, body1 = gateway.post(chat_payload(OK_MARKER))
            assert status1 == 200
            first = json.loads(body1)["choices"][0]["message"]["content"]
            assert first == "ОК"

            status2, body2 = gateway.post(chat_payload("Назови столицу Франции"))
            assert status2 == 200
            second = json.loads(body2)["choices"][0]["message"]["content"]
            assert second == "ответ на: Ты система.\n\nНазови столицу Франции"
            assert second != first, "второй ответ — реплей turn_done прошлого хода"

            _requests, sessions, _cancelled = fake.snapshot()
            assert len(sessions) == 1, "оба хода идут в одной сессии с историей"


# --------------------------------------------------------------------------- #
# (л) идентификатор хода в turn_done может быть числовым полем turn
# --------------------------------------------------------------------------- #


def test_turn_field_correlates_with_accepted_item(tmp_path):
    with FakeSpine(correlation="turn") as fake:
        with start_gateway(tmp_path, fake, mode_command="") as gateway:
            status1, body1 = gateway.post(chat_payload(OK_MARKER))
            assert status1 == 200
            assert json.loads(body1)["choices"][0]["message"]["content"] == "ОК"

            status2, body2 = gateway.post(chat_payload("Второй вопрос"))
            assert status2 == 200
            assert (
                json.loads(body2)["choices"][0]["message"]["content"]
                == "ответ на: Ты система.\n\nВторой вопрос"
            )


# --------------------------------------------------------------------------- #
# (м) ответ POST /messages без item.id — fail-closed, а не первый turn_done
# --------------------------------------------------------------------------- #


def test_missing_item_id_fails_closed(tmp_path):
    with FakeSpine(announce_item=False) as fake:
        with start_gateway(tmp_path, fake, mode_command="") as gateway:
            status, body = gateway.post(chat_payload("Привет"))
            assert status == 502
            assert "item.id" in body
            assert "fail-closed" in body
            assert TOKEN not in body
            assert TOKEN not in "\n".join(gateway.logs)

            texts = [
                entry["json"]["text"]
                for entry in fake.posts("/messages")
                if isinstance(entry["json"], dict)
            ]
            assert texts == ["Ты система.\n\nПривет"]
            _requests, _sessions, cancelled = fake.snapshot()
            assert cancelled == [], "fail-closed не отменяет сессию"


# --------------------------------------------------------------------------- #
# (н) отменённый turn_done из реплея не мешает ответу нового хода
# --------------------------------------------------------------------------- #


def test_replayed_cancelled_turn_done_is_ignored(tmp_path):
    with FakeSpine() as fake:
        with start_gateway(tmp_path, fake, mode_command="") as gateway:
            status1, body1 = gateway.post(chat_payload(CANCEL_MARKER))
            assert status1 == 502
            assert "cancelled" in body1

            status2, body2 = gateway.post(chat_payload("После отмены"))
            assert status2 == 200
            assert (
                json.loads(body2)["choices"][0]["message"]["content"]
                == "ответ на: Ты система.\n\nПосле отмены"
            )
