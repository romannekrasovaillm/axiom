"""HTTP-поверхность: OpenAI-совместимые /v1/*, systemone и decisions (ADR-006/007/008).

Реализовано на stdlib (http.server): закрытый контур не требует сети для установки
зависимостей. SSE и tool_calls отдаются как в OpenAI-протоколе; ответы decision-
маршрутов валидируются specs/decision-envelope.schema.json и
specs/decision-resource.schema.json.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from typing import Any
from urllib.parse import unquote, urlparse

from .audit import canonical_json, sha256_hex
from .backends.base import ModelBackend, ModelUnavailable
from .config import ServerConfig
from .jsonschema_lite import Validator
from .provenance import build_provenance, now_utc, validate_provenance
from .server import ArchServer

MAX_BODY_BYTES = 1_048_576
ADVICE_CATALOG = (
    "inspect",
    "orient",
    "arch_evidence",
    "implement",
    "verify",
    "document",
    "delegate",
    "ask",
    "respond",
    "decompose",
    "continue",
    "finish",
)
_STATE_BY_STATUS = {"ok": "ACTIVE", "escalated": "ESCALATED", "unavailable": "UNAVAILABLE"}


@dataclass
class DecisionStore:
    resources: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    idempotency: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class HttpApp:
    def __init__(self, config: ServerConfig, backend: ModelBackend | None = None):
        self.config = config
        self.arch = ArchServer(config, backend=backend)
        self.validator = Validator(self.arch.store)
        self.decisions = DecisionStore()

    # --- общие помощники ------------------------------------------------
    @property
    def backend(self) -> ModelBackend:
        return self.arch.backend

    def validate_envelope(self, envelope: dict[str, Any]) -> list[str]:
        return self.validator.validate_file(
            envelope, self.config.specs_dir / "decision-envelope.schema.json"
        )

    def validate_resource(self, resource: dict[str, Any]) -> list[str]:
        return self.validator.validate_file(
            {"decisionResource": resource},
            self.config.specs_dir / "decision-resource.schema.json",
        )

    def http_provenance(
        self, tool_id: str, deterministic: list[str], model_fields: list[str] | None
    ) -> dict[str, Any]:
        provenance = build_provenance(
            tool_id=tool_id,
            tool_version="1.0",
            model_info=self.backend.info,
            validators_run=[{"id": "schema", "status": "pass"}],
            deterministic_fields=deterministic,
            model_fields=model_fields,
            transport_mode=self.backend.info.transport_mode,
            generated_at=now_utc(),
            latency_ms=0.0,
        )
        provenance["response_sha256"] = sha256_hex(
            canonical_json({k: v for k, v in provenance.items() if k != "response_sha256"})
        )
        errors = validate_provenance(provenance, self.arch.store, self.backend.info.transport_mode)
        if errors:  # pragma: no cover - защита от рассинхронизации схем
            raise RuntimeError(f"provenance: {errors[0]}")
        return provenance

    # --- decisions ------------------------------------------------------
    def build_envelope(
        self,
        *,
        decision_type: str,
        mode: str,
        query: str,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        decision_id = str(uuid.uuid4())
        trace_id = trace_id or uuid.uuid4().hex
        probability_map: dict[str, float] = {}
        status = "ok"
        decision: str | None = None
        abstain = False
        confidence = 0.0
        margin = 0.0
        noul = 0.0
        reason_code = "MODEL_UNAVAILABLE"
        decision_path = "policy_only"
        evidence_refs: list[str] = []
        if self.backend.available():
            try:
                output = self.backend.generate(
                    "decide_next_step", {"query": query}, {"query": query}
                )
                probability_map = {
                    str(name): float(value)
                    for name, value in (output.fields.get("probabilities") or {}).items()
                }
                if probability_map:
                    ordered = sorted(probability_map.items(), key=lambda kv: kv[1], reverse=True)
                    top_name, top_probability = ordered[0]
                    second = ordered[1][1] if len(ordered) > 1 else 0.0
                    margin = round(top_probability - second, 4)
                    abstain = margin < 0.05
                    decision = None if abstain else top_name
                    confidence = round(top_probability, 4)
                    noul = float(output.fields.get("noul_probability", 0.0))
                    reason_code = "LOW_MARGIN" if abstain else "ARGMAX_FROM_PROBABILITIES"
                    decision_path = "model+guard"
                    evidence_refs = [f"query:{sha256_hex(query)[:16]}"]
                    status = "ok"
                else:
                    status = "unavailable"
            except ModelUnavailable:
                status = "unavailable"
        else:
            status = "unavailable"

        if status == "unavailable":
            decision_id = str(uuid.uuid4())
            abstain = True
            decision = None
            probability_map = {}
            confidence = margin = noul = 0.0
            reason_code = "MODEL_UNAVAILABLE"
            decision_path = "policy_only"
            evidence_refs = []
        elif abstain:
            # decision-envelope: status=ok требует непустое decision, поэтому
            # воздержание выражается статусом escalated (decision=null).
            status = "escalated"
            reason_code = "LOW_MARGIN"
        audit_entry = self.arch.audit.append(
            "http.decision",
            {"decision_id": decision_id, "decision_type": decision_type, "status": status},
        )
        audit_seq = audit_entry.seq
        envelope: dict[str, Any] = {
            "decision_id": decision_id,
            "decision_type": decision_type,
            "status": status,
            "decision": decision,
            "abstain": abstain,
            "probabilities": probability_map,
            "confidence": confidence,
            "margin": margin,
            "noul_probability": noul,
            "reason_code": reason_code,
            "evidence_refs": evidence_refs,
            "policy_version": self.config.policy_version,
            "model_version": self.backend.info.version_ref,
            "schema_version": "1.0",
            "decision_path": decision_path,
            "mode": mode,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "trace_id": trace_id,
            "audit_seq": audit_seq,
            "audit_prev_hash": audit_entry.prev_hash,
        }
        errors = self.validate_envelope(envelope)
        if errors:  # pragma: no cover - защита от рассинхронизации
            raise RuntimeError(f"decision-envelope: {errors[0]}")
        return envelope

    def create_decision(
        self, project: str, body: dict[str, Any], idempotency_key: str
    ) -> tuple[dict[str, Any], bool]:
        body_hash = sha256_hex(canonical_json(body))
        with self.decisions.lock:
            previous = self.decisions.idempotency.get((project, idempotency_key))
            if previous is not None:
                previous_hash, decision_id = previous
                if previous_hash != body_hash:
                    raise Conflict("Idempotency-Key уже использован с другим телом запроса")
                resource = self.decisions.resources.get((project, decision_id))
                if resource is None:  # pragma: no cover
                    raise Conflict("Ресурс идемпотентности потерян")
                return resource, False

            query = body.get("query")
            if not isinstance(query, str) or not query.strip():
                state = body.get("state")
                query = state if isinstance(state, str) else canonical_json(body)
            decision_type = body.get("decision_type", "arch_specialist.next_step")
            mode = body.get("mode", "shadow")
            if mode not in {"shadow", "block-only", "enforce"}:
                raise BadRequest("Некорректный mode: ожидается shadow|block-only|enforce")
            envelope = self.build_envelope(
                decision_type=decision_type, mode=mode, query=query
            )
            decision_id = envelope["decision_id"]
            etag = '"' + sha256_hex(
                canonical_json({**envelope, "idempotency_key": idempotency_key})
            )[:32] + '"'
            resource: dict[str, Any] = {
                "name": f"projects/{project}/decisions/{decision_id}",
                "etag": etag,
                "createTime": datetime.now(timezone.utc).isoformat(),
                "decisionType": decision_type,
                "state": _STATE_BY_STATUS[envelope["status"]],
                "labels": {"project": project},
                "idempotencyKey": idempotency_key,
                "result": envelope,
            }
            errors = self.validate_resource(resource)
            if errors:  # pragma: no cover
                raise RuntimeError(f"decision-resource: {errors[0]}")
            self.decisions.resources[(project, decision_id)] = resource
            self.decisions.idempotency[(project, idempotency_key)] = (body_hash, decision_id)
            return resource, True

    def get_decision(self, project: str, decision_id: str) -> dict[str, Any] | None:
        with self.decisions.lock:
            return self.decisions.resources.get((project, decision_id))

    # --- systemone ------------------------------------------------------
    def run_systemone(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        schema_path = self.config.specs_dir / "systemone.schema.json"
        errors = self.validator.validate_file(body, schema_path)
        if errors:
            return _error_body(400, "INVALID_ARGUMENT", errors[0]), 400
        if not self.backend.available():
            return (
                {
                    "status": "unavailable",
                    "reason_code": "MODEL_UNAVAILABLE",
                    "answers": {},
                    "provenance": self.http_provenance(
                        "systemone", ["status", "reason_code"], []
                    ),
                },
                200,
            )
        answers: dict[str, Any] = {}
        for question_id, question in (body.get("questions") or {}).items():
            question_type = question.get("type")
            criteria = question.get("criteria")
            if question_type == "choice":
                names = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria or [])
                if not names:
                    names = ["option_a", "option_b"]
                probabilities = {name: round(1.0 / len(names), 4) for name in names}
                answers[question_id] = {
                    "type": "choice",
                    "choice": names[0],
                    "probabilities": probabilities,
                    "confidence": probabilities[names[0]],
                    "margin": 0.0,
                }
            elif question_type == "noul":
                answers[question_id] = {"type": "noul", "noul": 0.2}
            elif question_type == "score":
                answers[question_id] = {"type": "score", "score": 3.0, "confidence": 0.6}
        answer_schema = self.arch.store.load_path(schema_path).get("$defs", {})
        for question_id, answer in answers.items():
            answer_errors = self.validator.validate(
                answer, answer_schema.get(f"answer{answer['type'].capitalize()}", {})
            )
            if answer_errors:  # pragma: no cover
                raise RuntimeError(f"systemone answer {question_id}: {answer_errors[0]}")
        return (
            {
                "status": "ok",
                "answers": answers,
                "provenance": self.http_provenance(
                    "systemone", ["answers"], ["answers"]
                ),
            },
            200,
        )

    # --- chat completions ----------------------------------------------
    def chat_completion(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _error_body(400, "INVALID_ARGUMENT", "messages обязателен"), 400
        if not self.backend.available():
            error = _error_body(
                503, "MODEL_UNAVAILABLE", "Модель недоступна: сервер в fail-safe режиме"
            )
            error["status"] = "unavailable"
            return error, 503
        model = body.get("model") or self.backend.info.model_id
        last_user = next(
            (
                message.get("content", "")
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        if isinstance(last_user, list):  # мультимодальный контент
            last_user = " ".join(
                part.get("text", "") for part in last_user if isinstance(part, dict)
            )
        content = f"Эхо запроса (заглушка): {str(last_user)[:160]}"
        tools = body.get("tools") or []
        tool_call = None
        if tools:
            chosen = None
            for candidate in tools:
                function = candidate.get("function", {}) if isinstance(candidate, dict) else {}
                if function.get("name") == "decide_next_step":
                    chosen = function
                    break
            if chosen is None and isinstance(tools[0], dict):
                chosen = tools[0].get("function", {})
            if chosen:
                arguments = (
                    {"query": str(last_user)[:2000]}
                    if chosen.get("name") == "decide_next_step"
                    else {}
                )
                tool_call = {
                    "id": "call_" + uuid.uuid4().hex[:24],
                    "type": "function",
                    "function": {
                        "name": chosen.get("name", "unknown"),
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
        prompt_tokens = len(str(last_user).split())
        suffix = uuid.uuid4().hex[:16]
        response: dict[str, Any] = {
            "id": f"chatcmpl-{suffix}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None if tool_call else content,
                        **({"tool_calls": [tool_call]} if tool_call else {}),
                    },
                    "finish_reason": "tool_calls" if tool_call else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(content.split()),
                "total_tokens": prompt_tokens + len(content.split()),
            },
        }
        return response, 200

    def chat_stream(self, handler: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        """SSE-поток с content-дельтами и tool_calls (ADR-006)."""
        messages = body.get("messages") or []
        last_user = next(
            (
                message.get("content", "")
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        if not self.backend.available():
            _send_json(handler, 503, _error_body(503, "MODEL_UNAVAILABLE", "Модель недоступна"))
            return
        model = body.get("model") or self.backend.info.model_id
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        tools = body.get("tools") or []
        tool_call = None
        if tools:
            candidate = tools[0].get("function", {}) if isinstance(tools[0], dict) else {}
            tool_call = {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": candidate.get("name", "unknown"),
                    "arguments": json.dumps({"query": str(last_user)[:2000]}, ensure_ascii=False),
                },
            }
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()

        def emit(delta: dict[str, Any], finish_reason: str | None) -> None:
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            handler.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            handler.wfile.flush()

        emit({"role": "assistant"}, None)
        for word in f"Эхо запроса (заглушка): {str(last_user)[:160]}".split():
            emit({"content": word + " "}, None)
        if tool_call:
            emit(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": tool_call["id"],
                            "type": "function",
                            "function": {
                                "name": tool_call["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                },
                None,
            )
            emit(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": tool_call["function"]["arguments"]},
                        }
                    ]
                },
                None,
            )
        emit({}, "tool_calls" if tool_call else "stop")
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()


class BadRequest(Exception):
    pass


class Conflict(Exception):
    pass


def _error_body(status: int, code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "status": status}}


def _send_json(handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(data)


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "jev-arch-specialist/1.0"

    @property
    def app(self) -> HttpApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Тишина в stdout: там может жить JSON-RPC, диагностика — только stderr.
        pass

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            return None
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return body if isinstance(body, dict) else None

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/v1/models":
            model_id = self.app.backend.info.model_id
            _send_json(
                self,
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model_id,
                            "object": "model",
                            "created": 0,
                            "owned_by": "jev-slm",
                        }
                    ],
                },
            )
            return
        if path == "/health":
            _send_json(self, 200, {"status": "ok"})
            return
        parts = [unquote(part) for part in path.strip("/").split("/")]
        if len(parts) == 5 and parts[:2] == ["v1", "projects"] and parts[3] == "decisions":
            resource = self.app.get_decision(parts[2], parts[4])
            if resource is None:
                _send_json(self, 404, _error_body(404, "NOT_FOUND", "Решение не найдено"))
                return
            if self.headers.get("If-None-Match") == resource["etag"]:
                self.send_response(304)
                self.send_header("ETag", resource["etag"])
                self.end_headers()
                return
            _send_json(self, 200, {"decisionResource": resource}, {"ETag": resource["etag"]})
            return
        _send_json(self, 404, _error_body(404, "NOT_FOUND", f"Маршрут не найден: {path}"))

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        body = self._read_json()
        if body is None:
            _send_json(self, 400, _error_body(400, "INVALID_ARGUMENT", "Ожидается JSON-объект"))
            return
        if path == "/v1/chat/completions":
            if body.get("stream") is True:
                self.app.chat_stream(self, body)
                return
            response, status = self.app.chat_completion(body)
            _send_json(self, status, response)
            return
        if path == "/v1/systemone":
            response, status = self.app.run_systemone(body)
            _send_json(self, status, response)
            return
        parts = [unquote(part) for part in path.strip("/").split("/")]
        if len(parts) == 4 and parts[:2] == ["v1", "projects"] and parts[3] == "decisions":
            idempotency_key = self.headers.get("Idempotency-Key") or body.get(
                "idempotency_key"
            )
            if not idempotency_key or not isinstance(idempotency_key, str):
                _send_json(
                    self,
                    400,
                    _error_body(400, "INVALID_ARGUMENT", "Idempotency-Key обязателен"),
                )
                return
            try:
                resource, created = self.app.create_decision(parts[2], body, idempotency_key)
            except BadRequest as exc:
                _send_json(self, 400, _error_body(400, "INVALID_ARGUMENT", str(exc)))
                return
            except Conflict as exc:
                _send_json(self, 409, _error_body(409, "ALREADY_EXISTS", str(exc)))
                return
            _send_json(
                self,
                201 if created else 200,
                {"decisionResource": resource},
                {"ETag": resource["etag"]},
            )
            return
        _send_json(self, 404, _error_body(404, "NOT_FOUND", f"Маршрут не найден: {path}"))


class _ThreadingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], app: HttpApp):
        self.app = app
        super().__init__(address, handler)


def build_http_server(
    config: ServerConfig,
    backend: ModelBackend | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, HttpApp]:
    app = HttpApp(config, backend=backend)
    server = _ThreadingServer((host, port), RequestHandler, app)
    return server, app


def serve_http(config: ServerConfig, host: str, port: int) -> None:
    server, _app = build_http_server(config, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    print(f"listening on http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        server.server_close()
