"""Smoke: --stub-model, все 6 tools, 4 HTTP-маршрута, идемпотентность, fail-safe."""

from __future__ import annotations

import http.client
import json
import threading
from typing import Any

from .config import ConfigError, ServerConfig
from .http_api import build_http_server
from .server import ArchServer

TOOL_CASES: dict[str, dict[str, Any]] = {
    "draft_adr": {
        "adr_dir": "docs/adr",
        "title": "Smoke-проверка MCP-сервера",
        "context_text": "Нужно убедиться, что черновик ADR собирается и проходит валидаторы.",
        "decision_text": "Использовать сервер arch-specialist как источник черновика.",
        "alternatives": ["Писать ADR вручную"],
        "spine_refs": ["AD-12", "AD-13"],
    },
    "check_architecture_constraint": {
        "constraints_ref": "CONSTRAINTS.yaml",
        "decision_description": "Добавлен инструмент MCP-сервера, побочных эффектов нет.",
        "diff": "+ новый валидатор артефакта в packages/mcp-server.",
    },
    "classify_change_significance": {
        "description": "Изменение конфигурации сервера и одного модуля.",
        "artifacts": ["packages/mcp-server/src/mcp_server/server.py"],
    },
    "propose_diagram_fragment": {
        "description": "Клиент обращается к MCP-серверу и получает валидированный ответ.",
        "kind": "mermaid",
    },
    "assess_invariant_applicability": {
        "invariant_id": "AD-12",
        "change_description": "Инструмент возвращает артефакт только после валидаторов.",
    },
    "score_architecture_quality": {
        "rubric_id": "arch-quality-v1",
        "content": "Границы пакета заданы, инварианты проверяются валидаторами, аудит неизменяем.",
    },
    "decide_next_step": {"query": "проверь тесты и зафиксируй результат", "mode": "shadow"},
}


class SmokeFailure(RuntimeError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def _http_request(
    server_address: tuple[str, int],
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    host, port = server_address[0], server_address[1]
    connection = http.client.HTTPConnection(host, port, timeout=15)
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = dict(headers or {})
    if payload is not None:
        headers.setdefault("Content-Type", "application/json")
    try:
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
    finally:
        connection.close()


def _json(raw: str) -> dict[str, Any]:
    return json.loads(raw)


def run_smoke(config: ServerConfig) -> int:
    tool_union = (
        "draft_adr",
        "check_architecture_constraint",
        "classify_change_significance",
        "propose_diagram_fragment",
        "assess_invariant_applicability",
        "score_architecture_quality",
        "decide_next_step",
    )
    smoke_config = ServerConfig(
        repo_root=config.repo_root,
        tools=tool_union,
        profile_label="smoke",
        stub_model=config.stub_model,
        model_artifact=config.model_artifact,
        simulate_model_unavailable=config.simulate_model_unavailable,
        specs_dir=config.specs_dir,
    )
    if not smoke_config.stub_model and not smoke_config.model_artifact:
        raise ConfigError("smoke требует --stub-model (или артефакт модели)")
    if smoke_config.simulate_model_unavailable:
        raise ConfigError("smoke проверяет fail-safe отдельно; не передавайте --simulate-model-unavailable")

    arch = ArchServer(smoke_config)
    checks = 0

    # --- MCP: initialize / tools/list / ping / tools/call -------------
    init = arch.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    _check(init is not None and "result" in init, "initialize не вернул result")
    listed = arch.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [tool["name"] for tool in listed["result"]["tools"]]  # type: ignore[index]
    _check(set(names) == set(tool_union), f"tools/list вернул {names}")
    pong = arch.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping"})
    _check(pong == {"jsonrpc": "2.0", "id": 3, "result": {}}, "ping не отвечает")
    print(f"OK  initialize/tools/list ({len(names)} tools)/ping")

    for tool_name, arguments in TOOL_CASES.items():
        outcome = arch.call_tool(tool_name, arguments)
        _check(not outcome.is_error, f"{tool_name}: isError={outcome.error_message}")
        _check(outcome.payload.get("status") == "ok", f"{tool_name}: status={outcome.payload.get('status')}")
        _check("provenance" in outcome.payload, f"{tool_name}: нет provenance")
        _check(
            outcome.payload["provenance"]["response_sha256"],
            f"{tool_name}: нет response_sha256",
        )
        print(f"OK  tool {tool_name}")
        checks += 1

    # --- HTTP: 4 маршрута ---------------------------------------------
    server, app = build_http_server(smoke_config, backend=arch.backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = server.server_address[:2]
    try:
        status, _headers, raw = _http_request(address, "GET", "/v1/models")
        models = _json(raw)
        _check(status == 200 and models.get("object") == "list" and models["data"], "GET /v1/models")
        print("OK  GET /v1/models")

        chat_body = {
            "model": "jev-stub",
            "messages": [{"role": "user", "content": "проверь тесты"}],
            "tools": [{"type": "function", "function": {"name": "decide_next_step"}}],
        }
        status, _headers, raw = _http_request(address, "POST", "/v1/chat/completions", chat_body)
        chat = _json(raw)
        tool_calls = chat["choices"][0]["message"].get("tool_calls")
        _check(status == 200 and tool_calls, "POST /v1/chat/completions без tool_calls")
        print("OK  POST /v1/chat/completions (JSON, tool_calls)")

        stream_body = dict(chat_body, stream=True)
        status, headers, raw = _http_request(address, "POST", "/v1/chat/completions", stream_body)
        _check(status == 200, "SSE: статус")
        _check("text/event-stream" in headers.get("content-type", ""), "SSE: content-type")
        _check("data: [DONE]" in raw and "tool_calls" in raw, "SSE: нет tool_calls/[DONE]")
        print("OK  POST /v1/chat/completions (SSE, tool_calls)")

        systemone_body = {
            "state": "агент выбирает следующий шаг",
            "questions": {
                "next": {
                    "type": "choice",
                    "instructions": "Какой шаг следующий?",
                    "criteria": {"inspect": "изучить", "verify": "проверить"},
                },
                "noul": {"type": "noul", "instructions": "Насколько вопрос вне области?"},
            },
            "mode": "shadow",
        }
        status, _headers, raw = _http_request(address, "POST", "/v1/systemone", systemone_body)
        systemone = _json(raw)
        _check(status == 200 and systemone.get("status") == "ok", "POST /v1/systemone")
        _check(set(systemone["answers"]) == {"next", "noul"}, "systemone: ответы неполные")
        print("OK  POST /v1/systemone")

        decision_body = {"query": "проверь тесты", "decision_type": "arch_specialist.next_step"}
        idem = {"Idempotency-Key": "smoke-key-1"}
        status, headers, raw = _http_request(
            address, "POST", "/v1/projects/smoke/decisions", decision_body, idem
        )
        first = _json(raw)["decisionResource"]
        _check(status == 201 and first["state"] in {"ACTIVE", "ESCALATED"}, "POST decisions: создание")
        _check(first["result"]["status"] in {"ok", "escalated"}, "POST decisions: envelope status")
        _check(headers.get("etag") == first["etag"], "POST decisions: ETag")
        status, headers, raw = _http_request(
            address, "POST", "/v1/projects/smoke/decisions", decision_body, idem
        )
        replay = _json(raw)["decisionResource"]
        _check(status == 200 and replay["name"] == first["name"], "идемпотентность: другой ресурс")
        _check(canonical_of(replay) == canonical_of(first), "идемпотентность: тело изменилось")
        status, _headers, _raw = _http_request(
            address,
            "POST",
            "/v1/projects/smoke/decisions",
            {"query": "другое тело"},
            idem,
        )
        _check(status == 409, f"идемпотентность: конфликт тела дал {status}")
        status, headers, raw = _http_request(
            address, "GET", f"/v1/projects/smoke/decisions/{first['result']['decision_id']}"
        )
        fetched = _json(raw)["decisionResource"]
        _check(status == 200 and fetched["etag"] == first["etag"], "GET decisions")
        status, _headers, raw = _http_request(
            address,
            "GET",
            f"/v1/projects/smoke/decisions/{first['result']['decision_id']}",
            headers={"If-None-Match": first["etag"]},
        )
        _check(status == 304 and raw == "", "GET decisions: If-None-Match")
        print("OK  POST/GET /v1/projects/{p}/decisions (идемпотентность, etag)")
        checks += 4
    finally:
        server.shutdown()
        server.server_close()

    # --- fail-safe: модель недоступна => status=unavailable -----------
    down_config = ServerConfig(
        repo_root=config.repo_root,
        tools=tool_union,
        profile_label="smoke-fail-safe",
        stub_model=True,
        simulate_model_unavailable=True,
        specs_dir=config.specs_dir,
    )
    down_arch = ArchServer(down_config)
    down_server, _down_app = build_http_server(down_config, backend=down_arch.backend)
    down_thread = threading.Thread(target=down_server.serve_forever, daemon=True)
    down_thread.start()
    down_address = down_server.server_address[:2]
    try:
        status, _headers, raw = _http_request(
            down_address,
            "POST",
            "/v1/projects/smoke/decisions",
            {"query": "проверь тесты"},
            {"Idempotency-Key": "fail-safe-key-1"},
        )
        resource = _json(raw)["decisionResource"]
        _check(status == 201 or status == 200, "fail-safe decisions: HTTP")
        _check(resource["state"] == "UNAVAILABLE", "fail-safe decisions: state")
        _check(resource["result"]["status"] == "unavailable", "fail-safe decisions: envelope")
        _check(resource["result"]["decision"] is None, "fail-safe decisions: decision не null")
        status, _headers, raw = _http_request(
            down_address, "POST", "/v1/systemone", systemone_body
        )
        _check(status == 200 and _json(raw)["status"] == "unavailable", "fail-safe systemone")
        status, _headers, raw = _http_request(
            down_address, "POST", "/v1/chat/completions", chat_body
        )
        _check(status == 503 and _json(raw)["status"] == "unavailable", "fail-safe chat")
        outcome = down_arch.call_tool("decide_next_step", {"query": "проверь тесты"})
        _check(outcome.is_error and outcome.error_code == "model_unavailable", "fail-safe tool")
        print("OK  fail-safe: decisions/systemone/chat/tool => unavailable")
        checks += 4
    finally:
        down_server.shutdown()
        down_server.server_close()

    print(f"SMOKE OK: {checks} проверок, профиль {smoke_config.profile_label}")
    return 0


def canonical_of(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
