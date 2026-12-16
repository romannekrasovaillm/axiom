#!/usr/bin/env python3
"""Детерминированный локальный OpenAI-совместимый провайдер для E2E браузерного ArchSpine.

Это НЕ модель jev-slm и не доказательство её качества: провайдер изображает
внешнюю main-LLM потребителя, чтобы браузерный ArchSpine (`spine ui`) прошёл
реальный агентный цикл и вызвал настоящий MCP-инструмент `route_request`.
Модель jev-slm в E2E — реальный MCP-сервер `python3 -m mcp_server --profile router`.

Поведение:
  * если среди tools есть функция с `route_request` — вернуть tool_call на неё
    с observation = последнее user-сообщение (или фиксированное наблюдение);
  * если в истории уже есть tool-результат — вернуть финальный текст с его
    началом (демонстрирует, что ArchSpine получил и передал ответ jev-slm);
  * поддержка stream=true (SSE) и stream=false; только loopback.

  python3 integrations/archspine/e2e_llm_stub.py --port 18899
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = "jev-e2e-stub"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
DEFAULT_OBSERVATION = "Проверь ARCHITECTURE-SPINE.md на нарушения"
CATALOG_VERSION = "0.8.31"


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


def _pick_tool(tools: list[dict]) -> str | None:
    for tool in tools or []:
        fn = (tool or {}).get("function") or {}
        name = str(fn.get("name") or "")
        if "route_request" in name:
            return name
    return None


def _completion(model: str, body: dict) -> dict:
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    tool_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    user_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    observation = DEFAULT_OBSERVATION
    if user_messages:
        text = _text_of(user_messages[-1].get("content")).strip()
        if text:
            observation = text[:4000]
    if tool_messages:
        tool_text = _text_of(tool_messages[-1].get("content"))
        try:
            data = json.loads(tool_text)
            summary = json.dumps(
                {
                    "status": data.get("status"),
                    "source": data.get("source"),
                    "match_type": data.get("match_type"),
                    "tool": data.get("tool"),
                    "calibration_id": data.get("calibration_id"),
                    "thresholds_used": data.get("thresholds_used"),
                },
                ensure_ascii=False,
            )
        except Exception:  # noqa: BLE001
            summary = tool_text[:600]
        message = {"role": "assistant", "content": f"Ответ jev-slm route_request: {summary}"}
        return {
            "id": "chatcmpl-jev-e2e",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
    tool_name = _pick_tool(tools)
    if tool_name:
        arguments = json.dumps(
            {"observation": observation, "catalog_version": CATALOG_VERSION},
            ensure_ascii=False,
        )
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_jev_e2e_1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                }
            ],
        }
        return {
            "id": "chatcmpl-jev-e2e",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
    return {
        "id": "chatcmpl-jev-e2e",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


def _sse_chunks(payload: dict) -> bytes:
    choice = payload["choices"][0]
    message = choice["message"]
    model = payload["model"]
    created = payload["created"]
    events = []
    if message.get("tool_calls"):
        events.append(
            {
                "id": payload["id"], "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "tool_calls": [
                        {
                            "index": 0, "id": message["tool_calls"][0]["id"], "type": "function",
                            "function": message["tool_calls"][0]["function"],
                        }
                    ]}, "finish_reason": None}
                ],
            }
        )
    else:
        events.append(
            {
                "id": payload["id"], "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": message.get("content") or ""}, "finish_reason": None}],
            }
        )
    events.append(
        {
            "id": payload["id"], "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}],
            "usage": payload.get("usage"),
        }
    )
    raw = "".join("data: " + json.dumps(e, ensure_ascii=False) + "\n\n" for e in events)
    return (raw + "data: [DONE]\n\n").encode("utf-8")


def make_handler(default_model: str = DEFAULT_MODEL):
    class Handler(BaseHTTPRequestHandler):
        server_version = "jev-e2e-llm-stub/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": default_model, "object": "model", "owned_by": "local"}]})
            elif path in ("/health", "/healthz"):
                self._json(200, {"status": "ok", "model": default_model})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._json(404, {"error": {"message": "not found"}})
                return
            length = int(self.headers.get("Content-Length") or "0")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": {"message": "bad json"}})
                return
            model = str(body.get("model") or default_model)
            payload = _completion(model, body)
            if body.get("stream"):
                self._send(200, _sse_chunks(payload), "text/event-stream; charset=utf-8")
            else:
                self._json(200, payload)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18899)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    if a.host not in LOOPBACK:
        print("только loopback", file=sys.stderr)
        return 2
    server = ThreadingHTTPServer((a.host, a.port), make_handler(a.model))
    print(json.dumps({"serving": "jev-e2e-llm-stub", "url": f"http://{a.host}:{a.port}/v1", "model": a.model}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
