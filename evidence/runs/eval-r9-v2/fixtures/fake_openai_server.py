#!/usr/bin/env python3
"""Механика-заглушка OpenAI-совместимого фасада для проверки стоп-правил.

НЕ модель и НЕ приёмка: отвечает фиксированным R9-объектом, чтобы проверить
на CPU, что eval_roles (а) видит /health, (б) отправляет запросы, (в) при
n < 150 пишет числа, но статус NOT_MEASURED.  Живёт только в fixtures.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWER = {
    "status": "blocked",
    "assumptions": [],
    "open_questions": [],
    "conflicts_with_prior_decisions": [],
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/health":
            self._json(
                200,
                {
                    "status": "ok",
                    "model": "axiom-arch-slice",
                    "loaded": True,
                    "seed": 1337,
                },
            )
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._json(404, {"error": "not_found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self._json(
            200,
            {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "model": "axiom-arch-slice",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(ANSWER, ensure_ascii=False),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 60, "total_tokens": 120},
                "x_axiom_seed": 1337,
            },
            headers={"x_axiom_ttft_ms": "50", "x-axiom-seed": "1337"},
        )

    def _json(self, code: int, payload: dict, headers: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18099)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
