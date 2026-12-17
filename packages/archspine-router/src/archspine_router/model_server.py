"""Локальный HTTP-сервис модели роутера (ADR-021 D6, поправка 2026-12-16).

Зачем отдельный сервис:
  * адаптер модели (``RouterModel``) требует JAX/ml_dtypes и окружения ``venv-axiom-0112cpu-py312``;
  * MCP-сервер и путь правил живут в системном Python; в ``router.mode: hybrid``
    они обращаются к этому сервису по loopback-HTTP (``model.transport: http``);
  * сервис только слушает 127.0.0.1, не ходит во внешнюю сеть, проверяет sha256
    артефакта и пин ``axiom_commit`` при загрузке модели; таймаут/ошибка →
    ``ModelTimeout``/``ModelUnavailable`` на клиенте (fail-safe: политика вернёт
    ``status: unavailable``, правила продолжат работать).

Запуск (в venv Axiom, где есть jax/tokenizers):

  PYTHONPATH=packages/archspine-router/src \
  /home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
    --config configs/router.yaml --host 127.0.0.1 --port 8793 --preload

Маршруты:
  GET  /health   — статус, sha256 модели, axiom_commit, загружена ли модель и
                   ``hardware``: фактический JAX backend/device (active/backend/
                   device/devices/jax_version), хост/CPU/платформа и справочно
                   nvidia-smi (VRAM/драйвер);
  POST /generate — {prompt, candidates?, max_new_tokens?, timeout_ms?} →
                   {text, noul_probability, probabilities, confidence, margin,
                    logits_source, elapsed_ms, model_sha256, axiom_commit}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from .config import ConfigError, load_config
from .model import (
    LOOPBACK_HOSTS,
    ModelResult,
    ModelTimeout,
    ModelUnavailable,
    RouterModel,
)

DEFAULT_CONFIG = "configs/router.yaml"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8793
MAX_BODY_BYTES = 262_144
MAX_PROMPT_CHARS = 32_768
MAX_NEW_TOKENS = 512


class _State:
    def __init__(self, model: RouterModel):
        self.model = model
        self.lock = threading.Lock()
        self.load_error: str | None = None

    def preload(self) -> bool:
        try:
            with self.lock:
                self.model.load()
            return True
        except ModelUnavailable as exc:
            self.load_error = str(exc) or type(exc).__name__
            return False
        except Exception as exc:  # noqa: BLE001 - health должен отвечать, а не падать
            self.load_error = f"{type(exc).__name__}: {exc}"
            return False

    def health(self) -> dict:
        loaded = bool(getattr(self.model, "_loaded", False))
        available = self.model.available() if hasattr(self.model, "available") else False
        error = self.load_error
        if not loaded:
            try:
                with self.lock:
                    self.model.load()
                loaded = True
                error = None
            except ModelUnavailable as exc:
                error = str(exc) or type(exc).__name__
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        hardware = None
        hardware_fn = getattr(self.model, "hardware", None)
        if callable(hardware_fn):
            try:
                hardware = hardware_fn()
            except Exception as exc:  # noqa: BLE001 - health должен отвечать всегда
                hardware = {"error": f"{type(exc).__name__}: {exc}"}
        return {
            "status": "ok" if loaded else "unavailable",
            "loaded": loaded,
            "artifact_available": available,
            "model_sha256": self.model.expected_sha256 or None,
            "axiom_commit": self.model.axiom_commit,
            "axiom_path": self.model.axiom_path,
            "load_error": None if loaded else (error or self.load_error),
            "hardware": hardware,
        }

    def warmup(self) -> tuple[bool, float, str | None]:
        """Прогрев после preload: компилирует forward/логиты/decode до первого запроса."""
        try:
            with self.lock:
                self.model.load()
                started = time.perf_counter()
                self.model.generate(
                    "Наблюдение: Проверь ARCHITECTURE-SPINE.md на нарушения",
                    candidates=["spine_lint", "null"],
                    max_new_tokens=4,
                    timeout_ms=None,
                )
                return True, (time.perf_counter() - started) * 1000.0, None
        except ModelUnavailable as exc:
            self.load_error = str(exc)[:240]
            return False, 0.0, str(exc)[:240]
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"{type(exc).__name__}: {exc}"[:240]

    def generate(self, payload: dict) -> tuple[int, dict]:
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return 400, {"error": "invalid_request", "message": "prompt обязателен"}
        if len(prompt) > MAX_PROMPT_CHARS:
            return 400, {"error": "invalid_request", "message": "prompt слишком длинный"}
        candidates = payload.get("candidates") or []
        if not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
            return 400, {"error": "invalid_request", "message": "candidates — список строк"}
        max_new_tokens = payload.get("max_new_tokens", self.model.max_new_tokens)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            return 400, {"error": "invalid_request", "message": "max_new_tokens — положительное целое"}
        if max_new_tokens > MAX_NEW_TOKENS:
            max_new_tokens = MAX_NEW_TOKENS
        timeout_ms = payload.get("timeout_ms")
        if timeout_ms is not None and (
            isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)) or timeout_ms <= 0
        ):
            return 400, {"error": "invalid_request", "message": "timeout_ms — положительное число"}
        try:
            with self.lock:
                self.model.load()
                result: ModelResult = self.model.generate(
                    prompt,
                    candidates=candidates,
                    max_new_tokens=max_new_tokens,
                    timeout_ms=None if timeout_ms is None else float(timeout_ms),
                )
        except ModelTimeout as exc:
            return 504, {"status": "timeout", "error": str(exc)[:240]}
        except ModelUnavailable as exc:
            self.load_error = str(exc)[:240]
            return 503, {"status": "unavailable", "error": str(exc)[:240]}
        except Exception as exc:  # noqa: BLE001 - любой сбой модели → unavailable (fail-safe)
            return 503, {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:240]}
        return 200, {
            "text": result.text,
            "noul_probability": float(result.noul_probability),
            "probabilities": dict(result.probabilities or {}),
            "confidence": float(result.confidence),
            "margin": float(result.margin),
            "logits_source": result.logits_source,
            "elapsed_ms": round(float(result.elapsed_ms), 3),
            "model_sha256": self.model.expected_sha256 or None,
            "axiom_commit": self.model.axiom_commit,
        }


def make_handler(state: _State):
    class Handler(BaseHTTPRequestHandler):
        server_version = "archspine-router-model/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # тихо: без текста запросов в журнал
            pass

        def _send_json(self, code: int, body: dict) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                # клиент ушёл по таймауту — это штатный fail-safe путь
                return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/health", "/healthz"):
                health = state.health()
                self._send_json(200 if health["status"] == "ok" else 503, health)
            elif path == "/generate":
                self._send_json(405, {"error": "method_not_allowed"})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path != "/generate":
                self._send_json(404, {"error": "not_found"})
                return
            length_raw = self.headers.get("Content-Length") or "0"
            try:
                length = int(length_raw)
            except ValueError:
                self._send_json(400, {"error": "bad_content_length"})
                return
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "body_too_large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "bad_json"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "bad_json", "message": "тело должно быть объектом"})
                return
            code, payload = state.generate(body)
            self._send_json(code, payload)

    return Handler


def make_server(state: _State, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> HTTPServer:
    """Однопоточный HTTP-сервер: все вызовы JAX идут из одного потока.

    ThreadingHTTPServer создаёт новый поток на запрос; на GPU-JAX повторные
    вызовы из разных потоков приводили к падению процесса (GB10, 2026-12-16).
    Модель и так сериализована lock'ом, поэтому очередь запросов — норма.
    """
    if host not in LOOPBACK_HOSTS:
        raise ConfigError(
            f"сервис модели слушает только loopback: допустимо {LOOPBACK_HOSTS}, получено {host!r}"
        )
    return HTTPServer((host, int(port)), make_handler(state))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Локальный HTTP-сервис модели роутера (loopback-only)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--preload", action="store_true", help="загрузить модель до первого запроса")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, repo_root=args.repo_root)
        model = RouterModel(cfg.model_section(), repo_root=args.repo_root or cfg.repo_root)
        state = _State(model)
        server = make_server(state, host=args.host, port=args.port)
    except ConfigError as exc:
        print(json.dumps({"error": "config_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    except ModelUnavailable as exc:
        print(json.dumps({"error": "model_unavailable", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    if args.preload:
        ok = state.preload()
        warm_ok, warm_ms, warm_err = (False, 0.0, None)
        if ok:
            warm_ok, warm_ms, warm_err = state.warmup()
        print(
            json.dumps(
                {
                    "preload": ok,
                    "warmup": warm_ok,
                    "warmup_ms": round(warm_ms, 1),
                    "warmup_error": warm_err,
                    "model": "archspine-router-model",
                    "model_sha256": cfg.model_sha256,
                    "axiom_commit": cfg.axiom_commit,
                    "load_error": state.load_error,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    host, port = server.server_address[:2]
    print(
        json.dumps(
            {
                "serving": "archspine-router-model",
                "url": f"http://{host}:{port}",
                "routes": ["GET /health", "POST /generate"],
                "model_sha256": cfg.model_sha256,
                "axiom_commit": cfg.axiom_commit,
                "loaded": bool(getattr(model, "_loaded", False)),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
