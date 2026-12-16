"""CLI и HTTP-поверхность роутера (ADR-021 D4/D6): только 127.0.0.1, без внешней сети.

  python -m archspine_router route --observation "<текст>" --json
  python -m archspine_router serve --host 127.0.0.1 --port 8787 --config configs/router.yaml
"""

from __future__ import annotations

import json
import os
import sys

from .catalog import CatalogError, load_catalog
from .config import ConfigError, RouterConfig, find_repo_root, load_config
from .log import RouteLogger
from .policy import CatalogVersionError, PolicyGateError, RouterPolicy

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_BODY_BYTES = 1_048_576
DEFAULT_CONFIG = "configs/router.yaml"


def build_policy(
    config_path=DEFAULT_CONFIG,
    *,
    repo_root=None,
    model: Any | None = None,
    log_override=None,
    gate_passed: bool | None = None,
    gate_path=None,
) -> RouterPolicy:
    cfg_path = os.path.expanduser(os.fspath(config_path))
    root = os.path.abspath(os.fspath(repo_root)) if repo_root is not None else None
    if not os.path.isabs(cfg_path):
        if os.path.exists(cfg_path):
            cfg_path = os.path.abspath(cfg_path)
        else:
            base = root or find_repo_root()
            cfg_path = os.path.abspath(os.path.join(base, cfg_path))
    if root is None:
        root = find_repo_root(os.path.dirname(cfg_path))
        if not os.path.isdir(os.path.join(root, "evals", "archspine-sim", "v1", "harness")):
            cwd_root = find_repo_root()
            if os.path.isdir(os.path.join(cwd_root, "evals", "archspine-sim", "v1", "harness")):
                root = cwd_root
            else:
                pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
                if os.path.isdir(os.path.join(pkg_root, "evals", "archspine-sim", "v1", "harness")):
                    root = pkg_root
                    if not os.path.isabs(os.fspath(config_path)):
                        cfg_path = os.path.abspath(os.path.join(pkg_root, os.fspath(config_path)))
    cfg = load_config(cfg_path, repo_root=root)
    root = os.path.abspath(root or cfg.repo_root)
    catalog = load_catalog(repo_root=root)
    logger = RouteLogger(os.path.expanduser(os.fspath(log_override)) if log_override else cfg.resolved_log_path)
    return RouterPolicy(
        cfg,
        catalog=catalog,
        model=model,
        logger=logger,
        repo_root=root,
        gate_passed=gate_passed,
        gate_path=gate_path,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_route(args: argparse.Namespace) -> int:
    try:
        policy = build_policy(
            args.config,
            repo_root=args.repo_root,
            log_override=args.log_path,
            gate_path=args.gate_path if args.gate_path else None,
        )
    except (ConfigError, PolicyGateError, CatalogError) as exc:
        print(json.dumps({"error": "config_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    history = args.history
    if isinstance(history, list) and len(history) == 1:
        history = history[0]
    try:
        result = policy.route(
            args.observation,
            history=history,
            catalog_version=args.catalog_version,
            log=not args.no_log,
        )
    except (CatalogVersionError, ValueError) as exc:
        print(json.dumps({"error": "invalid_request", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _make_handler(policy: RouterPolicy):
    from http.server import BaseHTTPRequestHandler

    catalog_version = policy.catalog.version

    class Handler(BaseHTTPRequestHandler):
        server_version = "archspine-router/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # тихо, без текста запросов
            pass

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/health", "/healthz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": policy.config.mode,
                        "policy_version": policy.config.policy_version,
                        "catalog_version": catalog_version,
                    },
                )
            elif path == "/route":
                self._send_json(405, {"error": "method_not_allowed"})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path != "/route":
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
            observation = body.get("observation")
            if not isinstance(observation, str) or not observation.strip():
                self._send_json(400, {"error": "invalid_request", "message": "observation обязателен"})
                return
            history = body.get("history")
            version = body.get("catalog_version", catalog_version)
            try:
                result = policy.route(observation, history=history, catalog_version=version)
            except (CatalogVersionError, ValueError) as exc:
                self._send_json(400, {"error": "invalid_request", "message": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 - fail-safe HTTP
                self._send_json(500, {"error": "internal_error", "message": type(exc).__name__})
                return
            self._send_json(200, result)

    return Handler


def make_http_server(policy: RouterPolicy, host: str = "127.0.0.1", port: int = 0):
    if host not in LOOPBACK_HOSTS:
        raise ConfigError(f"HTTP-сервер роутера слушает только loopback: допустимо {LOOPBACK_HOSTS}, получено {host!r}")
    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer((host, int(port)), _make_handler(policy))
    return server


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        policy = build_policy(args.config, repo_root=args.repo_root)
        server = make_http_server(policy, host=args.host, port=args.port)
    except (ConfigError, PolicyGateError, CatalogError) as exc:
        print(json.dumps({"error": "config_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print(
        json.dumps(
            {
                "serving": "archspine-router",
                "url": f"http://{host}:{port}",
                "mode": policy.config.mode,
                "catalog_version": policy.catalog.version,
                "routes": ["GET /health", "POST /route"],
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


class _Args:
    __slots__ = (
        "command", "observation", "history", "catalog_version", "config", "repo_root",
        "log_path", "gate_path", "no_log", "json", "host", "port",
    )

    def __init__(self):
        self.command = None
        self.observation = None
        self.history = None
        self.catalog_version = None
        self.config = DEFAULT_CONFIG
        self.repo_root = None
        self.log_path = None
        self.gate_path = None
        self.no_log = False
        self.json = False
        self.host = "127.0.0.1"
        self.port = 8787


_VALUE_FLAGS = {
    "--observation": "observation",
    "--history": "history",
    "--catalog-version": "catalog_version",
    "--config": "config",
    "--repo-root": "repo_root",
    "--log-path": "log_path",
    "--gate-path": "gate_path",
    "--host": "host",
    "--port": "port",
}
_BOOL_FLAGS = {"--no-log": "no_log", "--json": "json"}
ROUTE_FLAGS = {"--observation", "--history", "--catalog-version", "--config", "--repo-root", "--log-path", "--gate-path", "--no-log", "--json"}
SERVE_FLAGS = {"--config", "--repo-root", "--host", "--port"}


def parse_args(argv: list[str]) -> _Args:
    args = _Args()
    if not argv or argv[0] in ("-h", "--help"):
        args.command = "help"
        return args
    args.command = argv[0]
    allowed = ROUTE_FLAGS if args.command == "route" else SERVE_FLAGS if args.command == "serve" else set()
    if args.command not in ("route", "serve"):
        raise ConfigError(f"неизвестная команда: {args.command!r} (допустимо route|serve)")
    i = 1
    while i < len(argv):
        token = argv[i]
        if token in ("-h", "--help"):
            args.command = "help"
            return args
        if token in _BOOL_FLAGS and token in allowed:
            setattr(args, _BOOL_FLAGS[token], True)
            i += 1
            continue
        if token in _VALUE_FLAGS and token in allowed:
            if i + 1 >= len(argv):
                raise ConfigError(f"флаг {token} требует значения")
            attr = _VALUE_FLAGS[token]
            value = argv[i + 1]
            if attr == "history":
                if args.history is None:
                    args.history = []
                args.history.append(value)
            elif attr == "port":
                try:
                    args.port = int(value)
                except ValueError as exc:
                    raise ConfigError(f"--port: ожидается целое, получено {value!r}") from exc
            else:
                setattr(args, attr, value)
            i += 2
            continue
        raise ConfigError(f"неизвестный аргумент: {token!r}")
    return args


USAGE = (
    "usage: archspine-router route --observation <текст> [--history <текст>] "
    "[--catalog-version V] [--config configs/router.yaml] [--json]\n"
    "       archspine-router serve [--config configs/router.yaml] [--host 127.0.0.1] [--port 8787]"
)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(argv)
    except ConfigError as exc:
        print(json.dumps({"error": "usage_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if args.command == "help":
        print(USAGE)
        return 0
    if args.command == "route":
        if not args.observation:
            print(json.dumps({"error": "usage_error", "message": "--observation обязателен"}, ensure_ascii=False), file=sys.stderr)
            return 2
        return _cmd_route(args)
    if args.command == "serve":
        return _cmd_serve(args)
    print(USAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
