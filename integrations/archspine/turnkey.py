#!/usr/bin/env python3
"""Turnkey-сервинг модели для ArchSpine: проверка готовности, запуск и проба контракта.

Контур интеграции (ADR-016 D6): ArchSpine обращается к модели как к OpenAI-совместимому
endpoint (`src/llm/openai_compat.rs`). Этот файл — единая точка входа: он не заменяет
`training/serve.py` (PyTorch-модель) и `packages/mcp-server` (DEC/специалист), а связывает
их с деплоем и проверяет, что отдача соответствует контракту.

Команды (только stdlib; сеть — только loopback):

  python3 integrations/archspine/turnkey.py check --mode role --run <run_id>
  python3 integrations/archspine/turnkey.py plan  --mode advisor --run <run_id>
  python3 integrations/archspine/turnkey.py serve --mode role --run <run_id> [--port 18790]
  python3 integrations/archspine/turnkey.py probe --url http://127.0.0.1:18790/v1
  python3 integrations/archspine/turnkey.py selftest

Команды возвращают JSON в stdout. Коды возврата: 0 — ок, 1 — ошибка/неготовность,
2 — ядро контракта ок, но есть расхождения с полной конформностью (только probe).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18790
DEFAULT_TEMPERATURE = 1.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
BASE_CKPT_REL = Path("artifacts") / "skeleton-32m-baseline" / "checkpoint-000902"
MANIFEST_REQUIRED = (
    "model_id",
    "weights_sha256",
    "checkpoint_date",
    "data_mix_id",
    "tokenizer_sha256",
)
def _emit(obj: dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _check(checks: list[dict[str, Any]], cid: str, ok: bool, detail: str, *, blocking: bool = True) -> bool:
    checks.append({"id": cid, "ok": bool(ok), "blocking": blocking, "detail": detail})
    return bool(ok)


def _port_free(host: str, port: int) -> tuple[bool, str]:
    try:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True, f"{host}:{port} свободен"
    except OSError as exc:
        return False, f"{host}:{port} недоступен для bind: {exc}"


def _find_free_port(host: str = DEFAULT_HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _model_id_for_run(run: str) -> str:
    return f"jev-slm-32m-sft-{run}"


def _serve_command(repo: Path, *, mode: str, run: str, host: str, port: int, temperature: float, allow_think: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(repo / "training" / "serve.py"),
        "--run",
        run,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if mode == "advisor":
        cmd.extend(["--scored", "--temperature", str(temperature)])
    elif not allow_think:
        # ADR-016: на носителе 32M механическая мысль снижает точность — режим мысли выключен.
        cmd.append("--strip-think")
    return cmd


def _artifact_check(path: Path, checks: list[dict[str, Any]]) -> None:
    manifest_path = path / "manifest.json" if path.is_dir() else path
    if not _check(checks, "artifact_manifest_exists", manifest_path.is_file(), f"манифест: {manifest_path}"):
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _check(checks, "artifact_manifest_json", False, f"манифест не читается: {exc}")
        return
    missing = [key for key in MANIFEST_REQUIRED if not manifest.get(key)]
    _check(
        checks,
        "artifact_manifest_fields",
        not missing,
        "манифест полон" if not missing else f"нет обязательных полей: {', '.join(missing)}",
    )


def run_check(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    repo = Path(args.repo_root).expanduser().resolve() if args.repo_root else ROOT
    checks: list[dict[str, Any]] = []
    mode = args.mode
    host = args.host
    port = int(args.port)

    _check(checks, "host_loopback", host in LOOPBACK_HOSTS, f"host={host} (разрешён только loopback)")
    _check(checks, "repo_root", repo.is_dir(), f"корень репозитория: {repo}")
    _check(
        checks,
        "python_version",
        sys.version_info >= (3, 11),
        f"python {sys.version_info.major}.{sys.version_info.minor} (нужен >= 3.11)",
    )
    free, detail = _port_free(host, port)
    _check(checks, "port_free", free, detail)

    model_id: str | None = None
    command: list[str] | None = None
    if args.run:
        run = args.run
        serve_py = repo / "training" / "serve.py"
        _check(checks, "training_serve_present", serve_py.is_file(), f"сервер: {serve_py}")
        base = repo / BASE_CKPT_REL
        base_ok = (base / "config.yaml").is_file() and (base / "weights.pt").is_file() and (base / "tokenizer" / "tokenizer.json").is_file()
        _check(checks, "base_checkpoint_present", base_ok, f"базовый чекпойнт (вне git, AD-7): {base}")
        run_ckpt = repo / "training" / "runs" / f"{run}.pt"
        size = run_ckpt.stat().st_size if run_ckpt.is_file() else 0
        _check(
            checks,
            "run_checkpoint_present",
            run_ckpt.is_file() and size > 0,
            f"веса прогона (вне git, AD-7): {run_ckpt}" + (f" ({size} байт)" if size else ""),
        )
        import importlib.util

        torch_spec = importlib.util.find_spec("torch")
        _check(checks, "torch_available", torch_spec is not None, "torch импортируем" if torch_spec else "torch не установлен в этом окружении")
        model_id = _model_id_for_run(run)
        command = _serve_command(
            repo,
            mode=mode,
            run=run,
            host=host,
            port=port,
            temperature=float(args.temperature),
            allow_think=bool(args.allow_think),
        )
        _check(checks, "mode_flag", mode in {"role", "advisor"}, f"режим {mode}: " + ("--scored" if mode == "advisor" else "генерация/контракт"))
    elif args.artifact:
        artifact = Path(args.artifact).expanduser().resolve()
        _artifact_check(artifact, checks)
        mcp_src = repo / "packages" / "mcp-server" / "src"
        _check(checks, "mcp_server_present", mcp_src.is_dir(), f"пакет mcp-server: {mcp_src}")
        model_id = "artifact"
        command = [
            sys.executable,
            "-m",
            "mcp_server",
            "--profile",
            "arch,advice",
            "--model-artifact",
            str(artifact),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--repo-root",
            str(repo),
        ]
    else:
        _check(checks, "run_or_artifact", False, "нужен --run <run_id> или --artifact <manifest/каталог>")

    env = {"CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONUNBUFFERED": "1"}
    if args.artifact:
        env["PYTHONPATH"] = str(repo / "packages" / "mcp-server" / "src")
    ok = all(item["ok"] for item in checks if item["blocking"])
    report = {
        "ok": ok,
        "mode": mode,
        "model_id": model_id,
        "artifact_mode": bool(args.artifact),
        "checks": checks,
        "command": command,
        "env": env,
    }
    return report, 0 if ok else 1


def cmd_check(args: argparse.Namespace) -> int:
    report, code = run_check(args)
    _emit(report)
    return code


def cmd_plan(args: argparse.Namespace) -> int:
    report, _code = run_check(args)
    # План печатается даже при неготовности: он показывает, что именно нужно хосту.
    _emit(report)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    report, code = run_check(args)
    if not report["ok"]:
        report["error"] = "сервер не запущен: проверьте blocking-пункты checks"
        _emit(report)
        return 1
    _emit({"starting": True, "command": report["command"], "env": report["env"], "model_id": report["model_id"]})
    env = dict(os.environ)
    env.update(report["env"])
    os.execvpe(report["command"][0], report["command"], env)
    return 0  # pragma: no cover


def _http(method: str, url: str, body: Any = None, headers: dict[str, str] | None = None, timeout: float = 15.0) -> tuple[int, dict[str, str], bytes]:
    data: bytes | None = None
    hdrs = dict(headers or {})
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        else:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read() if hasattr(exc, "read") else b""
        return int(exc.code), {k.lower(): v for k, v in (exc.headers or {}).items()}, raw


def _parse_json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def probe_endpoint(base_url: str, model: str | None = None, timeout: float = 15.0) -> dict[str, Any]:
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    checks: list[dict[str, Any]] = []

    # 1. GET /v1/models
    resolved_model = model
    try:
        status, _headers, raw = _http("GET", f"{base}/models", timeout=timeout)
        payload = _parse_json(raw)
        data = payload.get("data") if isinstance(payload, dict) else None
        ids = [str(item.get("id")) for item in data or [] if isinstance(item, dict) and item.get("id")]
        ok = status == 200 and bool(ids)
        detail = f"status={status}, models={ids[:4]}"
        if model:
            ok = ok and model in ids
            detail += f", ожидалась модель {model}"
        if ids and not resolved_model:
            resolved_model = ids[0]
        _check(checks, "models", ok, detail)
    except Exception as exc:  # noqa: BLE001
        _check(checks, "models", False, f"ошибка запроса: {exc}")

    model_for_requests = resolved_model or "jev-slm"

    # 2. POST /v1/chat/completions (non-stream)
    chat_payload = {
        "model": model_for_requests,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    try:
        status, _headers, raw = _http("POST", f"{base}/chat/completions", body=chat_payload, timeout=timeout)
        payload = _parse_json(raw)
        choices = payload.get("choices") if isinstance(payload, dict) else None
        message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        has_content = isinstance(message, dict) and (isinstance(message.get("content"), str) or bool(message.get("tool_calls")))
        _check(checks, "chat", status == 200 and bool(choices) and has_content, f"status={status}, message_keys={sorted((message or {}).keys())}")
        usage = payload.get("usage") if isinstance(payload, dict) else None
        usage_ok = isinstance(usage, dict) and all(key in usage for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        _check(checks, "usage", usage_ok, f"usage={usage if isinstance(usage, dict) else None}")
    except Exception as exc:  # noqa: BLE001
        _check(checks, "chat", False, f"ошибка запроса: {exc}")
        _check(checks, "usage", False, "chat не выполнен")

    # 3. SSE-стриминг (§2 п.2)
    try:
        body = dict(chat_payload, stream=True)
        status, headers, raw = _http("POST", f"{base}/chat/completions", body=body, timeout=timeout)
        ctype = headers.get("content-type", "")
        text = raw.decode("utf-8", errors="replace")
        sse_chunks = [line[6:].strip() for line in text.splitlines() if line.startswith("data: ") and line[6:].strip() not in {"", "[DONE]"}]
        parsed = 0
        for chunk in sse_chunks:
            obj = _parse_json(chunk.encode("utf-8"))
            if isinstance(obj, dict) and obj.get("choices"):
                parsed += 1
        ok = status == 200 and ctype.startswith("text/event-stream") and parsed > 0 and "data: [DONE]" in text
        _check(
            checks,
            "conformance:sse",
            ok,
            f"status={status}, content-type={ctype or '?'}, чанков={parsed}, [DONE]={'data: [DONE]' in text}",
            blocking=False,
        )
    except Exception as exc:  # noqa: BLE001
        _check(checks, "conformance:sse", False, f"ошибка запроса: {exc}", blocking=False)

    # 4. tool_calls (§2 п.3)
    try:
        tool_body = {
            "model": model_for_requests,
            "messages": [{"role": "user", "content": "реши, что делать дальше"}],
            "max_tokens": 32,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "decide_next_step",
                        "description": "вернуть следующий шаг",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                    },
                }
            ],
        }
        status, _headers, raw = _http("POST", f"{base}/chat/completions", body=tool_body, timeout=timeout)
        payload = _parse_json(raw)
        message = ((payload or {}).get("choices") or [{}])[0].get("message") or {}
        calls = message.get("tool_calls") or []
        call_ok = False
        if calls and isinstance(calls, list):
            fn = (calls[0] or {}).get("function") or {}
            args_raw = fn.get("arguments")
            try:
                args_ok = isinstance(json.loads(args_raw), dict) if isinstance(args_raw, str) else isinstance(args_raw, dict)
            except json.JSONDecodeError:
                args_ok = False
            call_ok = fn.get("name") == "decide_next_step" and args_ok
        _check(checks, "conformance:tool_calls", status == 200 and call_ok, f"status={status}, tool_calls={len(calls) if isinstance(calls, list) else 0}", blocking=False)
    except Exception as exc:  # noqa: BLE001
        _check(checks, "conformance:tool_calls", False, f"ошибка запроса: {exc}", blocking=False)

    # 5. Коды ошибок (§2 п.4)
    try:
        status, _headers, raw = _http("POST", f"{base}/chat/completions", body=b"{", headers={"Content-Type": "application/json"}, timeout=timeout)
        _check(checks, "bad_json_400", status == 400, f"status={status}")
    except Exception as exc:  # noqa: BLE001
        _check(checks, "bad_json_400", False, f"ошибка запроса: {exc}")

    try:
        status, _headers, _raw = _http("GET", f"{base}/no-such-route-archspine", timeout=timeout)
        _check(checks, "unknown_route_404", status == 404, f"status={status}")
    except Exception as exc:  # noqa: BLE001
        _check(checks, "unknown_route_404", False, f"ошибка запроса: {exc}")

    try:
        unknown = dict(chat_payload, model="__archspine_missing_model__")
        status, _headers, _raw = _http("POST", f"{base}/chat/completions", body=unknown, timeout=timeout)
        _check(checks, "conformance:unknown_model_404", status == 404, f"status={status}", blocking=False)
    except Exception as exc:  # noqa: BLE001
        _check(checks, "conformance:unknown_model_404", False, f"ошибка запроса: {exc}", blocking=False)

    core_ok = all(item["ok"] for item in checks if item["blocking"])
    conf_ok = all(item["ok"] for item in checks if not item["blocking"])
    failed_core = [item["id"] for item in checks if item["blocking"] and not item["ok"]]
    failed_conf = [item["id"] for item in checks if not item["blocking"] and not item["ok"]]
    return {
        "url": base,
        "model": resolved_model,
        "core_ok": core_ok,
        "conformance_ok": conf_ok,
        "ok": core_ok and conf_ok,
        "failed_core": failed_core,
        "failed_conformance": failed_conf,
        "checks": checks,
    }


def cmd_probe(args: argparse.Namespace) -> int:
    report = probe_endpoint(args.url, args.model, timeout=float(args.timeout))
    _emit(report)
    if not report["core_ok"]:
        return 1
    if not report["conformance_ok"] and args.require_conformance:
        return 2
    return 0


def _wait_ready(health_url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, _headers, _raw = _http("GET", health_url, timeout=2.0)
            if status == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.2)
    return False


def cmd_selftest(args: argparse.Namespace) -> int:
    repo = Path(args.repo_root).expanduser().resolve() if args.repo_root else ROOT
    port = _find_free_port()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "packages" / "mcp-server" / "src")
    cmd = [
        sys.executable,
        "-m",
        "mcp_server",
        "--profile",
        "arch,advice",
        "--stub-model",
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--repo-root",
        str(repo),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    result: dict[str, Any]
    try:
        root_url = f"http://127.0.0.1:{port}"
        url = f"{root_url}/v1"
        if not _wait_ready(f"{root_url}/health", timeout=20.0):
            stderr = ""
            if proc.poll() is not None and proc.stderr is not None:
                stderr = proc.stderr.read().decode("utf-8", errors="replace")[-800:]
            result = {"ok": False, "phase": "startup", "error": "stub-сервер не поднялся", "stderr": stderr, "command": cmd}
            _emit(result)
            return 1
        probe = probe_endpoint(url)
        result = {
            "ok": probe["core_ok"],
            "conformance_ok": probe["conformance_ok"],
            "probe": probe,
            "note": "selftest проверяет инструмент и HTTP-ядро на stub-сервере mcp-server; реальные веса и PyTorch-путь training/serve.py проверяются командой check на хосте с artifacts/",
        }
        _emit(result)
        return 0 if probe["core_ok"] else 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Turnkey-сервинг модели для ArchSpine (OpenAI-совместимый endpoint)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--repo-root", help="корень репозитория (по умолчанию — корень этого дерева)")
        p.add_argument("--mode", choices=["role", "advisor"], default="role", help="role — ролевая модель (генерация), advisor — советник решений (--scored)")
        p.add_argument("--run", help="идентификатор прогона training/runs/<run>.pt")
        p.add_argument("--artifact", help="манифест/каталог артефакта для mcp-server (вместо --run)")
        p.add_argument("--host", default=DEFAULT_HOST, help="адрес прослушивания (только loopback)")
        p.add_argument("--port", type=int, default=DEFAULT_PORT)
        p.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
        p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="температура для режима advisor")
        p.add_argument("--allow-think", action="store_true", help="не добавлять --strip-think (режим мысли; по умолчанию выключен, ADR-016)")

    for name in ("check", "plan", "serve"):
        p = sub.add_parser(name)
        add_common(p)
        p.set_defaults(func={"check": cmd_check, "plan": cmd_plan, "serve": cmd_serve}[name])

    probe = sub.add_parser("probe")
    probe.add_argument("--url", default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}/v1")
    probe.add_argument("--model", help="ожидаемый id модели")
    probe.add_argument("--timeout", type=float, default=15.0)
    probe.add_argument("--require-conformance", action="store_true", help="вернуть 2, если есть расхождения конформности")
    probe.set_defaults(func=cmd_probe)

    st = sub.add_parser("selftest")
    st.add_argument("--repo-root", help="корень репозитория")
    st.set_defaults(func=cmd_selftest)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
