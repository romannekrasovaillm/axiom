#!/usr/bin/env python3
"""UI E2E: локальная модель jev-slm через ArchSpine WebUI + железо инференса.

Что проверяется:
  * установленный ``spine`` (последняя версия с auto-MCP) реально поднимает
    WebUI, подключает MCP-сервер ``jev-slm`` и регистрирует
    ``jev-slm__route_request``;
  * после сообщения в браузере (Playwright) ArchSpine делает ровно один вызов
    инструмента, а его результат приходит из модели: ``source=model``,
    ``tool=spine_lint``, калиброванный ``calibration_id`` и пороги;
  * ``/health`` сервиса модели показывает фактическое железо инференса:
    JAX backend/device (``hardware.active=true``, ``backend=gpu|cpu``,
    ``device=...``), хост/CPU/платформу, справочно nvidia-smi (VRAM/драйвер);
  * результат инструмента в журнале сессии совпадает с ``/health`` по
    sha256/axiom_commit (``provenance.transport_mode=remote``).

Важно: main-LLM в этом E2E — детерминированный stub
(``integrations/archspine/e2e_llm_stub.py``), он нужен только чтобы ArchSpine
прошёл агентный цикл. MCP-сервер ``jev-slm``, HTTP-сервис модели и сама модель
— настоящие.

Запуск:
  pytest tests/test_archspine_ui_local_model.py -q -s
  python3 tests/test_archspine_ui_local_model.py

Зависимости: Python ``playwright`` + Chromium/Google Chrome, установленный
``spine`` (``ARCHSPINE_BIN``, по умолчанию ``/home/roman/.local/bin/spine``),
сервис модели на ``http://127.0.0.1:8793`` (если он не запущен, тест поднимет
его через ``venv-axiom-0112cpu-py312`` и после теста остановит).

Переменные:
  ARCHSPINE_BIN=/path/to/spine     бинарь ArchSpine (по умолчанию latest)
  JEV_MODEL_HEALTH=http://.../health  health сервиса модели
  JEV_ALLOW_CPU=1                  не требовать backend=gpu (dev/CPU-профиль)
  JEV_E2E_REPORT=/path/report.json записать JSON-отчёт и копию журнала сессии
  JEV_E2E_SCREENSHOT=/path/ui.png  сохранить скриншот UI
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from archspine_router.config import load_config  # noqa: E402

CFG = load_config(ROOT / "configs" / "router.yaml", repo_root=ROOT)
MODEL_BASE = CFG.endpoint.rsplit("/generate", 1)[0]
MODEL_HEALTH_URL = os.environ.get("JEV_MODEL_HEALTH", f"{MODEL_BASE}/health")
OBSERVATION = "Проверь ARCHITECTURE-SPINE.md на нарушения"
DEFAULT_SPINE = "/home/roman/.local/bin/spine"
STUB_PATH = ROOT / "integrations" / "archspine" / "e2e_llm_stub.py"
DEFAULT_AXIOM_PYTHON = "/home/roman/venv-axiom-0112cpu-py312/bin/python"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _http_json(url: str, timeout: float = 5.0) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_http(url: str, timeout: float, proc: subprocess.Popen | None = None) -> dict:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"процесс завершился с кодом {proc.returncode} до готовности {url}")
        try:
            return _http_json(url, timeout=2.0)
        except Exception as exc:  # noqa: BLE001 - ждём подъёма сервиса
            last_error = exc
            time.sleep(0.25)
    raise RuntimeError(f"не дождались {url}: {last_error}")


def _wait_health(timeout: float, proc: subprocess.Popen | None = None) -> dict:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"сервис модели завершился с кодом {proc.returncode}")
        try:
            health = _http_json(MODEL_HEALTH_URL, timeout=3.0)
            if health.get("status") == "ok" and health.get("loaded") is True:
                return health
            last_error = RuntimeError(f"/health: {health}")
        except Exception as exc:  # noqa: BLE001 - сервис ещё загружает модель
            last_error = exc
        time.sleep(0.5)
    raise RuntimeError(f"не дождались готовности /health: {last_error}")


def _cuda_ld_library_path() -> str:
    bases = sorted(Path("/home/roman/miniconda3/lib").glob("python*/site-packages/nvidia"))
    dirs: list[str] = []
    for base in bases:
        for package in sorted(base.glob("*")):
            for lib_name in ("lib", "lib64"):
                lib_dir = package / lib_name
                if lib_dir.is_dir():
                    dirs.append(str(lib_dir))
    if dirs:
        return os.pathsep.join(dirs)
    return os.environ.get("LD_LIBRARY_PATH", "")


def _service_env() -> dict[str, str]:
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    src = str(ROOT / "packages" / "archspine-router" / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    ld_path = _cuda_ld_library_path()
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    return env


def _stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            pass


def _tail(path: Path, lines: int = 30) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


@contextmanager
def _model_service():
    """Использовать запущенный сервис; при закрытом порте поднять и погасить свой."""
    started: subprocess.Popen | None = None
    log_path: Path | None = None
    health: dict | None = None
    host, port = "127.0.0.1", 8793
    try:
        parsed = urllib.parse.urlparse(MODEL_HEALTH_URL)
        host = parsed.hostname or host
        port = parsed.port or port
    except Exception:  # noqa: BLE001
        pass
    try:
        try:
            health = _wait_health(timeout=2.0)
        except Exception as exc:
            if _port_open(host, port):
                raise RuntimeError(
                    f"порт {host}:{port} занят, но /health не готов: {exc}"
                ) from exc
            python = Path(os.environ.get("JEV_AXIOM_PYTHON", DEFAULT_AXIOM_PYTHON))
            if not python.is_file():
                raise unittest.SkipTest(
                    f"сервис модели не запущен и нет venv Axiom: {python}"
                ) from exc
            log_path = Path(tempfile.mkstemp(prefix="jev-model-service-", suffix=".log")[1])
            log_handle = log_path.open("w", encoding="utf-8")
            cmd = [
                str(python),
                "-m",
                "archspine_router.model_server",
                "--config",
                str(ROOT / "configs" / "router.yaml"),
                "--repo-root",
                str(ROOT),
                "--host",
                host,
                "--port",
                str(port),
                "--preload",
            ]
            started = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=_service_env(),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            log_handle.close()
            try:
                health = _wait_health(timeout=180.0, proc=started)
            except Exception as exc:
                raise RuntimeError(
                    f"сервис модели не поднялся: {exc}\n--- log ---\n{_tail(log_path)}"
                ) from exc
        yield health
    finally:
        _stop_process(started)
        if log_path is not None:
            try:
                log_path.unlink()
            except OSError:
                pass


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_test_configs(tmp: Path, stub_port: int) -> tuple[Path, Path, Path]:
    workspace = tmp / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (tmp / "sessions").mkdir(exist_ok=True)
    (tmp / "state").mkdir(exist_ok=True)
    (tmp / "reports").mkdir(exist_ok=True)

    mcp_path = tmp / "mcp.json"
    mcp = {
        "mcpServers": {
            "jev-slm": {
                "command": sys.executable,
                "args": [
                    "-m",
                    "mcp_server",
                    "--profile",
                    "router",
                    "--repo-root",
                    str(ROOT),
                ],
                "env": {
                    "PYTHONPATH": (
                        f"{ROOT / 'packages' / 'mcp-server' / 'src'}:"
                        f"{ROOT / 'packages' / 'archspine-router' / 'src'}"
                    ),
                    "JEV_SLM_ROOT": str(ROOT),
                    "JEV_ROUTER_CONFIG": str(ROOT / "configs" / "router.yaml"),
                },
            }
        }
    }
    mcp_path.write_text(json.dumps(mcp, ensure_ascii=False, indent=2), encoding="utf-8")

    cfg_path = tmp / "arch-harness.toml"
    cfg_text = f"""default_model = "jev-e2e-stub"

[models.jev-e2e-stub]
base_url = "http://127.0.0.1:{stub_port}/v1"
model = "jev-e2e-stub"
api_key_env = "SLM_LOCAL_API_KEY"
max_tokens = 1024
timeout_secs = 30
context_limit = 32768

[mcp]
servers_file = "{mcp_path}"
connect_on_start = true
playwright = false
timeout_secs = 60

[paths]
assets_dir = "/home/roman/.arch-harness/assets"
reports_dir = "{tmp / 'reports'}"
sessions_dir = "{tmp / 'sessions'}"
state_dir = "{tmp / 'state'}"
memory_file = "{tmp / 'MEMORY.md'}"
"""
    cfg_path.write_text(cfg_text, encoding="utf-8")
    return cfg_path, mcp_path, workspace


def _start_stub(tmp: Path) -> tuple[subprocess.Popen, int, Path]:
    port = _free_port()
    log_path = tmp / "stub.log"
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(STUB_PATH), "--port", str(port)],
        cwd=str(ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_handle.close()
    try:
        _wait_http(f"http://127.0.0.1:{port}/health", timeout=15.0, proc=proc)
    except Exception:
        _stop_process(proc)
        raise RuntimeError(f"stub не поднялся:\n{_tail(log_path)}")
    return proc, port, log_path


def _start_ui(
    spine_bin: Path, cfg_path: Path, workspace: Path, tmp: Path
) -> tuple[subprocess.Popen, str, Path]:
    log_path = tmp / "ui.log"
    log_handle = log_path.open("w", encoding="utf-8")
    env = os.environ.copy()
    env.setdefault("SLM_LOCAL_API_KEY", "local-e2e")
    proc = subprocess.Popen(
        [
            str(spine_bin),
            "ui",
            "--config",
            str(cfg_path),
            "--workspace",
            str(workspace),
            "--port",
            "0",
            "--ask-timeout",
            "5",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_handle.close()
    deadline = time.time() + 30.0
    pattern = re.compile(r"http://127\.0\.0\.1:\d+/#token=[0-9a-f]+")
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"spine ui завершился с кодом {proc.returncode}:\n{_tail(log_path)}"
            )
        text = log_path.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"\x1b\[[0-9;]*m", "", text)
        match = pattern.search(text)
        if match:
            return proc, match.group(0), log_path
        time.sleep(0.2)
    _stop_process(proc)
    raise RuntimeError(f"spine ui не напечатал ссылку с токеном:\n{_tail(log_path)}")


def _read_events(path: Path) -> list[dict]:
    events: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue  # ASCII-баннер перед JSONL
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _session_snapshot(events: list[dict]) -> dict:
    connected = [event for event in events if event.get("event") == "mcp_connected"]
    tools = sorted(
        {
            str(tool)
            for event in connected
            for tool in (event.get("tools") or [])
            if tool
        }
    )
    calls = [
        tool_call
        for event in events
        if event.get("kind") == "assistant"
        for tool_call in (event.get("tool_calls") or [])
        if isinstance(tool_call, dict)
        and tool_call.get("name") == "jev-slm__route_request"
    ]
    results = [
        event
        for event in events
        if event.get("kind") == "tool"
        and event.get("name") == "jev-slm__route_request"
        and event.get("dispatched") is True
        and event.get("is_error") is not True
    ]
    payload = None
    if results:
        try:
            payload = json.loads(str(results[-1].get("content") or ""))
        except json.JSONDecodeError:
            payload = None
    return {
        "mcp_connected_servers": sorted(
            {
                str(server)
                for event in connected
                for server in (event.get("servers") or [])
                if server
            }
        ),
        "mcp_connected_tools": tools,
        "tool_calls": len(calls),
        "tool_results": len(results),
        "tool_payload": payload,
    }


def _find_session(sessions_dir: Path, timeout: float = 15.0) -> tuple[Path, list[dict], dict]:
    deadline = time.time() + timeout
    last: tuple[Path, list[dict], dict] | None = None
    while time.time() < deadline:
        files = sorted(
            sessions_dir.glob("session-*.jsonl"), key=lambda item: item.stat().st_mtime
        )
        if files:
            session = files[-1]
            events = _read_events(session)
            snapshot = _session_snapshot(events)
            last = (session, events, snapshot)
            if snapshot["tool_payload"] is not None and snapshot["tool_calls"] > 0:
                return last
        time.sleep(0.2)
    if last is not None:
        return last
    raise RuntimeError(f"в {sessions_dir} не найден журнал сессии")


def _hardware_summary(hardware: dict) -> str:
    parts = [
        f"backend={hardware.get('backend')}",
        f"device={hardware.get('device')}",
        f"host={hardware.get('host')}",
        f"cpu={hardware.get('cpu_count')}",
        f"platform={hardware.get('platform')}",
    ]
    if hardware.get("jax_version"):
        parts.append(f"jax={hardware['jax_version']}")
    smi = hardware.get("nvidia_smi") or []
    if smi:
        first = smi[0]
        if first.get("memory_total"):
            parts.append(f"vram={first['memory_total']}")
        if first.get("driver_version"):
            parts.append(f"driver={first['driver_version']}")
    return " ".join(parts)


def _assert_inference_hardware(health: dict) -> dict:
    assert health.get("status") == "ok", health
    assert health.get("loaded") is True, health
    hardware = health.get("hardware")
    assert isinstance(hardware, dict), (
        "/health не содержит hardware — сервис модели запущен старой версией? "
        "перезапустите archspine_router.model_server"
    )
    assert hardware.get("active") is True, f"JAX не активен: {hardware}"
    assert hardware.get("backend") in {"gpu", "cpu"}, hardware
    assert hardware.get("device"), hardware
    devices = hardware.get("devices") or []
    assert devices, hardware
    assert any(
        isinstance(device, dict) and device.get("device_kind") == hardware["device"]
        for device in devices
    ), hardware
    assert hardware.get("host") and hardware.get("platform"), hardware
    assert isinstance(hardware.get("cpu_count"), int) and hardware["cpu_count"] >= 1, hardware
    if os.environ.get("JEV_ALLOW_CPU", "0") != "1":
        assert hardware["backend"] == "gpu", (
            f"модель инференсит на CPU ({hardware.get('device')}): для prod нужен GPU; "
            "для dev/CPU-профиля задайте JEV_ALLOW_CPU=1"
        )
    return hardware


def _run_ui_e2e() -> dict:
    spine_bin = Path(os.environ.get("ARCHSPINE_BIN", DEFAULT_SPINE)).expanduser()
    if not spine_bin.is_file():
        raise unittest.SkipTest(f"нет бинаря ArchSpine: {spine_bin}")
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # noqa: BLE001
        raise unittest.SkipTest(f"нет Python playwright: {exc}") from exc
    if not STUB_PATH.is_file():
        raise unittest.SkipTest(f"нет stub: {STUB_PATH}")
    if CFG.mode != "hybrid" or CFG.transport != "http":
        raise AssertionError(
            f"E2E ожидает hybrid+http в configs/router.yaml, получено {CFG.mode}/{CFG.transport}"
        )

    calibration = json.loads(
        Path(CFG.resolved_calibration_path).read_text(encoding="utf-8")
    )
    expected_calibration_id = str(calibration["calibration_id"])
    thresholds = calibration["thresholds"]
    expected_thresholds = {
        "theta": thresholds["theta"],
        "theta_noul": thresholds["theta_noul"],
        "source": thresholds["source"],
    }

    with _model_service() as health:
        hardware = _assert_inference_hardware(health)
        assert health.get("model_sha256") == CFG.model_sha256, health
        assert health.get("axiom_commit") == CFG.axiom_commit, health

        version_proc = subprocess.run(
            [str(spine_bin), "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        spine_version = (version_proc.stdout or version_proc.stderr).strip()
        spine_sha = _sha256(spine_bin)

        with tempfile.TemporaryDirectory(prefix="jev-ui-e2e-") as tmp_raw:
            tmp = Path(tmp_raw)
            stub_proc: subprocess.Popen | None = None
            ui_proc: subprocess.Popen | None = None
            try:
                stub_proc, stub_port, _stub_log = _start_stub(tmp)
                cfg_path, _mcp_path, workspace = _write_test_configs(tmp, stub_port)
                ui_proc, ui_url, _ui_log = _start_ui(
                    spine_bin, cfg_path, workspace, tmp
                )

                page_errors: list[str] = []
                with sync_playwright() as playwright:
                    chrome = os.environ.get("JEV_CHROME")
                    if not chrome and Path("/usr/bin/google-chrome").is_file():
                        chrome = "/usr/bin/google-chrome"
                    launch_kwargs: dict = {"headless": True}
                    if chrome:
                        launch_kwargs["executable_path"] = chrome
                    browser = playwright.chromium.launch(**launch_kwargs)
                    try:
                        context = browser.new_context(
                            viewport={"width": 1600, "height": 1000}, locale="ru-RU"
                        )
                        page = context.new_page()
                        page.on("pageerror", lambda error: page_errors.append(str(error)))
                        page.goto(ui_url, wait_until="domcontentloaded", timeout=30_000)
                        composer = page.get_by_role("textbox", name="Задача архитектору")
                        try:
                            composer.wait_for(state="visible", timeout=8_000)
                        except Exception:
                            start = page.get_by_role("button", name="Начать сессию")
                            if start.count() > 0:
                                start.first.click()
                            composer.wait_for(state="visible", timeout=20_000)
                        send = page.locator("#send")
                        send.wait_for(state="visible", timeout=15_000)
                        page.wait_for_function(
                            "() => { const b = document.querySelector('#send'); "
                            "return !!b && !b.disabled; }",
                            timeout=15_000,
                        )
                        composer.click()
                        composer.fill(OBSERVATION)
                        send.click()
                        page.get_by_text(
                            "Ответ jev-slm route_request", exact=False
                        ).first.wait_for(timeout=90_000)
                        page.get_by_text("Собрал факты", exact=False).first.wait_for(
                            timeout=15_000
                        )
                        body_text = page.locator("body").inner_text()
                        assert expected_calibration_id in body_text, body_text[:1200]
                        assert "spine_lint" in body_text, body_text[:1200]
                        assert "source" in body_text and "model" in body_text, body_text[:1200]

                        screenshot_spec = os.environ.get("JEV_E2E_SCREENSHOT")
                        screenshot_path = None
                        if screenshot_spec:
                            screenshot_path = (
                                Path(screenshot_spec).expanduser().resolve()
                            )
                            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                            page.screenshot(path=str(screenshot_path))
                    finally:
                        browser.close()

                assert not page_errors, f"ошибки страницы: {page_errors}"
                session_path, events, snapshot = _find_session(tmp / "sessions")
                payload = snapshot["tool_payload"]
                assert snapshot["tool_calls"] == 1, (
                    f"ожидался 1 вызов jev-slm__route_request, "
                    f"получено {snapshot['tool_calls']}: {snapshot}"
                )
                assert "jev-slm__route_request" in snapshot["mcp_connected_tools"], snapshot
                assert payload["status"] == "ok", payload
                assert payload["source"] == "model", payload
                assert payload["match_type"] == "inferred", payload
                assert payload["tool"] == {
                    "name": "spine_lint",
                    "arguments": {"path": "ARCHITECTURE-SPINE.md"},
                }, payload
                assert payload["calibration_id"] == expected_calibration_id, payload
                assert payload["thresholds_used"] == expected_thresholds, payload
                provenance = payload.get("provenance") or {}
                assert provenance.get("transport_mode") == "remote", provenance
                assert provenance.get("model_id") == "ax199-hard1-s1337", provenance
                # ArchSpine может маскировать длинные sha в журнале сессии
                # (f600bbb5***), поэтому сверяем префикс; полный sha — в /health.
                assert str(provenance.get("model_sha256") or "").startswith(
                    CFG.model_sha256[:8]
                ), provenance
                assert provenance.get("axiom_commit") == CFG.axiom_commit, provenance

                redacted_url = re.sub(r"#token=.*", "#token=<redacted>", ui_url)
                report = {
                    "schema": "jev-ui-local-model-test/v1",
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "result": "passed",
                    "archspine": {
                        "binary": str(spine_bin),
                        "sha256": spine_sha,
                        "version": spine_version,
                        "main_llm": "deterministic stub (e2e_llm_stub.py), not jev-slm",
                        "ui_url": redacted_url,
                    },
                    "ui": {
                        "observation": OBSERVATION,
                        "tool": "jev-slm__route_request",
                        "tool_calls": snapshot["tool_calls"],
                        "answer_source": payload["source"],
                        "tool_name": payload["tool"]["name"],
                        "calibration_id": payload["calibration_id"],
                        "thresholds_used": payload["thresholds_used"],
                        "mcp_connected_tools": snapshot["mcp_connected_tools"],
                        "page_errors": page_errors,
                    },
                    "model_service": {
                        "health_url": MODEL_HEALTH_URL,
                        "status": health.get("status"),
                        "loaded": health.get("loaded"),
                        "model_sha256": health.get("model_sha256"),
                        "axiom_commit": health.get("axiom_commit"),
                        "load_error": health.get("load_error"),
                    },
                    "inference_hardware": hardware,
                    "inference_hardware_summary": _hardware_summary(hardware),
                    "session": {
                        "events": len(events),
                        "mcp_connected_servers": snapshot["mcp_connected_servers"],
                        "tool_calls": snapshot["tool_calls"],
                        "tool_results": snapshot["tool_results"],
                        "transport_mode": provenance.get("transport_mode"),
                        "model_id": provenance.get("model_id"),
                        "model_sha256": provenance.get("model_sha256"),
                        "latency_ms": provenance.get("latency_ms"),
                        "response_sha256": provenance.get("response_sha256"),
                    },
                }
                if screenshot_spec:
                    report["screenshot"] = str(screenshot_path)

                report_spec = os.environ.get("JEV_E2E_REPORT")
                if report_spec:
                    report_path = Path(report_spec).expanduser().resolve()
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    session_copy = report_path.with_name(
                        report_path.stem + "_session.jsonl"
                    )
                    shutil.copy2(session_path, session_copy)
                    report["session"]["copy"] = str(session_copy)
                    report_path.write_text(
                        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                return report
            finally:
                _stop_process(ui_proc)
                _stop_process(stub_proc)


def test_archspine_ui_local_model_e2e():
    report = _run_ui_e2e()
    print(
        "UI E2E OK: "
        + json.dumps(
            {
                "spine": report["archspine"]["version"],
                "spine_sha256": report["archspine"]["sha256"],
                "tool_calls": report["ui"]["tool_calls"],
                "source": report["ui"]["answer_source"],
                "tool": report["ui"]["tool_name"],
                "calibration_id": report["ui"]["calibration_id"],
                "hardware": report["inference_hardware_summary"],
            },
            ensure_ascii=False,
        )
    )


def main() -> int:
    try:
        report = _run_ui_e2e()
    except unittest.SkipTest as exc:
        print(f"SKIP: {exc}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "result": report["result"],
                "archspine": report["archspine"],
                "ui": report["ui"],
                "model_service": report["model_service"],
                "inference_hardware_summary": report["inference_hardware_summary"],
                "inference_hardware": report["inference_hardware"],
                "session": report["session"],
                "screenshot": report.get("screenshot"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
