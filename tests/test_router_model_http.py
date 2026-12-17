"""HTTP-транспорт модели роутера: локальный сервис + клиент (loopback-only, fail-safe).

  python3 tests/test_router_model_http.py
  pytest tests/test_router_model_http.py -q
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import RouterConfig, parse_config_text  # noqa: E402
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.model import (  # noqa: E402
    HttpModelClient,
    ModelResult,
    ModelTimeout,
    ModelUnavailable,
    make_model,
)
from archspine_router.model_server import _State, make_server  # noqa: E402
from archspine_router.policy import RouterPolicy  # noqa: E402

SHA = "a" * 64


class FakeRouterModel:
    expected_sha256 = SHA
    axiom_commit = "c4e5cad8"
    axiom_path = "/tmp/axiom"
    max_new_tokens = 16
    _loaded = True

    def __init__(self, delay: float = 0.0, fail: Exception | None = None):
        self.delay = delay
        self.fail = fail
        self.calls = 0
        self._load_error = None

    def available(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def hardware(self) -> dict:
        return {
            "active": True,
            "backend": "gpu",
            "device": "Fake GPU",
            "devices": [{"id": 0, "platform": "gpu", "device_kind": "Fake GPU"}],
            "host": "test-host",
            "cpu_count": 4,
        }

    def generate(self, prompt, **kwargs) -> ModelResult:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        return ModelResult(
            text='{"name": "adr_registry", "arguments": {"path": "."}}',
            noul_probability=0.125,
            probabilities={"adr_registry": 0.75, "null": 0.125, "spine_lint": 0.125},
            confidence=0.75,
            margin=0.625,
            logits_source="first_token",
            elapsed_ms=12.5,
        )


def _serve(model: FakeRouterModel):
    state = _State(model)
    server = make_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def _client(endpoint: str, *, timeout_ms: int = 2000, sha: str = SHA) -> HttpModelClient:
    return HttpModelClient(
        {
            "endpoint": endpoint,
            "sha256": sha,
            "timeout_ms": timeout_ms,
            "max_new_tokens": 16,
            "axiom_commit": "c4e5cad8",
        },
        repo_root=ROOT,
    )


def test_endpoint_loopback_only():
    for endpoint in (
        "http://10.0.0.5:8793/generate",
        "https://127.0.0.1:8793/generate",
        "http://127.0.0.1:8793/route",
        "http://127.0.0.1/generate",
        "ftp://127.0.0.1/generate",
    ):
        try:
            HttpModelClient({"endpoint": endpoint, "sha256": SHA}, repo_root=ROOT)
        except ModelUnavailable:
            pass
        else:
            raise AssertionError(f"не отклонён endpoint {endpoint!r}")
    ok = HttpModelClient({"endpoint": "http://127.0.0.1:8793/generate", "sha256": SHA}, repo_root=ROOT)
    assert ok.endpoint.endswith("/generate")


def test_config_validates_http_transport():
    text = (ROOT / "configs" / "router.yaml").read_text(encoding="utf-8")
    cfg = parse_config_text(text, repo_root=ROOT)
    assert cfg.transport == "http"
    assert cfg.endpoint == "http://127.0.0.1:8793/generate"
    bad = text.replace("endpoint: http://127.0.0.1:8793/generate", "endpoint: http://192.168.1.10:8793/generate")
    try:
        parse_config_text(bad, repo_root=ROOT)
    except Exception as exc:  # ConfigError
        assert "loopback" in str(exc)
    else:
        raise AssertionError("не-loopback endpoint не отклонён")


def test_http_server_health_and_generate_roundtrip():
    model = FakeRouterModel()
    server, base = _serve(model)
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=3) as response:
            health = json.loads(response.read().decode("utf-8"))
        assert health["status"] == "ok" and health["loaded"] is True
        assert health["model_sha256"] == SHA and health["axiom_commit"] == "c4e5cad8"
        assert health["hardware"]["active"] is True
        assert health["hardware"]["backend"] == "gpu"
        assert health["hardware"]["device"] == "Fake GPU"
        client = _client(f"{base}/generate")
        result = client.generate("Сделай что-то непонятное", candidates=["adr_registry"], max_new_tokens=8)
        assert result.text.startswith('{"name": "adr_registry"')
        assert result.noul_probability == 0.125
        assert result.confidence == 0.75 and result.margin == 0.625
        assert result.probabilities["adr_registry"] == 0.75
        assert result.logits_source == "first_token"
        assert result.elapsed_ms > 0
        assert model.calls == 1
        # /generate не принимает GET, неизвестный маршрут — 404
        for method, path, expected in (
            ("GET", "/generate", 405),
            ("GET", "/nope", 404),
            ("POST", "/nope", 404),
        ):
            req = urllib.request.Request(f"{base}{path}", method=method)
            if method == "POST":
                req.data = b"{}"
                req.add_header("Content-Type", "application/json")
            try:
                urllib.request.urlopen(req, timeout=3)
            except urllib.error.HTTPError as exc:
                assert exc.code == expected, (path, exc.code)
            else:
                raise AssertionError(f"{method} {path} не дал {expected}")
    finally:
        server.shutdown()
        server.server_close()


def test_http_client_timeout_is_model_timeout():
    model = FakeRouterModel(delay=0.4)
    server, base = _serve(model)
    try:
        client = _client(f"{base}/generate", timeout_ms=50)
        started = time.perf_counter()
        try:
            client.generate("x")
        except ModelTimeout:
            pass
        else:
            raise AssertionError("таймаут не дал ModelTimeout")
        assert (time.perf_counter() - started) < 0.35
    finally:
        server.shutdown()
        server.server_close()


def test_http_client_failures_are_unavailable():
    # закрытый порт
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = _client(f"http://127.0.0.1:{port}/generate", timeout_ms=200)
    try:
        client.generate("x")
    except ModelUnavailable:
        pass
    else:
        raise AssertionError("закрытый порт не дал ModelUnavailable")
    # сервис вернул 503/ошибку модели
    model = FakeRouterModel(fail=ModelUnavailable("нет артефакта"))
    server, base = _serve(model)
    try:
        try:
            _client(f"{base}/generate").generate("x")
        except ModelUnavailable as exc:
            assert "нет артефакта" in str(exc) or "503" in str(exc)
        else:
            raise AssertionError("ошибка модели не дала ModelUnavailable")
    finally:
        server.shutdown()
        server.server_close()
    # sha256 модели в ответе не совпал с конфигом
    model2 = FakeRouterModel()
    server2, base2 = _serve(model2)
    try:
        try:
            _client(f"{base2}/generate", sha="b" * 64).generate("x")
        except ModelUnavailable as exc:
            assert "sha256" in str(exc)
        else:
            raise AssertionError("расхождение sha256 не дало ModelUnavailable")
    finally:
        server2.shutdown()
        server2.server_close()


def test_policy_hybrid_uses_http_transport_without_jax():
    model = FakeRouterModel()
    server, base = _serve(model)
    gate_dir = tempfile.TemporaryDirectory()
    git = Path(gate_dir.name) / "gate.json"
    git.write_text(json.dumps({"passed": 1}), encoding="utf-8")
    try:
        cfg = RouterConfig(
            path=None,
            repo_root=ROOT,
            mode="hybrid",
            model_path="training/runs/ax199-final-s1337.pkl",
            model_sha256=SHA,
            axiom_path="/home/roman/axiom",
            axiom_commit="c4e5cad8",
            timeout_ms=2000,
            max_new_tokens=16,
            transport="http",
            endpoint=f"{base}/generate",
            gate_path=str(git),
            log_path="training/results/router_requests.jsonl",
        )
        policy = RouterPolicy(
            cfg,
            catalog=load_catalog(repo_root=ROOT),
            logger=RouteLogger(None),
            repo_root=ROOT,
        )
        result = policy.route("Сделай что-то непонятное", log=False)
        assert result["status"] == "ok", result
        assert result["source"] == "model"
        assert result["tool"] == {"name": "adr_registry", "arguments": {"path": "."}}
        assert result["probabilities"]["adr_registry"] == 0.75
        assert result["noul_probability"] == 0.125
        assert model.calls == 1
        assert "jax" not in sys.modules, "HTTP-транспорт не должен импортировать jax"
    finally:
        gate_dir.cleanup()
        server.shutdown()
        server.server_close()


def test_make_model_selects_transport():
    cfg = {
        "path": "/nonexistent.pkl",
        "sha256": SHA,
        "axiom_path": "/home/roman/axiom",
        "axiom_commit": "c4e5cad8",
        "timeout_ms": 1000,
        "max_new_tokens": 8,
    }
    assert make_model(cfg, repo_root=ROOT).__class__.__name__ == "RouterModel"
    http_cfg = dict(cfg, transport="http", endpoint="http://127.0.0.1:8793/generate")
    assert make_model(http_cfg, repo_root=ROOT).__class__.__name__ == "HttpModelClient"


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
