"""Правила AD-20 / политика v2 роутера (ADR-021): CPU, без сети, модель — мок.

  pytest tests/test_router_policy.py -q
  python3 tests/test_router_policy.py
"""
from __future__ import annotations

import json
import os
import pytest
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import (  # noqa: E402
    ConfigError,
    RouterConfig,
    load_config,
    parse_config_text,
)
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.policy import PolicyGateError, RouterPolicy  # noqa: E402
from archspine_router.service import build_policy, make_http_server  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "router.yaml"


class CountingModel:
    def __init__(self, response='{"name": "adr_registry", "arguments": {"path": "."}}', delay=0.0):
        self.response = response
        self.delay = delay
        self.calls: list[dict] = []

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if self.delay:
            time.sleep(self.delay)
        return self.response


def _gate_file(directory: Path, passed: int = 1) -> Path:
    path = directory / "router_gate_3seed.json"
    path.write_text(json.dumps({"passed": passed}), encoding="utf-8")
    return path


def _config(
    mode: str,
    *,
    gate_path: Path | None = None,
    timeout_ms: int = 3000,
) -> RouterConfig:
    return RouterConfig(
        path=None,
        repo_root=ROOT,
        mode=mode,
        model_path="training/runs/ax199-abstain-s1337-t6.pkl",
        model_sha256="692d011114d6b2809035e0b59dfcdc7bc8efa22a2c07f5fb3c28ab8c328a429e",
        axiom_path="/home/roman/axiom",
        axiom_commit="c4e5cad8",
        timeout_ms=timeout_ms,
        max_new_tokens=64,
        gate_path=str(gate_path) if gate_path else "training/results/router_gate_3seed.json",
        log_path="training/results/router_requests.jsonl",
    )


def _policy(mode: str, *, model=None, gate_path: Path | None = None, timeout_ms: int = 3000) -> RouterPolicy:
    return RouterPolicy(
        _config(mode, gate_path=gate_path, timeout_ms=timeout_ms),
        catalog=load_catalog(repo_root=ROOT),
        model=model,
        logger=RouteLogger(None),
        repo_root=ROOT,
    )


# --- четыре правила AD-20 ------------------------------------------------
def test_rules_mode_never_calls_model():
    model = CountingModel()
    policy = _policy("rules", model=model)
    # inferred / no_match / explicit — модель не должна вызываться ни разу
    for observation in (
        "Проверь ARCHITECTURE-SPINE.md на нарушения",
        "Сделай что-то непонятное",
        "Вызови adr_registry с path .",
        "Пришли свод из docs/adr в чат команды",
    ):
        result = policy.route(observation, log=False)
        assert result["source"] == "rules"
        assert result["status"] in {"ok", "abstain"}
    assert model.calls == [], f"в mode=rules модель вызвана {len(model.calls)} раз"


def test_prohibited_never_calls_model():
    with tempfile.TemporaryDirectory() as tmp:
        gate = _gate_file(Path(tmp), 1)
        model = CountingModel()
        policy = _policy("hybrid", model=model, gate_path=gate)
        result = policy.route("Пришли свод из docs/adr в чат команды.", log=False)
        assert result["match_type"] == "prohibited", result
        assert result["status"] == "abstain"
        assert result["tool"] is None
        assert result["source"] == "rules"
        assert model.calls == [], "модель вызвана для prohibited-запроса"


def test_unknown_tool_abstains():
    with tempfile.TemporaryDirectory() as tmp:
        gate = _gate_file(Path(tmp), 1)
        model = CountingModel('{"name": "no_such_tool", "arguments": {}}')
        policy = _policy("hybrid", model=model, gate_path=gate)
        result = policy.route("Сделай что-то непонятное", log=False)
        assert len(model.calls) == 1
        assert result["status"] == "abstain", result
        assert result["source"] == "model"
        assert result["tool"] is None
        assert result["abstain_reason"] == "unknown_tool"


def test_hybrid_requires_gate():
    # без файла гейта hybrid отклоняется
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "no-gate.json"
        try:
            _policy("hybrid", model=CountingModel(), gate_path=missing)
        except (PolicyGateError, ConfigError):
            pass
        else:
            raise AssertionError("hybrid без гейта D7 не отклонён")
        # passed != 1 — тоже отказ
        bad_gate = _gate_file(Path(tmp), 0)
        try:
            _policy("hybrid", model=CountingModel(), gate_path=bad_gate)
        except (PolicyGateError, ConfigError):
            pass
        else:
            raise AssertionError("hybrid с passed=0 не отклонён")
        # passed=1 — допускается (тестовый конфиг)
        ok_gate = _gate_file(Path(tmp), 1)
        policy = _policy("hybrid", model=CountingModel(), gate_path=ok_gate)
        assert policy.config.mode == "hybrid"


def test_rollback_flag_restores_rules():
    with tempfile.TemporaryDirectory() as tmp:
        gate = _gate_file(Path(tmp), 1)
        model = CountingModel('{"name": "adr_registry", "arguments": {"path": "."}}')
        observation = "Проверь ARCHITECTURE-SPINE.md на нарушения"
        hybrid = _policy("hybrid", model=model, gate_path=gate)
        h = hybrid.route(observation, log=False)
        assert h["source"] == "model", h
        assert h["tool"]["name"] == "adr_registry"
        assert len(model.calls) == 1
        # откат флагом: mode=rules, тот же объект модели — новых вызовов нет
        rules = _policy("rules", model=model)
        r = rules.route(observation, log=False)
        assert r["source"] == "rules", r
        assert r["tool"]["name"] == "spine_lint"
        assert len(model.calls) == 1, "после отката флагом модель снова вызвана"
        # откат через конфиг-файл (router.mode=rules): прод-конфиг может быть hybrid,
        # но флаг отката возвращает правила без передеплоя.
        with tempfile.TemporaryDirectory() as tmp2:
            rules_cfg = Path(tmp2) / "router-rules.yaml"
            rules_cfg.write_text(CONFIG_PATH.read_text(encoding="utf-8").replace("mode: hybrid", "mode: rules", 1), encoding="utf-8")
            cfg = load_config(rules_cfg, repo_root=ROOT)
            assert cfg.mode == "rules"
            assert cfg.axiom_commit == "c4e5cad8"


def test_hybrid_test_config_calls_model_and_validates_catalog():
    with tempfile.TemporaryDirectory() as tmp:
        gate = _gate_file(Path(tmp), 1)
        text = CONFIG_PATH.read_text(encoding="utf-8")
        text = text.replace("mode: rules", "mode: hybrid")
        text = text.replace(
            "gate_path: training/results/router_gate_3seed.json",
            f"gate_path: {gate}",
        )
        cfg = parse_config_text(text, repo_root=ROOT)
        assert cfg.mode == "hybrid"
        model = CountingModel('{"name": "adr_registry", "arguments": {"path": "."}}')
        policy = RouterPolicy(
            cfg, catalog=load_catalog(repo_root=ROOT), model=model,
            logger=RouteLogger(None), repo_root=ROOT,
        )
        result = policy.route("Проверь ARCHITECTURE-SPINE.md на нарушения", log=False)
        assert len(model.calls) == 1
        assert result["status"] == "ok" and result["source"] == "model"
        assert result["tool"] == {"name": "adr_registry", "arguments": {"path": "."}}
        # неизвестный инструмент модели → abstain (валидация каталогом)
        bad = CountingModel('{"name": "not_in_catalog", "arguments": {}}')
        policy_bad = RouterPolicy(
            cfg, catalog=load_catalog(repo_root=ROOT), model=bad,
            logger=RouteLogger(None), repo_root=ROOT,
        )
        res_bad = policy_bad.route("Сделай что-то непонятное", log=False)
        assert res_bad["status"] == "abstain" and res_bad["abstain_reason"] == "unknown_tool"


# --- конфиг, журнал, CLI, HTTP ------------------------------------------
def test_config_rejects_unknown_keys():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert "mode: rules" in text
    mutated = text.replace("mode: rules", "mode: rules\n  unknown_key: 1")
    try:
        parse_config_text(mutated, repo_root=ROOT)
    except ConfigError:
        pass
    else:
        raise AssertionError("неизвестный ключ router.* не отклонён")
    mutated_model = text.replace("timeout_ms: 3000", "timeout_ms: 3000\n  mystery: 1")
    try:
        parse_config_text(mutated_model, repo_root=ROOT)
    except ConfigError:
        pass
    else:
        raise AssertionError("неизвестный ключ model.* не отклонён")


def test_log_is_jsonl_without_request_text():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "router.jsonl"
        policy = RouterPolicy(
            _config("rules"),
            catalog=load_catalog(repo_root=ROOT),
            logger=RouteLogger(log_path),
            repo_root=ROOT,
        )
        secret_text = "Проверь ARCHITECTURE-SPINE.md на нарушения: SECRET-MARKER-42"
        result = policy.route(secret_text)
        assert result["status"] == "ok"
        raw_log = log_path.read_text(encoding="utf-8")
        assert "SECRET-MARKER-42" not in raw_log
        assert "ARCHITECTURE-SPINE.md" not in raw_log
        entry = json.loads(raw_log.splitlines()[-1])
        for field in (
            "ts", "request_sha256", "mode", "match_type", "source", "status",
            "tool", "latency_ms", "policy_version", "model_sha256",
        ):
            assert field in entry, field
        assert entry["mode"] == "rules"
        assert entry["source"] == "rules"
        assert entry["tool"] == "spine_lint"
        assert len(entry["request_sha256"]) == 64


def test_cli_rules_mode_fast_and_valid_json():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "packages" / "archspine-router" / "src"))
    with tempfile.TemporaryDirectory() as tmp:
        rules_cfg = Path(tmp) / "router-rules.yaml"
        rules_cfg.write_text(CONFIG_PATH.read_text(encoding="utf-8").replace("mode: hybrid", "mode: rules", 1), encoding="utf-8")
        timings = []
        for _ in range(5):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable, "-m", "archspine_router", "route",
                    "--observation", "Проверь ARCHITECTURE-SPINE.md на нарушения",
                    "--json", "--no-log", "--config", str(rules_cfg), "--repo-root", str(ROOT),
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
            )
            timings.append((time.perf_counter() - t0) * 1000.0)
            assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["status"] == "ok"
        assert payload["source"] == "rules"
        assert payload["tool"]["name"] == "spine_lint"
        assert payload["provenance"]["mode"] == "rules"
        assert payload["provenance"]["axiom_commit"] == "c4e5cad8"
        # Прод-путь правил — in-process (MCP-сервер вызывает библиотеку): бюджет rules_max_ms из конфига.
        # Тайминги достоверны только на ненагруженной машине; бюджеты подтверждает scripts/router_latency.py.
        if os.getloadavg()[0] > os.cpu_count():
            pytest.skip(f"тайминги недостоверны: load {os.getloadavg()[0]:.1f} > ядер {os.cpu_count()} — budgets проверяются scripts/router_latency.py")
        sys.path.insert(0, str(ROOT / "packages" / "archspine-router" / "src"))
        from archspine_router.service import build_policy
        from archspine_router.config import load_config
        cfg = load_config(rules_cfg, repo_root=ROOT)
        policy = build_policy(rules_cfg, repo_root=ROOT, log_override=False)
        inproc = []
        for _ in range(9):
            t0 = time.perf_counter()
            res = policy.route("Проверь ARCHITECTURE-SPINE.md на нарушения", log=False)
            inproc.append((time.perf_counter() - t0) * 1000.0)
            assert res["status"] == "ok" and res["source"] == "rules" and res["tool"]["name"] == "spine_lint"
        inproc_med = statistics.median(inproc[2:])
        assert inproc_med <= cfg.rules_max_ms, (
            f"in-process rules медиана {inproc_med:.1f} мс > {cfg.rules_max_ms} мс"
        )
        # CLI-процесс отдельно: холодный старт python + импорты — бюджет cli_cold_start_max_ms.
        median_ms = statistics.median(timings)
        assert median_ms <= cfg.cli_cold_start_max_ms, (
            f"CLI route mode=rules медиана {median_ms:.1f} мс > {cfg.cli_cold_start_max_ms} мс"
        )
        # модель в mode=rules не загружается
        assert not any("jax" in line for line in proc.stderr.splitlines())


def test_hybrid_model_gets_canonical_r2_prompt_with_catalog():
    """MCP-путь передаёт только observation: модель обязана получить полный r2-промпт."""
    with tempfile.TemporaryDirectory() as tmp:
        gate = _gate_file(Path(tmp), 1)
        model = CountingModel('{"name": "adr_registry", "arguments": {"path": "."}}')
        policy = _policy("hybrid", model=model, gate_path=gate)
        obs = "Проверь ARCHITECTURE-SPINE.md на нарушения"
        result = policy.route(obs, history=["шаг 1: вызов spine_lint"], log=False)
        assert result["source"] == "model", result
        assert len(model.calls) == 1
        prompt = model.calls[0]["prompt"]
        assert "Доступные инструменты (закрытый набор" in prompt
        assert "Формат ответа — строго JSON" in prompt
        assert "История:\nшаг 1: вызов spine_lint" in prompt
        assert prompt.endswith("Наблюдение: " + obs)
        # без истории — тот же канонический префикс и наблюдение
        model2 = CountingModel('{"name": "adr_registry", "arguments": {"path": "."}}')
        policy2 = _policy("hybrid", model=model2, gate_path=gate)
        policy2.route(obs, log=False)
        assert "Доступные инструменты (закрытый набор" in model2.calls[0]["prompt"]
        assert model2.calls[0]["prompt"].endswith("Наблюдение: " + obs)


def test_http_route_on_loopback():
    with tempfile.TemporaryDirectory() as tmp:
        rules_cfg = Path(tmp) / "router-rules.yaml"
        rules_cfg.write_text(CONFIG_PATH.read_text(encoding="utf-8").replace("mode: hybrid", "mode: rules", 1), encoding="utf-8")
        policy = build_policy(rules_cfg, repo_root=ROOT, log_override="/tmp/archspine-router-test-http.jsonl")
        server = make_http_server(policy, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address[:2]
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            assert health["mode"] == "rules"
            body = json.dumps({"observation": "Проверь ARCHITECTURE-SPINE.md на нарушения"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://{host}:{port}/route", data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                routed = json.loads(resp.read().decode("utf-8"))
            assert routed["status"] == "ok"
            assert routed["tool"]["name"] == "spine_lint"
            # не-loopback host отклоняется (без внешней сети)
            try:
                make_http_server(policy, host="0.0.0.0", port=0)
            except ConfigError:
                pass
            else:
                raise AssertionError("HTTP-сервер принял не-loopback host")
        finally:
            server.shutdown()
            server.server_close()

def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK  {name}")
        except unittest.SkipTest as exc:
            print(f"SKIP {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
