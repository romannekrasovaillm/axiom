"""Адаптер модели роутера на моках (CPU, без сети) + slow smoke на реальном pkl.

  pytest tests/test_router_model_adapter.py -q
  python3 tests/test_router_model_adapter.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import RouterConfig, load_config  # noqa: E402
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.model import (  # noqa: E402
    ModelResult,
    ModelUnavailable,
    RouterModel,
    confidence_and_margin,
    noul_probability_from_logits,
    probabilities_from_logits,
)
from archspine_router.policy import RouterPolicy  # noqa: E402

try:  # pytest есть на хосте; в песочнице тесты запускаются напрямую
    import pytest

    def slow_marker(fn):
        return pytest.mark.slow(fn)
except Exception:  # pragma: no cover - без pytest
    def slow_marker(fn):
        return fn


class FakeModel:
    def __init__(self, result, delay: float = 0.0):
        self.result = result
        self.delay = delay
        self.calls = 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _gate_file(directory: Path) -> Path:
    path = directory / "router_gate_3seed.json"
    path.write_text(json.dumps({"passed": 1}), encoding="utf-8")
    return path


def _hybrid_policy(model, *, timeout_ms: int = 3000) -> RouterPolicy:
    tmp = tempfile.TemporaryDirectory()
    gate = _gate_file(Path(tmp.name))
    cfg = RouterConfig(
        path=None,
        repo_root=ROOT,
        mode="hybrid",
        model_path="training/runs/ax199-abstain-s1337-t6.pkl",
        model_sha256="692d011114d6b2809035e0b59dfcdc7bc8efa22a2c07f5fb3c28ab8c328a429e",
        axiom_path="/home/roman/axiom",
        axiom_commit="c4e5cad8",
        timeout_ms=timeout_ms,
        max_new_tokens=64,
        gate_path=str(gate),
        log_path="/tmp/archspine-router-model-adapter-test.jsonl",
    )
    policy = RouterPolicy(
        cfg,
        catalog=load_catalog(repo_root=ROOT),
        model=model,
        logger=RouteLogger(None),
        repo_root=ROOT,
    )
    # держим tmp живым, пока policy используется (gate уже прочитан при init)
    policy._test_tmp = tmp  # type: ignore[attr-defined]
    return policy


# --- readout: чистые функции --------------------------------------------
def test_noul_probability_from_first_token_logits():
    # логиты первого токена: id 1 = префикс вызова, id 2 = префикс отказа
    logits_call = [-5.0, 2.0, -2.0]
    p_call = noul_probability_from_logits(logits_call, [1], [2])
    assert 0.0 <= p_call <= 1.0
    assert abs(p_call - 1.0 / (1.0 + math.exp(4.0))) < 1e-6
    p_refuse = noul_probability_from_logits([-5.0, -2.0, 2.0], [1], [2])
    assert p_refuse > 0.9
    assert noul_probability_from_logits(None, [1], [2]) == 0.5


def test_candidate_probabilities_confidence_margin():
    candidates = {"spine_lint": [1], "adr_registry": [2], "null": [3]}
    probs = probabilities_from_logits([0.0, 3.0, 1.0, -1.0], candidates, fallback="spine_lint")
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs["spine_lint"] == max(probs.values())
    conf, margin = confidence_and_margin(probs)
    assert abs(conf - probs["spine_lint"]) < 1e-9
    assert 0.0 <= margin <= 1.0
    # равномерный fallback
    assert probabilities_from_logits(None, candidates) == {
        "spine_lint": 1 / 3, "adr_registry": 1 / 3, "null": 1 / 3
    }


# --- моки модели через политику -----------------------------------------
def test_model_unknown_tool_abstains():
    model = FakeModel('{"name": "unknown_tool_xyz", "arguments": {}}')
    policy = _hybrid_policy(model)
    result = policy.route("Сделай что-то непонятное", log=False)
    assert model.calls == 1
    assert result["status"] == "abstain"
    assert result["source"] == "model"
    assert result["tool"] is None
    assert result["abstain_reason"] == "unknown_tool"


def test_model_invalid_json_abstains():
    model = FakeModel('{"name": "spine_lint", "arguments": {')
    policy = _hybrid_policy(model)
    result = policy.route("Проверь ARCHITECTURE-SPINE.md на нарушения", log=False)
    assert model.calls == 1
    assert result["status"] == "abstain"
    assert result["tool"] is None
    assert result["abstain_reason"] == "invalid_json"


def test_model_timeout_is_unavailable():
    model = FakeModel('{"name": "spine_lint", "arguments": {"path": "ARCHITECTURE-SPINE.md"}}', delay=0.5)
    policy = _hybrid_policy(model, timeout_ms=30)
    started = time.perf_counter()
    result = policy.route("Сделай что-то непонятное", log=False)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert result["status"] == "unavailable", result
    assert result["tool"] is None
    assert result["abstain_reason"] == "model_timeout"
    assert elapsed_ms < 400, f"таймаут не сработал вовремя: {elapsed_ms:.1f} мс"


def test_model_valid_tool_and_abstain_paths():
    valid = FakeModel(ModelResult(
        text='{"name": "adr_registry", "arguments": {"path": "."}}',
        noul_probability=0.1,
        probabilities={"adr_registry": 0.7, "spine_lint": 0.2, "null": 0.1},
        confidence=0.7,
        margin=0.5,
    ))
    policy = _hybrid_policy(valid)
    result = policy.route("Проверь ARCHITECTURE-SPINE.md на нарушения", log=False)
    assert result["status"] == "ok", result
    assert result["source"] == "model"
    assert result["tool"] == {"name": "adr_registry", "arguments": {"path": "."}}
    assert result["confidence"] == 0.7 and result["margin"] == 0.5
    assert result["noul_probability"] == 0.1

    abstain = FakeModel("null")
    result2 = _hybrid_policy(abstain).route("Сделай что-то непонятное", log=False)
    assert result2["status"] == "abstain" and result2["abstain_reason"] == "model_abstain"

    empty = FakeModel("   ")
    result3 = _hybrid_policy(empty).route("Сделай что-то непонятное", log=False)
    assert result3["status"] == "abstain" and result3["abstain_reason"] == "empty_output"

    bad_args = FakeModel('{"name": "fitness_check", "arguments": {}}')
    result4 = _hybrid_policy(bad_args).route("Сделай что-то непонятное", log=False)
    assert result4["status"] == "abstain" and result4["abstain_reason"] == "invalid_arguments"


def test_model_unavailable_is_fail_safe():
    model = FakeModel(ModelUnavailable("нет артефакта"))
    policy = _hybrid_policy(model)
    result = policy.route("Сделай что-то непонятное", log=False)
    assert result["status"] == "unavailable"
    assert result["tool"] is None
    assert result["abstain_reason"] == "model_unavailable"


def test_lazy_load_missing_artifact_does_not_import_jax():
    cfg = load_config(ROOT / "configs" / "router.yaml")
    model = RouterModel(
        {
            "path": "/nonexistent/ax199-abstain-s1337-t6.pkl",
            "sha256": cfg.model_sha256,
            "axiom_path": "/home/roman/axiom",
            "axiom_commit": cfg.axiom_commit,
            "timeout_ms": 1000,
            "max_new_tokens": 8,
        },
        repo_root=ROOT,
    )
    assert model.available() is False
    assert "jax" not in sys.modules
    try:
        model.generate("Проверь ARCHITECTURE-SPINE.md")
    except ModelUnavailable:
        pass
    else:
        raise AssertionError("отсутствующий артефакт не дал ModelUnavailable")
    assert "jax" not in sys.modules, "jax импортирован до проверки артефакта"


class _FakeDevice:
    id = 0
    platform = "gpu"
    device_kind = "NVIDIA GeForce RTX 4080 SUPER"


class _FakeJax:
    __version__ = "0.11.2"

    def default_backend(self):
        return "gpu"

    def devices(self):
        return [_FakeDevice()]


def test_hardware_before_load_is_inactive():
    model = RouterModel(
        {"path": "/nonexistent/ax199-abstain-s1337-t6.pkl", "sha256": "a" * 64},
        repo_root=ROOT,
    )
    hw = model.hardware()
    assert hw["active"] is False
    assert hw["backend"] is None and hw["device"] is None
    assert hw["devices"] == []
    assert hw["host"] and hw["platform"] and hw["machine"]
    assert isinstance(hw["cpu_count"], int) and hw["cpu_count"] >= 1
    assert isinstance(hw["nvidia_smi"], list)


def test_hardware_reports_loaded_jax_device():
    model = RouterModel(
        {"path": "/nonexistent/ax199-abstain-s1337-t6.pkl", "sha256": "a" * 64},
        repo_root=ROOT,
    )
    model._loaded = True
    model._jax = _FakeJax()
    hw = model.hardware()
    assert hw["active"] is True
    assert hw["backend"] == "gpu"
    assert hw["device"] == "NVIDIA GeForce RTX 4080 SUPER"
    assert hw["devices"] == [
        {"id": 0, "platform": "gpu", "device_kind": "NVIDIA GeForce RTX 4080 SUPER"}
    ]
    assert hw["jax_version"] == "0.11.2"
    assert hw["host"] and hw["platform"]
    assert hw["python_version"]


def _real_artifact_configured() -> tuple[Path, Path] | None:
    cfg = load_config(ROOT / "configs" / "router.yaml")
    artifact = Path(cfg.resolved_model_path)
    axiom = Path(cfg.axiom_path)
    if artifact.is_file() and axiom.is_dir():
        return artifact, axiom
    return None


@slow_marker
def test_real_pkl_smoke_slow():
    """Slow smoke на реальном pkl (артефакт вне git, AD-7): пропускается без артефакта."""
    found = _real_artifact_configured()
    if found is None:
        raise unittest.SkipTest("реальный pkl/axiom отсутствуют (AD-7, артефакт вне worktree)")
    try:  # jax живёт в venv Axiom; на голом хосте slow smoke пропускается
        import jax  # type: ignore  # noqa: F401
    except Exception:
        raise unittest.SkipTest("jax недоступен: запускайте в venv Axiom (venv-axiom-0112cpu-py312)")
    cfg = load_config(ROOT / "configs" / "router.yaml")
    model = RouterModel(cfg.model_section(), repo_root=ROOT)
    result = model.generate("Проверь ARCHITECTURE-SPINE.md на нарушения", candidates=["spine_lint"], max_new_tokens=8)
    assert isinstance(result.text, str)
    assert 0.0 <= result.noul_probability <= 1.0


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
