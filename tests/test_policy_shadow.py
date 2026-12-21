#!/usr/bin/env python3
"""Shadow-режим политики (canary в тени, ADR-026): вторая модель вызывается асинхронно, только логируется,
не влияет на ответ, не блокирует основной путь; при занятом воркере — запись dropped."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packages/archspine-router/src"))
from archspine_router import config as C  # noqa: E402
from archspine_router import policy as P  # noqa: E402
from archspine_router.rules import RuleDecision  # noqa: E402


class _FakeShadow(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", "0")); body = json.loads(self.rfile.read(n) or b"{}")
        time.sleep(0.05)
        out = json.dumps({"text": '{"name": "fitness_check", "arguments": {}}', "noul_probability": 0.1, "confidence": 0.9,
                          "margin": 0.8, "probabilities": {"fitness_check": 0.9, "null": 0.1}}).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out)))
        self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):  # тихо
        pass


def _policy(endpoint: str, log_path: str, sample_rate: float = 1.0) -> P.RouterPolicy:
    pol = P.RouterPolicy.__new__(P.RouterPolicy)
    root = Path(tempfile.mkdtemp()); pol.repo_root = root
    pol.theta_noul = 0.25
    import copy, yaml
    base = copy.deepcopy(yaml.safe_load((ROOT / "configs/router.yaml").read_text(encoding="utf-8")))
    base["router"]["mode"] = "rules"                      # гейт не нужен: тестируем только shadow
    base["model"]["transport"] = "http"; base["model"]["endpoint"] = endpoint
    base["log_path"] = str(root / "l.jsonl")
    base["shadow"] = {"enabled": True, "endpoint": endpoint, "model_id": "shadow-test", "sample_rate": sample_rate,
                      "timeout_ms": 3000, "log_path": log_path}
    pol.config = C.validate_config_dict(base, repo_root=root, path=None)
    pol._shadow_cfg = pol.config.shadow
    pol._shadow_model = None
    from concurrent.futures import ThreadPoolExecutor
    pol._shadow_exec = ThreadPoolExecutor(max_workers=1)
    pol._shadow_lock = threading.RLock(); pol._shadow_busy = False
    import random
    pol._shadow_rng = random.Random(1)
    return pol


class TestShadowConfig(unittest.TestCase):
    def test_shadow_section_validated_and_optional(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            import copy
            base = {"router": {"mode": "rules"}, "model": {"transport": "http", "endpoint": "http://127.0.0.1:8793/generate", "path": "x.pkl",
                                                              "sha256": "0" * 64, "axiom_path": str(root), "axiom_commit": "0" * 40, "timeout_ms": 3000, "max_new_tokens": 32, "prefill": "<think>\n\n</think>\n\n"},
                    "budgets": {"rules_max_ms": 50, "model_p95_max_ms": 3000, "cli_cold_start_max_ms": 600}, "log_path": "l.jsonl"}
            cfg = C.validate_config_dict(copy.deepcopy(base), repo_root=root, path=None)
            self.assertEqual(cfg.shadow, {})
            base["shadow"] = {"enabled": True, "endpoint": "http://127.0.0.1:8794/generate", "model_id": "s", "sample_rate": 0.5}
            cfg = C.validate_config_dict(copy.deepcopy(base), repo_root=root, path=None)
            self.assertTrue(cfg.shadow["enabled"]); self.assertEqual(cfg.shadow["timeout_ms"], 2000.0)
            base["shadow"]["bogus"] = 1
            with self.assertRaises(C.ConfigError):
                C.validate_config_dict(copy.deepcopy(base), repo_root=root, path=None)
            base["shadow"].pop("bogus"); base["shadow"]["endpoint"] = "http://10.0.0.1:80/generate"
            with self.assertRaises(C.ConfigError):
                C.validate_config_dict(copy.deepcopy(base), repo_root=root, path=None)


class TestShadowSubmit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), _FakeShadow); cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_logs_agreement_without_blocking(self):
        with tempfile.TemporaryDirectory() as d:
            log = str(Path(d) / "shadow.jsonl")
            pol = _policy(f"http://127.0.0.1:{self.port}/generate", log)
            dec = RuleDecision(raw="x", match_type="model", role="r2_call", rule=None, tool=None, abstain_reason=None, explicit_names=())
            primary = {"tool": {"name": "spine_lint"}, "status": "ok", "source": "model", "noul_probability": 0.05, "confidence": 0.95}
            t0 = time.perf_counter(); pol._shadow_submit("промпт", dec, primary); dt = time.perf_counter() - t0
            self.assertLess(dt, 0.05, "submit не должен ждать ответа тени")
            pol._shadow_exec.shutdown(wait=True)
            rows = [json.loads(l) for l in open(log, encoding="utf-8")]
            self.assertEqual(len(rows), 1); self.assertIn("shadow", rows[0]); self.assertEqual(rows[0]["primary"]["tool"], "spine_lint")
            self.assertTrue(rows[0]["agree_abstain"]); self.assertGreaterEqual(rows[0]["shadow_latency_ms"], 40)

    def test_busy_drops_and_sample_rate_zero(self):
        with tempfile.TemporaryDirectory() as d:
            log = str(Path(d) / "shadow.jsonl")
            pol = _policy(f"http://127.0.0.1:{self.port}/generate", log)
            dec = RuleDecision(raw="x", match_type="model", role="r2_call", rule=None, tool=None, abstain_reason=None, explicit_names=())
            primary = {"tool": None, "status": "ok", "source": "model", "noul_probability": 0.9, "confidence": 0.1}
            pol._shadow_submit("a", dec, primary); pol._shadow_submit("b", dec, primary)   # вторая — пока воркер занят
            pol._shadow_exec.shutdown(wait=True)
            rows = [json.loads(l) for l in open(log, encoding="utf-8")]
            self.assertEqual(sum(1 for r in rows if r.get("dropped")), 1); self.assertEqual(sum(1 for r in rows if "shadow" in r), 1)
            log2 = str(Path(d) / "shadow0.jsonl"); pol0 = _policy(f"http://127.0.0.1:{self.port}/generate", log2, sample_rate=0.0)
            pol0._shadow_submit("c", dec, primary); pol0._shadow_exec.shutdown(wait=True)
            self.assertFalse(os.path.exists(log2))


if __name__ == "__main__":
    unittest.main(verbosity=1)
