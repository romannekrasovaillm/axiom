import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import REPO_ROOT, SRC  # noqa: E402


def spawn(extra_args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(
        [sys.executable, "-m", "mcp_server", "--repo-root", str(REPO_ROOT), *extra_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
        env=env,
    )


class StdioJsonRpcTest(unittest.TestCase):
    def test_arch_profile_protocol(self):
        process = spawn(["--profile", "arch", "--stub-model"])
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "draft_adr",
                    "arguments": {
                        "adr_dir": "docs/adr",
                        "title": "Контракт stdio JSON-RPC",
                        "context_text": "Контекст достаточной длины для прохождения валидации.",
                    },
                },
            },
            {"jsonrpc": "2.0", "id": 5, "method": "no/such/method"},
            "not-json",
        ]
        stdout, stderr = process.communicate(
            "\n".join(json.dumps(line) if isinstance(line, dict) else line for line in lines) + "\n",
            timeout=60,
        )
        self.assertEqual(process.returncode, 0, stderr)
        responses = [json.loads(line) for line in stdout.strip().splitlines()]
        self.assertEqual(len(responses), 6, stdout)

        initialize = responses[0]["result"]
        self.assertEqual(initialize["protocolVersion"], "2024-11-05")
        self.assertEqual(initialize["serverInfo"]["name"], "arch-specialist")
        self.assertIn("tools", initialize["capabilities"])

        tools = [tool["name"] for tool in responses[1]["result"]["tools"]]
        self.assertEqual(len(tools), 6)
        self.assertNotIn("decide_next_step", tools)

        self.assertEqual(responses[2]["result"], {})

        call = responses[3]["result"]
        self.assertFalse(call["isError"])
        payload = call["structuredContent"]
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["provenance"]["transport_mode"], "stub")
        self.assertEqual(payload["provenance"]["tool_id"], "draft_adr")
        self.assertTrue(call["content"][0]["text"])

        self.assertEqual(responses[4]["error"]["code"], -32601)
        self.assertEqual(responses[5]["error"]["code"], -32700)

    def test_advice_profile_only_decide_next_step(self):
        process = spawn(["--profile", "advice", "--stub-model"])
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "decide_next_step", "arguments": {"query": "проверь тесты"}},
            },
        ]
        stdout, stderr = process.communicate(
            "\n".join(json.dumps(line) for line in lines) + "\n", timeout=60
        )
        self.assertEqual(process.returncode, 0, stderr)
        responses = [json.loads(line) for line in stdout.strip().splitlines()]
        tools = [tool["name"] for tool in responses[0]["result"]["tools"]]
        self.assertEqual(tools, ["decide_next_step"])
        payload = responses[1]["result"]["structuredContent"]
        self.assertFalse(responses[1]["result"]["isError"])
        self.assertEqual(payload["status"], "ok")
        self.assertIn(payload["decision"], {"verify", None})

    def test_fail_fast_without_model_or_stub(self):
        process = spawn(["--profile", "arch"])
        _stdout, stderr = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 2)
        self.assertIn("fail-fast", stderr)

    def test_artifact_mode_starts_when_manifest_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "model_id": "jev-test",
                        "weights_sha256": "abcdef123456",
                        "checkpoint_date": "2026-01-01",
                        "data_mix_id": "mix-1",
                        "tokenizer_sha256": "a" * 64,
                    }
                )
            )
            process = spawn(["--profile", "arch", "--model-artifact", str(manifest)])
            stdout, stderr = process.communicate("", timeout=60)
            self.assertEqual(process.returncode, 0, stderr)
            self.assertEqual(stdout, "")

    def test_missing_artifact_fails_fast(self):
        process = spawn(
            ["--profile", "arch", "--model-artifact", "/nonexistent/model/manifest.json"]
        )
        _stdout, stderr = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 2)
        self.assertIn("fail-fast", stderr)


if __name__ == "__main__":
    unittest.main()
