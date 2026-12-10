import io
import unittest
from contextlib import redirect_stdout

from helpers import make_config  # noqa: E402
from mcp_server.config import ConfigError  # noqa: E402
from mcp_server.smoke import run_smoke  # noqa: E402


class SmokeTest(unittest.TestCase):
    def test_smoke_all_tools_and_routes(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = run_smoke(make_config())
        output = buffer.getvalue()
        self.assertEqual(code, 0, output)
        self.assertIn("SMOKE OK", output)
        self.assertIn("tool draft_adr", output)
        self.assertIn("tool decide_next_step", output)
        self.assertIn("GET /v1/models", output)
        self.assertIn("SSE", output)
        self.assertIn("идемпотентность", output)
        self.assertIn("fail-safe", output)

    def test_smoke_requires_model_or_stub(self):
        config = make_config(stub=False, artifact=None)
        with self.assertRaises(ConfigError):
            run_smoke(config)


if __name__ == "__main__":
    unittest.main()
