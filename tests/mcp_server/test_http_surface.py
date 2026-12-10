import http.client
import json
import threading
import unittest

from helpers import make_config  # noqa: E402
from mcp_server.http_api import build_http_server  # noqa: E402


class HttpSurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = make_config()
        cls.server, cls.app = build_http_server(cls.config)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.address = cls.server.server_address[:2]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.address, timeout=15)
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        headers = dict(headers or {})
        if payload is not None:
            headers.setdefault("Content-Type", "application/json")
        try:
            connection.request(method, path, body=payload, headers=headers)
            response = connection.getresponse()
            raw = response.read().decode("utf-8")
            return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
        finally:
            connection.close()

    # --- models / chat -------------------------------------------------
    def test_get_models(self):
        status, _headers, raw = self.request("GET", "/v1/models")
        body = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "list")
        self.assertTrue(body["data"][0]["id"])

    def test_chat_completion_json_with_tool_calls(self):
        status, _headers, raw = self.request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "проверь тесты"}],
                "tools": [{"type": "function", "function": {"name": "decide_next_step"}}],
            },
        )
        body = json.loads(raw)
        self.assertEqual(status, 200)
        message = body["choices"][0]["message"]
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "decide_next_step")
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("usage", body)

    def test_chat_completion_sse_with_tool_calls(self):
        status, headers, raw = self.request(
            "POST",
            "/v1/chat/completions",
            {
                "stream": True,
                "messages": [{"role": "user", "content": "проверь тесты"}],
                "tools": [{"type": "function", "function": {"name": "decide_next_step"}}],
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        chunks = [
            json.loads(line[len("data: "):])
            for line in raw.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertTrue(chunks)
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
        self.assertEqual(deltas[0]["role"], "assistant")
        self.assertTrue(any("content" in delta for delta in deltas))
        self.assertTrue(any("tool_calls" in delta for delta in deltas))
        self.assertIn("data: [DONE]", raw)

    # --- systemone -----------------------------------------------------
    def test_systemone_answers(self):
        status, _headers, raw = self.request(
            "POST",
            "/v1/systemone",
            {
                "state": "контекст",
                "questions": {
                    "pick": {
                        "type": "choice",
                        "instructions": "Что делать?",
                        "criteria": {"inspect": "изучить", "verify": "проверить"},
                    },
                    "noul": {"type": "noul", "instructions": "Вне области?"},
                    "score": {"type": "score", "instructions": "Оцени."},
                },
                "mode": "shadow",
            },
        )
        body = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(set(body["answers"]), {"pick", "noul", "score"})
        self.assertEqual(body["answers"]["pick"]["type"], "choice")
        self.assertEqual(body["answers"]["noul"]["type"], "noul")
        self.assertEqual(body["answers"]["score"]["type"], "score")

    def test_systemone_invalid_body(self):
        status, _headers, raw = self.request("POST", "/v1/systemone", {"questions": {}})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "INVALID_ARGUMENT")

    # --- decisions -----------------------------------------------------
    def _create(self, key="key-1", body=None):
        body = body or {"query": "проверь тесты", "decision_type": "arch_specialist.next_step"}
        return self.request(
            "POST", "/v1/projects/demo/decisions", body, {"Idempotency-Key": key}
        )

    def test_decision_create_get_idempotency_etag(self):
        status, headers, raw = self._create()
        resource = json.loads(raw)["decisionResource"]
        self.assertEqual(status, 201)
        self.assertEqual(headers["etag"], resource["etag"])
        self.assertEqual(self.app.validate_resource(resource), [])
        envelope = resource["result"]
        self.assertEqual(self.app.validate_envelope(envelope), [])
        self.assertEqual(envelope["status"], "ok")
        self.assertIsNotNone(envelope["decision"])
        self.assertEqual(resource["state"], "ACTIVE")

        status, headers, raw = self._create()
        replay = json.loads(raw)["decisionResource"]
        self.assertEqual(status, 200)
        self.assertEqual(replay["name"], resource["name"])
        self.assertEqual(replay["etag"], resource["etag"])

        status, _headers, raw = self._create(body={"query": "другое тело"})
        self.assertEqual(status, 409)

        path = f"/v1/projects/demo/decisions/{envelope['decision_id']}"
        status, headers, raw = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["decisionResource"]["etag"], resource["etag"])
        status, _headers, raw = self.request("GET", path, headers={"If-None-Match": resource["etag"]})
        self.assertEqual(status, 304)

    def test_decision_requires_idempotency_key(self):
        status, _headers, raw = self.request(
            "POST", "/v1/projects/demo/decisions", {"query": "x"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "INVALID_ARGUMENT")

    def test_decision_unknown_id_is_404(self):
        status, _headers, raw = self.request(
            "GET", "/v1/projects/demo/decisions/00000000-0000-0000-0000-000000000000"
        )
        self.assertEqual(status, 404)


class FailSafeHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = make_config(simulate_unavailable=True)
        cls.server, cls.app = build_http_server(cls.config)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.address = cls.server.server_address[:2]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.address, timeout=15)
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        headers = dict(headers or {})
        if payload is not None:
            headers.setdefault("Content-Type", "application/json")
        try:
            connection.request(method, path, body=payload, headers=headers)
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_decisions_status_unavailable(self):
        status, raw = self.request(
            "POST",
            "/v1/projects/demo/decisions",
            {"query": "проверь тесты"},
            {"Idempotency-Key": "fail-safe"},
        )
        resource = json.loads(raw)["decisionResource"]
        self.assertIn(status, {200, 201})
        self.assertEqual(resource["state"], "UNAVAILABLE")
        self.assertEqual(resource["result"]["status"], "unavailable")
        self.assertIsNone(resource["result"]["decision"])
        self.assertTrue(resource["result"]["abstain"])
        self.assertEqual(self.app.validate_envelope(resource["result"]), [])
        self.assertEqual(self.app.validate_resource(resource), [])

    def test_systemone_unavailable(self):
        status, raw = self.request(
            "POST",
            "/v1/systemone",
            {"state": "x", "questions": {"qq": {"type": "noul", "instructions": "?"}}},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["status"], "unavailable")

    def test_chat_completion_503_unavailable(self):
        status, raw = self.request(
            "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        body = json.loads(raw)
        self.assertEqual(body["status"], "unavailable")
        self.assertEqual(body["error"]["code"], "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
