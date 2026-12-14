#!/usr/bin/env python3
"""Локальный serving PyTorch-ролевой модели с контрактом pocket_server (ADR-016 D6):
GET /v1/models, POST /v1/chat/completions (OpenAI-совместимо; ArchSpine обращается через llm/openai_compat).

Только 127.0.0.1, без сети. Ответ модели = «<think>…</think>\\n{контракт json}»; по `"x_strip_think": true`
или модели с суффиксом `-nothink` блок мысли снимается.
  python3 training/serve.py --run thoughton-lr3e-4-s1337 --port 18790 [--strip-think]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft as SFT  # noqa: E402

MODEL = None
TOK = None
STRIP = False
META = {}
SCORED = False
TEMPERATURE = 1.0
CANDS = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness", "finish", "null"]


def answer(messages: list[dict], max_tokens: int, think: bool) -> tuple[str, dict]:
    prompt = "\n".join(m["content"] for m in messages if m.get("role") == "user")
    if SCORED:  # советник решений: выбор по сумме logprob кандидатов (sim-v2), калибровочная температура — из чекпойнта
        import math
        sc = SFT.candidate_scores(MODEL, TOK, prompt, CANDS)
        z = [v / TEMPERATURE for v in sc]; m = max(z); p = [math.exp(v - m) for v in z]; tot = sum(p); p = [v / tot for v in p]
        k = max(range(len(p)), key=lambda i: p[i])
        label = None if CANDS[k] == "null" else CANDS[k]
        return json.dumps({"decision": label, "confidence": round(p[k], 4), "temperature": TEMPERATURE, "top3": [[CANDS[i], round(p[i], 4)] for i in sorted(range(len(p)), key=lambda i: -p[i])[:3]]}, ensure_ascii=False), {}
    text, first = SFT.generate(MODEL, TOK, {"prompt": prompt, "thought": "", "target": ""}, think, max_new=max_tokens)
    if think and STRIP and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text, {"first_token_logits": None}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # тихо
        pass

    def _json(self, code: int, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": META["model"], "object": "model", "owned_by": "jev-slm-pytorch", **META}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n))
        except Exception:
            return self._json(400, {"error": "bad json"})
        model = str(body.get("model", META["model"]))
        think = not (STRIP or body.get("x_strip_think") or model.endswith("-nothink"))
        t0 = time.perf_counter()
        try:
            text, _ = answer(body.get("messages") or [], int(body.get("max_tokens") or 220), think)
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": f"generation failed: {type(e).__name__}"})
        ms = round((time.perf_counter() - t0) * 1000)
        self._json(200, {"id": "chatcmpl-pytorch", "object": "chat.completion", "model": model,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                         "usage": {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0, "latency_ms": ms},
                         "x_provenance": "jev-slm-pytorch-sft " + META["model"] + " (auditor artifact; not a human decision)"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--port", type=int, default=18790)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--strip-think", action="store_true")
    ap.add_argument("--scored", action="store_true", help="советник решений: выбор из закрытого набора по logprob + температура")
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    global MODEL, TOK, STRIP, META
    from slm.tokenizer import load_tokenizer
    MODEL, spec = SFT.load_base()
    sd = torch.load(SFT.HERE / "runs" / f"{a.run}.pt", map_location="cuda")
    MODEL.load_state_dict(sd, strict=True)
    MODEL.eval()
    TOK = load_tokenizer(SFT.CKPT / "tokenizer" / "tokenizer.json")
    STRIP = a.strip_think
    global SCORED, TEMPERATURE
    SCORED, TEMPERATURE = a.scored, a.temperature
    META = {"model": f"jev-slm-32m-sft-{a.run}", "max_seq": SFT.MAX_SEQ, "device": "cuda", "think": (not STRIP) and not SCORED, "run": a.run,
            "mode": "scored" if SCORED else "generate", "temperature": TEMPERATURE if SCORED else None}
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(json.dumps({"serving": META, "url": f"http://{a.host}:{a.port}"}, ensure_ascii=False), flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
