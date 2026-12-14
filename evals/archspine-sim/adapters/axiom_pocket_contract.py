#!/usr/bin/env python3
"""Адаптер Axiom (arch195m, слайс 40M токенов) через локальный pocket_server на CPU (JAX CPU venv).

Проверка КОНТРАКТА (валидность формата ответа модели на промптах симулятора), не accuracy: L0.
Сервер поднимается на 127.0.0.1 с изолированным HOME, без сети; decode-guard none — «сырая» модель.
  python3 adapters/axiom_pocket_contract.py --split dev_contract12 --role r9_contract --port 18777
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.error as _ue
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AXIOM = Path("/home/roman/axiom")
VENV = Path("/home/roman/venv-axiom-0112cpu-py312/bin/python")
CKPT = Path("/home/roman/gb10-shared/checkpoints/sft-ckpt-v2e")
TOKDIR = Path("/home/roman/gb10-shared/tokenizer-v4-48k")
CONFIG = AXIOM / "net" / "config-arch195m.json"
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wait_port(port: int, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return True
        except OSError:
            time.sleep(2)
    return False


def chat(port: int, prompt: str, max_tokens: int, timeout: float = 600.0) -> dict:
    body = json.dumps({"model": "pocket", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "seed": 1337}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            break
        except _ue.HTTPError as e:  # 503 — ленивая загрузка чекпойнта
            if e.code != 503 or time.time() - t0 > 420:
                raise
            time.sleep(5)
    ch = (d.get("choices") or [{}])[0]
    return {"text": (ch.get("message") or {}).get("content") or ch.get("text") or "", "usage": d.get("usage"), "raw_keys": list(d)[:8]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="v1")
    ap.add_argument("--split", default="dev_contract12")
    ap.add_argument("--role", default="r9_contract")
    ap.add_argument("--port", type=int, default=18777)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--decode-guard", default="none")
    ap.add_argument("--limit", type=int, default=3)
    a = ap.parse_args()
    import sandbox as SB
    from jev_slm_contract import contract_valid
    env = SB.isolated_env()
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = str(AXIOM / "env")
    log = open(f"/tmp/axiom-pocket-{a.port}.log", "w")
    proc = subprocess.Popen([str(VENV), "env/pocket_server.py", "--config-path", str(CONFIG), "--ckpt", str(CKPT), "--tokenizer-dir", str(TOKDIR),
                             "--host", "127.0.0.1", "--port", str(a.port), "--decode-guard", a.decode_guard, "--seed", "1337"],
                            cwd=str(AXIOM), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.perf_counter()
    try:
        up = wait_port(a.port, 300)
        if not up:
            tail = open(f"/tmp/axiom-pocket-{a.port}.log").read()[-800:]
            print("SERVER NOT UP:", tail)
            return 2
        load_s = round(time.perf_counter() - t0, 1)
        tasks = [json.loads(l) for l in (ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        tasks = [t for t in tasks if t["role"] == a.role][: a.limit]
        rows = []
        for t in tasks:
            t1 = time.perf_counter()
            r = chat(a.port, t["prompt"], a.max_tokens)
            ok, head = contract_valid(a.role, r["text"])
            rows.append({"id": t["id"], "valid": ok, "head": r["text"][:160], "ms": round((time.perf_counter() - t1) * 1000), "usage": r["usage"]})
        man = json.load(open(ROOT / "evals/archspine-sim" / a.sim / "tasks" / "manifest.json"))
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sim_version": man["version"], "split": a.split, "role": a.role,
               "data_snapshot_hash": hashlib.sha256((ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_bytes()).hexdigest(),
               "predictor": "axiom-arch195m-slice40m-sft-r9-v2e (step 4000)", "level": "L0-contract (валидность формата, без accuracy)", "decode_guard": a.decode_guard,
               "config_hash": hashlib.sha256(CONFIG.read_bytes() + Path(__file__).read_bytes()).hexdigest(),
               "ckpt_manifest": json.loads((CKPT / "manifest.json").read_text()) if (CKPT / "manifest.json").exists() else None,
               "ckpt_dir": str(CKPT), "tokenizer_dir": str(TOKDIR), "device": "cpu (JAX)", "load_seconds": load_s, "seed": 1337,
               "machine": socket.gethostname(), "platform": platform.platform(),
               "format_valid": {"valid": sum(int(r["valid"]) for r in rows), "n": len(rows)}, "max_tokens": a.max_tokens, "n": len(rows)}
        out = ROOT / "evals/archspine-sim" / "adapters" / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"axiom-r9-v2e_{a.sim}_{a.split}_contract.json").write_text(json.dumps(dict(rec, rows=rows), ensure_ascii=False, indent=1))
        with open(ROOT / "evals/archspine-sim" / a.sim / "registry.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec[k] for k in ("predictor", "level", "decode_guard", "load_seconds", "format_valid", "n")}, ensure_ascii=False))
        for r in rows:
            print("  ", r["id"], r["valid"], r["ms"], "ms |", r["head"][:110].replace("\n", " "))
        return 0
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(10)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()


if __name__ == "__main__":
    sys.exit(main())
