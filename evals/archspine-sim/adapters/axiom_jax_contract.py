#!/usr/bin/env python3
"""Axiom (arch195m, слайс 40M токенов; SFT R9 v2e) напрямую через env/jaxlm_adapter.py на CPU — проверка контракта (L0).

Почему не pocket_server: сервер требует sentencepiece `tokenizer.model`, которого для vocab 48 000 нет
(только HF tokenizer.json v4-48k); jaxlm_adapter умеет HF-токенизатор и KV-cache декод (ADR-061).
Запуск: /home/roman/venv-axiom-0112cpu-py312/bin/python adapters/axiom_jax_contract.py --role r9_contract --limit 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[3]
AXIOM = Path("/home/roman/axiom")
sys.path.insert(0, str(AXIOM / "env"))
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
CKPT = Path("/home/roman/gb10-shared/checkpoints/sft-ckpt-v2e")
TOKDIR = Path("/home/roman/gb10-shared/tokenizer-v4-48k")
TOK = TOKDIR / "tokenizer.json"  # манифест v4-48k содержит artifact.file, а resolve_tokenizer_pin ждёт tokenizer.file (AD-4):
# манифест не распознаётся и уходит в Tokenizer.from_file → ошибка парсинга. Поэтому грузим артефакт напрямую,
# а пин tokenizer_hash сверяем сами по manifest.artifact.sha256 (записывается в реестр).
TOKMAN = TOKDIR / "tokenizer-manifest.json"
CONFIG = AXIOM / "net" / "config-arch195m.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="v1")
    ap.add_argument("--split", default="dev_contract12")
    ap.add_argument("--role", default="r9_contract")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--prompt-tokens", type=int, default=900)
    a = ap.parse_args()
    import jaxlm_adapter as J
    from jev_slm_contract import contract_valid
    t0 = time.perf_counter()
    man_t = json.loads(TOKMAN.read_text())
    pin_ok = hashlib.sha256(TOK.read_bytes()).hexdigest() == man_t.get("artifact", {}).get("sha256")
    if not pin_ok:
        raise SystemExit("REFUSED: sha256 tokenizer.json ≠ manifest.artifact.sha256 (пин токенизатора не сходится)")
    be = J._NetBackend(CKPT, CONFIG, tokenizer_path=TOK, seed=1337)
    tasks = [json.loads(l) for l in (ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    tasks = [t for t in tasks if t["role"] == a.role][: a.limit]
    rows = []
    load_s = None
    for t in tasks:
        t1 = time.perf_counter()
        ids = be.encode(t["prompt"])[-a.prompt_tokens:]
        if load_s is None:
            load_s = round(time.perf_counter() - t0, 1)
        new = be.generate_ids(ids, a.max_new, 1337, 0.0, 1.0, 0)
        text = be.decode(new)
        ok, head = contract_valid(a.role, text)
        rows.append({"id": t["id"], "valid": ok, "head": text[:200], "prompt_tokens": len(ids), "out_tokens": len(new), "ms": round((time.perf_counter() - t1) * 1000)})
        print("  ", t["id"], "valid" if ok else "INVALID", rows[-1]["ms"], "ms", "|", text[:100].replace("\n", " "), flush=True)
    man = json.load(open(ROOT / "evals/archspine-sim" / a.sim / "tasks" / "manifest.json"))
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sim_version": man["version"], "split": a.split, "role": a.role,
           "data_snapshot_hash": hashlib.sha256((ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_bytes()).hexdigest(),
           "predictor": "axiom-arch195m-slice40m-tokens-sft-r9-v2e(step4000)", "level": "L0-contract (валидность формата, без accuracy)",
           "adapter": "env/jaxlm_adapter._NetBackend (HF tokenizer v4-48k, KV-cache декод, greedy)", "decode_guard": "none",
           "config_hash": hashlib.sha256(CONFIG.read_bytes() + Path(__file__).read_bytes() + TOK.read_bytes()).hexdigest(),
           "tokenizer": str(TOK), "tokenizer_pin_verified": True, "tokenizer_manifest_note": "manifest v4-48k: artifact.file/sha256 (пин сверен адаптером, не resolve_tokenizer_pin)",
           "ckpt_dir": str(CKPT), "device": "cpu (JAX)", "jax": __import__("jax").__version__, "load_seconds": load_s, "seed": 1337,
           "machine": socket.gethostname(), "platform": platform.platform(),
           "format_valid": {"valid": sum(int(r["valid"]) for r in rows), "n": len(rows)}, "max_new_tokens": a.max_new, "n": len(rows),
           "total_seconds": round(time.perf_counter() - t0, 1)}
    out = ROOT / "evals/archspine-sim" / "adapters" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"axiom-r9-v2e_{a.sim}_{a.split}_contract.json").write_text(json.dumps(dict(rec, rows=rows), ensure_ascii=False, indent=1))
    with open(ROOT / "evals/archspine-sim" / a.sim / "registry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("predictor", "level", "jax", "load_seconds", "format_valid", "n", "total_seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
