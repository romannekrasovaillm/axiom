#!/usr/bin/env python3
"""Адаптер jev-slm skeleton-32m (CPU): загрузка артефакта + генерация на задачах симулятора.

Проверка КОНТРАКТА (валидность формата), не accuracy: L0. Прогон локальный, без сети и GPU.
  python3 adapters/jev_slm_contract.py --sim v1 --split dev --max-new 96
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim" / "v1"))
CKPT = ROOT / "artifacts" / "skeleton-32m-baseline" / "checkpoint-000902"
CHAIN = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness", "finish"]


def contract_valid(role: str, pred) -> tuple[bool, str]:
    import sim as S
    if role == "decide_next_step":
        lab = str(pred).strip().strip("`'\"").lower()
        return lab in CHAIN, lab[:30]
    p = S.parse_json_pred(pred if isinstance(pred, str) else json.dumps(pred, ensure_ascii=False))
    if role == "r2_call":
        if p is None:
            return True, "null"
        return isinstance(p, dict) and "name" in p and isinstance(p.get("arguments", {}), dict), str(p)[:40]
    if role == "r9_contract":
        ok = isinstance(p, dict) and p.get("status") in {"complete", "partial", "blocked"} and all(isinstance(p.get(k, []), list) for k in ("assumptions", "open_questions", "conflicts_with_prior_decisions"))
        return ok, str(p)[:40]
    if role == "r4_findings":
        ok = isinstance(p, list) and all(isinstance(x, dict) and {"finding_id", "file", "line", "quote", "ru_comment", "severity"} <= set(x) for x in p)
        return ok, f"list[{len(p) if isinstance(p, list) else '?'}]"
    return False, "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="v1")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from slm.config import load_model_config
    from slm.model import build_model
    from slm.tokenizer import load_tokenizer, token_ids, decode
    torch.set_num_threads(12)
    t0 = time.perf_counter()
    # Артефакт обучен ДО тумблера E1 (ADR-013 D1: дефолт cosine+AdamW, qk_norm — абляция со значением false).
    # Загрузчик не подставляет дефолт (AD-8), поэтому поле задаём явно в производном конфиге в /tmp; артефакт не меняется.
    import yaml
    raw = yaml.safe_load((CKPT / "config.yaml").read_text(encoding="utf-8"))
    raw.setdefault("stability", {})["qk_norm"] = bool((raw.get("stability") or {}).get("qk_norm", False))
    derived = Path("/tmp/jev-slm-sim-derived-config.yaml")
    derived.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    spec = load_model_config(derived)
    tok = load_tokenizer(next(iter(sorted((CKPT / "tokenizer").glob("*.json")))))
    model = build_model(spec)
    state = torch.load(CKPT / "weights.pt", map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    load_s = round(time.perf_counter() - t0, 1)
    n_params = sum(p.numel() for p in model.parameters())
    tasks = [json.loads(l) for l in (ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if a.limit:
        tasks = tasks[: a.limit]
    budget = getattr(spec, "max_seq_len", 1024) - a.max_new - 1
    rows = []
    for t in tasks:
        ids = token_ids(tok, t["prompt"])[:budget]
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(torch.tensor([ids], dtype=torch.long), max_new_tokens=a.max_new, temperature=0.0, seed=1337,
                                 eos_token_id=getattr(spec, "eos_token_id", None))
        new = out[0, len(ids):].tolist() if out.ndim == 2 and out.shape[1] > len(ids) else out[0].tolist()
        text = decode(tok, new)
        ok, head = contract_valid(t["role"], text)
        rows.append({"id": t["id"], "role": t["role"], "valid": ok, "head": head, "prompt_tokens": len(ids), "out_tokens": len(new), "ms": round((time.perf_counter() - t1) * 1000)})
    by = {}
    for r in rows:
        s = by.setdefault(r["role"], [0, 0]); s[0] += int(r["valid"]); s[1] += 1
    man = json.load(open(CKPT / "manifest.json"))
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sim_version": json.load(open(ROOT / "evals/archspine-sim" / a.sim / "tasks" / "manifest.json"))["version"],
           "split": a.split,
           "data_snapshot_hash": json.load(open(ROOT / "evals/archspine-sim" / a.sim / "tasks" / "manifest.json"))["splits"].get(a.split, {}).get("sha256")
                                 or hashlib.sha256((ROOT / "evals/archspine-sim" / a.sim / "tasks" / f"{a.split}.jsonl").read_bytes()).hexdigest(),
           "subset_of": None if a.split in ("train", "dev", "test") else "dev (стратифицированная подвыборка 3/роль, seed 1337)",
           "predictor": "jev-slm-skeleton-32m", "level": "L0-contract (валидность формата, без accuracy)", "max_new_tokens": a.max_new,
           "config_hash": hashlib.sha256((CKPT / "config.yaml").read_bytes() + derived.read_bytes() + Path(__file__).read_bytes()).hexdigest(),
           "config_note": "derived: stability.qk_norm=false добавлено явно (ADR-013 D1), артефакт не менялся",
           "weights_sha256": hashlib.sha256((CKPT / "weights.pt").read_bytes()).hexdigest(), "manifest_checkpoint_hash": man.get("checkpoint_hash"),
           "params": n_params, "seed": 1337, "machine": socket.gethostname(), "platform": platform.platform(), "device": "cpu", "load_seconds": load_s,
           "format_valid": {k: {"valid": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)} for k, v in by.items()}, "n": len(rows),
           "total_seconds": round(time.perf_counter() - t0, 1)}
    out = ROOT / "evals/archspine-sim" / "adapters" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"jev-slm-32m_{a.sim}_{a.split}_contract.json").write_text(json.dumps(dict(rec, rows=rows), ensure_ascii=False, indent=1))
    reg = ROOT / "evals/archspine-sim" / a.sim / "registry.jsonl"
    with open(reg, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("predictor", "level", "params", "load_seconds", "format_valid", "n", "total_seconds")}, ensure_ascii=False))
    for r in rows[:4]:
        print("  ", r["role"], r["valid"], r["out_tokens"], "|", r["head"][:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
