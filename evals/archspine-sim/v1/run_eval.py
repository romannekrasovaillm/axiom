#!/usr/bin/env python3
"""Прогон предиктора на сплите archspine-sim/v1 → метрики + запись в registry.jsonl.

  python3 run_eval.py --tasks dev --predictor keyword [--exec] [--tag name]
test-сплит защищён: без --i-am-the-gate не считается (правило ADR-015).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import sim as S

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="dev")
    ap.add_argument("--predictor", default="keyword")
    ap.add_argument("--exec", action="store_true", help="L2: исполнять вызов в локальном харнессе")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--i-am-the-gate", action="store_true")
    a = ap.parse_args()
    if a.tasks == "test" and not a.i_am_the_gate:
        print("REFUSED: test-сплит вычисляется только на гейте (ADR-015); используйте --i-am-the-gate на гейте")
        return 3

    man = json.load(open(HERE / "tasks" / "manifest.json"))
    grammar_all = json.load(open(HERE / "harness" / "grammar-mcp-0.8.31.json"))
    grammar = {t["name"]: t for t in grammar_all["tools"]}
    tasks = S.load_split(a.tasks)
    if a.limit:
        tasks = tasks[: a.limit]

    import keyword_baseline as KB
    import build_sim as B
    predictors = {"keyword": KB}
    P = predictors[a.predictor]

    mcp = None
    results = []
    t0 = time.perf_counter()
    for t in tasks:
        if a.exec and t["role"] == "r2_call" and t.get("exec"):
            # одна сессия на fixture (cwd = репозиторий задачи)
            if mcp is None or cur_repo != t["fixture"]:
                if mcp:
                    mcp.close()
                cur_repo = t["fixture"]
                mcp = B.MCP(S.fixture_repo(t))
        raw = P.predict(t)
        v = S.verify(t, raw, grammar, mcp if a.exec else None)
        results.append({"id": t["id"], "role": t["role"], "subtype": t.get("subtype"),
                        "expect_name": (t.get("expect") or {}).get("name") if isinstance(t.get("expect"), dict) else None,
                        "ok": v["ok"], "level": v["level"], "checks": v["checks"], "evidence": v["evidence"], "pred": raw})
    if mcp:
        mcp.close()
    dt = time.perf_counter() - t0

    m = S.metrics(results)
    cfg_hash = getattr(P, "CONFIG_HASH", hashlib.sha256(json.dumps({"predictor": a.predictor}).encode()).hexdigest())
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sim_version": man["version"], "split": a.tasks,
           "data_snapshot_hash": man["splits"][a.tasks]["sha256"], "predictor": a.predictor, "tag": a.tag,
           "config_hash": cfg_hash, "seed": man["seed"], "machine": socket.gethostname(), "platform": platform.platform(),
           "gpu": _gpu(), "spine_version": man["spine_version"], "spine_sha256": man["spine_sha256"],
           "level": "L2" if a.exec else "L1", "metrics": m, "n": len(results), "seconds": round(dt, 1)}
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = f"{a.predictor}_{a.tasks}{'_' + a.tag if a.tag else ''}.json"
    (out / name).write_text(json.dumps(dict(rec, results=[{k: r[k] for k in ("id", "role", "ok", "level", "checks")} for r in results]),
                                         ensure_ascii=False, indent=1))
    with open(HERE / "registry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in rec.items() if k != "metrics"} | {"metrics": m}, ensure_ascii=False) + "\n")
    print(json.dumps({"predictor": a.predictor, "split": a.tasks, "level": rec["level"], "n": rec["n"], "seconds": rec["seconds"]}))
    for role, v in m.items():
        print(f"  {role:18s} n={v['n']:3d} acc={v['acc']:.3f} ci95={v['ci95']} {('sub=' + str(v['by_subtype'])) if v.get('by_subtype') else ''}")
    return 0


def _gpu() -> str:
    try:
        import subprocess
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
