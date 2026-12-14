#!/usr/bin/env python3
"""archspine-sim/v1.1 — keyword-бейзлайн (правила v1, применённые к каждому шагу) и прогон с проверкой песочницы.

  python3 eval11.py --tasks dev --predictor keyword --exec
test — только с --i-am-the-gate. L2-исполнение идёт батчами по fixture внутри sandbox.checked_run
(хэш дерева до/after; расхождение → SandboxViolation, прогон невалиден, стоп).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v1"))
import sandbox as SB  # noqa: E402
import sim as S  # noqa: E402
import build_sim as B  # noqa: E402
import keyword_baseline as KB  # noqa: E402
import pool as P  # noqa: E402


def load(split: str) -> list[dict]:
    return [json.loads(l) for l in (HERE / "tasks" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l]


def predict_keyword(task: dict):
    if task["role"] == "trajectory":
        return [KB.r2({"prompt": "Наблюдение: " + s["obs"]}) for s in task["steps"]]
    if task["role"] == "r2_call":
        return KB.r2(task)
    if task["role"] == "r4_findings":
        return json.dumps(KB.r4(task), ensure_ascii=False)
    if task["role"] == "r9_contract":
        return json.dumps(KB.r9(task), ensure_ascii=False)
    return KB.dns(task)


PREDICTORS = {"keyword": (predict_keyword, hashlib.sha256((HERE.parent / "v1" / "keyword_baseline.py").read_bytes() +
                                                           Path(__file__).read_bytes()).hexdigest())}


def verify_l1(task: dict, pred, grammar: dict) -> dict:
    if task["role"] == "trajectory":
        per = [S.verify_r2(dict(task, expect=s["expect"], exec=None), p, grammar, None) for s, p in zip(task["steps"], pred)]
        return {"ok": all(v["ok"] for v in per), "level": "L1", "checks": {"steps_ok": sum(v["ok"] for v in per), "steps_n": len(per)},
                "evidence": {"per_step": [v["checks"] for v in per]}, "steps": per}
    v = S.verify(task, pred, grammar, None)
    return v


def exec_l2(task: dict, pred, grammar: dict, mcp, fx: Path) -> dict:
    """L2: исполнить предсказанные вызовы в fixture (read-only), сравнить isError и маркер."""
    if task["role"] == "trajectory":
        res = []
        for s, p in zip(task["steps"], pred):
            v = S.verify_r2(dict(task, expect=s["expect"], exec=s["exec"]), p, grammar, mcp)
            res.append(v)
        ok = all(v["ok"] for v in res) and len(res) == len(task["steps"])
        return {"ok": ok, "level": "L2", "checks": {"steps_ok_L2": sum(v["ok"] for v in res), "steps_n": len(res)},
                "evidence": {"per_step": [v["evidence"] for v in res]}}
    if task["role"] != "r2_call" or not task.get("exec"):
        return None
    return S.verify_r2(task, pred, grammar, mcp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="dev")
    ap.add_argument("--predictor", default="keyword")
    ap.add_argument("--exec", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--i-am-the-gate", action="store_true")
    a = ap.parse_args()
    if a.tasks == "test" and not a.i_am_the_gate:
        print("REFUSED: test-сплит вычисляется только на гейте (ADR-015)"); return 3
    man = json.load(open(HERE / "tasks" / "manifest.json"))
    grammar = {t["name"]: t for t in json.load(open(HERE.parent / "v1" / "harness" / "grammar-mcp-0.8.31.json"))["tools"]}
    tasks = load(a.tasks)
    fn, cfg_hash = PREDICTORS[a.predictor]
    t0 = time.perf_counter()
    results = []
    for t in tasks:
        pred = fn(t)
        v = verify_l1(t, pred, grammar)
        results.append({"id": t["id"], "role": t["role"], "subtype": t.get("subtype"), "fixture": t["fixture"], "pred": pred,
                        "ok_L1": v["ok"], "checks_L1": v["checks"], "evidence_L1": v.get("evidence"), "ok": v["ok"], "level": "L1"})
    invalid = None
    if a.exec:
        by_fx: dict[str, list[int]] = {}
        for i, r in enumerate(results):
            if r["role"] in ("r2_call", "trajectory"):
                by_fx.setdefault(r["fixture"], []).append(i)
        keys = sorted(by_fx)
        env = SB.isolated_env()
        for b in range(0, len(keys), 12):
            batch = keys[b:b + 12]
            def run(bat=batch):
                out = {}
                for fxname in bat:
                    m = B.MCP(Path(man["sandbox"]) / fxname, env=env)
                    try:
                        for i in by_fx[fxname]:
                            out[i] = exec_l2(tasks[i], results[i]["pred"], grammar, m, Path(man["sandbox"]) / fxname)
                    finally:
                        m.close()
                return out
            try:
                got = SB.checked_run(f"sim11/eval {a.predictor} {a.tasks} L2 fixtures {batch[0]}..{batch[-1]} ({len(batch)})", run, expect_window=25)
            except SB.SandboxViolation as e:
                invalid = str(e)
                break
            for i, v in got.items():
                if v is not None:
                    results[i]["ok"], results[i]["level"], results[i]["checks_L2"], results[i]["evidence_L2"] = v["ok"], v["level"], v["checks"], v.get("evidence")
    dt = time.perf_counter() - t0
    m = S.metrics(results)
    sub = {}
    for r in results:
        k = r["role"] + "/" + str(r.get("subtype"))
        s_ = sub.setdefault(k, [0, 0]); s_[0] += r["ok"]; s_[1] += 1
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sim_version": man["version"], "split": a.tasks,
           "data_snapshot_hash": man["splits"][a.tasks]["sha256"], "predictor": a.predictor, "tag": a.tag, "config_hash": cfg_hash,
           "seed": man["seed"], "machine": socket.gethostname(), "platform": platform.platform(), "gpu": _gpu(),
           "spine_version": man["spine_version"], "spine_sha256": man["spine_sha256"], "level": "L2" if a.exec else "L1",
           "metrics": m, "by_subtype": {k: round(v[0] / v[1], 4) for k, v in sub.items()}, "n": len(results), "seconds": round(dt, 1),
           "sandbox_invalid": invalid}
    (HERE / "results").mkdir(exist_ok=True)
    name = f"{a.predictor}_{a.tasks}{'_' + a.tag if a.tag else ''}.json"
    (HERE / "results" / name).write_text(json.dumps(dict(rec, results=[{k: r.get(k) for k in ("id", "role", "subtype", "ok", "level", "checks_L1", "checks_L2")} for r in results]),
                                                      ensure_ascii=False, indent=1))
    if invalid is None:
        with open(HERE / "registry.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("predictor", "split", "level", "n", "seconds", "sandbox_invalid")}, ensure_ascii=False))
    for role, v in m.items():
        print(f"  {role:18s} n={v['n']:3d} acc={v['acc']:.3f} ci95={v['ci95']}")
    print("  by_subtype:", {k: v for k, v in sorted(rec["by_subtype"].items(), key=lambda x: x[1])})
    return 0 if invalid is None else 4


def _gpu() -> str:
    try:
        import subprocess
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
