#!/usr/bin/env python3
"""Верификатор и метрики archspine-sim/v1 (механические, без LLM-судьи).

Уровни: L1 — имя инструмента/аргументы или контракт по схеме; L2 — исполнение вызова
в локальном харнессе (MCP tools/call, read-only) и сверка с замороженным выводом.
Каждая проверка возвращает evidence: что подтверждено бинарём, что — отдельным кодом.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sim as B  # noqa: E402

FID = re.compile(r"^F-[0-9a-f]{12}$")
SEV = {"info", "warn", "error"}
STATUS = {"complete", "partial", "blocked"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_split(name: str) -> list[dict]:
    return [json.loads(l) for l in (HERE / "tasks" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l]


def fixture_repo(task: dict) -> Path:
    return B.SANDBOX / task["fixture"]


def parse_json_pred(raw: str):
    """Строгое извлечение JSON из ответа модели: целый текст, либо первый {...}/[...] блок."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    t = raw.strip()
    if t.lower() in ("null", "none", ""):
        return None
    try:
        return json.loads(t)
    except Exception:
        pass
    for pat in (r"```(?:json)?\s*(.*?)```", r"(\{.*\}|\[.*\])"):
        m = re.search(pat, t, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                continue
    return "__unparseable__"


def verify_r2(task: dict, pred, grammar: dict, mcp=None) -> dict:
    exp = task["expect"]
    checks, ev = {}, {}
    if exp["name"] is None:
        ok = pred is None
        return {"ok": ok, "level": "L1", "checks": {"abstain": ok}, "evidence": {"expected": "null"}}
    if not isinstance(pred, dict) or "name" not in pred:
        return {"ok": False, "level": "L1", "checks": {"format": False}, "evidence": {"pred": str(pred)[:80]}}
    args = pred.get("arguments") or {}
    checks["name"] = pred.get("name") == exp["name"]
    sch = grammar[exp["name"]]["inputSchema"]
    req = sch.get("required", [])
    checks["args_required"] = all(a in args for a in req)
    checks["args_match"] = all(args.get(k) == v for k, v in exp["arguments"].items())
    checks["args_types"] = all(_type_ok(args.get(k), v.get("type")) for k, v in sch.get("properties", {}).items() if k in args)
    ok1 = all(checks.values())
    ev["L1"] = "имя+аргументы сверены кодом с грамматикой grammar-mcp-0.8.31.json"
    level = "L1"
    if ok1 and mcp is not None and task.get("exec"):
        ex = task["exec"]
        r = mcp.call(pred["name"], args)
        norm = B.normalize(r["text"])
        same_err = r["isError"] == ex["expect_error"]
        # marker — первые 60 символов сырого вывода, замороженные при сборке
        same_head = r["text"][:60] == ex["marker"]
        checks["exec_isError"] = same_err
        checks["exec_marker"] = same_head
        ev["L2"] = {"binary": "spine mcp serve (tools/call)", "isError": r["isError"], "json_valid": _is_json(r["text"]),
                    "head": r["text"][:60]}
        level = "L2"
    return {"ok": all(checks.values()), "level": level, "checks": checks, "evidence": ev}


def _type_ok(v, t):
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t in ("integer", "number"):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    return True


def _is_json(t: str) -> bool:
    try:
        json.loads(t)
        return True
    except Exception:
        return False


def verify_r4(task: dict, pred) -> dict:
    repo = fixture_repo(task)
    if not repo.is_dir():
        # fail-closed (2026-12-18): без fixture-репозитория цитаты проверить нельзя — это сломанный
        # стенд, а не ошибка модели; молчаливое quotes=False занижало r4 даже на эталоне (0/16).
        raise RuntimeError(f"fixture {task.get('fixture')!r} отсутствует: {repo}; восстанови: "
                           "python3 evals/archspine-sim/v1/restore_fixtures.py")
    if not isinstance(pred, list):
        return {"ok": False, "level": "L1", "checks": {"format_list": False}, "evidence": {}}
    checks = {"ids": True, "quotes": True, "comments": True, "severity": True, "set": False}
    got = set()
    for f in pred:
        if not isinstance(f, dict):
            checks["ids"] = False
            continue
        fid = str(f.get("finding_id", ""))
        checks["ids"] &= bool(FID.match(fid))
        q = f.get("quote") or ""
        try:
            content = (repo / str(f.get("file", ""))).read_text(encoding="utf-8")
        except Exception:
            content = ""
        checks["quotes"] &= len(q) >= 20 and q in content
        c = f.get("ru_comment") or ""
        checks["comments"] &= 0 < len(c) <= 200
        checks["severity"] &= f.get("severity") in SEV
        ln = f.get("line")
        got.add((f.get("file"), ln if isinstance(ln, int) else -1, f.get("severity")))
    exp = {(e["file"], e["line"], e["severity"]) for e in task["expect"]}
    checks["set"] = got == exp and len(pred) == len(exp)
    return {"ok": all(checks.values()), "level": "L1", "checks": checks,
            "evidence": {"expected_set": sorted(map(str, exp)), "got_set": sorted(map(str, got)), "n_pred": len(pred)}}


def verify_r9(task: dict, pred) -> dict:
    if not isinstance(pred, dict):
        return {"ok": False, "level": "L1", "checks": {"format": False}, "evidence": {}}
    e = task["expect"]
    checks = {"status": pred.get("status") == e["status"], "status_enum": pred.get("status") in STATUS,
              "assumptions": sorted(map(str, pred.get("assumptions") or [])) == sorted(e["assumptions"]),
              "open_questions": sorted(map(str, pred.get("open_questions") or [])) == sorted(e["open_questions"]),
              "conflicts": sorted(map(str, pred.get("conflicts_with_prior_decisions") or [])) == sorted(e["conflicts"])}
    return {"ok": all(checks.values()), "level": "L1", "checks": checks, "evidence": {"expected": e}}


def verify_dns(task: dict, pred) -> dict:
    if isinstance(pred, dict):
        pred = pred.get("decision", pred.get("next_step", pred))
    label = str(pred).strip().strip("`'\"").lower() if pred is not None else ""
    ok = label == task["expect"]
    return {"ok": ok, "level": "L1", "checks": {"label": ok}, "evidence": {"expected": task["expect"], "got": label[:40]}}


def verify(task: dict, raw_pred, grammar: dict, mcp=None) -> dict:
    pred = parse_json_pred(raw_pred) if task["role"] != "decide_next_step" else raw_pred
    if task["role"] == "r2_call":
        return verify_r2(task, pred, grammar, mcp)
    if task["role"] == "r4_findings":
        return verify_r4(task, pred)
    if task["role"] == "r9_contract":
        return verify_r9(task, pred)
    return verify_dns(task, raw_pred)


def bootstrap_ci(xs: list[int], n: int = 1000, seed: int = 1337) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rnd = random.Random(seed)
    k = len(xs)
    means = sorted(sum(rnd.choices(xs, k=k)) / k for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def metrics(results: list[dict]) -> dict:
    out = {}
    for role in sorted({r["role"] for r in results}):
        rs = [r for r in results if r["role"] == role]
        xs = [1 if r["ok"] else 0 for r in rs]
        lo, hi = bootstrap_ci(xs)
        sub = {}
        for r in rs:
            if r.get("subtype") or r["role"] == "r2_call":
                key = r.get("subtype") or ("abstain" if r.get("expect_name") is None else "tool")
                s = sub.setdefault(key, [0, 0])
                s[0] += 1 if r["ok"] else 0
                s[1] += 1
        out[role] = {"n": len(xs), "acc": round(sum(xs) / len(xs), 4), "ci95": [round(lo, 4), round(hi, 4)], "by_subtype": sub}
    allx = [1 if r["ok"] else 0 for r in results]
    lo, hi = bootstrap_ci(allx)
    out["ALL"] = {"n": len(allx), "acc": round(sum(allx) / len(allx), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out
