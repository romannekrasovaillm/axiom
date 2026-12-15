#!/usr/bin/env python3
"""Независимый CPU-пересчёт чисел carve-out (131 non-dns) из thinkeval-JSON.

Не импортирует training/*.py и sim.py для скоринга: использует свой разбор ответа и
свою реализацию правил verify_r2/r4/r9 (семантика task/grammar/expect).
Для r4 цитата проверяется по нумерованному фрагменту файла из промпта
(fixture-репозитории /tmp/archspine-sim-v1 в этой песочнице отсутствуют).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FID = re.compile(r"^F-[0-9a-f]{12}$")
SEV = {"info", "warn", "error"}
STATUS = {"complete", "partial", "blocked"}


def parse_pred(raw: str):
    if raw is None:
        return None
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


def type_ok(v, t):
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


def excerpt_text(prompt: str) -> str:
    return "\n".join(m.group(2) for m in re.finditer(r"^\s*(\d+)→(.*)$", prompt, flags=re.M))


def indep_verify(task: dict, raw: str, grammar: dict) -> bool:
    role = task["role"]
    if role == "r2_call":
        pred = parse_pred(raw)
        exp = task["expect"]
        if exp["name"] is None:
            return pred is None
        if not isinstance(pred, dict) or "name" not in pred:
            return False
        args = pred.get("arguments") or {}
        sch = grammar[exp["name"]]["inputSchema"]
        req = sch.get("required", [])
        return (pred.get("name") == exp["name"]
                and all(a in args for a in req)
                and all(args.get(k) == v for k, v in exp["arguments"].items())
                and all(type_ok(args.get(k), v.get("type")) for k, v in sch.get("properties", {}).items() if k in args))
    if role == "r4_findings":
        pred = parse_pred(raw)
        if not isinstance(pred, list):
            return False
        content = excerpt_text(task["_prompt"])
        got = set()
        ok = True
        for f in pred:
            if not isinstance(f, dict):
                ok = False
                continue
            fid = str(f.get("finding_id", ""))
            q = f.get("quote") or ""
            c = f.get("ru_comment") or ""
            ok &= bool(FID.match(fid))
            ok &= len(q) >= 20 and q in content
            ok &= 0 < len(c) <= 200
            ok &= f.get("severity") in SEV
            ln = f.get("line")
            got.add((f.get("file"), ln if isinstance(ln, int) else -1, f.get("severity")))
        exp = {(e["file"], e["line"], e["severity"]) for e in task["expect"]}
        return bool(ok and got == exp and len(pred) == len(exp))
    if role == "r9_contract":
        pred = parse_pred(raw)
        if not isinstance(pred, dict):
            return False
        e = task["expect"]
        return (pred.get("status") == e["status"]
                and pred.get("status") in STATUS
                and sorted(map(str, pred.get("assumptions") or [])) == sorted(e["assumptions"])
                and sorted(map(str, pred.get("open_questions") or [])) == sorted(e["open_questions"])
                and sorted(map(str, pred.get("conflicts_with_prior_decisions") or [])) == sorted(e["conflicts"]))
    raise ValueError(role)


def strip_think(raw: str) -> str:
    m = list(re.finditer(r"</think>", raw))
    return raw[m[-1].end():].lstrip() if m else raw.lstrip()


def occ(ids):
    seen = defaultdict(int)
    out = []
    for i in ids:
        out.append(f"{i}#{seen[i]}")
        seen[i] += 1
    return out


def recompute(path: Path, cv: list[dict], grammar: dict):
    d = json.loads(path.read_text())
    rows = d["rows"]
    assert len(rows) == len(cv) == 131
    keys_match = occ([r["id"] for r in rows]) == occ([r["id"] for r in cv])
    n_ok_stored = 0
    n_ok_indep = 0
    mismatches = []
    by_role = defaultdict(lambda: [0, 0])
    by_role_stored = defaultdict(lambda: [0, 0])
    fallback_parse = 0
    for r, c in zip(rows, cv):
        task = dict(c["task"], _prompt=c["prompt"])
        raw = r["raw"]
        ans = strip_think(raw)
        if parse_pred(ans) not in (None, "__unparseable__") and not _strict_json(ans):
            fallback_parse += 1
        ok_i = indep_verify(task, ans, grammar)
        ok_s = bool(r["ok"])
        n_ok_indep += int(ok_i)
        n_ok_stored += int(ok_s)
        if ok_i != ok_s:
            mismatches.append({"id": c["id"], "role": c["role"], "stored": ok_s, "indep": ok_i, "raw": raw[:160]})
        by_role[c["role"]][0] += int(ok_i)
        by_role[c["role"]][1] += 1
        by_role_stored[c["role"]][0] += int(ok_s)
        by_role_stored[c["role"]][1] += 1
    abstain_n = abstain_ok = 0
    for r, c in zip(rows, cv):
        if c["role"] == "r2_call" and c["task"]["expect"].get("name") is None:
            abstain_n += 1
            abstain_ok += int(indep_verify(dict(c["task"], _prompt=c["prompt"]), strip_think(r["raw"]), grammar))
    return {
        "file": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": len(rows),
        "meta_acc": d.get("acc"),
        "meta_by_role": d.get("by_role"),
        "prefill": d.get("prefill"),
        "n_think": d.get("n_think"),
        "keys_match_carveout_order": keys_match,
        "stored_ok": n_ok_stored,
        "indep_ok": n_ok_indep,
        "indep_acc": round(n_ok_indep / len(rows), 4),
        "indep_by_role": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_role.items())},
        "stored_by_role": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_role_stored.items())},
        "abstain_indep": f"{abstain_ok}/{abstain_n}",
        "mismatches": mismatches,
        "fallback_parsed_rows": fallback_parse,
    }


def _strict_json(text: str) -> bool:
    t = text.strip()
    if t.lower() in ("null", "none", ""):
        return True
    try:
        json.loads(t)
        return True
    except Exception:
        return False


def main():
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    cv_all = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    cv = [r for r in cv_all if r["role"] != "decide_next_step"]
    names = sys.argv[1:] or [
        "ax199-abstain-s1337-t5c-prefill-thinkeval.json",
        "ax199-abstain-s2027-t5c-prefill-thinkeval.json",
        "ax199-sft1463c-s1337-prefill-thinkeval.json",
        "ax199-sft-s1337-prefill-thinkeval.json",
    ]
    out = {"carveout_rows": len(cv), "runs": []}
    for n in names:
        out["runs"].append(recompute(ROOT / "training/runs" / n, cv, grammar))
    # duplicate structure and prompt-based effective-n scores
    ids = [r["id"] for r in cv]
    prompts = [r["prompt"] for r in cv]
    out["duplicates"] = {
        "unique_ids": len(set(ids)),
        "duplicate_id_groups": sum(1 for v in Counter(ids).values() if v > 1),
        "unique_prompts": len(set(prompts)),
        "duplicate_prompt_groups": sum(1 for v in Counter(prompts).values() if v > 1),
        "rows_in_duplicate_prompt_groups": sum(v for v in Counter(prompts).values() if v > 1),
    }
    for run in out["runs"]:
        d = json.loads((ROOT / run["file"]).read_text())
        rows = d["rows"]
        byp, byid = {}, {}
        for r, c in zip(rows, cv):
            byp.setdefault(c["prompt"], bool(r["ok"]))
            byid.setdefault(c["id"], bool(r["ok"]))
        run["unique_prompt_ok"] = f"{sum(byp.values())}/{len(byp)} = {sum(byp.values())/len(byp):.3f}"
        run["unique_id_first_ok"] = f"{sum(byid.values())}/{len(byid)} = {sum(byid.values())/len(byid):.3f}"
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
