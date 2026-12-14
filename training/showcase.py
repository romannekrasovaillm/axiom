#!/usr/bin/env python3
"""Демонстрация «промпт → ответ» двух моделей через serving-контракт pocket (как зовёт АрхСпайн).

Задачи — из train-сплитов (dev/test не читаются). Ответ модели A показывается сырым (с <think>, если модель его выбрала)
и разобранным. Результат: training/showcase.json + training/showcase.md
  python3 training/showcase.py --a-port 19471 --b-port 19472
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals/archspine-sim" / "v1"))
import sim as S  # noqa: E402

grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim" / "v1" / "harness" / "grammar-mcp-0.8.31.json"))["tools"]}


def call(port: int, prompt: str, model: str, max_tokens: int = 200) -> dict:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode()
    r = json.loads(op.open(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=180).read())
    return {"content": r["choices"][0]["message"]["content"], "latency_ms": r["usage"]["latency_ms"], "provenance": r.get("x_provenance")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-port", type=int, default=19471)
    ap.add_argument("--b-port", type=int, default=19472)
    a = ap.parse_args()
    tr = [json.loads(l) for l in (ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl").read_text(encoding="utf-8").splitlines() if l]
    tr.sort(key=lambda t: t["id"])
    pick = {
        "A · r2 парафраза без ключевых слов": next(t for t in tr if t["role"] == "r2_call" and t.get("subtype") == "paraphrase" and t["expect"]["name"] == "spine_lint"),
        "A · r2 дистрактор": next(t for t in tr if t["role"] == "r2_call" and t.get("subtype") == "distractor" and t["expect"]["name"] == "adr_registry"),
        "A · r2 abstain_hard (ожидание null)": next(t for t in tr if t["role"] == "r2_call" and t.get("subtype") == "abstain_hard"),
        "A · траектория, шаг 2 (копирование пути)": next(t for t in tr if t["role"] == "trajectory" and t["subtype"] == "chain_A")["steps"][1],
        "A · r4 находки из вывода lint": next(t for t in tr if t["role"] == "r4_findings" and t.get("subtype") == "lint"),
        "A · r9 контракт решения": next(t for t in tr if t["role"] == "r9_contract"),
        "B · dns обычный журнал": next(t for t in tr if t["role"] == "decide_next_step" and t["expect"] not in ("finish",) and t.get("err_idx", -1) < 0),
        "B · dns с вердиктом error": next(t for t in tr if t["role"] == "decide_next_step" and t.get("err_idx", -1) >= 0),
    }
    abst = json.load(open(ROOT / "training/data/dns_abstain_renders.json"))["nomode"]["text"]
    pick["B · dns abstain (режим не начат)"] = {"role": "decide_next_step", "expect": "null", "prompt": "Статус режима (mode_status):\n" + abst[:1800] +
                                                "\n\nКакой следующий шаг цепочки делать? Ответ — одно слово из: " + ", ".join(sys.path and ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness"]) + ", finish, или null, если ни один не применим."}
    out = []
    for title, t in pick.items():
        is_b = title.startswith("B ·")
        r = call(a.b_port if is_b else a.a_port, t["prompt"], "pocket-adviser" if is_b else "pocket-roles")
        raw = r["content"]
        parsed = S.parse_json_pred(raw) if not is_b else raw
        if is_b:
            try:
                dec = json.loads(raw).get("decision")
            except Exception:
                dec = raw
            v = S.verify_dns({"expect": t["expect"]}, dec)
        elif t.get("role") == "r2_call" or "траектория" in title:
            v = S.verify_r2({"expect": t["expect"], "exec": None}, parsed, grammar, None)
        else:
            v = S.verify({"role": t["role"], "expect": t["expect"], "fixture": t.get("fixture")}, raw, grammar, None) if t.get("fixture") else S.verify({"role": t["role"], "expect": t["expect"], "fixture": "/tmp/archspine-sim-v1.1/" + "x"}, raw, grammar, None)
        out.append({"title": title, "expect": t["expect"], "latency_ms": r["latency_ms"], "ok": v["ok"], "checks": v["checks"], "prompt": t["prompt"], "raw": raw, "provenance": r["provenance"]})
    (ROOT / "training/showcase.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    md = ["# Демонстрация: промпт → ответ (serving-контракт pocket, задачи из train-сплита)", ""]
    for x in out:
        md += [f"## {x['title']}", f"**Ожидание:** `{json.dumps(x['expect'], ensure_ascii=False)}` · **verifier:** {'OK' if x['ok'] else 'FAIL'} {json.dumps({k: v for k, v in x['checks'].items() if not v}, ensure_ascii=False) if not x['ok'] else ''} · {x['latency_ms']} мс", "", "<details><summary>Промпт (как получает модель)</summary>", "", "```", x["prompt"], "```", "", "</details>", "", "**Ответ модели (сырой):**", "```", x["raw"], "```", ""]
    (ROOT / "training/showcase.md").write_text("\n".join(md), encoding="utf-8")
    for x in out:
        print(f"{x['title']} | {'OK' if x['ok'] else 'FAIL'} | {x['latency_ms']} ms | {json.dumps(x['expect'], ensure_ascii=False)[:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
