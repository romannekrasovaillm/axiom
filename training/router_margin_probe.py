#!/usr/bin/env python3
"""Вторая ось уверенности роутера (библиотека Ариадны: jev-realtime-confidence, typesafe-jev/jev-primitives-api).

Сейчас калибровка берёт кандидатов [инструмент правила, null] → распределение из двух исходов, и
confidence == 1 − noul (36/39 dev-строк): два порога политики — одна ось. Настоящая вторая ось —
неопределённость МЕЖДУ ИНСТРУМЕНТАМИ: кандидаты = все инструменты, перечисленные в промпте, + null;
margin_tools = P(топ-инструмент) − P(второй инструмент). Скрипт гоняет модель на калибровочных строках
(dev + holdout), пишет readout и AUC каждого сигнала для «ответ верен» и «нужен abstain».

  python3 router_margin_probe.py --model-config '{"path": "...pkl", "tokenizer_path": ".../tokenizer.model",
      "axiom_path": "...", "axiom_commit": "<sha>"}' --data a.jsonl b.jsonl --out results/deep1665/router_margin_probe.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "packages/archspine-router/src"))
sys.path.insert(0, str(REPO / "evals/archspine-sim/v1"))


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S).strip()


def tools_from_prompt(prompt: str) -> list[str]:
    seen, out = set(), []
    for m in re.finditer(r"^\s*-\s*([A-Za-z_][\w]*)\s*\(", prompt, flags=re.M):
        if m.group(1) not in seen:
            seen.add(m.group(1)); out.append(m.group(1))
    return out


def auc(scores: list[float], labels: list[int]) -> float | None:
    """AUC (Mann–Whitney, средние ранги при связях); scores — «чем больше, тем вероятнее метка 1»."""
    pairs = sorted(zip(scores, labels))
    n1 = sum(labels); n0 = len(labels) - n1
    if not n1 or not n0:
        return None
    ranks = [0.0] * len(pairs); i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    rank_sum1 = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return round((rank_sum1 - n1 * (n1 + 1) / 2) / (n1 * n0), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config", required=True, help="JSON: path, tokenizer_path, axiom_path, axiom_commit[, prefill]")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=str(REPO / "training/results/deep1665/router_margin_probe.json"))
    ap.add_argument("--max-new-tokens", type=int, default=64)
    a = ap.parse_args()
    cfg = json.loads(a.model_config)
    from archspine_router.model import make_model
    import sim as S
    model = make_model(cfg, repo_root=REPO)
    grammar = {t["name"]: t for t in json.load(open(REPO / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    rows_out = []
    for f in a.data:
        for line in open(f if Path(f).is_absolute() else REPO / f, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            expect = row.get("expect") or (row.get("task") or {}).get("expect") or {}
            tools = tools_from_prompt(row["prompt"])
            cands = tools + ["null"]
            t0 = time.perf_counter()
            try:
                res = model.generate(row["prompt"], candidates=cands, max_new_tokens=a.max_new_tokens, timeout_ms=120000)
            except Exception as exc:  # noqa: BLE001
                rows_out.append({"id": row.get("id"), "split": row.get("split"), "error": f"{type(exc).__name__}: {exc}"[:200]})
                continue
            ms = (time.perf_counter() - t0) * 1000
            cleaned = strip_think(res.text)
            task = {"role": row.get("role", "r2_call"), "expect": expect, "fixture": row.get("fixture"), "exec": row.get("exec")}
            v = S.verify(task, cleaned, grammar, None)
            probs = {k: round(float(x), 6) for k, x in (res.probabilities or {}).items()}
            tool_p = sorted([p for k, p in probs.items() if k != "null"], reverse=True)
            rows_out.append({
                "id": row.get("id"), "split": row.get("split"), "subtype": row.get("subtype"), "n_candidates": len(cands),
                "expected_abstain": expect.get("name") is None, "ok": bool(v.get("ok")), "checks": v.get("checks"),
                "noul_probability": round(float(res.noul_probability), 6), "confidence": round(float(res.confidence), 6),
                "margin": round(float(res.margin), 6),
                "top_tool_prob": round(tool_p[0], 6) if tool_p else 0.0,
                "margin_tools": round(tool_p[0] - tool_p[1], 6) if len(tool_p) > 1 else None,
                "probabilities": probs, "text": res.text[:400], "latency_ms": round(ms, 1),
            })
            print(f"{row.get('id'):28s} ok={int(bool(v.get('ok')))} noul={res.noul_probability:.3f} conf={res.confidence:.3f} "
                  f"margin_tools={rows_out[-1]['margin_tools']} top_tool={rows_out[-1]['top_tool_prob']:.3f}", flush=True)
    ok_rows = [r for r in rows_out if "error" not in r]
    summary = {"n": len(ok_rows), "n_errors": len(rows_out) - len(ok_rows), "by_signal": {}}
    labels_ok = [int(r["ok"]) for r in ok_rows]
    labels_abst = [int(r["expected_abstain"]) for r in ok_rows]
    for sig, getter in [
        ("confidence", lambda r: r["confidence"]),
        ("1-noul", lambda r: 1 - r["noul_probability"]),
        ("margin", lambda r: r["margin"]),
        ("margin_tools", lambda r: r["margin_tools"] if r["margin_tools"] is not None else 0.0),
        ("top_tool_prob", lambda r: r["top_tool_prob"]),
    ]:
        s_ok = [getter(r) for r in ok_rows]
        s_ab = [1 - getter(r) for r in ok_rows]                 # для abstain: чем ниже уверенность в инструменте, тем вероятнее abstain
        summary["by_signal"][sig] = {"auc_ok": auc(s_ok, labels_ok), "auc_expected_abstain": auc(s_ab, labels_abst)}
    summary["chance_ok"] = round(sum(labels_ok) / max(1, len(labels_ok)), 4)
    summary["chance_abstain"] = round(sum(labels_abst) / max(1, len(labels_abst)), 4)
    out = {"model_config": {k: v for k, v in cfg.items() if k != "sha256"}, "rows": rows_out, "summary": summary}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
