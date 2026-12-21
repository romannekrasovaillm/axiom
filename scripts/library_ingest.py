#!/usr/bin/env python3
"""Вливание знаний из новых PDF библиотеки (recipes_taxonomy) в проект jev-slm.

Этапы:
  scan    — PDF новее --since (по умолчанию 2026-12-11), кроме archive/;
  extract — pdftotext первых 2 страниц (заголовок/аннотация/введение) в кеш /tmp/library_ingest/<sha1>.p2.txt;
  score   — релевантность проекту по группам ключевых слов (SFT/забывание, MoE/роутинг, tool-use/abstain,
            оценка/калибровка/утечка, системы/ядра/GB10, midtraining/микс данных, инференс/MTP/квантование,
            малые модели/дистилляция, RL/DPO для роутера);
  select  — топ-N общего + топ-M на группу; extract -l 6 страниц для выбранных;
  emit    — JSON-индекс + Markdown-скелет (заголовок, таксономия, аннотация-выжимка, счёт групп).

  python3 scripts/library_ingest.py --since 2026-12-11 --top 48 --per-group 10 \
      --out-json docs/plans/library_ingest_20261219.json --out-md docs/plans/library_ingest_20261219.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path("/media/roman/Data/recipes_taxonomy")
CACHE = Path("/tmp/library_ingest")

GROUPS = {
    "sft_forgetting": r"supervised fine-?tun|\bSFT\b|fine-?tuning|catastrophic forgetting|replay|rehearsal|continual|lora|instruction tun|label smooth|loss mask|learning rate|hyper-?parameter",
    "moe_routing": r"\bMoE\b|mixture[- ]of[- ]experts|expert(s)?\b.*(rout|balanc|load)|router|top-?k|routing|aux(iliary)?-?loss|expert.*bias|dead expert",
    "tool_use_router": r"tool[- ]use|function call|tool call|tool selection|tool router|routing.*(query|request|model)|abstain|refus|escalat|uncertainty|know when|selective prediction|deferral",
    "eval_calibration": r"calibrat|expected calibration|\bECE\b|benchmark|evaluation harness|contaminat|data leak|decontaminat|held-?out|LLM[- ]as[- ]a?[- ]judge|statistical(ly)? significan|confidence interval|seed variance|temperature scaling",
    "systems_kernels": r"\bGPU\b|kernel|throughput|\bMFU\b|FLOPS|Blackwell|B200|GB10|Grace|Hopper|FP8|bf16|matmul|attention.*(flash|kernel)|XLA|JAX|torch\.compile|CUDA|remat|activation checkpoint|memory bandwidth|thermal|power",
    "midtraining_data": r"mid-?training|midtrain|continued pre-?train|\bCPT\b|data mix(ing|ture)?|curriculum|anneal|decay|warmup|WSD|cosine|epochs|token budget|data quality|dedup|pre-?training",
    "inference_mtp": r"multi-?token prediction|\bMTP\b|speculative decod|kv[- ]cache|quantiz|\bINT4\b|\bINT8\b|distill|pruning|early exit|cascad",
    "small_models": r"small language model|\bSLM\b|\d{2,4}M (param|model)|sub-?billion|under 1B|compact model|on-?device|edge|nano|DistilBERT|tiny",
    "rl_dpo_router": r"\bDPO\b|\bGRPO\b|\bPPO\b|\bRLVR\b|preference optimi|reward model|self-?play|\bRLHF\b|policy optimi|verifier",
}
ARXIV = re.compile(r"arXiv:(\d{4}\.\d{4,5})(v\d+)?", re.I)
ARXIV2 = re.compile(r"\b(\d{4}\.\d{5})\b")


def scan(since: str) -> list[Path]:
    out = []
    for p in ROOT.rglob("*.pdf"):
        if "archive" in p.parts:
            continue
        if datetime.fromtimestamp(p.stat().st_mtime) >= datetime.fromisoformat(since):
            out.append(p)
    return out


def extract(args) -> tuple[str, str, int]:
    p, pages = args
    key = hashlib.sha1(str(p).encode()).hexdigest()[:16]
    dst = CACHE / f"{key}.p{pages}.txt"
    if dst.exists() and dst.stat().st_size > 0:
        return key, dst.read_text(errors="ignore"), pages
    try:
        subprocess.run(["pdftotext", "-l", str(pages), "-layout", str(p), str(dst)], check=True, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        txt = dst.read_text(errors="ignore") if dst.exists() else ""
    except Exception:
        txt = ""
    return key, txt, pages


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-11")
    ap.add_argument("--top", type=int, default=48)
    ap.add_argument("--per-group", type=int, default=10)
    ap.add_argument("--out-json", default="docs/plans/library_ingest_20261219.json")
    ap.add_argument("--out-md", default="docs/plans/library_ingest_20261219.md")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    pdfs = scan(a.since)
    print(f"scan: {len(pdfs)} PDF новее {a.since}", flush=True)
    recs = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (key, txt, _) in enumerate(ex.map(extract, [(p, 2) for p in pdfs], chunksize=16)):
            recs[key] = txt
            if (i + 1) % 200 == 0:
                print(f"  extract p2: {i+1}/{len(pdfs)}", flush=True)
    items = []
    for p in pdfs:
        key = hashlib.sha1(str(p).encode()).hexdigest()[:16]
        txt = recs.get(key, "")
        head = re.sub(r"\s+", " ", txt[:6000])
        rel = p.relative_to(ROOT)
        tax = "/".join(rel.parts[:2])
        m = ARXIV.search(txt[:3000]) or ARXIV2.search(txt[:600])
        scores = {g: len(re.findall(rx, head, flags=re.I)) for g, rx in GROUPS.items()}
        items.append({"sha": key, "path": str(p), "taxonomy": tax, "size": p.stat().st_size,
                      "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d"),
                      "arxiv": (m.group(1) if m else None), "chars2": len(txt), "scores": scores,
                      "score": sum(scores.values()), "head": head[:1800]})
    items.sort(key=lambda x: (-x["score"], -x["chars2"]))
    chosen: dict[str, dict] = {}
    for it in items[:a.top]:
        chosen[it["sha"]] = it
    for g in GROUPS:
        for it in sorted(items, key=lambda x: -x["scores"][g])[:a.per_group]:
            if it["scores"][g] > 0:
                chosen.setdefault(it["sha"], it)
    sel = list(chosen.values())
    print(f"select: {len(sel)} PDF для чтения (top {a.top} + {a.per_group}/группа)", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for key, txt, _ in ex.map(extract, [(Path(it["path"]), 6) for it in sel], chunksize=4):
            chosen[key]["text6"] = txt[:14000]
    out = {"since": a.since, "n_scanned": len(items), "n_selected": len(sel), "groups": list(GROUPS),
           "by_taxonomy": {}, "items": sel, "all_scores": [{k: v for k, v in it.items() if k != "head"} for it in items]}
    for it in items:
        out["by_taxonomy"][it["taxonomy"]] = out["by_taxonomy"].get(it["taxonomy"], 0) + 1
    Path(a.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Библиотека recipes_taxonomy: новые PDF с {a.since} — {len(items)} просканировано, {len(sel)} отобрано для чтения", "",
             "| # | таксономия | arXiv | счёт | группы | файл |", "|---|---|---|---|---|---|"]
    for i, it in enumerate(sel, 1):
        gs = ",".join(f"{g}:{it['scores'][g]}" for g in GROUPS if it["scores"][g])
        lines.append(f"| {i} | {it['taxonomy']} | {it['arxiv'] or ''} | {it['score']} | {gs} | {Path(it['path']).name[:80]} |")
    lines += ["", "## Аннотации (первые ~1200 символов)", ""]
    for i, it in enumerate(sel, 1):
        gstr = ", ".join(f"{g}={it['scores'][g]}" for g in GROUPS if it["scores"][g])
        lines += [f"### {i}. {Path(it['path']).stem[:110]}", f"`{it['taxonomy']}` · arXiv {it['arxiv'] or '—'} · счёт {it['score']} ({gstr})", "", it["head"][:1200], ""]
    Path(a.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {a.out_json}, {a.out_md}; by_taxonomy: {json.dumps(out['by_taxonomy'], ensure_ascii=False)[:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
