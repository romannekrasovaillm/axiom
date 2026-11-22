#!/usr/bin/env python3
"""S0b — документная частота (DF) eval-12-граммов по пулу concepts.

Зачем: eval-документы старого набора несут шаблонные разделы («## Уровень
β — концепция имеет эмпирическое подтверждение…»), которые встречаются в
десятках тысяч карточек. Совпадение по такому окну — не признак утечки
содержания, а шаблон. DF отделяет шаблонные окна от содержательных:
пурж идёт только по окнам с DF ≤ --thresh (ADR-069 п.1, AS-4).

Выход: gram-df.json ({gram: df} только для окон с df ≤ thresh + сводка),
       df-histogram.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from s0b_purge import (build_grams, load_eval, load_extra_eval,  # noqa: E402
                       normalize, parse_front)

NGRAM = 12
_GIDX: dict[tuple[str, ...], int] = {}
_PREF: set[tuple[str, str]] = set()


def _init_pref(pref: set[tuple[str, str]], gidx: dict[tuple[str, ...], int]) -> None:
    _PREF.update(pref)
    _GIDX.update(gidx)


def scan_df(path: str) -> list[int]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    _, body = parse_front(text)
    words = normalize(body).split()
    n = NGRAM
    hits: set[int] = set()
    if len(words) >= n:
        for k in range(len(words) - n + 1):
            if (words[k], words[k + 1]) in _PREF:
                idx = _GIDX.get(tuple(words[k : k + n]))
                if idx is not None:
                    hits.add(idx)
    return sorted(hits)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", default=os.path.expanduser("~/library/concepts"))
    ap.add_argument("--holdout", default=os.path.expanduser("~/gb10-shared/datasets/eval_holdout.jsonl"))
    ap.add_argument("--domain-eval", default=os.path.expanduser("~/gb10-shared/datasets/domain_eval_v3.txt"))
    ap.add_argument("--workdir", default="/home/roman/axiom/.scratch/pipeline-v6")
    ap.add_argument("--thresh", type=int, default=10)
    ap.add_argument("--extra-eval", action="append", default=[],
                    help="jsonl id/text: дополнительный eval-текст (кандидаты eval-v4)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    work = Path(args.workdir)
    eval_docs = load_eval(Path(args.holdout), Path(args.domain_eval))
    for extra in args.extra_eval:
        eval_docs.extend(load_extra_eval(extra))
    g2id, pref = build_grams(eval_docs)
    grams = sorted(g2id)
    gidx = {g: i for i, g in enumerate(grams)}
    print(f"[df] eval docs={len(eval_docs)} grams={len(grams)}", flush=True)
    files = sorted(str(p) for p in Path(args.concepts).rglob("*.md"))
    df = [0] * len(grams)
    done = 0
    ctx = get_context("fork")
    with ctx.Pool(args.workers, initializer=_init_pref, initargs=(pref, gidx)) as pool:
        for hits in pool.imap_unordered(scan_df, files, chunksize=200):
            done += 1
            for i in hits:
                df[i] += 1
            if done % 100000 == 0:
                print(f"[df] {done}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    hist = Counter()
    for v in df:
        if v == 0:
            hist["0"] += 1
        elif v <= 5:
            hist["1-5"] += 1
        elif v <= 50:
            hist["6-50"] += 1
        elif v <= args.thresh:
            hist[f"51-{args.thresh}"] += 1
        elif v <= 1000:
            hist["thresh-1000"] += 1
        else:
            hist[">1000"] += 1
    specific = {g: df[i] for g, i in gidx.items() if df[i] <= args.thresh}
    boiler = sorted(
        ((df[i], g) for g, i in gidx.items() if df[i] > args.thresh), reverse=True
    )
    (work / "gram-df.json").write_text(json.dumps({
        "thresh": args.thresh, "ngram": NGRAM, "grams_total": len(grams),
        "specific_count": len(specific), "boilerplate_count": len(boiler),
        "specific": {" ".join(g): d for g, d in specific.items()},
        "boilerplate_top": [{"df": d, "gram": " ".join(g)} for d, g in boiler[:40]],
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("[df] histogram", dict(hist), "specific", len(specific), "boiler", len(boiler), flush=True)
    print(f"[df] done {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
