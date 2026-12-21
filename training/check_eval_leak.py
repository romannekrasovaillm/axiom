#!/usr/bin/env python3
"""Гейт утечки eval → претрейн (L4, docs/plans/IMPROVEMENT-STUDY-20261218.md).

Для каждого документа eval-среза считает долю k-грамм токенов (k=12), встречающихся
в любом из потоков претрейна (J, S, D, K, R), и выносит вердикт по срезу:

  PASS — среди документов среза нет ни одного с hit_frac > --leak-threshold
  FAIL — такие документы есть (код выхода 2), перечислены top-документы

Порог по умолчанию: leak-threshold = 0.20 (политика L4: «0 док. с > 20 % n-грамм в претрейне»).
Исключение среза из гейта (например, DNS = decide_next_step, см. L4) задаётся --exclude-roles:
исключённые документы всё равно измеряются и попадают в отчёт, но в вердикт не входят.

Порт сверки из training/results/deep1665/leak_carveout_detail.py (та же схема хеша:
полиномиальный хеш k-грамм по uint64 с переполнением). Никакого GPU; numpy + tokenizers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_EVAL = REPO / "training/data/sft_carveout.jsonl"
DEFAULT_TOKENS = Path("~/gb10-shared/datasets/axiom-pretrain-domain-48k/tokens").expanduser()
DEFAULT_TOKENIZER = Path("~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model").expanduser()
DEFAULT_OUT = REPO / "training/results/eval_leak_gate.json"

K = 12
P = np.uint64(1000003)
_CHUNK = 2_000_000


def weights(k: int = K) -> np.ndarray:
    """Веса полиномиального хеша k-грамм (mod 2**64)."""
    return np.array([pow(int(P), k - 1 - j, 1 << 64) for j in range(k)], dtype=np.uint64)


def rolling_hashes(arr: np.ndarray, w: np.ndarray, chunk: int = _CHUNK) -> np.ndarray:
    """uint64-хеш каждого окна длины k по 1-D массиву токенов."""
    k = len(w)
    n = int(len(arr)) - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    arr = np.asarray(arr, dtype=np.uint64)
    out = np.empty(n, dtype=np.uint64)
    sw = np.lib.stride_tricks.sliding_window_view(arr, k)
    for i in range(0, n, chunk):
        block = sw[i:i + chunk]
        out[i:i + block.shape[0]] = block @ w
    return out


def doc_text(row: dict) -> str:
    return (row.get("prompt") or "") + "\n" + (row.get("thought") or "") + "\n" + (row.get("target") or "")


def stream_hash_array(paths: list[Path], w: np.ndarray) -> np.ndarray:
    """Отсортированный массив хешей k-грамм потока из .bin-шардов (uint32)."""
    parts = []
    for f in paths:
        mm = np.memmap(f, dtype=np.uint32, mode="r")
        parts.append(rolling_hashes(np.asarray(mm).astype(np.uint64), w))
    if not parts:
        return np.empty(0, dtype=np.uint64)
    h = np.concatenate(parts) if len(parts) > 1 else parts[0]
    h.sort(kind="mergesort")
    return h


def count_hits(sorted_hashes: np.ndarray, doc_hashes: np.ndarray) -> int:
    """Сколько хешей документа встречается в отсортированном массиве потока."""
    if len(sorted_hashes) == 0 or len(doc_hashes) == 0:
        return 0
    idx = np.searchsorted(sorted_hashes, doc_hashes)
    idx = np.clip(idx, 0, len(sorted_hashes) - 1)
    return int((sorted_hashes[idx] == doc_hashes).sum())


def summarize(per_doc: list[dict], rows: list[dict], leak_threshold: float) -> dict:
    """Сводка по срезам: доля задетых документов (hit_frac > leak_threshold)."""
    by_role: dict[str, list[dict]] = {}
    for i, d in enumerate(per_doc):
        role = rows[i].get("role") or "unknown"
        by_role.setdefault(role, []).append(d)

    slices = {}
    for role, docs in sorted(by_role.items()):
        hit = [d["hit_frac"] for d in docs]
        slices[role] = {
            "n": len(docs),
            "n_with_hit": sum(1 for x in hit if x > 0),
            "n_leaked": sum(1 for x in hit if x > leak_threshold),
            "mean_hit_frac": round(float(np.mean(hit)), 4) if hit else None,
            "max_hit_frac": round(float(np.max(hit)), 4) if hit else None,
        }
    all_hit = [d["hit_frac"] for d in per_doc]
    return {
        "n_docs": len(per_doc),
        "leak_threshold": leak_threshold,
        "n_leaked": sum(1 for x in all_hit if x > leak_threshold),
        "mean_hit_frac": round(float(np.mean(all_hit)), 4) if all_hit else None,
        "max_hit_frac": round(float(np.max(all_hit)), 4) if all_hit else None,
        "slices": slices,
    }


def gate_verdict(summary: dict, exclude_roles: set[str]) -> tuple[bool, list[str]]:
    """Вердикт по срезу: не более 0 документов с hit_frac > leak_threshold вне exclude_roles."""
    failed = [r for r, s in summary["slices"].items() if r not in exclude_roles and s["n_leaked"] > 0]
    return (len(failed) == 0), failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Гейт утечки eval → претрейн (L4)")
    ap.add_argument("--eval-data", default=str(DEFAULT_EVAL))
    ap.add_argument("--tokens-dir", default=str(DEFAULT_TOKENS))
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--streams", default="J,S,D,K,R")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--leak-threshold", type=float, default=0.20,
                    help="доля k-грамм документа, выше которой документ считается задетым (0.20 по L4)")
    ap.add_argument("--exclude-roles", default="decide_next_step",
                    help="срезы вне гейта (L4: DNS-слайс carve-out; пусто — гейтить всё)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer

    rows = [json.loads(line) for line in open(a.eval_data, encoding="utf-8") if line.strip()]
    tok = Tokenizer.from_file(a.tokenizer)
    w = weights(a.k)

    doc_hashes = []
    for r in rows:
        ids = np.asarray(tok.encode(doc_text(r)).ids, dtype=np.uint64)
        doc_hashes.append(rolling_hashes(ids, w))

    per_doc = [{"i": i, "n_ngram": int(len(h)), "hit": 0, "hit_frac": 0.0}
               for i, h in enumerate(doc_hashes)]
    streams = [s.strip() for s in a.streams.split(",") if s.strip()]
    by_stream = {}
    tokens_dir = Path(a.tokens_dir)
    for s in streams:
        files = sorted((tokens_dir / s).glob(f"{s}-*.bin"))
        if not files:
            print(f"[warn] поток {s}: файлов нет в {tokens_dir / s} — пропущен", file=sys.stderr)
            continue
        sh = stream_hash_array(files, w)
        hits = 0
        for i, h in enumerate(doc_hashes):
            n = count_hits(sh, h)
            if n:
                per_doc[i]["hit"] += n
                hits += n
        by_stream[s] = {"files": len(files), "hashes": int(len(sh)), "doc_hit_ngrams": hits}
        del sh

    for d, h in zip(per_doc, doc_hashes):
        d["hit_frac"] = round(d["hit"] / max(len(h), 1), 4)

    summary = summarize(per_doc, rows, a.leak_threshold)
    exclude = {s.strip() for s in a.exclude_roles.split(",") if s.strip()}
    ok, failed = gate_verdict(summary, exclude)
    top = sorted(per_doc, key=lambda d: -d["hit_frac"])[:20]
    top = [{"i": d["i"], "role": rows[d["i"]].get("role"), "id": rows[d["i"]].get("id"),
            "hit_frac": d["hit_frac"]} for d in top]

    report = {
        "gate": "eval_leak/L4",
        "eval_data": a.eval_data,
        "k": a.k,
        "streams": streams,
        "by_stream": by_stream,
        "excluded_roles": sorted(exclude),
        "summary": summary,
        "top_docs": top,
        "passed": bool(ok),
        "failed_roles": failed,
        "how": "python3 training/check_eval_leak.py",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"гейт утечки: passed={int(ok)} · задетых док (> {a.leak_threshold}) {summary['n_leaked']} из {summary['n_docs']}"
          f" · failed_roles={failed or 'нет'} → {out}", flush=True)
    for role, s in summary["slices"].items():
        print(f"  {role:18s} n={s['n']:3d} leaked={s['n_leaked']:3d} mean={s['mean_hit_frac']} max={s['max_hit_frac']}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
