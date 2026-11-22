"""ЛИНЗА B: замер токенного налога и мёртвых строк embedding на реальном корпусе.

Метод: канонический BPE v2 (160K, пин net/config.json 16e4a532) обрезается по
списку мерджей до vocab 64k/48k/32k/16k.  BPE жаден и порядок мерджей
детерминирован корпусом обучения, поэтому «первые N мерджей» == токенизатор,
обученный на том же корпусе с vocab 260+N (prefix-свойство BPE).  Текст не
переобучается — сравниваются длины на ОДНОМ И ТОМ ЖЕ тексте.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import zstandard as zstd
from tokenizers import Tokenizer

L3 = Path("/home/roman/gb10-shared/datasets/axiom-pretrain-l3")
MODEL = L3 / "tokenizer-v2" / "tokenizer.model"


def read_jsonl_zst(path: Path, limit_bytes: int, keys=("text", "content")):
    out, got = [], 0
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh, dctx.stream_reader(fh) as rd:
        buf = b""
        while got < limit_bytes:
            chunk = rd.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(b"\n")
            buf = parts.pop()
            for line in parts:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                for k in keys:
                    if isinstance(rec.get(k), str):
                        out.append(rec[k])
                        got += len(rec[k])
                        break
                if got >= limit_bytes:
                    break
    return out


def build(tok_json: dict, vocab_size: int) -> Tokenizer:
    m = dict(tok_json["model"])
    n_merges = vocab_size - 260
    vocab = {t: i for t, i in m["vocab"].items() if i < vocab_size}
    model = {k: v for k, v in m.items() if k not in ("vocab", "merges")}
    model["vocab"] = vocab
    model["merges"] = [" ".join(x) if isinstance(x, list) else x for x in m["merges"][:n_merges]]
    doc = dict(tok_json)
    doc["model"] = model
    return Tokenizer.from_str(json.dumps(doc))


def measure(tok: Tokenizer, texts, keep_hist=False):
    n_tok = n_bytes = n_chars = 0
    hist = Counter()
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False).ids
        n_tok += len(ids)
        n_bytes += len(t.encode("utf-8"))
        n_chars += len(t)
        if keep_hist:
            hist.update(ids)
    r = {"tokens": n_tok, "bytes": n_bytes, "chars": n_chars,
         "bytes_per_token": round(n_bytes / max(1, n_tok), 4),
         "tokens_per_byte": round(n_tok / max(1, n_bytes), 5),
         "chars_per_token": round(n_chars / max(1, n_tok), 4)}
    if keep_hist:
        r["hist"] = hist
    return r


def main():
    tok_json = json.loads(MODEL.read_text())
    t0 = time.time()
    slices = {
        "W_web_en": read_jsonl_zst(L3 / "W" / "W-00000.jsonl.zst", 8 << 20),
        "C_code": read_jsonl_zst(L3 / "C" / "C-00000.jsonl.zst", 4 << 20),
    }
    ru_path = Path("/home/roman/corpus-v13/cpt_corpus_v13.txt")
    ru = ru_path.read_text(encoding="utf-8", errors="replace")[:12 << 20]
    slices["R_domain_ru"] = [p for p in ru.split("\n\n") if p.strip()][:4000]
    print(f"[sample] {time.time()-t0:.1f}s " + ", ".join(f"{k}={len(v)}docs" for k, v in slices.items()), flush=True)

    report = {"source": {"tokenizer": str(MODEL), "ru_corpus": str(ru_path)}, "by_slice": {}}
    for vocab_size in (160000, 64000, 48000, 32000, 16000):
        tok = build(tok_json, vocab_size)
        row = {}
        for name, texts in slices.items():
            row[name] = measure(tok, texts, keep_hist=(vocab_size == 160000))
        agg_tok = sum(v["tokens"] for v in row.values())
        agg_bytes = sum(v["bytes"] for v in row.values())
        report["by_slice"][str(vocab_size)] = {
            "slices": {k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in row.items()},
            "aggregate": {"tokens": agg_tok, "bytes": agg_bytes,
                          "tokens_per_byte": round(agg_tok / agg_bytes, 5),
                          "bytes_per_token": round(agg_bytes / agg_tok, 4)},
        }
        print(f"[vocab {vocab_size:>6}] tokens/byte={agg_tok/agg_bytes:.4f} "
              f"bytes/token={agg_bytes/agg_tok:.3f} tokens={agg_tok}", flush=True)

    hist = Counter()
    for v in report["by_slice"]["160000"]["slices"].values():
        pass
    # histogram collected separately (keep_hist on 160k run)
    tok160 = build(tok_json, 160000)
    hist = Counter()
    for texts in slices.values():
        h = measure(tok160, texts, keep_hist=True)["hist"]
        hist.update(h)
    total = sum(hist.values())
    used = len(hist)
    cum, marks = 0, {}
    for rank, (_tid, c) in enumerate(hist.most_common(), 1):
        cum += c
        for frac in (0.5, 0.9, 0.99, 0.999):
            if frac not in marks and cum / total >= frac:
                marks[frac] = rank
    report["histogram_160k"] = {
        "tokens_measured": total, "distinct_ids_used": used,
        "vocab_size": 160000, "never_used_ids": 160000 - used,
        "never_used_share": round((160000 - used) / 160000, 4),
        "ranks_for_coverage": {str(k): v for k, v in marks.items()},
        "singleton_ids": sum(1 for c in hist.values() if c == 1),
        "ids_under_10_occurrences": sum(1 for c in hist.values() if c < 10),
        "special_and_byte_ids_observed": sum(1 for i in hist if i < 260),
    }
    out = Path(__file__).with_name("B-measure.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report["histogram_160k"], ensure_ascii=False, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
