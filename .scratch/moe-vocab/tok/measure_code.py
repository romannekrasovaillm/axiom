"""Линза F: замер на кодовой части микса (поток C = 15% бюджета претрейна).

Holdout — C-00001 (обучающая выборка бралась из C-00000), 8 МБ текста.
Меряются: обученные 32k/48k/64k/96k/160k + канон v2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/roman/axiom/tools")
sys.path.insert(0, str(Path(__file__).parent))
import bpe_train  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from measure_tok import ART, CANON_V2, MODELS, VOCABS, load_canon, measure  # noqa: E402

SHARD_ROOT = "/home/roman/gb10-shared/datasets/axiom-pretrain-l3"
CODE_HOLD_CHARS = 8_000_000


def code_holdout() -> list[str]:
    shards = bpe_train.load_corpus_shards(SHARD_ROOT, ["C"])
    shard = next(s for s in shards if s.path.name == "C-00001.jsonl.zst")
    docs: list[str] = []
    total = 0
    for text in bpe_train.iter_shard_texts(shard):
        if not text:
            continue
        docs.append(text)
        total += len(text)
        if total >= CODE_HOLD_CHARS:
            break
    return docs


def main() -> int:
    docs = code_holdout()
    print(f"[F-code] holdout {len(docs)} док, {sum(map(len, docs))/1e6:.1f}M симв", flush=True)
    rows = {}
    for vocab in VOCABS:
        tok = Tokenizer.from_file(str(MODELS / f"bpe-{vocab}.json"))
        res = measure(tok, docs)
        rows[f"trained-{vocab}"] = {k: v for k, v in res.items() if not k.startswith("_")}
        print(f"[F-code] trained-{vocab}: {res['bytes_per_token']:.3f} Б/ток "
              f"({res['tokens_per_kb']:.0f} т/КБ, {res['chars_per_token']:.2f} симв/ток)", flush=True)
    tok, how = load_canon(CANON_V2)
    res = measure(tok, docs)
    rows["canon-v2-160k"] = {k: v for k, v in res.items() if not k.startswith("_")}
    rows["canon-v2-160k"]["load"] = how
    print(f"[F-code] canon-v2-160k: {res['bytes_per_token']:.3f} Б/ток "
          f"({res['tokens_per_kb']:.0f} т/КБ, {res['chars_per_token']:.2f} симв/ток)", flush=True)
    (ART / "tok-code-metrics.json").write_text(json.dumps(
        {"holdout": {"source": "C/C-00001.jsonl.zst", "docs": len(docs),
                     "chars": sum(map(len, docs))}, "results": rows},
        ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
