#!/usr/bin/env python3
"""Точный подсчёт токенов корпуса по манифесту (BPE, потоково).

Зачем: `tokens_estimate` в data/manifests/* считается от размера файла и завышает
реальный объём в 2,6 раза (e1-corpus: 100,45M в манифесте против 38,25M после BPE).
Бюджет точки E1 планируется по этому числу, поэтому нужен измеримый источник истины.

Пример:
    python3 scripts/corpus_tokens.py --manifest data/manifests/e1-corpus.yaml \
        --tokenizer artifacts/skeleton-32m/tokenizer/tokenizer.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))

from slm.config import sha256_file  # noqa: E402
from slm.tokenizer import load_tokenizer  # noqa: E402
from slm.train import _iter_shard_chunks, _load_corpus_shards  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args(argv)

    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    checked, manifest = _load_corpus_shards(manifest_path)
    tokenizer = load_tokenizer(args.tokenizer)

    chars = 0
    tokens = 0
    for shard in checked:
        for chunk in _iter_shard_chunks(Path(shard["path"])):
            chars += len(chunk)
            tokens += len(tokenizer.encode(chunk).ids)

    declared = sum(int(s.get("tokens_estimate") or 0) for s in manifest.get("shards", []))
    result = {
        "report": "corpus-tokens",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "shards": len(checked),
        "bytes": sum(int(s["bytes"]) for s in checked),
        "chars": chars,
        "tokens": tokens,
        "tokens_per_char": round(tokens / chars, 6) if chars else None,
        "tokens_estimate_in_manifest": declared,
        "estimate_overstatement_pct": round(100.0 * (declared - tokens) / tokens, 1) if tokens else None,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
