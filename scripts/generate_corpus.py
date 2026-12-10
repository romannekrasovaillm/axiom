#!/usr/bin/env python3
"""Синтетический корпус вне git + манифест с sha256 (AD-7, data/README.md).

Данные пишутся в /tmp (вне репозитория); в git попадает только data/manifests/*.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "data" / "src"))

from data.synthetic import generate_corpus  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="/tmp/jev-slm-corpus")
    parser.add_argument("--manifest", default="data/manifests/skeleton-corpus.yaml")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--docs", type=int, default=240)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args(argv)

    paths = generate_corpus(args.out_dir, seed=args.seed, n_docs=args.docs, shards=args.shards)
    shards = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        shards.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "tokens_estimate": len(text) // 4,
            }
        )
    manifest = {
        "corpus_id": "skeleton-corpus",
        "version": 1,
        "created": "2026-12-10",
        "provenance": {
            "source": "deterministic synthetic generator scripts/generate_corpus.py",
            "license": "synthetic text generated in-repo; no third-party content",
            "snapshot_date": "2026-12-10",
        },
        "redaction": {
            "secrets": True,
            "personal_data": True,
            "policy": "docs/spec/component-model.md#4",
        },
        "dedup": {"method": "normalized_sha256", "doc_overlap_train_val": 0},
        "shards": shards,
        "splits": {"train": list(range(len(shards))), "val": []},
    }
    out = Path(args.manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"corpus: {len(shards)} shards, {sum(s['bytes'] for s in shards)} bytes -> {args.out_dir}")
    print(f"manifest: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
