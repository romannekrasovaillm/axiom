#!/usr/bin/env python3
"""Сборка decision-датасета: синтетические примеры → валидация/редакция/сплиты → манифест.

Токенизатор берётся из артефакта train-конфига; если его нет — обучается на корпусе
с бюджетом tokenizer_train_tokens из конфига (AD-8).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "data" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))

from data.builder import BuildConfig, build_decision_dataset  # noqa: E402
from data.synthetic import generate_decision_examples, global_label_map  # noqa: E402
from slm.config import load_model_config, load_train_config, read_yaml, sha256_file  # noqa: E402
from slm.tokenizer import load_tokenizer, train_bpe  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-config", default="configs/train/skeleton-pretrain.yaml")
    parser.add_argument("--out-dir", default="/tmp/jev-slm-decision")
    parser.add_argument("--manifest", default="data/manifests/dec-skeleton.yaml")
    parser.add_argument("--report", default="data/manifests/dec-skeleton-report.json")
    parser.add_argument("--n-families", type=int, default=48)
    parser.add_argument("--examples-per-family", type=int, default=8)
    args = parser.parse_args(argv)

    train_cfg = load_train_config(args.train_config)
    model_spec = load_model_config(train_cfg.model_config_path)
    out_dir = Path(train_cfg.value("checkpoint", "out_dir"))
    tokenizer_path = out_dir / "tokenizer" / "tokenizer.json"
    data_cfg = train_cfg.section("data")
    manifest = read_yaml(data_cfg["manifest"])
    shard_paths = [s["path"] for s in manifest["shards"]]
    if not tokenizer_path.is_file():
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        train_bpe(
            shard_paths,
            model_spec.vocab_size,
            tokenizer_path,
            max_chars=int(data_cfg["tokenizer_train_tokens"]),
        )
    tokenizer = load_tokenizer(tokenizer_path)

    raw = generate_decision_examples(
        seed=train_cfg.seed,
        n_families=args.n_families,
        examples_per_family=args.examples_per_family,
    )
    label_map = {
        "version": "d1-12-labels-v1",
        "tokens": global_label_map(),
        "canonical_form": "bare",
    }
    result = build_decision_dataset(
        raw,
        tokenizer=tokenizer,
        config=BuildConfig(
            out_dir=args.out_dir,
            label_map=label_map,
            canonical_form="bare",
            source="synthetic",
            manifest_id="dec-skeleton-v1",
        ),
    )
    committed = {
        "manifest_id": result.manifest["manifest_id"],
        "version": result.manifest["version"],
        "created": result.manifest["created"],
        "example_schema": result.manifest["example_schema"],
        "source": result.manifest["source"],
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": sha256_file(tokenizer_path),
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "label_map": result.manifest["label_map"],
        "redaction": result.manifest["redaction"],
        "dedup": result.manifest["dedup"],
        "splits": result.manifest["splits"],
        "shards": result.manifest["shards"],
        "rejected_examples": result.manifest["rejected_examples"],
        "rejected_by_reason": result.manifest["rejected_by_reason"],
        "shard_dir": str(args.out_dir),
    }
    out = Path(args.manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(committed, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report = {
        "rejected_examples": result.manifest["rejected_examples"],
        "rejected_by_reason": result.manifest["rejected_by_reason"],
        "counts_by_split": result.counts_by_split,
        "families_per_split": {
            split: sum(1 for s in result.split_of_family.values() if s == split)
            for split in ("train", "calib", "test")
        },
        "label_map_id": label_map["version"],
        "canonical_form": "bare",
        "status": "ok" if result.manifest["rejected_examples"] == 0 else "rejected",
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"manifest: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
