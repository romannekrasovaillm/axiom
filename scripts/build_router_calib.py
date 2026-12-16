#!/usr/bin/env python3
"""Собирает калибровочный срез роутера из dev-сплита archspine-sim/v1.1.

Калибровка (AD-5 / ADR-008) должна идти на отдельном срезе, не на carve-out
(тест D7) и не на train. Источник — `evals/archspine-sim/v1.1/tasks/dev.jsonl`,
только r2_call; исключаются промпты, нормализованно совпадающие с:
  * обучающими файлами SFT (sft_train_clean, aug1_clean, aug2_clean,
    abstain_train_clean, r4_extra_clean, r4_extra_clean_v1);
  * sft_carveout.jsonl и abstain_eval_ext.jsonl.
Выход: training/data/router_calib_v11dev.jsonl + manifest_router_calib.json.

  python3 scripts/build_router_calib.py
  python3 scripts/build_router_calib.py --split test   # независимый holdout для проверки калибровки
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "training" / "data"
OUT = D / "router_calib_v11dev.jsonl"
MAN = D / "manifest_router_calib.json"
OUT_TEST = D / "router_holdout_v1test.jsonl"
MAN_TEST = D / "manifest_router_holdout.json"
DEV_SOURCES = (
    ROOT / "evals" / "archspine-sim" / "v1.1" / "tasks" / "dev.jsonl",
    ROOT / "evals" / "archspine-sim" / "v1" / "tasks" / "dev.jsonl",
)
TEST_SOURCES = (
    ROOT / "evals" / "archspine-sim" / "v1.1" / "tasks" / "test.jsonl",
    ROOT / "evals" / "archspine-sim" / "v1" / "tasks" / "test.jsonl",
)

TRAIN_FILES = (
    "sft_train_clean.jsonl",
    "aug1_clean.jsonl",
    "aug2_clean.jsonl",
    "abstain_train_clean.jsonl",
    "r4_extra_clean.jsonl",
    "r4_extra_clean_v1.jsonl",
)
EVAL_FILES = ("sft_carveout.jsonl", "abstain_eval_ext.jsonl")


def norm(text: str) -> str:
    return " ".join(str(text or "").split())


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    a = ap.parse_args(argv)
    sources = DEV_SOURCES if a.split == "dev" else TEST_SOURCES
    out_path = OUT if a.split == "dev" else OUT_TEST
    man_path = MAN if a.split == "dev" else MAN_TEST
    version = "router-calib-v11dev-v1" if a.split == "dev" else "router-holdout-v1test-v1"
    extra_guard = "training/data/router_calib_v11dev.jsonl" if a.split == "test" else None
    blocked: set[str] = set()
    blocked_sources: dict[str, str] = {}
    names = list(TRAIN_FILES + EVAL_FILES)
    if extra_guard:
        names.append("router_calib_v11dev.jsonl")
    for name in names:
        path = D / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = norm(row.get("prompt", ""))
            if key:
                blocked.add(key)
                blocked_sources.setdefault(key, name)
    source_rows = []
    for src in sources:
        source_rows += [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    r2 = [r for r in source_rows if r.get("role") == "r2_call" and r.get("prompt")]
    kept, excluded_overlap, excluded_dup = [], 0, 0
    seen: set[str] = set()
    for row in r2:
        key = norm(row["prompt"])
        if key in blocked:
            excluded_overlap += 1
            continue
        if key in seen:
            excluded_dup += 1
            continue
        seen.add(key)
        kept.append(row)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    out_path.write_text(lines, encoding="utf-8")
    labels = Counter("abstain" if (r.get("expect") or {}).get("name") is None else "call" for r in kept)
    subtypes = Counter(r.get("subtype") or "none" for r in kept)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": "router-calibration-slice",
        "version": version,
        "split": a.split,
        "sources": [str(src.relative_to(ROOT)) for src in sources],
        "source_sha256": {str(src.relative_to(ROOT)): sha_file(src) for src in sources},
        "output": str(out_path.relative_to(ROOT)),
        "output_sha256": sha_file(out_path),
        "n": len(kept),
        "labels": dict(labels),
        "subtypes": dict(subtypes),
        "excluded": {"overlap_with_train_or_eval": excluded_overlap, "duplicate": excluded_dup},
        "excluded_sources": {
            name: sum(1 for key in blocked if blocked_sources.get(key) == name)
            for name in names
        },
        "rule": (
            ("r2_call из v1.1 dev + v1 dev; " if a.split == "dev" else "r2_call из v1.1 test + v1 test; ")
            + "исключены нормализованные совпадения промптов с train-файлами SFT, carve-out, abstain_eval_ext"
            + (" и calib-срезом" if a.split == "test" else "")
            + "; дубли внутри среза удалены"
        ),
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(kept), "labels": dict(labels), "subtypes": dict(subtypes),
                      "excluded_overlap": excluded_overlap, "excluded_dup": excluded_dup,
                      "sha256": manifest["output_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
