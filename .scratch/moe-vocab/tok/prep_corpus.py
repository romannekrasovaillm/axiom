"""Линза F: детерминированная подготовка train/holdout для замера «сколько нужно словаря».

Источники — РЕАЛЬНЫЕ, без подмены:
  RU  : /home/roman/gb10-shared/datasets/cpt_corpus_v10.1.txt  (299 141 131 Б, корпус ADR-042)
  EN  : axiom-pretrain-l3/W/W-0000{0,1}.jsonl.zst   (поток W претрейн-корпуса)
  CODE: axiom-pretrain-l3/C/C-0000{0,1}.jsonl.zst   (поток C, код)

Разбиение train/holdout — по sha256 документа (bucket 0..99), наборы bucket'ов
не пересекаются, поэтому утечки из train в holdout нет по построению.
Для EN/C holdout берётся из ДРУГОГО шарда (W-00003/C-00001), не из обучающего окна.

Выход: /tmp/f-bpe-corpus/{train,holdout}-{ru,en,code}.jsonl  (один документ = строка)
        /home/roman/axiom/.scratch/moe-vocab/tok/corpus-manifest.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/roman/axiom/tools")
import bpe_train  # noqa: E402

OUT = Path("/tmp/f-bpe-corpus")
ART = Path("/home/roman/axiom/.scratch/moe-vocab/tok")
RU_FILE = Path("/home/roman/gb10-shared/datasets/cpt_corpus_v10.1.txt")
SHARD_ROOT = "/home/roman/gb10-shared/datasets/axiom-pretrain-l3"

RU_TRAIN_BUCKETS = range(10, 30)   # 20% корпуса ≈ 42 МБ символов
RU_HOLD_BUCKETS = range(0, 2)      # 2%  корпуса ≈ 4.2 МБ
EN_TRAIN_CHARS = 360_000_000       # из W-00000
EN_HOLD_CHARS = 12_000_000         # из W-00003
CODE_TRAIN_CHARS = 64_000_000      # из C-00000


def bucket(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 100


def ru_docs() -> list[str]:
    text = RU_FILE.read_text(encoding="utf-8", errors="replace")
    return [b.strip("\n") for b in text.split("\n\n") if b.strip("\n")]


def shard_texts(name: str):
    path = Path(SHARD_ROOT) / name
    stream = name[0]
    shards = bpe_train.load_corpus_shards(SHARD_ROOT, [stream])
    shard = next(s for s in shards if s.path.name == path.name)
    for text in bpe_train.iter_shard_texts(shard):
        if text:
            yield text


def take_shard(name: str, budget_chars: int) -> list[str]:
    out: list[str] = []
    total = 0
    for text in shard_texts(name):
        out.append(text)
        total += len(text)
        if total >= budget_chars:
            break
    return out


def dump(path: Path, docs: list[str]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    chars = 0
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            line = json.dumps({"text": doc}, ensure_ascii=False)
            fh.write(line + "\n")
            h.update(line.encode())
            chars += len(doc)
    return {"file": path.name, "docs": len(docs), "chars": chars,
            "approx_bytes": chars, "sha256": h.hexdigest()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"ru_source": {"path": str(RU_FILE), "bytes": RU_FILE.stat().st_size},
                      "shard_root": SHARD_ROOT,
                      "split_rule": "RU: sha256(doc)%%100 in train/[-]holdout buckets; "
                                    "EN/CODE: holdout из другого шарда",
                      "ru_train_buckets": list(RU_TRAIN_BUCKETS),
                      "ru_holdout_buckets": list(RU_HOLD_BUCKETS)}
    docs = ru_docs()
    tr = [d for d in docs if bucket(d) in RU_TRAIN_BUCKETS]
    ho = [d for d in docs if bucket(d) in RU_HOLD_BUCKETS]
    manifest["ru_all_docs"] = len(docs)
    manifest["train-ru"] = dump(OUT / "train-ru.jsonl", tr)
    manifest["holdout-ru"] = dump(OUT / "holdout-ru.jsonl", ho)
    print("RU", manifest["train-ru"], manifest["holdout-ru"], flush=True)
    manifest["train-en"] = dump(OUT / "train-en.jsonl", take_shard("W/W-00000.jsonl.zst", EN_TRAIN_CHARS))
    manifest["holdout-en"] = dump(OUT / "holdout-en.jsonl", take_shard("W/W-00003.jsonl.zst", EN_HOLD_CHARS))
    print("EN", manifest["train-en"], manifest["holdout-en"], flush=True)
    manifest["train-code"] = dump(OUT / "train-code.jsonl", take_shard("C/C-00000.jsonl.zst", CODE_TRAIN_CHARS))
    print("CODE", manifest["train-code"], flush=True)
    (ART / "corpus-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
