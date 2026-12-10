"""Потоковая загрузка корпуса: тот же поток токенов, но без чтения корпуса в память.

Проверяем ровно то, что было дефектом E1-2 (research/jev-jax/ABLATIONS.md):
`prepare_data` читал все шарды целиком и склеивал корпус в одну строку. Здесь
фиксируется инвариант совместимости — кусочное кодирование даёт тот же id-поток,
что и кодирование всего текста сразу, плюс работают потолок data.max_tokens и упаковка.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from slm.train import _encode_corpus, _iter_shard_chunks, _load_corpus_shards, _pack
from slm.tokenizer import load_tokenizer, train_bpe


def _make_corpus(tmp_path: Path, texts: list[str]) -> tuple[Path, list[dict]]:
    shard = tmp_path / "shard-0000.jsonl"
    with shard.open("w", encoding="utf-8") as fh:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")
    shard_sha = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest = {
        "corpus_id": "test-corpus",
        "version": 1,
        "created": "2026-12-10",
        "provenance": {"source": "unit test", "license": "synthetic"},
        "redaction": {"secrets": True, "personal_data": True, "policy": "test"},
        "dedup": {"method": "normalized_sha256", "doc_overlap_train_val": 0},
        "shards": [
            {
                "path": str(shard),
                "sha256": shard_sha,
                "bytes": shard.stat().st_size,
                "tokens_estimate": 0,
            }
        ],
        "splits": {"train": [0], "val": []},
    }
    manifest_path = tmp_path / "corpus.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
    return manifest_path, manifest["shards"]


def _tokenizer(tmp_path: Path, corpus_path: Path):
    tok_path = tmp_path / "tokenizer" / "tokenizer.json"
    train_bpe([corpus_path], 300, tok_path, max_chars=100_000)
    return load_tokenizer(tok_path)


def test_streaming_gives_same_token_stream_as_whole_text(tmp_path: Path) -> None:
    texts = [
        "первая запись корпуса с одинаково устроенным текстом",
        "вторая запись: другой порядок слов и цифры 12345",
        "третья запись замыкает маленький корпус",
    ]
    manifest_path, shards = _make_corpus(tmp_path, texts)
    checked, _manifest = _load_corpus_shards(manifest_path)
    tokenizer = _tokenizer(tmp_path, Path(shards[0]["path"]))

    ids, truncated = _encode_corpus(tokenizer, checked, max_tokens=0)
    whole = np.asarray(tokenizer.encode("\n".join(texts)).ids, dtype=np.int32)

    assert truncated is False
    assert ids.tolist() == whole.tolist()


def test_chunks_are_bounded(tmp_path: Path) -> None:
    text = "повторяющийся текст для проверки границ куска " * 500
    manifest_path, _shards = _make_corpus(tmp_path, [text])
    checked, _manifest = _load_corpus_shards(manifest_path)

    chunks = list(_iter_shard_chunks(Path(checked[0]["path"]), chunk_chars=1000))
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert "".join(chunks) == text


def test_max_tokens_is_a_hard_cap(tmp_path: Path) -> None:
    texts = [" ".join(f"слово{i}" for i in range(50)) for _ in range(10)]
    manifest_path, shards = _make_corpus(tmp_path, texts)
    checked, _manifest = _load_corpus_shards(manifest_path)
    tokenizer = _tokenizer(tmp_path, Path(shards[0]["path"]))

    full, _ = _encode_corpus(tokenizer, checked, max_tokens=0)
    capped, truncated = _encode_corpus(tokenizer, checked, max_tokens=len(full) // 2)

    assert truncated is True
    assert capped.size == len(full) // 2
    assert capped.tolist() == full[: capped.size].tolist()


def test_pack_returns_long_tensor_of_whole_examples() -> None:
    ids = np.arange(100, dtype=np.int32)
    packed = _pack(ids, 32)
    assert packed.dtype == torch.long
    assert packed.shape == (3, 32)
    assert packed[0, 0].item() == 0 and packed[-1, -1].item() == 95
