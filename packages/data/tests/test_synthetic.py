"""CORP-1: бюджет корпуса считается фактическим BPE, а не символами."""
from __future__ import annotations

import json
from pathlib import Path

from data.synthetic import (
    corpus_text,
    count_tokens,
    estimate_corpus_budget,
    estimate_corpus_tokens,
)


class _WordTokenizer:
    """Игрушечный BPE-подобный токенизатор: 1 токен на слово."""

    def encode(self, text: str):
        return type("Encoded", (), {"ids": text.split()})()


def _write_shard(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for text in texts:
            fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


def test_budget_counts_text_tokens_not_json_chars(tmp_path):
    first = tmp_path / "shard-0000.jsonl"
    second = tmp_path / "shard-0001.jsonl"
    _write_shard(first, ["архитектура инвариант решение", "политика модель скоринг"])
    _write_shard(second, ["маршрут документ счёт"])
    paths = [first, second]

    budget = estimate_corpus_budget(paths, _WordTokenizer())
    first_text = "архитектура инвариант решение\nполитика модель скоринг"
    second_text = "маршрут документ счёт"
    assert budget["tokens"] == 9
    assert budget["chars"] == len(first_text) + len(second_text)
    assert budget["tokens"] < sum(path.stat().st_size for path in paths)
    assert [shard["tokens"] for shard in budget["shards"]] == [6, 3]
    assert all(shard["tokens_estimate"] == shard["tokens"] for shard in budget["shards"])
    assert estimate_corpus_tokens(paths, _WordTokenizer()) == 9


def test_corpus_text_strips_json_envelope(tmp_path):
    shard = tmp_path / "shard.jsonl"
    _write_shard(shard, ["привет мир"])
    text = corpus_text(shard)
    assert text == "привет мир"
    assert count_tokens(_WordTokenizer(), text) == 2
    assert "привет" in text and '"text"' not in text
