"""BPE: vocab_size из конфига, sha256, однотокенность метки, отчёт токенов/символ."""
from __future__ import annotations

import hashlib

from slm.tokenizer import (
    canonical_label,
    is_single_token,
    load_tokenizer,
    token_ids,
    tokenizer_report,
    train_bpe,
)

TEXT = (
    "Архитектура инвариант решение политика модель скоринг калибровка отчёт. "
    "Architecture invariant decision policy model scoring calibration report. "
    "Маршрут документ счёт оператор проверка риск отказ эскалация аудит конверт. "
) * 40


def test_bpe_vocab_sha_and_roundtrip(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = tmp_path / "tokenizer.json"
    artifact = train_bpe([corpus], 320, out, max_chars=len(TEXT))
    assert artifact.vocab_size == 320
    assert artifact.sha256 == hashlib.sha256(out.read_bytes()).hexdigest()
    tokenizer = load_tokenizer(out)
    ids = token_ids(tokenizer, "архитектура")
    assert ids
    assert "архитектура" in tokenizer.decode(ids)


def test_single_char_labels_are_single_tokens(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = tmp_path / "tokenizer.json"
    train_bpe([corpus], 300, out, max_chars=len(TEXT))
    tokenizer = load_tokenizer(out)
    for label in "ABCDEFGHIJ":
        assert is_single_token(tokenizer, label, "bare"), label
    assert canonical_label("A", "bare") == "A"
    assert not is_single_token(tokenizer, "A", "bracketed")


def test_tokenizer_report_fields(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = tmp_path / "tokenizer.json"
    artifact = train_bpe([corpus], 300, out, max_chars=len(TEXT))
    tokenizer = load_tokenizer(out)
    report = tokenizer_report(tokenizer, TEXT, artifact.vocab_size, "own-bpe")
    for field in ("tokens_per_char", "tokens_per_char_gap_pct", "vocab_size", "source"):
        assert field in report
    assert report["vocab_size"] == 300
    assert report["source"] == "own-bpe"
    assert report["tokens_per_char"] > 0
