"""BPE-токенизатор с vocab_size из model-конфига (AD-9, skeleton: own-bpe).

Реализация — byte-level BPE (HuggingFace tokenizers): любой одиночный ASCII-символ
всегда кодируется одним токеном, что делает каноническую метку вида "A" однотокенной
и проверяемой (AD-16). Словарь сохраняется как артефакт: tokenizer.json + sha256.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")


@dataclass(frozen=True)
class TokenizerArtifact:
    path: str
    sha256: str
    vocab_size: int
    special_token_ids: dict[str, int]
    tokens_per_char: float


def _tokenizers():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    return Tokenizer, decoders, models, pre_tokenizers, trainers


def train_bpe(
    files: list[str | Path],
    vocab_size: int,
    out_path: str | Path,
    *,
    special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS,
    max_chars: int | None = None,
    report_text: str | None = None,
) -> TokenizerArtifact:
    """Обучить byte-level BPE ровно на vocab_size токенов и сохранить словарь."""
    Tokenizer, decoders, models, pre_tokenizers, trainers = _tokenizers()
    if vocab_size < 256 + len(special_tokens):
        raise ValueError(f"vocab_size={vocab_size} меньше байтового алфавита + спецтокены")

    paths = [str(Path(f)) for f in files]
    if not paths:
        raise ValueError("нет файлов корпуса для обучения BPE")
    if max_chars is not None:
        # Ограничение бюджета токенизатора (tokenizer_train_tokens в train-конфиге):
        # режем детерминированно по началу файлов, не меняя порядок.
        tmp_paths = []
        budget = max_chars
        for path in paths:
            if budget <= 0:
                break
            data = Path(path).read_text(encoding="utf-8")
            chunk = data[:budget]
            budget -= len(chunk)
            tmp = Path(out_path).with_suffix(f".train-chunk-{len(tmp_paths)}.txt")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(chunk, encoding="utf-8")
            tmp_paths.append(str(tmp))
        paths = tmp_paths

    tokenizer = Tokenizer(models.BPE(byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=1,
        show_progress=False,
    )
    tokenizer.train(paths, trainer)

    # Корпус skeleton может исчерпать пары раньше целевого словаря. Тогда добиваем
    # зарезервированными токенами, чтобы размер словаря совпал с vocab_size конфига (AD-9).
    reserved_idx = 0
    while tokenizer.get_vocab_size() < vocab_size:
        tokenizer.add_special_tokens([f"<reserved_{reserved_idx}>"])
        reserved_idx += 1
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError(
            f"словарь получился {tokenizer.get_vocab_size()} вместо vocab_size={vocab_size}"
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    special_ids = {tok: int(tokenizer.token_to_id(tok)) for tok in special_tokens}
    sample = report_text
    if sample is None:
        sample = Path(paths[0]).read_text(encoding="utf-8")[:200_000]
    tpc = tokens_per_char(tokenizer, sample)
    return TokenizerArtifact(
        path=str(out),
        sha256=digest,
        vocab_size=tokenizer.get_vocab_size(),
        special_token_ids=special_ids,
        tokens_per_char=tpc,
    )


def load_tokenizer(path: str | Path):
    Tokenizer, *_ = _tokenizers()
    return Tokenizer.from_file(str(path))


def token_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids)


def tokens_per_char(tokenizer, text: str) -> float:
    if not text:
        return 0.0
    return len(tokenizer.encode(text).ids) / len(text)


def canonical_label(text: str, form: str) -> str:
    if form == "bare":
        return text
    if form == "leading_space":
        return " " + text
    if form == "bracketed":
        return "[" + text + "]"
    raise ValueError(f"неизвестная каноническая форма метки: {form}")


def is_single_token(tokenizer, text: str, form: str = "bare") -> bool:
    return len(tokenizer.encode(canonical_label(text, form)).ids) == 1


def tokenizer_report(tokenizer, text: str, vocab_size: int, source: str) -> dict:
    """Обязательные поля evals/README.md §2 для tokenizer-report.json."""
    tpc = tokens_per_char(tokenizer, text)
    # Базовая точка сравнения — char-level (1 токен/символ): разрыв показывает сжатие BPE.
    gap_pct = 0.0 if tpc == 0 else (1.0 - tpc) * 100.0
    return {
        "tokens_per_char": round(tpc, 6),
        "tokens_per_char_gap_pct": round(gap_pct, 6),
        "vocab_size": vocab_size,
        "source": source,
    }


def save_report(report: dict, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
