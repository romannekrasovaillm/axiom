"""Линза F: реальный замер BPE — 32k / 48k / 64k / 96k (+ контроль 160k) и якорь-канон.

Рецепт 1:1 как у канона (tools/bpe_train.py + tools/bpe_train_ru.py):
byte-level BPE, спецтокены <pad> <bos> <eos> <|code|> (ids 0..3), 256 байтовых
токенов из алфавита ByteLevel, add_prefix_space=False; микс W/C + RU x3.

Замер — на отложенной части (см. prep_corpus.py), RU и EN отдельно:
  байт/токен = utf8_bytes / tokens;  токенов/КБ = tokens / (bytes/1024);
  симв/токен — для сверки с ADR-042 (там у v2 RU = 4.64).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/roman/axiom/tools")
import bpe_train  # noqa: E402

CORPUS = Path("/tmp/f-bpe-corpus")
ART = Path("/home/roman/axiom/.scratch/moe-vocab/tok")
MODELS = Path(os.environ.get("F_MODELS_DIR", "/tmp/f-bpe-corpus/models"))  # бинари вне git
CANON_V2 = Path("/home/roman/gb10-shared/datasets/axiom-pretrain-l3/tokenizer-v2/tokenizer.model")
CANON_V1 = Path("/home/roman/gb10-shared/datasets/axiom-pretrain-l3/tokenizer/tokenizer.model")
VOCABS = (32000, 48000, 64000, 96000, 160000)
RU_OVERSAMPLE = 3
SPECIALS = bpe_train.DEFAULT_SPECIALS


def load_docs(name: str) -> list[str]:
    with (CORPUS / f"{name}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line)["text"] for line in fh]


def model_stats(tok) -> dict:
    payload = json.loads(tok.to_str())
    vocab = payload["model"]["vocab"]
    merges = payload["model"].get("merges") or []
    specials = {name: tok.token_to_id(name) for name in SPECIALS}
    reserved = [t for t in vocab if t.startswith("[unused") or t.startswith("<unused")
                or "reserved" in t.lower()]
    return {"vocab_entries": len(vocab), "merges": len(merges),
            "byte_tokens": bpe_train.N_BYTE_TOKENS, "specials": specials,
            "reserved_like": len(reserved), "reserved_examples": reserved[:5],
            "vocab_capacity_used": (len(merges) + bpe_train.N_BYTE_TOKENS + len(SPECIALS))}


def measure(tok, docs: list[str], batch: int = 512) -> dict:
    tok.no_padding()
    tok.no_truncation()
    n_tok = 0
    n_bytes = 0
    n_chars = 0
    counts: dict[int, int] = {}
    for start in range(0, len(docs), batch):
        chunk = docs[start:start + batch]
        encs = tok.encode_batch(chunk, add_special_tokens=False)
        for enc, text in zip(encs, chunk):
            n_tok += len(enc.ids)
            n_bytes += len(text.encode("utf-8"))
            n_chars += len(text)
            for i in enc.ids:
                counts[i] = counts.get(i, 0) + 1
    return {"docs": len(docs), "tokens": n_tok, "utf8_bytes": n_bytes, "chars": n_chars,
            "bytes_per_token": n_bytes / n_tok, "tokens_per_kb": n_tok / (n_bytes / 1024),
            "chars_per_token": n_chars / n_tok, "distinct_tokens": len(counts),
            "_counts": counts}


def coverage(counts: dict[int, int], top: int) -> float:
    total = sum(counts.values())
    ordered = sorted(counts.values(), reverse=True)
    return sum(ordered[:top]) / total


def load_canon(path: Path):
    """Загрузить канон-артефакт. Обход бага: tokenizers 0.19.1 не читает
    ``Tokenizer.from_file`` файл, записанный более новой версией (мерджи списком),
    — собираем модель из блока ``model`` напрямую (эквивалентно побайтово)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    try:
        return Tokenizer.from_file(str(path)), "from_file"
    except Exception as exc:  # noqa: BLE001 — фиксируем причину в метрике
        payload = json.loads(Path(path).read_text())
        model = payload["model"]
        tok = Tokenizer(models.BPE(vocab=model["vocab"],
                                   merges=[tuple(m) for m in model["merges"]],
                                   unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        return tok, f"model-block-fallback ({type(exc).__name__})"


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    ru_train = load_docs("train-ru")
    en_train = load_docs("train-en")
    code_train = load_docs("train-code")
    hold_ru = load_docs("holdout-ru")
    hold_en = load_docs("holdout-en")
    train_chars = sum(map(len, en_train)) + sum(map(len, code_train)) + RU_OVERSAMPLE * sum(map(len, ru_train))
    train_docs = en_train + code_train + ru_train * RU_OVERSAMPLE
    print(f"[F] train: {len(train_docs)} док, {train_chars/1e6:.1f}M симв "
          f"(RU x{RU_OVERSAMPLE}, holdout RU {sum(map(len,hold_ru))/1e6:.1f}M / EN "
          f"{sum(map(len,hold_en))/1e6:.1f}M)", flush=True)

    results = []
    reuse = bool(int(__import__("os").environ.get("F_REUSE_MODELS", "0")))
    for vocab in VOCABS:
        t0 = time.time()
        saved = MODELS / f"bpe-{vocab}.json"
        if reuse and saved.exists():
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(saved))
            train_s = float("nan")
        else:
            tok = bpe_train.train_bpe(train_docs, vocab_size=vocab,
                                      echo=lambda m: print(m, flush=True))
            train_s = time.time() - t0
            tok.save(str(saved))
        stats = model_stats(tok)
        ru = measure(tok, hold_ru)
        en = measure(tok, hold_en)
        row = {"label": f"trained-{vocab}", "vocab": vocab, "train_s": round(train_s, 1),
               "train_chars": train_chars, **stats,
               "ru": {k: v for k, v in ru.items() if not k.startswith("_")},
               "en": {k: v for k, v in en.items() if not k.startswith("_")},
               "coverage_top24k_ru": coverage(ru["_counts"], 24000),
               "coverage_top24k_en": coverage(en["_counts"], 24000)}
        results.append(row)
        print(f"[F] vocab={vocab} за {train_s:.0f}s merges={stats['merges']} "
              f"RU {ru['bytes_per_token']:.3f} Б/ток ({ru['tokens_per_kb']:.0f} т/КБ, "
              f"{ru['chars_per_token']:.2f} симв/ток), EN {en['bytes_per_token']:.3f} Б/ток "
              f"({en['tokens_per_kb']:.0f} т/КБ)", flush=True)

    for label, path in (("canon-v1-160k", CANON_V1), ("canon-v2-160k", CANON_V2)):
        tok, how = load_canon(path)
        ru = measure(tok, hold_ru)
        en = measure(tok, hold_en)
        results.append({"label": label, "vocab": 160000, "path": str(path),
                        "load": how, **model_stats(tok),
                        "ru": {k: v for k, v in ru.items() if not k.startswith("_")},
                        "en": {k: v for k, v in en.items() if not k.startswith("_")}})
        print(f"[F] {label}: RU {ru['bytes_per_token']:.3f} Б/ток ({ru['tokens_per_kb']:.0f} т/КБ, "
              f"{ru['chars_per_token']:.2f} симв/ток), EN {en['bytes_per_token']:.3f} Б/ток "
              f"({en['tokens_per_kb']:.0f} т/КБ)", flush=True)

    (ART / "tok-metrics.json").write_text(json.dumps(
        {"train_chars": train_chars, "ru_oversample": RU_OVERSAMPLE,
         "holdout": {"ru_chars": sum(map(len, hold_ru)), "en_chars": sum(map(len, hold_en))},
         "results": results}, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
