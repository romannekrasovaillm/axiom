"""Линза F, дополнительный замер: заполненность словаря и усечение канона.

(а) Сколько мерджей реально заполнено vs reserved в 160K-артефактах.
(б) Сколько токенов канона ВООБЩЕ появляются на отложенном тексте (12 МБ EN,
    4.5 МБ RU) и как распределена их «полезность» (покрытие длины по top-K).
(в) Усечение канона v2 без переобучения: оставить первые K-260 мерджей
    (BPE учит мерджи в порядке убывания частоты) и померить длину на holdout —
    прямая проверка «можно ли просто обрезать словарь».
(г) Кириллическая доля словаря канона (контекст ADR-042/044).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/roman/axiom/tools")
sys.path.insert(0, str(Path(__file__).parent))
from tokenizers import Tokenizer, models, pre_tokenizers, decoders  # noqa: E402

from measure_tok import CANON_V2, CORPUS, SPECIALS, load_canon, load_docs, measure  # noqa: E402

ART = Path("/home/roman/axiom/.scratch/moe-vocab/tok")
TRUNC = (24000, 32000, 48000, 64000, 96000)


_BLEVEL_DEC = decoders.ByteLevel()


def is_cyrillic(token: str) -> bool:
    """Токен словаря byte-level BPE хранится в Latin-1-обёртке UTF-8 байтов:
    сначала раскрываем байты декодером ByteLevel, потом ищем кириллицу."""
    try:
        text = _BLEVEL_DEC.decode([token])
    except Exception:  # noqa: BLE001 — нечитаемый токен кириллицей не считаем
        return False
    return any("\u0400" <= ch <= "\u04ff" for ch in text)


def build_truncated(payload: dict, vocab_size: int) -> Tokenizer:
    n_merges = vocab_size - 4 - 256
    merges = [tuple(m) for m in payload["model"]["merges"][:n_merges]]
    vocab = dict(payload["model"]["vocab"])
    used = set(vocab.keys()) - set()  # keep ids as-is: id renumbering is unsupported
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    del used
    return tok


def main() -> int:
    hold_en = load_docs("holdout-en")
    hold_ru = load_docs("holdout-ru")
    payload = json.loads(Path(CANON_V2).read_text())
    report: dict = {}

    vocab = payload["model"]["vocab"]
    merges = payload["model"]["merges"]
    cyr = [t for t in vocab if is_cyrillic(t)]
    report["canon_v2"] = {
        "path": str(CANON_V2),
        "vocab_entries": len(vocab), "merges": len(merges),
        "capacity": 4 + 256 + len(merges),
        "reserved_entries": max(0, len(vocab) - (4 + 256 + len(merges))),
        "cyrillic_tokens": len(cyr), "cyrillic_share": len(cyr) / len(vocab),
    }
    print("[F+] canon v2:", report["canon_v2"], flush=True)

    canon, how = load_canon(CANON_V2)
    report["canon_v2"]["load"] = how
    en = measure(canon, hold_en)
    ru = measure(canon, hold_ru)
    report["canon_v2"]["en"] = {k: v for k, v in en.items() if not k.startswith("_")}
    report["canon_v2"]["ru"] = {k: v for k, v in ru.items() if not k.startswith("_")}
    for domain, res in (("en", en), ("ru", ru)):
        counts = res["_counts"]
        total = sum(counts.values())
        ordered = sorted(counts.values(), reverse=True)
        cumulative = []
        acc = 0
        for c in ordered:
            acc += c
            cumulative.append(acc / total)
        def cov(k: int) -> float:
            return cumulative[min(k, len(cumulative)) - 1]
        report["canon_v2"][f"{domain}_usage"] = {
            "distinct_tokens_used": len(counts),
            "share_of_vocab_used": len(counts) / len(vocab),
            "coverage_top16k": cov(16000),
            "coverage_top24k": cov(24000),
            "coverage_top32k": cov(32000),
            "coverage_top48k": cov(48000),
            "coverage_top64k": cov(64000),
            "coverage_top96k": cov(96000),
            "tokens_for_99pct": next(i + 1 for i, v in enumerate(cumulative) if v >= 0.99),
            "tokens_for_999pct": next(i + 1 for i, v in enumerate(cumulative) if v >= 0.999),
        }
    print("[F+] usage:", json.dumps({k: v for k, v in report["canon_v2"].items()
                                     if k.endswith("_usage")}, ensure_ascii=False), flush=True)

    report["truncated_canon_v2"] = {}
    for vocab_size in TRUNC:
        tok = build_truncated(payload, vocab_size)
        e = measure(tok, hold_en)
        r = measure(tok, hold_ru)
        report["truncated_canon_v2"][str(vocab_size)] = {
            "merges_kept": vocab_size - 260,
            "en": {k: v for k, v in e.items() if not k.startswith("_")},
            "ru": {k: v for k, v in r.items() if not k.startswith("_")},
        }
        print(f"[F+] truncate v2 → {vocab_size}: EN {e['bytes_per_token']:.3f} Б/ток "
              f"({e['tokens_per_kb']:.0f} т/КБ), RU {r['bytes_per_token']:.3f} Б/ток", flush=True)

    (ART / "tok-canon-prune.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
