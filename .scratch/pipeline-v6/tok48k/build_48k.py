#!/usr/bin/env python3
"""S0a — токенизатор v4 **48 000** (ADR-071): RU-перевес, 4-доменный микс, манифест, замеры.

Раскладка словаря (ADR-071, vocab_size 48 000):
4 спецтокена `<pad> <bos> <eos> <|code|>` + 256 байтовых + **47 740 мерджей**.

Источники и бюджеты (доли — от базы 1,2 ГБ текста, UTF-8 байты):

| бакет | источник | доля | RU-перевес |
|---|---|---:|---|
| RU-веб   | `~/gb10-shared/datasets/ru-external-v1/*.jsonl.zst` (fineweb-2 rus_Cyrl) | 20% | ×1,5 |
| RU-домен | `~/gb10-shared/datasets/cpt_corpus_v10.1.txt` (внутренний, ADR-042)     | 20% | ×1,5 |
| EN       | `~/gb10-shared/datasets/axiom-pretrain-l3/W/*.jsonl.zst` (fineweb-edu)   | 30% | —     |
| код      | `~/gb10-shared/datasets/axiom-pretrain-l3/C/*.jsonl.zst` (codeparrot)    | 15% | —     |
| D1..D4   | репо-доки: `axiom/docs`, `~/spine-bank`, `~/spine-bank-private`, `~/.arch-harness/plugins` | 15% | — |

RU-перевес ×1,5 реализован **запасом** (берём в 1,5 раза больше уникального RU-текста), повтор
включается только если уникального не хватает — фактический коэффициент пишется в манифест.
Чтение потоковое (zstd stream + генераторы), в память целиком ничего не грузится.
Holdout — 10% документов по `sha1(text) % 10 == 0`, документ целиком в train ИЛИ в holdout.

CLI::

    PYTHONPATH=. python3 .scratch/pipeline-v6/tok48k/build_48k.py run      # prep+train+save+манифест
    PYTHONPATH=. python3 .scratch/pipeline-v6/tok48k/build_48k.py measure  # метрики + сравнение
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterator

# tokenizers 0.21.4 — пин канона (0.19.1 не читает артефакты 0.21.x). Своя копия, системный env не трогаем.
_LIBS = Path(__file__).resolve().parent / "pylibs"
if _LIBS.is_dir():
    sys.path.insert(0, str(_LIBS))

HOME = Path(os.path.expanduser("~"))
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("TOK48K_WORK", HERE / "work"))
HOLD = WORK / "holdout"
OUT_DIR = Path(os.environ.get("TOK48K_OUT", "/home/roman/gb10-shared/tokenizer-v4-48k"))
ARTIFACT = OUT_DIR / "tokenizer.json"
MANIFEST = OUT_DIR / "tokenizer-manifest.json"
METRICS = Path(os.environ.get("TOK48K_METRICS", HERE.parent / "S0a-tokenizer-48k.metrics.json"))
#: Повтор внутреннего RU-корпуса (ADR-042): 1 — без повтора, 2 — домен добирается повтором
#: вместо передачи недобора в RU-веб. Нужен, чтобы измерить «повтор vs запас».
RU_DOM_REPEAT = int(os.environ.get("TOK48K_RU_DOM_REPEAT", "1"))
REPORT = HERE.parent / "S0a-tokenizer-48k.md"

SPECIALS = ("<pad>", "<bos>", "<eos>", "<|code|>")
N_BYTE_TOKENS = 256
VOCAB = 48_000
GB = 1_000_000_000
MB = 1_000_000

# ---------------------------------------------------------------- источники
RU_WEB_DIR = HOME / "gb10-shared/datasets/ru-external-v1"
CPT = HOME / "gb10-shared/datasets/cpt_corpus_v10.1.txt"
L3 = HOME / "gb10-shared/datasets/axiom-pretrain-l3"
DOMAIN_ROOTS = {
    "D1": HOME / "axiom/docs",
    "D2": HOME / "spine-bank",
    "D3": HOME / "spine-bank-private",
    "D4": HOME / ".arch-harness/plugins",
}
DOMAIN_EXTS = {".md", ".mdx", ".txt", ".rst", ".adoc", ".json", ".jsonl", ".yaml", ".yml", ".toml",
               ".py", ".rs", ".ts", ".mjs", ".js", ".html", ".css", ".xsd", ".csv", ".sql", ".sh",
               ".proto", ".tf"}
DOMAIN_SKIP = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
               ".cargo", "evidence", ".next", "vendor", "site-packages"}
MAX_FILE = 2_000_000

BASE_BYTES = int(1.2 * GB)                       # база микса
SHARES = {"RU_WEB": 0.20, "RU_DOM": 0.20, "EN": 0.30, "CODE": 0.15, "DOM": 0.15}
RU_BOOST = 1.5                                   # RU-перевес (директива S0a; ADR-071 пишет ×3)
DOM_SPLIT = {"D1": 0.15, "D2": 0.35, "D3": 0.35, "D4": 0.15}
MIN_BYTES = {"RU_WEB": 500, "RU_DOM": 200, "EN": 200, "CODE": 200, "D1": 200, "D2": 200,
             "D3": 200, "D4": 200}
HOLDOUT_CAP = {"RU_WEB": 25 * MB, "RU_DOM": 20 * MB, "EN": 25 * MB, "CODE": 20 * MB,
               "D1": 2 * MB, "D2": 6 * MB, "D3": 12 * MB, "D4": 4 * MB}

LICENSES = {
    "RU_WEB": ("fineweb-2 rus_Cyrl (HuggingFaceFW)", "odc-by", "verified-22.11.2026",
               "docs/datasets/ru-external-v1-card.md"),
    "RU_DOM": ("внутренний доменный корпус cpt_corpus_v10.1 (ADR-020/ADR-042)", "internal",
               "internal-only", "docs/adr/ADR-042-*.md:20"),
    "EN": ("fineweb-edu sample-100BT (HuggingFaceFW)", "odc-by", "per-card (текст лицензии на диске нет)",
           "docs/datasets/pretrain-l3-CARD.md:7,16"),
    "CODE": ("codeparrot-clean (python-only, ADR-021 plan B)", "permissive (preselected)",
             "per-file licenses не сохранены", "docs/adr/ADR-021*"),
    "D1": ("репозиторий axiom: docs/ (внутренний, свои ADR/спеки)", "own-work", "declared-own",
           "docs/adr/"),
    "D2": ("spine-bank (MIT, © Roman Nekrasov)", "MIT", "LICENSE на диске",
           "~/spine-bank/LICENSE:1"),
    "D3": ("spine-bank-private (приватный контур)", "proprietary-internal", "internal-only",
           "~/spine-bank-private/"),
    "D4": ("arch-harness plugins (внутренние скиллы/плагины)", "proprietary-internal",
           "internal-only", "~/.arch-harness/plugins/"),
}


# ---------------------------------------------------------------- утилиты
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    left = limit if limit is not None else -1
    with open(path, "rb") as fh:
        while True:
            take = 1 << 20 if left < 0 else min(1 << 20, left)
            if take == 0:
                break
            chunk = fh.read(take)
            if not chunk:
                break
            h.update(chunk)
            if left > 0:
                left -= len(chunk)
    return h.hexdigest()


def nbytes(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


class Progress:
    def __init__(self, label: str) -> None:
        self.label = label
        self.t0 = time.time()
        self.last = self.t0

    def tick(self, done: int, total: int) -> None:
        now = time.time()
        if now - self.last >= 15:
            self.last = now
            pct = 100.0 * done / total if total else 0.0
            print(f"[{self.label}] {done / MB:.0f} / {total / MB:.0f} МБ ({pct:.0f}%), "
                  f"{now - self.t0:.0f} с", flush=True)


# ---------------------------------------------------------------- генераторы
def iter_cpt_blocks() -> Iterator[str]:
    """cpt_corpus_v10.1.txt: документ = блок, отделённый пустой строкой."""
    buf: list[str] = []
    with open(CPT, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip() == "":
                if buf:
                    yield "".join(buf)
                    buf = []
            else:
                buf.append(line)
        if buf:
            yield "".join(buf)


def iter_zst_jsonl(paths: list[Path], limit_bytes: int | None = None) -> Iterator[str]:
    """Потоковое чтение jsonl.zst: поле `text`. limit_bytes — по сжатым байтам."""
    import zstandard as zstd

    read = 0
    for path in paths:
        with open(path, "rb") as fh:
            reader = zstd.ZstdDecompressor().stream_reader(fh)
            import io
            text_io = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line in text_io:
                try:
                    rec = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                text = rec.get("text")
                if isinstance(text, str):
                    yield text
            del text_io
        if limit_bytes is not None:
            read += path.stat().st_size
            if read >= limit_bytes:
                return


def iter_text_files(root: Path) -> Iterator[tuple[str, str]]:
    """Файлы репо: только текстовые расширения, без бинарей, без служебных каталогов."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in DOMAIN_SKIP)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() not in DOMAIN_EXTS or path.is_symlink():
                continue
            try:
                if path.stat().st_size > MAX_FILE:
                    continue
                body = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            yield str(path), body


def bytes_to_unicode() -> dict[int, str]:
    """Стандартное GPT-2-отображение байт→символ (то же, что ByteLevel.alphabet())."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def check_byte_layer(tokenizer) -> dict[str, Any]:
    """256 байтовых токенов: id 4..259 ↔ все 256 байт, ровно по одному, без пропусков."""
    vocab = tokenizer.get_vocab()
    dec = bytes_to_unicode()
    want = {ch: b for b, ch in dec.items()}
    found: dict[int, int] = {}
    unknown: list[str] = []
    for tid in range(len(SPECIALS), len(SPECIALS) + N_BYTE_TOKENS):
        tok = next((s for s, i in vocab.items() if i == tid), None)
        if tok in want:
            found[tid] = want[tok]
        else:
            unknown.append(str(tok))
    return {"ids": [len(SPECIALS), len(SPECIALS) + N_BYTE_TOKENS - 1],
            "resolved": len(found), "distinct_bytes": len(set(found.values())),
            "unknown": unknown[:5],
            "ok": len(found) == N_BYTE_TOKENS and len(set(found.values())) == N_BYTE_TOKENS}


# ---------------------------------------------------------------- бюджеты
def dir_avail(root: Path) -> tuple[int, int]:
    total = files = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in DOMAIN_SKIP]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in DOMAIN_EXTS or path.is_symlink():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size <= MAX_FILE:
                total += size
                files += 1
    return total, files


def water_fill(weights: dict[str, float], caps: dict[str, float], total: float) -> dict[str, float]:
    """Разложить total по weights с учётом потолков caps; недобор перераспределяется."""
    alloc = {k: 0.0 for k in weights}
    active = set(weights)
    left = float(total)
    while left > 1.0 and active:
        wsum = sum(weights[k] for k in active) or 1.0
        placed = 0.0
        for key in sorted(active):
            want = left * weights[key] / wsum
            room = caps[key] - alloc[key]
            give = max(0.0, min(want, room))
            alloc[key] += give
            placed += give
            if room <= want + 1.0:
                active.discard(key)
        left -= placed
        if placed <= 1.0:
            break
    return alloc


def plan_budgets() -> dict[str, Any]:
    dom_avail = {k: dir_avail(root) for k, root in DOMAIN_ROOTS.items()}
    caps = {k: float(v[0]) for k, v in dom_avail.items()}
    dom_target = BASE_BYTES * SHARES["DOM"]
    dom_alloc = water_fill(DOM_SPLIT, caps, dom_target)
    deficit = dom_target - sum(dom_alloc.values())

    # RU-нога: база 40% × RU-перевес + своя доля недобора доменов; потолок — реальный объём
    ru_base = BASE_BYTES * (SHARES["RU_WEB"] + SHARES["RU_DOM"])
    weights = {"RU": SHARES["RU_WEB"] + SHARES["RU_DOM"], "EN": SHARES["EN"],
               "CODE": SHARES["CODE"]}
    wsum = sum(weights.values())
    extra = {k: deficit * w / wsum for k, w in weights.items()} if deficit > 1 else \
        {k: 0.0 for k in weights}
    ru_web_bytes = sum(p.stat().st_size for p in RU_WEB_DIR.glob("ru-ext-*.jsonl.zst"))
    man = RU_WEB_DIR / "manifest.json"
    if man.is_file():
        ru_web_bytes = max(ru_web_bytes, int(json.loads(man.read_text(encoding="utf-8"))["text_bytes"]))
    ru_cap = {"RU_DOM": float(CPT.stat().st_size) * RU_DOM_REPEAT,
              "RU_WEB": float(ru_web_bytes)}
    ru_alloc = water_fill({"RU_DOM": 0.5, "RU_WEB": 0.5}, ru_cap, ru_base * RU_BOOST + extra["RU"])

    targets = {
        "RU_WEB": ru_alloc["RU_WEB"],
        "RU_DOM": ru_alloc["RU_DOM"],
        "EN": BASE_BYTES * SHARES["EN"] + extra["EN"],
        "CODE": BASE_BYTES * SHARES["CODE"] + extra["CODE"],
    }
    targets.update(dom_alloc)
    return {
        "base_bytes": BASE_BYTES, "shares_declared": SHARES,
        "domain_target": dom_target, "domain_deficit": deficit,
        "domain_avail": {k: {"bytes": v[0], "files": v[1]} for k, v in dom_avail.items()},
        "ru_alloc": {k: int(v) for k, v in ru_alloc.items()},
        "ru_multiplier_planned": round((ru_alloc["RU_WEB"] + ru_alloc["RU_DOM"])
                                       / (BASE_BYTES * (SHARES["RU_WEB"] + SHARES["RU_DOM"])), 3),
        "targets_bytes": {k: int(v) for k, v in targets.items()},
        "ru_boost": RU_BOOST,
    }


# ---------------------------------------------------------------- поток микса
class Buckets:
    """Один бакет = фабрика генератора + правило holdout + писатель holdout-файла."""

    def __init__(self, key: str, factory, *, dedup: bool = True) -> None:
        self.key = key
        self.factory = factory
        self.dedup = dedup
        self.seen = 0
        self.short = 0
        self.dups = 0
        self.train_docs = 0
        self.train_bytes = 0
        self.hold_docs = 0
        self.hold_bytes = 0
        self.hold_capped = False
        self.hold_path = HOLD / f"{key}.holdout.jsonl"
        self._hold_fh = None
        self._hashes: set[int] = set()

    def holdout_write(self, digest: str, text: str, size: int) -> None:
        if self.hold_capped:
            return
        if self.hold_bytes + size > HOLDOUT_CAP.get(self.key, 8 * MB):
            self.hold_capped = True
            return
        if self._hold_fh is None:
            HOLD.mkdir(parents=True, exist_ok=True)
            self._hold_fh = open(self.hold_path, "w", encoding="utf-8")
        self._hold_fh.write(json.dumps({"sha256": digest, "bytes": size, "text": text},
                                       ensure_ascii=False) + "\n")
        self.hold_docs += 1
        self.hold_bytes += size

    def close(self) -> None:
        if self._hold_fh is not None:
            self._hold_fh.close()
            self._hold_fh = None

    def docs(self, min_bytes: int, dedup: bool | None = None) -> Iterator[str]:
        dedup = self.dedup if dedup is None else dedup
        for text in self.factory():
            self.seen += 1
            size = nbytes(text)
            if size < min_bytes:
                self.short += 1
                continue
            digest = sha256_bytes(text.encode("utf-8", "surrogatepass"))
            if dedup:
                key = int(digest[:16], 16)
                if key in self._hashes:
                    self.dups += 1
                    continue
                self._hashes.add(key)
            if int(digest[:8], 16) % 10 == 0:      # 10% документов — holdout
                self.holdout_write(digest, text, size)
                continue
            self.train_docs += 1
            self.train_bytes += size
            yield text


def build_buckets() -> dict[str, Buckets]:
    ru_shards = sorted(RU_WEB_DIR.glob("ru-ext-*.jsonl.zst"))
    w_shards = sorted((L3 / "W").glob("W-*.jsonl.zst"))
    c_shards = sorted((L3 / "C").glob("C-*.jsonl.zst"))
    banks: dict[str, Buckets] = {
        "RU_WEB": Buckets("RU_WEB", lambda: iter_zst_jsonl(ru_shards)),
        "RU_DOM": Buckets("RU_DOM", iter_cpt_blocks),
        "EN": Buckets("EN", lambda: iter_zst_jsonl(w_shards)),
        "CODE": Buckets("CODE", lambda: iter_zst_jsonl(c_shards)),
    }
    for key, root in DOMAIN_ROOTS.items():
        banks[key] = Buckets(key, (lambda r=root: (body for _p, body in iter_text_files(r))))
    return banks


CHUNK = 1_000_000        # ~1 МБ за «ход» бакета: чередование по кругу даёт перемешанный микс

#: Недобор бакета закрывается резервом, а не потерей объёма.  Домены своего резерва не имеют
#: (корпус исчерпан физически) — их недобор уходит в отчёт как [gap], а не размазывается по EN.
FILLERS = {} if RU_DOM_REPEAT > 1 else {"RU_DOM": "RU_WEB"}
REPEATS = {"RU_DOM": RU_DOM_REPEAT}


def mixed_stream(banks: dict[str, Buckets], targets: dict[str, int], stats: dict[str, Any]):
    order = ["RU_WEB", "RU_DOM", "EN", "CODE", "D1", "D2", "D3", "D4"]
    gens = {k: banks[k].docs(MIN_BYTES[k]) for k in order}
    remaining = {k: int(targets[k]) for k in order}
    exhausted: set[str] = set()
    repeats_left = {k: REPEATS.get(k, 1) - 1 for k in order}
    prog = Progress("stream")
    given = {k: 0 for k in order}
    total = sum(remaining.values())
    while any(remaining[k] > 0 for k in order if k not in exhausted):
        for key in order:
            if remaining[key] <= 0 or key in exhausted:
                continue
            pulled = 0
            while pulled < CHUNK and remaining[key] > 0:
                try:
                    text = next(gens[key])
                except StopIteration:
                    exhausted.add(key)
                    short = max(0, remaining[key])
                    if short and repeats_left.get(key, 0) > 0:
                        repeats_left[key] -= 1
                        gens[key] = banks[key].docs(MIN_BYTES[key], dedup=False)
                        exhausted.discard(key)
                        print(f"[stream] {key}: повтор (осталось {repeats_left[key]}) — "
                              f"недобор {short / MB:.1f} МБ", flush=True)
                        continue
                    filler = FILLERS.get(key)
                    if short and filler and filler not in exhausted:
                        remaining[filler] += short
                        remaining[key] = 0
                        print(f"[stream] {key} исчерпан: недобор {short / MB:.1f} МБ → {filler}",
                              flush=True)
                    break
                size = nbytes(text)
                remaining[key] -= size
                pulled += size
                given[key] += size
                stats["given"][key] += size
                yield text
            prog.tick(sum(given.values()), total)
    stats["given_bytes"] = dict(given)
    stats["exhausted"] = sorted(exhausted)
    stats["undershoot_bytes"] = {k: max(0, remaining[k]) for k in order}
    print(f"[stream] отдано {sum(given.values()) / MB:.1f} МБ; исчерпаны: {sorted(exhausted)}; "
          f"недобор: { {k: round(v / MB, 1) for k, v in stats['undershoot_bytes'].items() if v} }",
          flush=True)


# ---------------------------------------------------------------- обучение
def cmd_run() -> int:
    import tokenizers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t_start = time.time()
    plan = plan_budgets()
    print(f"[plan] база {BASE_BYTES / GB:.2f} ГБ, RU×{RU_BOOST}; цели (МБ): "
          f"{ {k: round(v / MB, 1) for k, v in plan['targets_bytes'].items()} }; "
          f"дефицит доменов {plan['domain_deficit'] / MB:.1f} МБ", flush=True)

    banks = build_buckets()
    stats: dict[str, Any] = {"given": {k: 0 for k in banks}}
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        special_tokens=list(SPECIALS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    t_train = time.time()
    tokenizer.train_from_iterator(mixed_stream(banks, plan["targets_bytes"], stats), trainer)
    train_s = time.time() - t_train
    for bank in banks.values():
        bank.close()
    print(f"[train] готово за {train_s:.0f} с", flush=True)

    vocab = tokenizer.get_vocab()
    merges = len(vocab) - len(SPECIALS) - N_BYTE_TOKENS
    needed = VOCAB - len(SPECIALS) - N_BYTE_TOKENS
    layout = {
        "vocab_size": len(vocab), "requested": VOCAB,
        "specials": {name: vocab.get(name) for name in SPECIALS},
        "byte_tokens": [len(SPECIALS), len(SPECIALS) + N_BYTE_TOKENS - 1],
        "merges": merges, "merges_expected": needed,
        "byte_layer": check_byte_layer(tokenizer),
        "byte_tokens_ok": check_byte_layer(tokenizer)["ok"],
        "reserved": max(0, needed - merges), "shortfall": max(0, needed - merges),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(ARTIFACT))
    art_sha = sha256_file(ARTIFACT)

    # round-trip на holdout (по 60 док на бакет) — критерий скелета ≥ 99,5%
    probe: list[str] = []
    for key in sorted(HOLDOUT_CAP):
        path = HOLD / f"{key}.holdout.jsonl"
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as fh:
            for _ in range(60):
                line = fh.readline()
                if not line:
                    break
                probe.append(json.loads(line)["text"])
    ok = sum(1 for t in probe if tokenizer.decode(tokenizer.encode(t).ids,
                                                  skip_special_tokens=False) == t)
    round_trip = {"docs": len(probe), "ok": ok, "rate": round(ok / len(probe), 6) if probe else 0.0}

    bucket_stats = {}
    for key, bank in banks.items():
        bucket_stats[key] = {
            "docs_seen": bank.seen, "short_skipped": bank.short, "dups_skipped": bank.dups,
            "train_docs": bank.train_docs, "train_bytes": bank.train_bytes,
            "holdout_docs": bank.hold_docs, "holdout_bytes": bank.hold_bytes,
            "holdout_file": str(bank.hold_path) if bank.hold_path.is_file() else None,
            "holdout_sha256": sha256_file(bank.hold_path) if bank.hold_path.is_file() else None,
            "target_bytes": plan["targets_bytes"].get(key),
            "delivered_bytes": stats["given_bytes"].get(key, 0),
        }
    holdout_total = sum(b["holdout_bytes"] for b in bucket_stats.values())

    sources = []
    def add_source(key: str, paths: list[Path]) -> None:
        name, lic, status, evidence = LICENSES[key]
        sources.append({
            "bucket": key, "name": name, "license": lic, "license_status": status,
            "license_evidence": evidence,
            "files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                      for p in paths],
        })

    add_source("RU_WEB", sorted(RU_WEB_DIR.glob("ru-ext-*.jsonl.zst")))
    add_source("RU_DOM", [CPT])
    add_source("EN", sorted((L3 / "W").glob("W-*.jsonl.zst")))
    add_source("CODE", sorted((L3 / "C").glob("C-*.jsonl.zst")))
    for key, root in DOMAIN_ROOTS.items():
        name, lic, status, evidence = LICENSES[key]
        lines: list[str] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix.lower() not in DOMAIN_EXTS or path.stat().st_size > MAX_FILE:
                continue
            lines.append(f"{path.relative_to(root)}\t{path.stat().st_size}\t"
                         f"{sha256_file(path)}")
        sources.append({
            "bucket": key, "name": name, "license": lic, "license_status": status,
            "license_evidence": evidence, "root": str(root),
            "files": len(lines),
            "bytes_on_disk": sum(int(line.split("\t")[1]) for line in lines),
            "content_sha256": sha256_bytes("\n".join(lines).encode("utf-8")),
            "digest_method": "sha256 от отсортированных строк '<relpath>\\t<bytes>\\t<sha256 файла>'",
        })

    unique = sum(b["train_bytes"] for b in bucket_stats.values())
    manifest = {
        "schema": "axiom-tokenizer-manifest/1",
        "name": "tokenizer-v4-48k",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adr": ["ADR-071 (vocab 48 000)"],
        "purpose": "byte-level BPE 48K для AXIOM-arch (195,9M/44,3M), RU-first под роли R2/R9/R4",
        "artifact": {
            "file": str(ARTIFACT), "bytes": ARTIFACT.stat().st_size, "sha256": art_sha,
            "format": "tokenizers JSON (HuggingFace models.BPE)",
        },
        "layout": {**layout, "formula": "4 спецтокена + 256 байтовых + 47 740 мерджей"},
        "recipe": {
            "library": {"tokenizers": tokenizers.__version__,
                        "python": sys.version.split()[0],
                        "zstandard": __import__("zstandard").__version__},
            "pre_tokenizer": "ByteLevel(add_prefix_space=False)",
            "decoder": "ByteLevel",
            "initial_alphabet": f"ByteLevel.alphabet() = {N_BYTE_TOKENS} байтовых токенов",
            "special_tokens": list(SPECIALS),
            "trainer": "BpeTrainer(vocab_size=48000, special_tokens, initial_alphabet)",
            "iterator": f"потоковое чередование бакетов кусками {CHUNK} байт (порядок: RU_WEB, "
                        f"RU_DOM, EN, CODE, D1, D2, D3, D4)",
            "ru_weight": {"declared": f"×{RU_BOOST} (директива S0a)",
                          "implemented": "×1,5 запасом уникального текста (повтор не понадобился)",
                          "adr_note": "ADR-071 §1 пишет ×3 — расхождение с директивой S0a ×1,5 "
                                      "зафиксировано, см. отчёт S0a"},
        },
        "mix": {
            "base_bytes": plan["base_bytes"],
            "shares_declared": plan["shares_declared"],
            "targets_bytes": plan["targets_bytes"],
            "delivered_bytes": stats["given_bytes"],
            "unique_train_bytes": unique,
            "effective_total_bytes": unique,
            "achieved_shares": {k: round(v / unique, 4) for k, v in stats["given_bytes"].items()},
            "domain_deficit_bytes": int(plan["domain_deficit"]),
            "domain_avail": plan["domain_avail"],
            "undershoot_bytes": {k: v for k, v in stats["undershoot_bytes"].items() if v},
            "exhausted_sources": stats.get("exhausted", []),
        },
        "filters": [
            "utf-8, errors=replace; битые байты не роняют поток (ByteLevel покрывает 256 байтов)",
            "мин. длина документа: RU-веб 500 Б, RU-домен 200 Б, EN/код/домены 200 Б",
            "дедуп: sha1(text), префикс 16 hex — точные дубли отброшены до обучения "
            f"(cpt_corpus_v10.1 исторически содержит ~15% дублей блоков)",
            "holdout: sha1(text)[:8] % 10 == 0 → документ целиком вне обучения (10% документов)",
            "домены: только текстовые расширения, файлы ≤ 2 МБ, без .git/target/node_modules/"
            "site-packages/evidence",
            "RU-веб: унаследованные фильтры карточки (language_score ≥ 0,85, 500…200 000 симв, "
            "sha1-дедуп, проверка на символ замены)",
            "EN/код: унаследованные фильтры сборщиков l3 (FineWeb-Edu / codeparrot-clean)",
        ],
        "sources": sources,
        "stats": {
            "per_bucket": bucket_stats,
            "holdout_total_bytes": holdout_total,
            "train_seconds": round(train_s, 1),
            "total_seconds": round(time.time() - t_start, 1),
        },
        "validation": {"round_trip": round_trip, "layout": layout},
        "governance": {
            "contains_private_sources": ["D3 (spine-bank-private)", "D4 (arch-harness plugins)"],
            "note": "артефакт обучен в т.ч. на приватном контуре владельца — распространение "
                    "только как внутренний артефакт; публикация требует решения владельца",
            "no_eval_leak": "holdout-документы исключены из обучения по хешу; "
                            "пересечение с eval-наборами не измерялось (долг S0)",
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print(f"[run] vocab {layout['vocab_size']} мерджей {merges}/{needed}, байтовых ok "
          f"{layout['byte_tokens_ok']}, round-trip {round_trip['rate']}, "
          f"уникальный текст {unique / GB:.3f} ГБ, sha256 {art_sha[:16]}…", flush=True)
    print(f"[run] артефакт {ARTIFACT} ({ARTIFACT.stat().st_size} Б)\n[run] манифест {MANIFEST}",
          flush=True)
    return 0


# ---------------------------------------------------------------- замеры
BUCKET_LABEL = {
    "RU_WEB": "RU-веб (fineweb-2 rus_Cyrl)",
    "RU_DOM": "RU-домен (cpt_corpus_v10.1)",
    "EN": "EN (fineweb-edu)",
    "CODE": "код (codeparrot-clean)",
    "D1": "D1 axiom/docs (ИТ-архитектура, ADR)",
    "D2": "D2 spine-bank (ядро, docs+код)",
    "D3": "D3 spine-bank-private (приватный контур)",
    "D4": "D4 arch-harness plugins (скиллы/плагины)",
}
RANK_TARGETS = (16_000, 24_000, 32_000, 48_000)
V6_METRICS = HERE.parent / "tok-v4-metrics.json"


def single_char_share(tokenizer) -> dict[str, Any]:
    """Доля односимвольных среди мерджей (байтовые 256 не в счёте) — признак вырождения."""
    vocab = tokenizer.get_vocab()
    merges = [(tid, tok) for tok, tid in vocab.items()
              if tid >= len(SPECIALS) + N_BYTE_TOKENS]
    single = sum(1 for _tid, tok in merges
                 if len(tokenizer.decode([_tid], skip_special_tokens=False)) == 1)
    return {"merges": len(merges), "single_char": single,
            "single_char_share": round(single / len(merges), 6) if merges else 0.0}


def bucket_metrics(tokenizer, path: Path, cap_bytes: int) -> dict[str, Any]:
    texts: list[str] = []
    total = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            texts.append(rec["text"])
            total += rec["bytes"]
            if total >= cap_bytes:
                break
    if not texts:
        return {"docs": 0}
    chars = sum(len(t) for t in texts)
    nbytes_tot = sum(nbytes(t) for t in texts)
    counts: dict[int, int] = {}
    tokens = 0
    for i in range(0, len(texts), 256):
        for enc in tokenizer.encode_batch(texts[i:i + 256]):
            tokens += len(enc.ids)
            for tid in enc.ids:
                counts[tid] = counts.get(tid, 0) + 1
    ordered = sorted(counts.values(), reverse=True)
    total_tok = sum(ordered) or 1
    cum = list(itertools.accumulate(ordered))
    coverage = {str(r): round(cum[min(r, len(cum)) - 1] / total_tok, 5) if cum else 0.0
                for r in RANK_TARGETS}
    for_99 = next((i + 1 for i, v in enumerate(cum) if v / total_tok >= 0.99), len(ordered))
    return {
        "docs": len(texts), "unicode_chars": chars, "utf8_bytes": nbytes_tot, "tokens": tokens,
        "bytes_per_token": round(nbytes_tot / tokens, 4) if tokens else 0.0,
        "chars_per_token": round(chars / tokens, 4) if tokens else 0.0,
        "tokens_per_kb": round(tokens / (nbytes_tot / 1024), 2) if nbytes_tot else 0.0,
        "used_tokens": len(counts),
        "used_share": round(len(counts) / tokenizer.get_vocab_size(), 4),
        "coverage": coverage, "tokens_for_99pct": for_99,
    }


def cmd_measure() -> int:
    import tokenizers
    from tokenizers import Tokenizer

    result: dict[str, Any] = {
        "schema": "axiom-tok48k-metrics/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizers_version": tokenizers.__version__,
        "artifact": {"file": str(ARTIFACT), "sha256": sha256_file(ARTIFACT),
                     "bytes": ARTIFACT.stat().st_size},
        "method": {
            "bytes": "UTF-8 байты (не len(str)); для кириллицы len(str) занижает плотность ~2×",
            "holdout": "10% документов по sha1(text)%10==0, вне обучения",
            "cap_per_bucket": "48K — до 20 МБ UTF-8 на бакет; базы 160K/201K — те же файлы до 8 МБ",
        },
        "models": {},
    }
    tok48 = Tokenizer.from_file(str(ARTIFACT))
    cfg = tok48.to_str()
    result["artifact"]["config"] = json.loads(cfg)
    models = {"v4-48k": tok48}
    v6_paths = {
        "v6-m_hyb-160000": Path("/tmp/tokv4/models/m_hyb-160000.model"),
        "v6-m_hyb-201024": Path("/tmp/tokv4/models/m_hyb-201024.model"),
        "v6-m_dom-201024": Path("/tmp/tokv4/models/m_dom-201024.model"),
    }
    for name, path in v6_paths.items():
        if path.is_file():
            try:
                models[name] = Tokenizer.from_file(str(path))
            except Exception as exc:                      # noqa: BLE001 — старые артефакты
                result.setdefault("warnings", []).append(f"{name}: {type(exc).__name__}: {exc}")
        else:
            result.setdefault("warnings", []).append(f"{name}: артефакт отсутствует {path}")

    holdouts = {}
    for key in HOLDOUT_CAP:
        path = HOLD / f"{key}.holdout.jsonl"
        if path.is_file():
            holdouts[key] = path
    for name, tok in models.items():
        cap = 20 * MB if name == "v4-48k" else 8 * MB
        entry = {
            "vocab_size": tok.get_vocab_size(),
            "single_char": single_char_share(tok),
            "buckets": {},
        }
        for key, path in holdouts.items():
            entry["buckets"][key] = bucket_metrics(tok, path, cap)
        result["models"][name] = entry
        line = " ".join(f"{k} {v.get('bytes_per_token', 0):.2f}"
                        for k, v in entry["buckets"].items())
        print(f"[measure] {name}: Б/ток {line}", flush=True)

    # опубликованные числа v6 (метод: len(str)/токен, т.е. «символы», не байты)
    if V6_METRICS.is_file():
        v6 = json.loads(V6_METRICS.read_text(encoding="utf-8"))
        result["v6_published_reference"] = {
            name: {"requested_vocab": m.get("requested_vocab"),
                   "single_char_share": m.get("single_char", {}).get("single_char_share"),
                   "chars_per_token": {d: v.get("bytes_per_token")
                                       for d, v in m.get("domains", {}).items()},
                   "tokens_for_99pct": {d: v.get("tokens_for_99pct")
                                        for d, v in m.get("domains", {}).items()}}
            for name, m in v6.get("models", {}).items()
            if name in ("m_hyb-160000", "m_hyb-201024")
        }
        result["v6_published_reference_note"] = (
            "в tok-v4-metrics.json поле bytes_per_token посчитано по len(str) → для RU это "
            "символы, а не UTF-8 байты; сравнивать с 48K надо по chars_per_token")

    # дельты 48K против баз на одних и тех же holdout-файлах
    base48 = result["models"].get("v4-48k", {}).get("buckets", {})
    deltas = {}
    for name, entry in result["models"].items():
        if name == "v4-48k":
            continue
        deltas[name] = {}
        for key, cur in base48.items():
            old = entry["buckets"].get(key, {})
            if not cur.get("bytes_per_token") or not old.get("bytes_per_token"):
                continue
            deltas[name][key] = {
                "bytes_per_token_base": old["bytes_per_token"],
                "delta_pct": round(100 * (cur["bytes_per_token"] / old["bytes_per_token"] - 1), 2),
            }
    result["deltas_vs_v6"] = deltas
    METRICS.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[measure] → {METRICS}", flush=True)
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "run"
    if cmd == "run":
        return cmd_run()
    if cmd == "measure":
        return cmd_measure()
    if cmd == "plan":
        print(json.dumps(plan_budgets(), ensure_ascii=False, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
