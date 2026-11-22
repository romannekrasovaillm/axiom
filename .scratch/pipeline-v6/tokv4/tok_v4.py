#!/usr/bin/env python3
"""Токенизатор v4 (201 024): подготовка 4-доменного корпуса, обучение BPE, замер.

Линза 2/8 (`docs/adr/ADR-064` — vocab 201 024 = 4 спец + 256 байтовых + 200 764 мерджа).

Источники (только то, что реально есть на диске; размеры — замер, не оценка):

  D1 «агентная архитектура»  ~/gb10-shared/datasets/cpt_corpus_v10.1.txt
     50 000 карточек концептов (RU), families: Agentic Capabilities, Multi-Agent, RAG, RL.
     Это ТОТ ЖЕ файл, что поток R рецепта `tools/bpe_train_ru.py` (×3).
  D2 «научные статьи»        ~/gb10-shared/cold/translations/0000_unsorted/*.docx
     RU-переводы arXiv-статей (docx); текст достаётся stdlib zipfile+regex (без lib-зависимостей).
  D3 «ИТ-архитектура»        ~/.../Документы/ARXIV/ insights/**  (фильтр по содержанию)
     Корпоративная/ИТ-архитектура (материалы ДКА, EA_2030, интеграционные заметки).
     Отдельного корпуса ИТ-архитектуры НЕТ — это [gap], зона названа "proxy".
  D4 «ArchSpine»             репозиторий axiom: docs/ model/ changes/ tools/ net/ … *.md
     (evidence/ ИСКЛЮЧЁН: это синтетические копии docs/ — дублирование частот;
      .scratch/ исключён как рабочий мусор).

Рецепт обучения — 1:1 `tools/bpe_train.py`: byte-level BPE, спецтокены
`<pad> <bos> <eos> <|code|>`, 256 байтовых в начале, `ByteLevel(add_prefix_space=False)`,
`initial_alphabet`. Артефакт — `tokenizer.model` (JSON HF tokenizers) + манифест.

CLI::

    python .scratch/pipeline-v6/tokv4/tok_v4.py prep
    python .scratch/pipeline-v6/tokv4/tok_v4.py train --mix m_old  --vocab 201024
    python .scratch/pipeline-v6/tokv4/tok_v4.py train --mix m_dom  --vocab 201024
    python .scratch/pipeline-v6/tokv4/tok_v4.py train --mix m_hyb  --vocab 201024
    python .scratch/pipeline-v6/tokv4/tok_v4.py train --mix m_hyb  --vocab 160000
    python .scratch/pipeline-v6/tokv4/tok_v4.py train --mix m_hyb  --vocab 64000
    python .scratch/pipeline-v6/tokv4/tok_v4.py measure --out .scratch/pipeline-v6/tok-v4-metrics.json

Артефакты — в /tmp/tokv4 (бинари в git не кладём; хеши — в манифесте).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Iterator, Sequence

HOME = Path(os.path.expanduser("~"))
WORK = Path(os.environ.get("TOKV4_WORK", "/tmp/tokv4"))
CORPUS_DIR = WORK / "corpus"
MODEL_DIR = WORK / "models"

REPO = Path(__file__).resolve().parents[3]

#: Уже нарезанные F-bpe сэмплы (`.scratch/moe-vocab/F-bpe.md`): W = FineWeb-Edu,
#: C = код.  Переиспользуются, чтобы числа были сравнимы с таблицей канона v2.
FBPE = Path("/tmp/f-bpe-corpus")
W_SAMPLE = FBPE / "train-en.jsonl"
C_SAMPLE = FBPE / "train-code.jsonl"
W_HOLDOUT = FBPE / "holdout-en.jsonl"

D1_SRC = HOME / "gb10-shared/datasets/cpt_corpus_v10.1.txt"
D2_DIR = HOME / "gb10-shared/cold/translations/0000_unsorted"
INSIGHTS = HOME / "gb10-shared/cold/translations/Документы/ARXIV/ insights"
D3_ROOTS = [INSIGHTS / "Демидов"]

REPO_MD_ROOTS = ["docs", "model", "changes", "tools", "net", "data", "ops", "contracts",
                 "clients", "README.md", "ARCHITECTURE-SPINE.md", "AGENTS.md"]
REPO_MD_SKIP = ("evidence/", ".scratch/", "node_modules/", "__pycache__/")

SPECIALS = ("<pad>", "<bos>", "<eos>", "<|code|>")
N_BYTE_TOKENS = 256
MB = 1024 * 1024

#: Доли миксов (по символам).  `m_old` — прежний микс F-bpe/canon v2 (W .657 / C .117 /
#: R .226, R = cpt_corpus×3).  `m_dom` — только 4 домена, доли по доступному объёму.
#: `m_hyb` — рекомендация: прежний микс + доменная страта 20%.
MIXES: dict[str, dict[str, float]] = {
    "m_old": {"W": 0.657, "C": 0.117, "D1": 0.226},
    "m_dom": {"D1": 0.45, "D2": 0.50, "D3": 0.04, "D4": 0.01},
    "m_hyb": {"W": 0.50, "C": 0.09, "D1": 0.18, "D2": 0.19, "D3": 0.03, "D4": 0.01},
}
#: Переприсэмпл домена (дублирование документов) — так же, как RU×3 в v2.
OVERSAMPLE: dict[str, int] = {"D4": 3}


# --------------------------------------------------------------------------- #
# Извлечение текста
# --------------------------------------------------------------------------- #
DOCX_TAG = re.compile(r"<[^>]+>")
DOCX_PARA = re.compile(r"<w:p[ >]")


def docx_text(path: Path) -> str:
    """Текст .docx без зависимостей: word/document.xml → строки по абзацам."""
    try:
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", "replace")
    except (KeyError, zipfile.BadZipFile, OSError):
        return ""
    text = DOCX_PARA.sub("\n", xml)
    text = DOCX_TAG.sub("", text)
    return (text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                .replace("&quot;", '"').replace("&apos;", "'"))


def iter_d1() -> Iterator[tuple[str, str]]:
    text = D1_SRC.read_text(encoding="utf-8", errors="replace")
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if len(block) >= 40:
            yield "d1", block


def iter_d2() -> Iterator[tuple[str, str]]:
    for path in sorted(D2_DIR.glob("*.docx")):
        body = docx_text(path)
        if len(body) >= 400:
            yield str(path), body


D3_KEYWORD = re.compile(
    r"(?i)архитектур|TOGAF|ИТ-ландшафт|ландшафт[а-я]*\s+ИТ|интеграционн|микросервис|"
    r"корпоративн[а-я]*\s+архитектур|enterprise\s+architect|бизнес-архитектур|"
    r"целев[а-я]*\s+архитектур|архитектурн[а-я]*\s+решен"
)


def iter_d3() -> Iterator[tuple[str, str]]:
    for root in D3_ROOTS:
        for path in sorted(root.rglob("*")):
            sp = str(path)
            if not path.is_file() or "/архив/" in sp or "_archive" in sp or "/_архив/" in sp:
                continue
            try:
                if path.stat().st_size > 3 * MB:
                    continue
            except OSError:
                continue
            suffix = path.suffix.lower()
            if suffix in {".md", ".txt"}:
                body = path.read_text(encoding="utf-8", errors="replace")
            elif suffix == ".docx":
                body = docx_text(path)
            else:
                continue
            if len(body) < 400:
                continue
            # отбор по содержанию: домен ИТ/корпоративной архитектуры
            if not D3_KEYWORD.search(body[:6000]) and not D3_KEYWORD.search(path.name):
                continue
            yield str(path), body


def iter_d4() -> Iterator[tuple[str, str]]:
    files: list[Path] = []
    for rel in REPO_MD_ROOTS:
        target = REPO / rel
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.md")))
    for path in sorted(set(files)):
        rel = str(path.relative_to(REPO))
        if any(skip in rel for skip in REPO_MD_SKIP):
            continue
        body = path.read_text(encoding="utf-8", errors="replace")
        if len(body) >= 200:
            yield rel, body


SOURCES: dict[str, dict[str, Any]] = {
    "D1": {"name": "агентная архитектура", "kind": "настоящий корпус", "iter": iter_d1},
    "D2": {"name": "научные статьи (RU-переводы arXiv)", "kind": "настоящий корпус", "iter": iter_d2},
    "D3": {"name": "ИТ-архитектура", "kind": "proxy (своего корпуса нет — [gap])", "iter": iter_d3},
    "D4": {"name": "ArchSpine (репозиторий)", "kind": "настоящий корпус", "iter": iter_d4},
}


# --------------------------------------------------------------------------- #
# prep: домены → jsonl + holdout + манифест
# --------------------------------------------------------------------------- #
def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cmd_prep(args: argparse.Namespace) -> int:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "holdout_mod": 10, "domains": {}}
    for key, spec in SOURCES.items():
        started = time.time()
        seen: set[str] = set()
        train_path = CORPUS_DIR / f"{key}.train.jsonl"
        hold_path = CORPUS_DIR / f"{key}.holdout.jsonl"
        n_docs = n_train = n_hold = n_dup = 0
        chars_train = chars_hold = 0
        with open(train_path, "w", encoding="utf-8") as tr, open(hold_path, "w", encoding="utf-8") as ho:
            for src, text in spec["iter"]():
                n_docs += 1
                h = doc_hash(text)
                if h in seen:  # дедуп: в 0000_unsorted есть точные копии переводов
                    n_dup += 1
                    continue
                seen.add(h)
                bucket = int(h[:8], 16) % 10  # документ целиком в train ИЛИ в holdout
                rec = json.dumps({"src": src, "sha256": h, "chars": len(text), "text": text},
                                 ensure_ascii=False)
                if bucket == 0:
                    ho.write(rec + "\n")
                    n_hold += 1
                    chars_hold += len(text)
                else:
                    tr.write(rec + "\n")
                    n_train += 1
                    chars_train += len(text)
        manifest["domains"][key] = {
            "name": spec["name"], "kind": spec["kind"],
            "docs": n_docs, "dups": n_dup, "train_docs": n_train, "holdout_docs": n_hold,
            "train_chars": chars_train, "holdout_chars": chars_hold,
            "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "holdout_sha256": hashlib.sha256(hold_path.read_bytes()).hexdigest(),
            "train_jsonl": str(train_path), "holdout_jsonl": str(hold_path),
            "elapsed_s": round(time.time() - started, 1),
        }
        print(f"[prep] {key}: doc {n_docs} (дублей {n_dup}), train {n_train} "
              f"({chars_train / MB:.1f} МиБ), holdout {n_hold} ({chars_hold / MB:.1f} МиБ), "
              f"{manifest['domains'][key]['elapsed_s']} с", flush=True)
    # W/C — готовые сэмплы F-bpe (для сравнимости с таблицей канона v2).
    for key, path, hold in (("W", W_SAMPLE, W_HOLDOUT), ("C", C_SAMPLE, None)):
        chars = docs = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                chars += len(json.loads(line)["text"])
                docs += 1
        entry = {"name": {"W": "веб EN (FineWeb-Edu)", "C": "код"}[key],
                 "kind": "сэмпл F-bpe (переиспользован)", "docs": docs, "train_chars": chars,
                 "train_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                 "train_jsonl": str(path)}
        if hold is not None:
            chars_h = docs_h = 0
            with open(hold, encoding="utf-8") as fh:
                for line in fh:
                    chars_h += len(json.loads(line)["text"])
                    docs_h += 1
            entry.update(holdout_docs=docs_h, holdout_chars=chars_h,
                         holdout_sha256=hashlib.sha256(Path(hold).read_bytes()).hexdigest(),
                         holdout_jsonl=str(hold))
        manifest["domains"][key] = entry
        print(f"[prep] {key}: {entry['docs']} док, {chars / MB:.1f} МиБ", flush=True)
    out = CORPUS_DIR / "corpus-manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[prep] манифест: {out}")
    return 0


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def load_texts(domain: str, limit_chars: int) -> list[str]:
    path = CORPUS_DIR / f"{domain}.train.jsonl"
    texts: list[str] = []
    total = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            text = json.loads(line)["text"]
            texts.append(text)
            total += len(text)
            if total >= limit_chars:
                break
    return texts


def cmd_train(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    mix = MIXES[args.mix]
    oversample = dict(OVERSAMPLE)
    for item in (args.oversample or []):
        key, _, value = item.partition("=")
        oversample[key.strip()] = int(value)
    total_chars = int(args.total_mb * MB)
    print(f"[train] микс {args.mix} {mix}, переприсэмпл {oversample}, "
          f"цель {args.total_mb:.0f} МиБ символов", flush=True)
    texts: list[str] = []
    effective: dict[str, int] = {}
    for domain, share in mix.items():
        budget = int(total_chars * share)
        if domain == "W" or domain == "C":
            chunk = []
            src = {"W": W_SAMPLE, "C": C_SAMPLE}[domain]
            with open(src, encoding="utf-8") as fh:
                total = 0
                for line in fh:
                    text = json.loads(line)["text"]
                    chunk.append(text)
                    total += len(text)
                    if total >= budget:
                        break
        else:
            chunk = load_texts(domain, budget)
        over = oversample.get(domain, 1)
        chunk = chunk * over
        chars = sum(len(t) for t in chunk)
        effective[domain] = chars
        texts.extend(chunk)
        print(f"[train]   {domain}: {len(chunk)} док × {over} = {chars / MB:.1f} МиБ симв", flush=True)
    total_eff = sum(effective.values())
    trainer = trainers.BpeTrainer(
        vocab_size=int(args.vocab),
        special_tokens=list(SPECIALS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    started = time.time()
    tokenizer.train_from_iterator(texts, trainer)
    elapsed = time.time() - started
    vocab = tokenizer.get_vocab()
    merges = len(vocab) - len(SPECIALS) - N_BYTE_TOKENS
    needed = int(args.vocab) - len(SPECIALS) - N_BYTE_TOKENS
    layout = {
        "vocab_size": len(vocab),
        "requested": int(args.vocab),
        "specials": {name: vocab.get(name) for name in SPECIALS},
        "byte_tokens": [len(SPECIALS), len(SPECIALS) + N_BYTE_TOKENS - 1],
        "merges": merges,
        "merges_needed": needed,
        "reserved": max(0, needed - merges),
        "shortfall": needed - merges,
    }
    # round-trip на выборке микса (критерий 9 скелета ≥ 99,5%)
    step = max(1, len(texts) // 2000)
    probe = texts[::step][:2000]
    ok = sum(1 for t in probe if tokenizer.decode(tokenizer.encode(t).ids,
                                                  skip_special_tokens=False) == t)
    round_trip = {"docs": len(probe), "ok": ok, "rate": round(ok / len(probe), 6)}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    os_tag = ("-os" + "_".join(sorted(i.replace("=", "") for i in args.oversample))
              if args.oversample else "")
    name = f"{args.mix}-{int(args.vocab)}" + os_tag
    artifact = MODEL_DIR / f"{name}.model"
    tokenizer.save(str(artifact))
    payload = {
        "schema": "axiom-tokv4-experiment/1",
        "name": name, "mix": args.mix, "mix_shares": mix, "oversample": oversample,
        "requested_vocab": int(args.vocab),
        "chars_by_domain": effective, "chars_total": total_eff, "docs_total": len(texts),
        "elapsed_s": round(elapsed, 1), "layout": layout, "round_trip": round_trip,
        "tokenizers_version": __import__("tokenizers").__version__,
        "artifact": str(artifact), "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (MODEL_DIR / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(f"[train] {name}: vocab {len(vocab)} мерджей {merges} (нужно {needed}, "
          f"reserved {layout['reserved']}), round-trip {round_trip['rate']}, {elapsed:.0f} с",
          flush=True)
    return 0


# --------------------------------------------------------------------------- #
# measure: плотность по каждому домену отдельно
# --------------------------------------------------------------------------- #
def single_char_share(tokenizer: Any) -> dict[str, Any]:
    """Доля односимвольных токенов среди МЕРДЖЕЙ (байтовые 256 — не в счёте).

    «Односимвольный» = декодируется в строку длиной 1 кодпойнт.  Рост доли —
    признак вырождения словаря (мерджи уходят в отдельные символы, а не в
    слоги/слова).  Порог AS-2 ADR-064: доля не растёт относительно 160K.
    """
    vocab = tokenizer.get_vocab()
    # Строка словаря — это GPT-2 byte-level представление ("Ġ", "Ð°"), поэтому
    # длину символа считаем по ДЕКОДУ токена, а не по длине записи словаря.
    ids = sorted(i for i in vocab.values() if i >= len(SPECIALS) + N_BYTE_TOKENS)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    one = 0
    for token_id in ids:
        if len(tokenizer.decode([token_id], skip_special_tokens=False)) == 1:
            one += 1
    del decoded
    return {"merges": len(ids), "single_char": one,
            "single_char_share": round(one / len(ids), 6) if ids else 0.0}


def domain_metrics(tokenizer: Any, domain: str, files: Sequence[Path]) -> dict[str, Any]:
    texts: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                texts.append(json.loads(line)["text"])
    if not texts:
        return {"docs": 0}
    chars = sum(len(t) for t in texts)
    enc = tokenizer.encode_batch(texts)
    tokens = sum(len(e.ids) for e in enc)
    counts: dict[int, int] = {}
    for e in enc:
        for tid in e.ids:
            counts[tid] = counts.get(tid, 0) + 1
    ordered = sorted(counts.values(), reverse=True)
    total = sum(ordered)
    cum = 0
    coverage: dict[str, Any] = {}
    running = 0
    targets = {32000, 48000, 64000, 96000, 128000, 160000, 201024}
    for rank, value in enumerate(ordered, start=1):
        running += value
        if rank in targets:
            coverage[str(rank)] = round(running / total, 5) if total else 0.0
    for rank in targets:  # ранг за пределами употребления — покрытие 1.0
        coverage.setdefault(str(rank), round(min(1.0, running / total), 5) if total else 0.0)
    c99 = next((i + 1 for i, v in enumerate(
        __import__("itertools").accumulate(ordered)) if v / total >= 0.99), len(ordered))
    return {
        "docs": len(texts), "chars": chars, "tokens": tokens,
        "bytes_per_token": round(chars / tokens, 4) if tokens else 0.0,
        "tokens_per_kb": round(tokens / (chars / 1024), 2) if chars else 0.0,
        "used_tokens": len(counts), "used_share": round(len(counts) / tokenizer.get_vocab_size(), 4),
        "coverage": coverage, "tokens_for_99pct": c99,
    }


def cmd_measure(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    corpus_manifest = CORPUS_DIR / "corpus-manifest.json"
    results: dict[str, Any] = {
        "schema": "axiom-tokv4-metrics/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer_version": __import__("tokenizers").__version__,
        "mixes": MIXES, "oversample_default": OVERSAMPLE,
        "corpora": json.loads(corpus_manifest.read_text(encoding="utf-8"))
        if corpus_manifest.is_file() else {},
        "models": {}}
    manifests = sorted(MODEL_DIR.glob("*.json"))
    if args.only:
        manifests = [p for p in manifests if args.only in p.name]
    holdouts = {
        "D1": [CORPUS_DIR / "D1.holdout.jsonl"],
        "D2": [CORPUS_DIR / "D2.holdout.jsonl"],
        "D3": [CORPUS_DIR / "D3.holdout.jsonl"],
        "D4": [CORPUS_DIR / "D4.holdout.jsonl"],
        "W": [W_HOLDOUT],
        "C": [CORPUS_DIR / "C.holdout.jsonl"],
    }
    for path in manifests:
        meta = json.loads(path.read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(meta["artifact"])
        entry = {"mix": meta["mix"], "requested_vocab": meta["requested_vocab"],
                 "layout": meta["layout"], "round_trip": meta["round_trip"],
                 "artifact": meta["artifact"], "artifact_sha256": meta["artifact_sha256"],
                 "single_char": single_char_share(tokenizer), "domains": {}}
        for domain, files in holdouts.items():
            if not any(Path(f).is_file() for f in files):
                continue
            entry["domains"][domain] = domain_metrics(tokenizer, domain, files)
        results["models"][meta["name"]] = entry
        line = " ".join(f"{d} {v.get('bytes_per_token', 0):.3f}" for d, v in entry["domains"].items())
        print(f"[measure] {meta['name']}: Б/ток {line}", flush=True)
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = REPO / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[measure] → {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep").set_defaults(func=cmd_prep)
    tr = sub.add_parser("train")
    tr.add_argument("--mix", choices=sorted(MIXES), required=True)
    tr.add_argument("--vocab", type=int, default=201024)
    tr.add_argument("--total-mb", type=float, default=550.0,
                    help="бюджет символов микса (МиБ); пока не исчерпан — по доле домена")
    tr.add_argument("--oversample", nargs="*", default=None,
                    help="переприсэмпл домена, напр. D3=8 D4=16 (дублирование документов)")
    tr.set_defaults(func=cmd_train)
    me = sub.add_parser("measure")
    me.add_argument("--out", default="")
    me.add_argument("--only", default="")
    me.set_defaults(func=cmd_measure)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
