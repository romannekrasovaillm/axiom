#!/usr/bin/env python3
"""Детерминированный сборщик срез-корпуса (H1, ``changes/3day-slice`` S0-lite).

Спецификация: ``docs/specs/HANDOFF-H1-DATA.ru.md`` §1.  Модуль собирает
документный срез из нескольких источников в jsonl-шарды по потокам ``D|W|C``,
манифест ``axiom-slice-corpus/1`` и карточку ``axiom-dataset-card/1``.

Требования и как они выполнены:

* **детерминизм** — порядок отбора задаётся ключом
  ``sha256(seed|source|relpath|index)`` (``random`` не используется: он зависит
  от версии/PYTHONHASHSEED); повторная сборка даёт побайтно те же шарды и
  манифест, кроме ``created_at``;
* **дедуп** — точный, по ``sha256(text)`` текста документа; ``duplicates_share``
  в манифесте = отброшенные дубли / прочитанные документы;
* **ротация** — шард на поток закрывается по 400 МиБ текста (константа
  :data:`SHARD_TEXT_LIMIT`, тестовый хук ``--shard-bytes``);
* **возобновляемость** — если шард уже существует и его sha256 совпадает с
  прежним манифестом, он не перезаписывается;
* **портативные пути** — в манифесте и карточке только ``~/…`` или
  относительный путь (никаких абсолютных домашних путей, ADR-014 в
  формулировке H1);
* **без зависимостей** — только stdlib; ``.jsonl.zst`` требует внешнего модуля
  (``zstandard``/``zstd``) и без него даёт внятную ошибку, а не тихий пропуск.

CLI::

    python3 tools/build_slice_corpus.py \\
        --out DIR --target-bytes N --seed 1337 \\
        --sources name=PATH:WEIGHT[:STREAM] [--sources ...]

``STREAM ∈ D|W|C``, по умолчанию ``D``.  ``PATH`` — каталог (рекурсивно
``*.jsonl``, ``*.jsonl.zst``, ``*.jsonl.gz``, ``*.txt``, ``*.md``) или файл.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

#: Схема манифеста среза-корпуса (H1 §1).
MANIFEST_SCHEMA = "axiom-slice-corpus/1"

#: Схема карточки датасета (ADR-004; H1 §1).
CARD_SCHEMA = "axiom-dataset-card/1"

#: Правило приближённого счёта токенов (H1 §1).
APPROX_TOKENS_RULE = "max(1, len(text)//4)"

#: Потоки среза (H1 §1; ``W`` — «веб/код», ``C`` — «code/контур»).
STREAMS = ("D", "W", "C")

#: Поток по умолчанию.
DEFAULT_STREAM = "D"

#: Порог ротации шарда по тексту: 400 МиБ (H1 §1).
SHARD_TEXT_LIMIT = 400 * 1024 * 1024

#: Расширения, которые считаются документами источника.
DOC_SUFFIXES = (".jsonl", ".jsonl.zst", ".jsonl.gz", ".txt", ".md")


class CorpusBuildError(RuntimeError):
    """Ошибка сборки срез-корпуса (внятная причина, ненулевой код выхода)."""


@dataclass(frozen=True)
class Source:
    """Один источник среза: имя, путь, вес и поток."""

    name: str
    raw_path: str
    path: Path
    weight: float
    stream: str
    portable: str


@dataclass(frozen=True)
class DocRef:
    """Ссылка на документ без текста (текст читается при эмиссии).

    ``offset``/``length`` — байтовые границы строки jsonl: второй проход
    читает ровно один документ, а не весь файл (на срезе ~1,9 ГБ повторное
    чтение файла на каждый документ было бы O(n²)).  Для ``.txt``/``.md``
    границы не нужны (файл целиком), для сжатых jsonl используется кэш
    распакованных документов.
    """

    source: Source
    relpath: str
    index: int
    size: int
    key: str  # sha256(seed|source|relpath|index) в hex
    offset: Optional[int] = None
    length: Optional[int] = None


@dataclass
class ShardState:
    """Накопитель одного шарда потока."""

    stream: str
    number: int
    records: int = 0
    text_bytes: int = 0
    approx_tokens: int = 0
    lines: list[str] = field(default_factory=list)


@dataclass
class StreamState:
    """Состояние потока: текущий шард и готовые шарды."""

    stream: str
    shards: list[dict[str, Any]] = field(default_factory=list)
    current: Optional[ShardState] = None
    records: int = 0
    bytes: int = 0
    approx_tokens: int = 0

    def next_number(self) -> int:
        return len(self.shards) + (1 if self.current is not None else 0) + 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _key(seed: int, source: str, relpath: str, index: int) -> str:
    """Детерминированный ключ отбора ``sha256(seed|source|relpath|index)``."""
    raw = f"{seed}|{source}|{relpath}|{index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def approx_tokens(text: str) -> int:
    """Правило H1 §1: ``max(1, len(text)//4)`` (в символах, не в байтах)."""
    return max(1, len(text) // 4)


def portable_path(raw: str) -> str:
    """Путь для манифеста/карточки: только ``~/…`` или относительный (H1 §1).

    Абсолютный путь вне домашнего каталога и вне CWD отвергается: молча
    записать его в артефакт значило бы нарушить правило переносимости.
    """
    expanded = Path(raw).expanduser()
    resolved = expanded.resolve()
    home = Path(os.path.expanduser("~")).resolve()
    try:
        return "~/" + resolved.relative_to(home).as_posix()
    except ValueError:
        pass
    try:
        rel = resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError as exc:
        raise CorpusBuildError(
            f"путь источника {raw!r} не переносим: разрешены только ~/… или "
            "путь относительно текущего каталога (H1 §1 / ADR-014)"
        ) from exc
    return rel if rel else "."


def parse_source_specs(raw_specs: Sequence[str], seed: int) -> list[Source]:
    """Разобрать ``name=PATH:WEIGHT[:STREAM]`` (``--sources`` может повторяться)."""
    sources: list[Source] = []
    seen: set[str] = set()
    for raw in raw_specs:
        if "=" not in raw:
            raise CorpusBuildError(
                f"источник {raw!r}: ожидается name=PATH:WEIGHT[:STREAM]"
            )
        name, rest = raw.split("=", 1)
        name = name.strip()
        if not name:
            raise CorpusBuildError(f"источник {raw!r}: пустое имя")
        if name in seen:
            raise CorpusBuildError(f"источник {name!r}: имя повторяется")
        seen.add(name)
        parts = rest.split(":")
        if len(parts) < 2:
            raise CorpusBuildError(
                f"источник {raw!r}: ожидается PATH:WEIGHT[:STREAM]"
            )
        if parts[-1] in STREAMS and len(parts) >= 3:
            stream = parts[-1]
            weight_raw = parts[-2]
            path_raw = ":".join(parts[:-2])
        else:
            stream = DEFAULT_STREAM
            weight_raw = parts[-1]
            path_raw = ":".join(parts[:-1])
        if not path_raw:
            raise CorpusBuildError(f"источник {raw!r}: пустой путь")
        try:
            weight = float(weight_raw)
        except ValueError as exc:
            raise CorpusBuildError(
                f"источник {raw!r}: вес {weight_raw!r} не число"
            ) from exc
        if not weight > 0:
            raise CorpusBuildError(f"источник {raw!r}: вес должен быть > 0")
        path = Path(path_raw).expanduser()
        if not path.exists():
            raise CorpusBuildError(f"источник {raw!r}: путь не найден: {path_raw}")
        portable = portable_path(path_raw)
        sources.append(
            Source(
                name=name,
                raw_path=path_raw,
                path=path,
                weight=weight,
                stream=stream,
                portable=portable,
            )
        )
    if not sources:
        raise CorpusBuildError("не задан ни один источник")
    return sources


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CorpusBuildError(
            f"{path}: файл не в UTF-8 — текстовый источник обязан быть UTF-8"
        ) from exc


def _decompress(path: Path) -> str:
    """Распаковать ``.jsonl.zst``/``.jsonl.gz``; без модуля — внятная ошибка."""
    raw = path.read_bytes()
    if path.name.endswith(".gz"):
        try:
            return gzip.decompress(raw).decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CorpusBuildError(f"{path}: не удалось распаковать gzip") from exc
    if path.name.endswith(".zst"):
        try:
            import zstandard  # type: ignore
        except ImportError:
            try:
                import zstd  # type: ignore
            except ImportError as exc:
                raise CorpusBuildError(
                    f"{path}: для .jsonl.zst нужен модуль zstandard или zstd; "
                    "модуль недоступен — распакуйте источник заранее"
                ) from exc
            try:
                return zstd.uncompress(raw).decode("utf-8")  # type: ignore[attr-defined]
            except Exception as exc2:  # pragma: no cover - зависит от модуля
                raise CorpusBuildError(f"{path}: не удалось распаковать zstd") from exc2
        try:
            dctx = zstandard.ZstdDecompressor()
            return dctx.decompress(raw).decode("utf-8")
        except Exception as exc:  # pragma: no cover - зависит от контента
            raise CorpusBuildError(f"{path}: не удалось распаковать zstd") from exc
    raise CorpusBuildError(f"{path}: неизвестное сжатие")


def _document_from_jsonl_line(line: str, where: str) -> str:
    """Текст документа из одной jsonl-строки (H1 §1: text → content → объект)."""
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        raise CorpusBuildError(f"{where} — невалидный JSON: {exc.msg}") from exc
    if isinstance(payload, dict):
        if isinstance(payload.get("text"), str):
            return payload["text"]
        if isinstance(payload.get("content"), str):
            return payload["content"]
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _documents_from_text(text: str, *, jsonl: bool) -> Iterator[str]:
    """Документы одного файла: для jsonl — по строкам, иначе файл целиком."""
    if not jsonl:
        yield text
        return
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        yield _document_from_jsonl_line(line, f"jsonl: строка {lineno}")


def iter_source_files(src: Source) -> list[tuple[str, Path]]:
    """Файлы источника с относительными путями (детерминированный порядок)."""
    if src.path.is_file():
        return [(src.path.name, src.path)]
    files: list[tuple[str, Path]] = []
    for path in sorted(src.path.rglob("*")):
        if path.is_file() and path.name.endswith(DOC_SUFFIXES):
            files.append((path.relative_to(src.path).as_posix(), path))
    return files


def _scan_plain_jsonl(src: Source, relpath: str, path: Path, seed: int) -> list[DocRef]:
    """Первый проход по несжатому jsonl: смещения строк + ключи отбора."""
    refs: list[DocRef] = []
    offset = 0
    index = 0
    lineno = 0
    with open(path, "rb") as handle:
        while True:
            raw = handle.readline()
            if not raw:
                break
            lineno += 1
            line_offset = offset
            offset += len(raw)
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CorpusBuildError(
                    f"{path}: строка {lineno} не в UTF-8 — jsonl обязан быть UTF-8"
                ) from exc
            if not line.strip():
                continue
            doc = _document_from_jsonl_line(line, f"{path}: строка {lineno}")
            refs.append(
                DocRef(
                    source=src,
                    relpath=relpath,
                    index=index,
                    size=len(doc.encode("utf-8")),
                    key=_key(seed, src.name, relpath, index),
                    offset=line_offset,
                    length=len(raw),
                )
            )
            index += 1
    return refs


def scan_source(src: Source, seed: int) -> list[DocRef]:
    """Первый проход: метаданные документов без хранения текстов."""
    refs: list[DocRef] = []
    for relpath, path in iter_source_files(src):
        if path.name.endswith(".jsonl"):
            refs.extend(_scan_plain_jsonl(src, relpath, path, seed))
            continue
        if path.name.endswith((".jsonl.zst", ".jsonl.gz")):
            docs = list(_documents_from_text(_decompress(path), jsonl=True))
        else:
            docs = [_read_text_file(path)]
        for index, doc in enumerate(docs):
            refs.append(
                DocRef(
                    source=src,
                    relpath=relpath,
                    index=index,
                    size=len(doc.encode("utf-8")),
                    key=_key(seed, src.name, relpath, index),
                )
            )
    refs.sort(key=lambda ref: (ref.key, ref.relpath, ref.index))
    return refs


def read_document(ref: DocRef, cache: Optional[dict[Path, list[str]]] = None) -> str:
    """Второй проход: текст конкретного документа по ссылке (без чтения файла)."""
    path = ref.source.path if ref.source.path.is_file() else ref.source.path / ref.relpath
    if path.name.endswith((".jsonl.zst", ".jsonl.gz")):
        # Сжатый jsonl: распаковываем файл один раз и кэшируем документы.
        cache = cache if cache is not None else {}
        if path not in cache:
            cache[path] = list(_documents_from_text(_decompress(path), jsonl=True))
        docs = cache[path]
        if ref.index >= len(docs):
            raise CorpusBuildError(
                f"{path}: документ #{ref.index} исчез между проходами (источник изменён)"
            )
        return docs[ref.index]
    if ref.offset is not None and path.name.endswith(".jsonl"):
        with open(path, "rb") as handle:
            handle.seek(ref.offset)
            raw = handle.read(ref.length if ref.length is not None else -1)
        return _document_from_jsonl_line(
            raw.decode("utf-8"), f"{path}: документ #{ref.index}"
        )
    # .txt/.md — один документ на файл.
    return _read_text_file(path)


def _previous_manifest(out_dir: Path) -> dict[str, Any]:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _previous_shard_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    streams = manifest.get("streams")
    if not isinstance(streams, dict):
        return hashes
    for state in streams.values():
        if not isinstance(state, dict):
            continue
        for shard in state.get("shards", []) or []:
            if isinstance(shard, dict) and isinstance(shard.get("file"), str):
                hashes[shard["file"]] = str(shard.get("sha256", ""))
    return hashes


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _flush_shard(state: StreamState, out_dir: Path, previous: dict[str, str]) -> None:
    shard = state.current
    if shard is None or not shard.lines:
        return
    relative = f"{state.stream}/shard-{shard.number:05d}.jsonl"
    payload = "".join(shard.lines).encode("utf-8")
    digest = _sha256_bytes(payload)
    path = out_dir / relative
    resume = (
        path.exists()
        and previous.get(relative) == digest
        and _sha256_bytes(path.read_bytes()) == digest
    )
    if not resume:
        _write_atomic(path, payload)
    state.shards.append(
        {
            "file": relative,
            "bytes": len(payload),
            "sha256": digest,
            "records": shard.records,
            "approx_tokens": shard.approx_tokens,
        }
    )
    state.current = None


def _emit_document(
    state: StreamState,
    out_dir: Path,
    previous: dict[str, str],
    text: str,
    shard_limit: int,
) -> None:
    size = len(text.encode("utf-8"))
    if state.current is not None:
        current = state.current
        if current.text_bytes > 0 and current.text_bytes + size > shard_limit:
            _flush_shard(state, out_dir, previous)
    if state.current is None:
        state.current = ShardState(stream=state.stream, number=state.next_number())
    current = state.current
    current.lines.append(
        json.dumps({"text": text}, ensure_ascii=False) + "\n"
    )
    current.records += 1
    current.text_bytes += size
    current.approx_tokens += approx_tokens(text)
    state.records += 1
    state.bytes += size
    state.approx_tokens += approx_tokens(text)


def build_corpus(
    *,
    out_dir: Path,
    target_bytes: int,
    seed: int,
    sources: Sequence[Source],
    name: Optional[str] = None,
    license_name: str = "internal",
    shard_limit: int = SHARD_TEXT_LIMIT,
    created_at: Optional[str] = None,
) -> dict[str, Any]:
    """Собрать корпус; вернуть манифест (он же пишется на диск)."""
    if target_bytes <= 0:
        raise CorpusBuildError("--target-bytes должен быть > 0")
    if shard_limit <= 0:
        raise CorpusBuildError("--shard-bytes должен быть > 0")
    out_dir.mkdir(parents=True, exist_ok=True)
    previous_hashes = _previous_shard_hashes(_previous_manifest(out_dir))

    total_weight = sum(src.weight for src in sources)
    quotas = {
        src.name: int(target_bytes * src.weight / total_weight) for src in sources
    }

    states: dict[str, StreamState] = {
        stream: StreamState(stream=stream) for stream in STREAMS
    }
    source_stats = {
        src.name: {"name": src.name, "path": src.portable, "weight": src.weight,
                   "stream": src.stream, "records": 0, "bytes": 0}
        for src in sources
    }

    seen_hashes: set[str] = set()
    read_count = 0
    dropped = 0
    read_cache: dict[Path, list[str]] = {}

    for src in sources:
        quota = quotas[src.name]
        if quota <= 0:
            continue
        refs = scan_source(src, seed)
        emitted = 0
        state = states[src.stream]
        for ref in refs:
            if emitted >= quota:
                break
            text = read_document(ref, read_cache)
            read_count += 1
            digest = _sha256_text(text)
            if digest in seen_hashes:
                dropped += 1
                continue
            seen_hashes.add(digest)
            _emit_document(state, out_dir, previous_hashes, text, shard_limit)
            emitted += len(text.encode("utf-8"))
            source_stats[src.name]["records"] += 1
            source_stats[src.name]["bytes"] += len(text.encode("utf-8"))

    for stream in STREAMS:
        _flush_shard(states[stream], out_dir, previous_hashes)

    duplicates_share = (dropped / read_count) if read_count else 0.0
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "target_bytes": target_bytes,
        "duplicates_share": round(duplicates_share, 6),
        "approx_tokens_rule": APPROX_TOKENS_RULE,
        "sources": [source_stats[src.name] for src in sources],
        "streams": {
            stream: {
                "records": states[stream].records,
                "bytes": states[stream].bytes,
                "approx_tokens": states[stream].approx_tokens,
                "shards": states[stream].shards,
            }
            for stream in STREAMS
            if states[stream].shards
        },
    }
    _write_atomic(
        out_dir / "manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )

    card = {
        "schema": CARD_SCHEMA,
        "name": name or out_dir.name,
        "license": license_name,
        "provenance": (
            "детерминированная сборка tools/build_slice_corpus.py; "
            f"seed={seed}; состав и sha256 шардов — в manifest.json"
        ),
        # H1 §1: «в карточке duplicates_share = отброшено / прочитано» —
        # дублируем в карточке рядом с манифестом (карточка без текстов).
        "duplicates_share": round(duplicates_share, 6),
        "no_text_included": True,
    }
    _write_atomic(
        out_dir / "card.json",
        (json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Детерминированный сборщик срез-корпуса (H1 §1)",
    )
    parser.add_argument("--out", required=True, help="каталог вывода")
    parser.add_argument("--target-bytes", type=int, required=True,
                        help="целевой объём текста в байтах UTF-8")
    parser.add_argument("--seed", type=int, default=1337, help="сид отбора")
    parser.add_argument(
        "--sources",
        nargs="+",
        action="append",
        required=True,
        metavar="name=PATH:WEIGHT[:STREAM]",
        help="источник (можно указывать несколько значений и повторять флаг)",
    )
    parser.add_argument("--name", default=None, help="имя датасета в карточке")
    parser.add_argument(
        "--license", default="internal", help="лицензия в карточке (internal)"
    )
    parser.add_argument(
        "--shard-bytes",
        type=int,
        default=SHARD_TEXT_LIMIT,
        help="порог ротации шарда по тексту (по умолчанию 400 МиБ; тестовый хук)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    flattened: list[str] = []
    for group in args.sources:
        flattened.extend(group)
    try:
        sources = parse_source_specs(flattened, args.seed)
        manifest = build_corpus(
            out_dir=Path(args.out).expanduser(),
            target_bytes=args.target_bytes,
            seed=args.seed,
            sources=sources,
            name=args.name,
            license_name=args.license,
            shard_limit=args.shard_bytes,
        )
    except CorpusBuildError as exc:
        print(f"build_slice_corpus: {exc}", file=sys.stderr)
        return 2
    streams = manifest.get("streams", {})
    total_records = sum(s["records"] for s in streams.values())
    total_bytes = sum(s["bytes"] for s in streams.values())
    print(
        f"build_slice_corpus: {total_records} документов, {total_bytes} Б текста, "
        f"дубли {manifest['duplicates_share']:.4f}, шарды "
        + ", ".join(
            f"{name}:{len(state['shards'])}" for name, state in streams.items()
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
