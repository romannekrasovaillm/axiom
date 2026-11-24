"""Приёмка стыка S0-lite: ``build_slice_corpus`` → ``pretokenize`` (H6).

Источник истины — ``docs/specs/HANDOFF-H6-S0-STYK.ru.md`` §2/§3. Проверяется:

* **fallback-манифест** — ``load_corpus_shards`` читает plain-шарды срез-корпуса
  из корневого ``manifest.json`` схемы ``axiom-slice-corpus/1``, когда
  ``<S>/manifest-<s>.json`` нет; счётчики ``records``/``bytes`` — из манифеста;
* **приоритет** — при наличии ``manifest-<s>.json`` поведение прежнее (контракт
  ``prep_pretrain``), корневой манифест его не подменяет;
* **чтец шардов** — ``iter_shard_texts`` отдаёт тексты из plain ``.jsonl`` и
  ``.jsonl.gz``; невалидная строка — пустая, а не падение; пустые строки
  пропускаются;
* **отказы** — отсутствующий файл из манифеста, чужая схема и полное
  отсутствие манифестов — ``CorpusError``, а не тихий пропуск;
* **CLI-стык** — при доступном ``tokenizers`` прогон ``tools/pretokenize.py``
  поверх plain-среза даёт ``tokens/D/shard-*.bin`` и ``manifest-d.json``;
  без библиотеки тест скипается с причиной (H6 §3).

Фикстуры синтетические (``tmp_path``), канонический диск не трогается.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:  # запуск и как скрипта, и как модуля тестов
    sys.path.insert(0, str(TOOLS_DIR))

import bpe_train  # noqa: E402

#: Поток среза-корпуса H1 (S0-lite): plain-шарды и один корневой манифест.
STREAM = "D"

#: Документы фикстуры: кириллица + ASCII, чтобы UTF-8-путь был не вакуумным.
DOCS = [
    "Первый документ среза: стык build_slice_corpus → pretokenize без адаптеров.",
    "Second document: plain jsonl shard of stream D, no compression at all.",
    "Третий документ — кириллица и ASCII вместе: data pipeline H6.",
]

#: Словарь фикстуры = 4 спец + 256 байтовых токенов: 0 мерджей, раскладка полная.
MINIMAL_VOCAB = 4 + 256


# --------------------------------------------------------------------------- #
# Фикстуры срез-корпуса (та же форма, что у build_slice_corpus.py)
# --------------------------------------------------------------------------- #


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_slice_corpus(root: Path, *, stream: str = STREAM) -> tuple[Path, dict]:
    """Срез-корпус ровно в форме ``tools/build_slice_corpus.py`` (H1 §1).

    Шард — plain ``<S>/shard-00001.jsonl``; манифест — один корневой
    ``manifest.json`` схемы ``axiom-slice-corpus/1``, где ``file`` записан как
    ``"<S>/shard-…jsonl"`` — именно так его пишет сборщик.
    """
    stream_dir = root / stream
    payload = "".join(
        json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in DOCS
    ).encode("utf-8")
    shard_path = stream_dir / "shard-00001.jsonl"
    stream_dir.mkdir(parents=True, exist_ok=True)
    shard_path.write_bytes(payload)
    text_bytes = sum(len(text.encode("utf-8")) for text in DOCS)
    approx = sum(max(1, len(text) // 4) for text in DOCS)
    manifest = {
        "schema": "axiom-slice-corpus/1",
        "created_at": "2026-11-24T00:00:00+00:00",
        "seed": 1337,
        "target_bytes": text_bytes,
        "duplicates_share": 0.0,
        "approx_tokens_rule": "max(1, len(text)//4)",
        "sources": [],
        "streams": {
            stream: {
                "records": len(DOCS),
                "bytes": text_bytes,
                "approx_tokens": approx,
                "shards": [
                    {
                        "file": f"{stream}/shard-00001.jsonl",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "records": len(DOCS),
                        "approx_tokens": approx,
                    }
                ],
            }
        },
    }
    _write_json(root / "manifest.json", manifest)
    return shard_path, manifest


def _shard_for(path: Path, records: int) -> bpe_train.CorpusShard:
    """``CorpusShard`` по фактическому файлу (так его соберёт load_corpus_shards)."""
    raw = path.read_bytes()
    return bpe_train.CorpusShard(
        stream=STREAM,
        file=path.name,
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        approx_tokens=0,
        bytes=len(raw),
        records=records,
    )


# --------------------------------------------------------------------------- #
# T-h6-1: корневой manifest.json (axiom-slice-corpus/1) как fallback
# --------------------------------------------------------------------------- #


def test_root_manifest_fallback_gives_counts(tmp_path: Path) -> None:
    """H6 §3: ``out/D/shard-00001.jsonl`` + ``out/manifest.json`` → 1 шард с верными счётчиками."""
    shard_path, manifest = write_slice_corpus(tmp_path)
    entry = manifest["streams"][STREAM]["shards"][0]

    shards = bpe_train.load_corpus_shards(tmp_path, [STREAM])

    assert len(shards) == 1
    shard = shards[0]
    assert shard.stream == STREAM
    assert shard.file == entry["file"]
    assert shard.path == shard_path
    assert shard.sha256 == entry["sha256"]
    assert shard.bytes == entry["bytes"] == shard_path.stat().st_size
    assert shard.records == entry["records"] == len(DOCS)
    assert shard.approx_tokens == entry["approx_tokens"]


def test_slice_manifest_accepts_spec_path_form(tmp_path: Path) -> None:
    """H6 §1: путь ``<root>/<S>/<file>`` — если ``file`` без префикса потока."""
    shard_path, manifest = write_slice_corpus(tmp_path)
    manifest["streams"][STREAM]["shards"][0]["file"] = shard_path.name
    _write_json(tmp_path / "manifest.json", manifest)

    shards = bpe_train.load_corpus_shards(tmp_path, [STREAM])

    assert len(shards) == 1
    assert shards[0].path == shard_path


def test_per_stream_manifest_keeps_precedence(tmp_path: Path) -> None:
    """Есть ``<S>/manifest-<s>.json`` — читается он, корневой манифест не участвует."""
    write_slice_corpus(tmp_path)
    legacy_payload = (
        json.dumps({"text": "legacy-документ прежнего контракта"}, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    legacy = tmp_path / STREAM / "legacy-00001.jsonl"
    legacy.write_bytes(legacy_payload)
    _write_json(
        tmp_path / STREAM / "manifest-d.json",
        {
            "version": "axiom-pretrain-l3/1",
            "shard": STREAM,
            "shards": [
                {
                    "file": legacy.name,
                    "bytes": len(legacy_payload),
                    "sha256": hashlib.sha256(legacy_payload).hexdigest(),
                    "approx_tokens": 8,
                    "records": 1,
                }
            ],
        },
    )

    shards = bpe_train.load_corpus_shards(tmp_path, [STREAM])

    assert [shard.file for shard in shards] == ["legacy-00001.jsonl"]
    assert shards[0].path == legacy


# --------------------------------------------------------------------------- #
# T-h6-2: plain и .gz шарды, невалидная строка
# --------------------------------------------------------------------------- #


def test_iter_shard_texts_plain_and_gzip(tmp_path: Path) -> None:
    """H6 §3: plain и ``.gz`` отдают тексты; невалидная строка — ``""``, не падение."""
    lines = [json.dumps({"text": text}, ensure_ascii=False) for text in DOCS]
    broken = "{не json}"

    plain = tmp_path / "shard-00001.jsonl"
    plain.write_text(
        "\n".join([lines[0], "", broken, lines[1], lines[2]]) + "\n", encoding="utf-8"
    )
    assert list(bpe_train.iter_shard_texts(_shard_for(plain, len(DOCS)))) == [
        DOCS[0],
        "",
        DOCS[1],
        DOCS[2],
    ]

    compressed = tmp_path / "shard-00002.jsonl.gz"
    compressed.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))
    assert list(bpe_train.iter_shard_texts(_shard_for(compressed, len(DOCS)))) == DOCS


# --------------------------------------------------------------------------- #
# T-h6-3: отказы вместо тихого пропуска
# --------------------------------------------------------------------------- #


def test_missing_shard_from_manifest_is_corpus_error(tmp_path: Path) -> None:
    """H6 §1: отсутствующий файл из манифеста — ``CorpusError``, не пропуск."""
    shard_path, _ = write_slice_corpus(tmp_path)
    shard_path.unlink()

    with pytest.raises(bpe_train.CorpusError):
        bpe_train.load_corpus_shards(tmp_path, [STREAM])


def test_alien_manifest_schema_is_refused(tmp_path: Path) -> None:
    """Корневой манифест не той схемы — отказ, а не «прочитаем как получится»."""
    _, manifest = write_slice_corpus(tmp_path)
    manifest["schema"] = "axiom-slice-corpus/0"
    _write_json(tmp_path / "manifest.json", manifest)

    with pytest.raises(bpe_train.CorpusError):
        bpe_train.load_corpus_shards(tmp_path, [STREAM])


def test_no_manifests_at_all_is_corpus_error(tmp_path: Path) -> None:
    """Ни ``manifest-<s>.json``, ни корневого ``manifest.json`` — отказ."""
    with pytest.raises(bpe_train.CorpusError):
        bpe_train.load_corpus_shards(tmp_path, [STREAM])


# --------------------------------------------------------------------------- #
# T-h6-4: CLI-стык pretokenize поверх plain-среза
# --------------------------------------------------------------------------- #


def test_pretokenize_cli_consumes_plain_slice(tmp_path: Path) -> None:
    """H6 §3: ``pretokenize.py --streams D`` даёт ``tokens/D/shard-*.bin`` и манифест."""
    pytest.importorskip(
        "tokenizers", reason="нет библиотеки tokenizers — CLI-путь не проверить"
    )
    pytest.importorskip("numpy", reason="tools/pretokenize.py импортирует numpy")
    root = tmp_path / "out"
    write_slice_corpus(root)
    tokenizer_dir = tmp_path / "tokenizer"
    # Токенизатор — тем же кодом, что боевой: мини-словарь на plain-срезе.
    assert (
        bpe_train.main(
            [
                "--shard-root", str(root),
                "--streams", STREAM,
                "--out", str(tokenizer_dir),
                "--vocab-size", str(MINIMAL_VOCAB),
                "--sample-mb", "1",
                "--round-trip-docs", "10",
            ]
        )
        == 0
    ), "BPE на plain-шардах среза не обучился"
    tokens_dir = tmp_path / "tokens"

    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "pretokenize.py"),
            "--shard-root", str(root),
            "--out", str(tokens_dir),
            "--tokenizer-dir", str(tokenizer_dir),
            "--streams", STREAM,
            "--limit-mb", "1",
            "--workers", "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert (tokens_dir / STREAM / "manifest-d.json").is_file()
    bins = sorted((tokens_dir / STREAM).glob("shard-*.bin"))
    assert bins, "претокенизация не выпустила tokens/D/shard-*.bin"
    assert bins[0].stat().st_size > 0
    manifest = json.loads(
        (tokens_dir / STREAM / "manifest-d.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == "axiom-pretrain-tokens/1"
    assert manifest["totals"]["documents"] == len(DOCS)
    assert manifest["sources"][0]["file"] == f"{STREAM}/shard-00001.jsonl"
