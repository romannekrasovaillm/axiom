"""Приёмочные тесты ``tools/build_slice_corpus.py`` (H1 §3, ``3day-slice`` S0-lite).

Источник истины — ``docs/specs/HANDOFF-H1-DATA.ru.md`` §1/§3, не реализация.
Проверяется:

* **детерминизм** — повторная сборка даёт те же sha256 шардов и тот же манифест
  (кроме ``created_at``); смена ``--seed`` меняет отбор;
* **дедуп** — точный по ``sha256(text)``, ``duplicates_share > 0`` и равен
  отброшено/прочитано; в шардах нет повторяющихся текстов;
* **портируемость** — в манифесте и карточке нет абсолютных домашних путей,
  ``path`` источника — ``~/…`` или относительный; абсолютный путь вне дома и
  CWD отвергается;
* **ротация** — шарды закрываются по порогу текста (тестовый хук
  ``--shard-bytes``), счётчики шардов сходятся с манифестом и файлами;
* **возобновляемость** — существующий шард с совпадающим sha256 не
  перезаписывается; удалённый шард восстанавливается побайтно.

Тесты не трогают канонические каталоги: источник и выход живут во временном
``HOME`` (пути передаются как ``~/…``), поэтому проверяется и правило
переносимости путей.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
TOOL = TOOLS_DIR / "build_slice_corpus.py"

for _path in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_slice_corpus as corpus  # noqa: E402

MANIFEST_KEYS = {
    "schema",
    "created_at",
    "seed",
    "target_bytes",
    "duplicates_share",
    "approx_tokens_rule",
    "sources",
    "streams",
}
SHARD_KEYS = {"file", "bytes", "sha256", "records", "approx_tokens"}
STREAM_KEYS = {"records", "bytes", "approx_tokens", "shards"}
SOURCE_KEYS = {"name", "path", "weight", "stream", "records", "bytes"}
CARD_KEYS = {
    "schema",
    "name",
    "license",
    "provenance",
    "duplicates_share",
    "no_text_included",
}


@contextlib.contextmanager
def _sandbox():
    root = Path(tempfile.mkdtemp(prefix="slice-corpus-test-"))
    home = root / "home"
    home.mkdir()
    try:
        yield root, home
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run(args, home, expect: int = 0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["HOME"] = str(home)
    proc = subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == expect, proc.stderr
    return proc


def _write_jsonl(path: Path, docs: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs),
        encoding="utf-8",
    )


def _make_corpus_inputs(home: Path) -> Path:
    src = home / "src"
    src.mkdir()
    docs = [
        {"text": f"Документ номер {index} про архитектуру контура: " + "текст " * (index % 4 + 1)}
        for index in range(6)
    ]
    _write_jsonl(src / "a.jsonl", docs)
    (src / "b.md").write_text(
        "# Markdown-источник\n\n" + "Длинный абзац про гейты и инварианты. " * 8,
        encoding="utf-8",
    )
    _write_jsonl(
        src / "c.jsonl",
        [
            {"content": "Документ через поле content, а не text. " * 2},
            {"title": "объект без text/content", "year": 2026},
        ],
    )
    _write_jsonl(
        src / "d.jsonl",
        [docs[0], {"text": "Уникальный документ четвёртого источника. " * 2}],
    )
    return src


def _read_manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _read_card(out: Path) -> dict:
    return json.loads((out / "card.json").read_text(encoding="utf-8"))


def _shard_texts(path: Path) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _without_created_at(manifest: dict) -> dict:
    stripped = dict(manifest)
    stripped.pop("created_at", None)
    return stripped


def test_rebuild_is_byte_deterministic_and_resumable() -> None:
    with _sandbox() as (root, home):
        _make_corpus_inputs(home)
        out = home / "out"
        args = [
            "--out", str(out),
            "--target-bytes", "200000",
            "--seed", "1337",
            "--sources", "main=~/src:70:D", "extra=~/src/d.jsonl:30:W",
        ]
        _run(args, home)
        manifest_first = _read_manifest(out)
        card_first = _read_card(out)
        shard_files = sorted(out.rglob("shard-*.jsonl"))
        assert shard_files, "ни одного шарда"
        bytes_first = {p.relative_to(out).as_posix(): p.read_bytes() for p in shard_files}
        mtimes_first = {p.relative_to(out).as_posix(): p.stat().st_mtime_ns for p in shard_files}

        # Второй прогон: манифест тот же (кроме created_at), шарды не переписаны.
        _run(args, home)
        manifest_second = _read_manifest(out)
        assert _without_created_at(manifest_first) == _without_created_at(manifest_second)
        assert _read_card(out) == card_first
        for relative, payload in bytes_first.items():
            path = out / relative
            assert path.read_bytes() == payload, relative
            assert path.stat().st_mtime_ns == mtimes_first[relative], (
                f"шард {relative} перезаписан, хотя sha256 совпал с манифестом"
            )

        # Возобновляемость: удалённый шард восстанавливается побайтно.
        victim = shard_files[0]
        relative = victim.relative_to(out).as_posix()
        victim.unlink()
        _run(args, home)
        assert (out / relative).read_bytes() == bytes_first[relative]


def test_manifest_and_card_have_contract_shape_and_portable_paths() -> None:
    with _sandbox() as (_, home):
        _make_corpus_inputs(home)
        out = home / "out"
        _run(
            [
                "--out", str(out),
                "--target-bytes", "500000",
                "--seed", "7",
                "--sources", "main=~/src:100:D",
            ],
            home,
        )
        manifest = _read_manifest(out)
        card = _read_card(out)
        assert set(manifest) == MANIFEST_KEYS
        assert set(card) == CARD_KEYS
        assert manifest["schema"] == "axiom-slice-corpus/1"
        assert manifest["approx_tokens_rule"] == "max(1, len(text)//4)"
        assert manifest["seed"] == 7
        assert manifest["target_bytes"] == 500000
        assert card["schema"] == "axiom-dataset-card/1"
        assert card["no_text_included"] is True
        assert card["duplicates_share"] == manifest["duplicates_share"]
        for source in manifest["sources"]:
            assert set(source) == SOURCE_KEYS
            assert source["path"].startswith("~/"), source["path"]
            assert not os.path.isabs(source["path"]), source["path"]
        for name, stream in manifest["streams"].items():
            assert name in corpus.STREAMS
            assert set(stream) == STREAM_KEYS
            for shard in stream["shards"]:
                assert set(shard) == SHARD_KEYS
                assert shard["file"].startswith(f"{name}/shard-")
                path = out / shard["file"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
                assert len(_shard_texts(path)) == shard["records"]

        raw = (out / "manifest.json").read_text(encoding="utf-8") + (
            out / "card.json"
        ).read_text(encoding="utf-8")
        for absolute in ("/home/", "/Users/", "/root/"):
            assert absolute not in raw, f"абсолютный домашний путь {absolute} в артефакте"

        # Абсолютный путь вне дома и CWD за пределами CWD отвергается.
        outside = home.parent / "outside"
        outside.mkdir()
        (outside / "x.txt").write_text("текст", encoding="utf-8")
        proc = _run(
            [
                "--out", str(home / "out2"),
                "--target-bytes", "1000",
                "--sources", f"bad={outside}:1:D",
            ],
            home,
            expect=2,
        )
        assert "переносим" in proc.stderr


def test_dedup_is_exact_and_duplicates_share_counts_read() -> None:
    with _sandbox() as (_, home):
        _make_corpus_inputs(home)
        out = home / "out"
        _run(
            [
                "--out", str(out),
                "--target-bytes", "1000000",
                "--seed", "1337",
                "--sources", "main=~/src:50:D", "dup=~/src/d.jsonl:50:D",
            ],
            home,
        )
        manifest = _read_manifest(out)
        assert manifest["duplicates_share"] > 0, "дубли не обнаружены"
        assert 0 < manifest["duplicates_share"] <= 1
        texts: list[str] = []
        for shard in manifest["streams"]["D"]["shards"]:
            texts.extend(_shard_texts(out / shard["file"]))
        assert len(texts) == len(set(texts)), "в шардах остались побайтные дубли"
        assert sum(s["records"] for s in manifest["sources"]) == len(texts)
        assert 0 in {source["records"] for source in manifest["sources"]}, (
            "второй источник должен быть целиком отброшен как дубль"
        )


def test_jsonl_field_fallbacks() -> None:
    with _sandbox() as (_, home):
        src = home / "fb"
        src.mkdir()
        _write_jsonl(
            src / "docs.jsonl",
            [
                {"text": "Документ с полем text — основной путь. " * 2},
                {"content": "Документ с полем content — второй путь. " * 2},
                {"title": "объект без text и content", "id": 5},
            ],
        )
        out = home / "out"
        _run(
            [
                "--out", str(out),
                "--target-bytes", "100000",
                "--seed", "1337",
                "--sources", "fb=~/fb:1:D",
            ],
            home,
        )
        manifest = _read_manifest(out)
        texts: list[str] = []
        for shard in manifest["streams"]["D"]["shards"]:
            texts.extend(_shard_texts(out / shard["file"]))
        assert any(text.startswith("Документ с полем text") for text in texts)
        assert any(text.startswith("Документ с полем content") for text in texts)
        assert any("объект без text и content" in text for text in texts)


def test_rotation_splits_shards_by_text_budget() -> None:
    with _sandbox() as (_, home):
        src = home / "rot"
        src.mkdir()
        docs = [
            {"text": (f"Ротация {index}: " + "слово " * 20)} for index in range(12)
        ]
        _write_jsonl(src / "r.jsonl", docs)
        out = home / "out"
        shard_limit = 600
        _run(
            [
                "--out", str(out),
                "--target-bytes", "10000000",
                "--seed", "1337",
                "--shard-bytes", str(shard_limit),
                "--sources", "rot=~/rot:1:D",
            ],
            home,
        )
        manifest = _read_manifest(out)
        stream = manifest["streams"]["D"]
        assert len(stream["shards"]) >= 2, "ротация не сработала"
        total_records = 0
        for shard in stream["shards"]:
            path = out / shard["file"]
            texts = _shard_texts(path)
            total_records += len(texts)
            text_bytes = sum(len(text.encode("utf-8")) for text in texts)
            assert text_bytes <= shard_limit, (
                f"{shard['file']}: {text_bytes} Б текста > {shard_limit}"
            )
            assert shard["records"] == len(texts)
            assert shard["approx_tokens"] == sum(
                max(1, len(text) // 4) for text in texts
            )
        assert total_records == stream["records"] == len(docs)
        assert stream["bytes"] == sum(
            len(doc["text"].encode("utf-8")) for doc in docs
        )
        assert stream["approx_tokens"] == sum(
            max(1, len(doc["text"]) // 4) for doc in docs
        )


def test_gzip_jsonl_is_read_and_zst_without_module_is_a_clear_error() -> None:
    import gzip

    with _sandbox() as (_, home):
        src = home / "packed"
        src.mkdir()
        line = json.dumps({"text": "Сжатый gzip-документ среза. " * 3}, ensure_ascii=False)
        (src / "g.jsonl.gz").write_bytes(gzip.compress((line + "\n").encode("utf-8")))
        out = home / "out"
        _run(
            [
                "--out", str(out),
                "--target-bytes", "100000",
                "--seed", "1337",
                "--sources", "gz=~/packed/g.jsonl.gz:1:D",
            ],
            home,
        )
        manifest = _read_manifest(out)
        texts: list[str] = []
        for shard in manifest["streams"]["D"]["shards"]:
            texts.extend(_shard_texts(out / shard["file"]))
        assert any("Сжатый gzip-документ" in text for text in texts)

        # .zst без модуля — внятная ошибка (не тихий пропуск); с модулем —
        # ошибка распаковки битого файла.  Оба пути называют zst.
        (src / "z.jsonl.zst").write_bytes(b"\x28\xb5\x2f\xfd broken")
        proc = _run(
            [
                "--out", str(home / "out-zst"),
                "--target-bytes", "1000",
                "--sources", "zst=~/packed/z.jsonl.zst:1:D",
            ],
            home,
            expect=2,
        )
        assert "zst" in proc.stderr.lower(), proc.stderr


def test_seed_changes_selection_deterministically() -> None:
    with _sandbox() as (_, home):
        src = home / "seed"
        src.mkdir()
        docs = [{"text": f"Выбор {index}: " + "контент " * (index + 1)} for index in range(20)]
        _write_jsonl(src / "s.jsonl", docs)

        def build(seed: int, out_name: str) -> set[str]:
            out = home / out_name
            _run(
                [
                    "--out", str(out),
                    "--target-bytes", "400",
                    "--seed", str(seed),
                    "--sources", f"seed=~/seed:1:D",
                ],
                home,
            )
            manifest = _read_manifest(out)
            texts: set[str] = set()
            for shard in manifest["streams"]["D"]["shards"]:
                texts.update(_shard_texts(out / shard["file"]))
            return texts

        first = build(1337, "out-a")
        again = build(1337, "out-b")
        other = build(1338, "out-c")
        assert first == again, "одинаковый seed дал разный отбор"
        assert first != other, "разные seed дали одинаковый отбор"
        assert len(first) < len(docs), "отбор обязан быть меньше полного корпуса"
