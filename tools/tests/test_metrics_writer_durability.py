"""H8c — metrics.jsonl: строка шага durable на диске (fsync), а не только close.

Повод: два жёстких отказа GB10 не оставили ни одной метрики.  ``MetricsWriter.log``
открывает файл на строку и закрывает его, но ``close()`` сбрасывает буферы лишь в
page cache ОС, а не на диск — при жёстком сбросе/потере питания хвост журнала
теряется.  Для аварийного хвоста нужен ``fsync`` (один на шаг — шаг прогона
секунды/минуты, цена приемлема).

Что пиннится здесь:

* **H8c-1** — ``log()`` создаёт файл, и строка видна ``read()`` сразу после возврата;
* **H8c-2** — две записи — две строки, схема ``pretrain-metrics/v1`` на месте;
* **H8c-3** — после ``log()`` файл ненулевой и ``st_mtime`` сдвигается (косвенная
  проверка записи);
* **H8c-4** — ``log()`` делает ``flush()`` и ``os.fsync()`` на каждую строку:
  без fsync-вызова тест красный, а size/mtime выполняются и без него;
* **H8c-5** — обрыв файла (дописана половина строки) не роняет ``read()``:
  целые строки возвращаются (поведение H5 не изменилось).

Формат строки, схема ``METRICS_SCHEMA``, путь файла и ``read()`` не меняются:
durability — это своевременный сброс, а не новая схема журнала.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent

for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _train_loop():
    """``net.train_loop`` с ``MetricsWriter``; jax для писателя метрик не нужен.

    Пиннинг ``NET_JAX_BACKEND`` здесь намеренно не выставляется: выставлять его
    значило бы заставить ``net.train_loop`` на импорте подтянуть точку пиннинга
    ``net/tests/conftest.py`` (а с ней jax) ради проверки чистого stdlib-писателя.
    Если бэкенд объявлен снаружи (общая сессия приёмки), пиннинг применит сам
    модуль — поведение то же, что у прочих файловых тестов.
    """
    from net import train_loop as tl

    return tl


def _record(step: int) -> dict:
    """Строка метрик шага в духе ``pretrain-metrics/v1`` (без новых полей)."""
    return {
        "step": step,
        "loss": 1.0 / (step + 1),
        "lr": 1e-2,
        "tokens_per_second": 1000.0,
        "mfu": 0.1,
        "phase": "stable",
    }


def test_log_creates_file_and_read_sees_the_line_immediately(tmp_path):
    """H8c-1: файл создаётся, и строка доступна ``read()`` сразу после ``log()``."""
    tl = _train_loop()
    metrics = tmp_path / "metrics.jsonl"
    tl.MetricsWriter(metrics).log(_record(0))

    assert metrics.is_file()
    assert metrics.stat().st_size > 0
    rows = tl.MetricsWriter.read(metrics)
    assert len(rows) == 1
    assert rows[0]["step"] == 0
    assert rows[0]["schema"] == tl.METRICS_SCHEMA


def test_two_logs_are_two_lines_with_schema_kept(tmp_path):
    """H8c-2: каждая запись — отдельная строка jsonl, схема строки не сменилась."""
    tl = _train_loop()
    metrics = tmp_path / "metrics.jsonl"
    writer = tl.MetricsWriter(metrics)
    writer.log(_record(0))
    writer.log(_record(1))

    lines = metrics.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert [row["step"] for row in parsed] == [0, 1]
    assert all(row["schema"] == tl.METRICS_SCHEMA for row in parsed)

    rows = tl.MetricsWriter.read(metrics)
    assert [row["step"] for row in rows] == [0, 1]
    assert [row["loss"] for row in rows] == [1.0, 0.5]


def test_log_moves_size_and_mtime(tmp_path):
    """H8c-3: запись видна в атрибутах файла — размер растёт, mtime сдвигается.

    mtime откатывается в прошлое перед второй записью: иначе грубая гранулярность
    ФС могла бы дать одинаковые отметки, и проверка «mtime меняется» стала бы
    флаки, ничего не доказывая.
    """
    tl = _train_loop()
    metrics = tmp_path / "metrics.jsonl"
    writer = tl.MetricsWriter(metrics)

    writer.log(_record(0))
    first = metrics.stat()
    assert first.st_size > 0, "после log() файл обязан быть непустым"

    past = first.st_mtime - 60.0
    os.utime(metrics, (past, past))
    writer.log(_record(1))

    second = metrics.stat()
    assert second.st_size > first.st_size, "вторая строка не дописалась"
    assert second.st_mtime > past, "mtime не сдвинут записью"


def test_log_flushes_and_fsyncs_each_record(tmp_path, monkeypatch):
    """H8c-4: на каждую строку — flush до fsync, то есть durable-якорь H8c.

    Проверка механическая, а не по атрибутам: без ``os.fsync`` в ``log()`` файл
    тоже становится ненулевым и mtime двигается (page cache), поэтому size/mtime
    не краснеют без фикса.  Здесь fsync-вызов перехватывается, и в момент вызова
    файл уже содержит целую строку с переводом строки — это же пиннит порядок
    «flush, затем fsync»: fsync, обогнавший flush, сбросил бы на диск пустоту.
    """
    tl = _train_loop()
    metrics = tmp_path / "metrics.jsonl"
    writer = tl.MetricsWriter(metrics)

    fsync_calls: list[tuple[int, str]] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        # Снимок файла на момент fsync: строка обязана быть уже сброшена flush().
        fsync_calls.append((fd, metrics.read_text(encoding="utf-8")))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    writer.log(_record(0))
    writer.log(_record(1))

    assert len(fsync_calls) == 2, "fsync обязан вызываться на каждую строку метрик"
    for call_index, (_fd, snapshot) in enumerate(fsync_calls, start=1):
        lines = snapshot.splitlines()
        assert len(lines) == call_index, "fsync обогнал flush: строки ещё нет в файле"
        assert snapshot.endswith("\n"), "строка не завершена к моменту fsync"
        json.loads(lines[-1])  # сброшенная строка — целый json, а не половина


def test_read_survives_truncated_tail_and_returns_whole_lines(tmp_path):
    """H8c-5: обрыв посреди строки не роняет ``read()``; целые строки целы (H5)."""
    tl = _train_loop()
    metrics = tmp_path / "metrics.jsonl"
    writer = tl.MetricsWriter(metrics)
    writer.log(_record(0))
    writer.log(_record(1))

    tail = json.dumps({"schema": tl.METRICS_SCHEMA, "step": 2, "loss": 0.25}) + "\n"
    with open(metrics, "a", encoding="utf-8") as handle:
        handle.write(tail[: len(tail) // 2])  # обрыв записи на середине строки

    rows = tl.MetricsWriter.read(metrics)
    assert [row["step"] for row in rows] == [0, 1]
    assert all(row["schema"] == tl.METRICS_SCHEMA for row in rows)
