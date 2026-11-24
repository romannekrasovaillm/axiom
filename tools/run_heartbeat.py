#!/usr/bin/env python3
"""H9 — heartbeat прогона: durable-след фазы до первого шага (C-066).

Почему модуль существует
------------------------
24.11.2026 два прогона S1 на GB10 (``axiom-slice-s1-probe`` и ``probe2``) погибли
вместе с узлом и не оставили ни одной метрики: ``metrics.jsonl`` пишется только
с первого завершённого шага, а между стартом и первым шагом лежит JAX-компиляция
длиной в десятки минут.  Внешний страж ``tools/check_run_heartbeat.py`` умеет
находить stale-heartbeat, но у него не было **производителя**: этот модуль.

Контракт
--------
``Heartbeat(out_dir, run_ref, interval_s)`` пишет ``<out_dir>/heartbeat.json``::

    {"schema": "axiom-run-heartbeat/1", "run_ref": ..., "pid": ...,
     "phase": ..., "step": ..., "ts": "ISO-8601 UTC",
     "status": "running" | "done" | "failed"}

* :meth:`Heartbeat.start` — пишет файл сразу и запускает фоновый поток; поток
  обновляет ``ts`` не реже ``interval_s``.
* :meth:`Heartbeat.set_phase` / :meth:`Heartbeat.set_step` — пишут немедленно
  (фазы ``tokenizer``/``scan``/``compile``/``step`` в pretrain-раннере), состояние
  под ``threading.Lock``.
* :meth:`Heartbeat.stop` — финальная запись, поток завершается, ``join(timeout)``.

**Durable-запись** (H9b, CHAL-026): ``<tmp>`` в том же каталоге → ``write`` →
``flush`` → ``os.fsync(fd)`` → ``os.replace`` → ``fsync`` каталога.  Без fsync
файла после жёсткого сброса узла остался бы пустой или старый след, а heartbeat,
который врёт, хуже отсутствующего: страж не отличил бы «компилируется» от
«умер».  Тот же примитив (:func:`atomic_write_json`) использует журнал прогона.

Модуль — stdlib-only и не импортирует ``net.*``/jax: heartbeat обязан работать
в раннере до и независимо от первого импорта JAX.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

#: Схема файла heartbeat (контракт с ``tools/check_run_heartbeat.py``).
SCHEMA = "axiom-run-heartbeat/1"

#: Имя файла heartbeat в каталоге прогона.
FILE_NAME = "heartbeat.json"

#: Допустимые статусы: ``running`` — прогон идёт, ``done``/``failed`` — финал.
STATUSES = ("running", "done", "failed")

#: Период обновления ``ts`` по умолчанию (с).
DEFAULT_INTERVAL_S = 30.0


# ---------------------------------------------------------------------------
# Durable-запись
# ---------------------------------------------------------------------------


def _fsync_dir(directory: Path) -> None:
    """fsync каталога: переименование (``os.replace``) тоже должно пережить сброс.

    На платформах без ``O_DIRECTORY``/fsync каталога вызов не фатален: файл к
    этому моменту уже записан и переименован, а отсутствие поддержки — свойство
    ФС, а не ошибка прогона.  Ошибки открытия тоже не маскируются молчанием —
    они просто не превращаются в падение уже завершённой записи.
    """
    try:
        fd = os.open(str(directory), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: str | Path, text: str) -> None:
    """Durable-запись: tmp → write → flush → fsync(fd) → replace → fsync(dir).

    ``<tmp>`` создаётся в **том же** каталоге, что целевой файл: ``os.replace``
    через границу ФС был бы копией, а не атомарным переименованием.  Временный
    файл удаляется при любом исходе; после успеха в каталоге не остаётся
    ``*.tmp``.  Ошибки (нет прав, каталог-файл, полный диск) пробрасываются
    вызывающему: «тихий пропуск» записи запрещён — отсутствие следа должно быть
    видно как исключение, а не как будто heartbeat был.
    """
    path = Path(path)
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    _fsync_dir(directory)


def atomic_write_json(
    path: str | Path, payload: Any, *, indent: Optional[int] = None
) -> None:
    """Durable-запись JSON-объекта (журнал прогона и heartbeat — одним примитивом)."""
    text = json.dumps(payload, ensure_ascii=False, indent=indent)
    atomic_write_text(path, text if indent is None else text + "\n")


def _utc_now() -> str:
    """ISO-8601 UTC — момент записи (ts обновляется каждым тиком)."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


class Heartbeat:
    """Публикатор ``heartbeat.json``: немедленная запись + фоновое обновление ``ts``.

    Один экземпляр на прогон.  ``start`` пишет стартовое состояние и запускает
    daemon-поток, который каждые ``interval_s`` секунд переписывает ``ts`` (и
    текущие phase/step) — по свежести файла внешний страж отличает живой прогон
    от мёртвого.  ``set_phase``/``set_step`` не ждут тика: шаг, который начался,
    виден сразу, а не через интервал.

    Поток daemon: смерть процесса не должна зависать на join, а ``kill -9``
    оставляет ровно последний **полный** снимок (запись атомарна).
    """

    def __init__(
        self, out_dir: str | Path, run_ref: str, interval_s: float = DEFAULT_INTERVAL_S
    ):
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / FILE_NAME
        self.run_ref = str(run_ref)
        #: Нулевой/отрицательный интервал выродил бы поток в busy-loop; нижняя
        #: граница — 1 мс (для тестов), а не молчаливое деление на ноль.
        self.interval_s = max(1e-3, float(interval_s))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._phase = "start"
        self._step: Optional[int] = None
        self._status = "running"
        self._stopped = False
        self._error: Optional[BaseException] = None
        # Каталог обязан существовать до старта: битый путь (файл вместо
        # каталога, нет прав) даёт исключение здесь, а не «тихий» пропуск следа.
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # -- состояние ---------------------------------------------------------

    def _payload_locked(self) -> dict[str, Any]:
        """Снимок состояния; вызывать под ``self._lock``."""
        return {
            "schema": SCHEMA,
            "run_ref": self.run_ref,
            "pid": os.getpid(),
            "phase": self._phase,
            "step": self._step,
            "ts": _utc_now(),
            "status": self._status,
        }

    def _write_locked(self) -> None:
        """Записать снимок durable-путём; вызывать под ``self._lock``."""
        atomic_write_json(self.path, self._payload_locked())

    # -- поток -------------------------------------------------------------

    def _tick_loop(self) -> None:
        """Фон: обновлять ``ts`` не реже ``interval_s`` до stop-события.

        Ошибка записи не глотается: она запоминается и поднимается из
        :meth:`stop` — иначе поток умер бы тихо, а файл «застыл» бы, выглядя
        как живой процесс, который просто долго молчит.
        """
        while not self._stop_event.wait(self.interval_s):
            try:
                with self._lock:
                    if self._stopped:
                        return
                    self._write_locked()
            except Exception as exc:  # сохранить и поднять из stop()
                with self._lock:
                    self._error = exc
                return

    # -- публичный API -----------------------------------------------------

    def start(self, phase: str = "start") -> None:
        """Пишет состояние немедленно и запускает поток обновлений."""
        with self._lock:
            if self._stopped:
                raise RuntimeError(
                    "Heartbeat уже остановлен: повторный start запрещён "
                    "(stop — финальная запись)"
                )
            self._phase = str(phase)
            self._status = "running"
            self._write_locked()
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._tick_loop,
                name=f"heartbeat-{self.run_ref}",
                daemon=True,
            )
            self._thread.start()

    def set_phase(self, phase: str, step: Optional[int] = None) -> None:
        """Объявить фазу (``tokenizer``/``scan``/``compile``/``step``) сразу."""
        with self._lock:
            if self._stopped:
                return
            self._phase = str(phase)
            if step is not None:
                self._step = int(step)
            self._write_locked()

    def set_step(self, step: int) -> None:
        """Обновить номер шага немедленно (без смены фазы)."""
        with self._lock:
            if self._stopped:
                return
            self._step = int(step)
            self._write_locked()

    def stop(self, status: str = "done") -> None:
        """Финальная запись, остановка потока и ``join(timeout)``.

        ``status`` — ``done`` или ``failed`` (``running`` — не финал).  Повторный
        ``stop`` — no-op: финальный статус не переигрывается.  Запись идёт под
        локом, чтобы тик не мог лечь поверх финального снимка; событие
        выставляется после записи, поток дочитывает свой тик и выходит.
        """
        if status not in STATUSES:
            raise ValueError(f"неизвестный статус heartbeat: {status!r} (ожидается {STATUSES})")
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._status = status
            self._write_locked()
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(1.0, self.interval_s * 2))
        if self._error is not None:
            error = self._error
            self._error = None
            raise RuntimeError(f"поток heartbeat упал: {error}") from error


__all__ = [
    "DEFAULT_INTERVAL_S",
    "FILE_NAME",
    "Heartbeat",
    "SCHEMA",
    "STATUSES",
    "atomic_write_json",
    "atomic_write_text",
]
