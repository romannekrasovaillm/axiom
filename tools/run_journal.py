#!/usr/bin/env python3
"""Журнал прогона ``journal.json`` для eval_roles/run_rl_roles (W2-1, C-066/C-071).

Почему модуль существует
------------------------
До 29.11.2026 журнал прогона писал только претрейн (``tools/pretrain_run.py``
через ``tools/run_heartbeat.py``).  Эвал-приёмка (``tools/eval_roles.py``) и
RL-стадия (``tools/run_rl_roles.py``) оставляли только артефакт результата:
каталог ``evidence/runs/<run>`` без ``journal.json`` нельзя ни датировать, ни
сверить по XLA-окружению, а ``tools/check_run_heartbeat.py`` (C-066) и
``tools/check_run_env_pin.py`` (C-071) видели в них ``run-no-journal``.

Контракт (AD-4/AD-8, W2-1)
------------------------------
``RunJournal(run_dir, tool=...)`` к моменту старта работы пишет
``<run_dir>/journal.json`` со статусом ``running`` и поднимает
:class:`run_heartbeat.Heartbeat` (``heartbeat.json`` обновляется не реже
``DEFAULT_INTERVAL_S`` — порог C-066 остаётся 900 с у стража).  Финальная
запись терминальна (``completed`` | ``failed`` | ``not_measured`` |
``stopped_*``) и несёт причину; она делается **после** остановки heartbeat,
чтобы исключение между двумя записями не оставило heartbeat=done, а
journal=running.

XLA-блок (``backend``) — факт окружения процесса, а не намерение:

* ``xla_mem_fraction`` — фактическая ``XLA_PYTHON_CLIENT_MEM_FRACTION``
  (``null``, если переменная не объявлена);
* ``mem_cap_gib`` — бюджет прогона ``AXIOM_MEM_CAP_GIB`` (дефолт 40 ГиБ —
  политика CHAL-027; ``mem_cap_declared`` говорит, объявил ли его процесс);
* ``xla_preallocate`` / ``xla_autotune_level`` / ``xla_compile_cache`` —
  фактические значения; ``*_declared`` и ``*_source`` честно различают
  «объявлено окружением» и «действует дефолт JAX», а не выдают дефолт за пин.

Значения читаются из ``os.environ`` (``XLA_FLAGS``/``XLA_PYTHON_CLIENT_*``/
``JAX_*``); CLI-флаги запуска сюда не подмешиваются.  Журнал stdlib-only и
не импортирует ``net.*``/jax.
"""

from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from run_heartbeat import Heartbeat, atomic_write_json  # noqa: E402

#: Схема журнала прогона ролей (не путать с ``axiom-rl-roles-journal/2`` —
#: журналом стадии RL и ``axiom-role-acceptance/1`` — артефактом приёмки).
SCHEMA = "axiom-role-run-journal/1"

#: Терминальные статусы журнала (согласованы с ``check_run_heartbeat.py``).
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_NOT_MEASURED = "not_measured"
STOPPED_PREFIX = "stopped_"

#: Имя файла журнала в каталоге прогона.
FILE_NAME = "journal.json"

#: Кэп памяти прогона (политика CHAL-027; env переопределяет).
MEM_CAP_ENV = "AXIOM_MEM_CAP_GIB"
DEFAULT_MEM_CAP_GIB = 40.0
#: Переменная XLA-фракции (та же, что у pretrain_run/jax_preflight).
MEM_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"


def utc_now() -> str:
    """ISO-8601 UTC — момент записи (как в pretrain-журнале)."""
    return datetime.now(timezone.utc).isoformat()


def is_terminal(status: str) -> bool:
    """Терминален ли статус журнала (``stopped_*`` — по префиксу)."""
    value = str(status or "").strip().lower()
    return value in (STATUS_COMPLETED, STATUS_FAILED, STATUS_NOT_MEASURED) or (
        value.startswith(STOPPED_PREFIX) and len(value) > len(STOPPED_PREFIX)
    )


def _env_float(name: str) -> tuple[Optional[float], Optional[str]]:
    """Число из env и сырое значение; ``(None, raw)`` — объявлено, но не число."""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None, None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None, str(raw)
    if value != value or value in (float("inf"), float("-inf")):  # NaN/inf
        return None, str(raw)
    return value, None


def _xla_autotune() -> tuple[int, bool]:
    """Уровень autotune из ``XLA_FLAGS``; ``(4, False)`` — флаг не объявлен."""
    flags = os.environ.get("XLA_FLAGS", "")
    match = re.search(r"--xla_gpu_autotune_level=(\d+)", str(flags))
    if match:
        return int(match.group(1)), True
    return 4, False


def _xla_preallocate() -> tuple[bool, bool]:
    """``XLA_PYTHON_CLIENT_PREALLOCATE``; ``(True, False)`` — дефолт JAX."""
    raw = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    if raw is None or not str(raw).strip():
        return True, False
    return str(raw).strip().lower() not in ("false", "0", "no", "off"), True


def _xla_compile_cache() -> tuple[Any, bool]:
    """Каталог compile-cache: env, иначе ``False`` (кэш не включён)."""
    for name in ("JAX_COMPILATION_CACHE_DIR", "JAX_PERSISTENT_CACHE_DIR"):
        value = os.environ.get(name)
        if value and str(value).strip():
            return str(value).strip(), True
    return False, False


def _without_home(path: str) -> str:
    """Путь без абсолютного домашнего префикса (C-054): ``~/…`` или как есть."""
    home = str(Path.home())
    if home and home != "/" and path.startswith(home + os.sep):
        return "~/" + path[len(home) + 1 :]
    return path


def env_block() -> dict[str, Any]:
    """Фактическое XLA-окружение процесса — значения и признак объявления.

    Ключи совпадают с требованиями ``tools/check_run_env_pin.py``:
    ``xla_mem_fraction``/``mem_cap_gib``, ``xla_preallocate`` (bool),
    ``xla_autotune_level`` (int), ``xla_compile_cache`` (path|bool).  Рядом —
    ``*_declared``/``*_source``: ``false`` означает «окружение не объявило»,
    а не «значение выдумано».
    """
    fraction, fraction_bad = _env_float(MEM_FRACTION_ENV)
    fraction_declared = MEM_FRACTION_ENV in os.environ and str(
        os.environ.get(MEM_FRACTION_ENV) or ""
    ).strip() != ""
    autotune, autotune_declared = _xla_autotune()
    preallocate, preallocate_declared = _xla_preallocate()
    compile_cache, cache_declared = _xla_compile_cache()
    mem_cap, mem_cap_bad = _env_float(MEM_CAP_ENV)
    mem_cap_declared = MEM_CAP_ENV in os.environ and str(
        os.environ.get(MEM_CAP_ENV) or ""
    ).strip() != ""
    if mem_cap is None and not mem_cap_declared:
        mem_cap = DEFAULT_MEM_CAP_GIB
    mem_cap_source = (
        "env_unparsable"
        if mem_cap_bad is not None
        else ("env" if mem_cap_declared else "default")
    )
    cache_value: Any = compile_cache
    if isinstance(cache_value, str):
        cache_value = _without_home(cache_value)
    block: dict[str, Any] = {
        "mem_cap_gib": float(mem_cap) if mem_cap is not None else None,
        "mem_cap_declared": bool(mem_cap_declared),
        "mem_cap_source": mem_cap_source,
        "xla_mem_fraction": fraction,
        "xla_mem_fraction_declared": bool(fraction_declared),
        "xla_mem_fraction_source": "env" if fraction_declared else "undeclared",
        "xla_preallocate": bool(preallocate),
        "xla_preallocate_declared": bool(preallocate_declared),
        "xla_preallocate_source": (
            "env" if preallocate_declared else "jax_default"
        ),
        "xla_autotune_level": int(autotune),
        "xla_autotune_declared": bool(autotune_declared),
        "xla_autotune_source": "XLA_FLAGS" if autotune_declared else "jax_default",
        "xla_compile_cache": cache_value,
        "xla_compile_cache_declared": bool(cache_declared),
        "declared": bool(
            ((fraction_declared and fraction_bad is None) or (mem_cap_declared and mem_cap_bad is None))
            and preallocate_declared
            and autotune_declared
            and cache_declared
        ),
        "jax_imported": "jax" in sys.modules,
        "note": (
            "значения — факт os.environ процесса; declared=false/source="
            "jax_default|undeclared означает, что переменная не объявлена, "
            "а не что значение применено"
        ),
    }
    if fraction_bad is not None:
        block["xla_mem_fraction_raw"] = fraction_bad
    if mem_cap_bad is not None:
        block["mem_cap_gib_raw"] = mem_cap_bad
    return block


class RunJournal:
    """``journal.json`` + ``heartbeat.json`` каталога прогона.

    Один экземпляр на прогон.  ``start`` пишет стартовый журнал и поднимает
    heartbeat; ``phase`` объявляет фазу (и в журнале, и в heartbeat);
    ``finish`` пишет терминальный статус с причиной.  Повторный ``finish`` —
    no-op: терминальный статус не переигрывается.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        tool: str,
        run_ref: Optional[str] = None,
        interval_s: float = 30.0,
        extra: Optional[dict[str, Any]] = None,
    ):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / FILE_NAME
        self.tool = str(tool)
        self.run_ref = str(run_ref or self.run_dir.name)
        self.interval_s = float(interval_s)
        self.journal: dict[str, Any] = {
            "schema": SCHEMA,
            "tool": self.tool,
            "run_ref": self.run_ref,
            "status": STATUS_RUNNING,
            "phase": "start",
            "reason": "",
            "started_at": utc_now(),
            "finished_at": None,
            "backend": env_block(),
        }
        if extra:
            self.journal.update(extra)
        self.heartbeat: Optional[Heartbeat] = None
        self.finished = False
        self.warnings: list[str] = []

    # -- запись ------------------------------------------------------------

    def _write(self) -> None:
        atomic_write_json(self.path, self.journal, indent=2)

    def start(self, phase: str = "start") -> None:
        """Создать каталог, записать журнал ``running`` и поднять heartbeat."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.journal["phase"] = str(phase)
        self._write()
        self.heartbeat = Heartbeat(
            self.run_dir, self.run_ref, interval_s=self.interval_s
        )
        self.heartbeat.start(str(phase))

    def phase(self, phase: str, step: Optional[int] = None) -> None:
        """Объявить фазу немедленно: журнал + heartbeat (C-066)."""
        if self.finished:
            return
        self.journal["phase"] = str(phase)
        if step is not None:
            self.journal["step"] = int(step)
        self._write()
        if self.heartbeat is not None:
            self.heartbeat.set_phase(str(phase), step)

    def refresh_backend(self) -> None:
        """Переснять XLA-блок на финише: факт среды, а не стартовое намерение.

        ``jax_preflight.ensure_mem_fraction()`` (ADR-041) выставляет
        ``XLA_PYTHON_CLIENT_MEM_FRACTION`` в процессе **до** импорта jax.
        Стартовый снимок тогда честно говорит ``declared=false``, а финальный —
        какое значение реально действовало.  Оба остаются в журнале: стартовый
        под ``backend_at_start``, если он отличается.
        """
        initial = self.journal.get("backend")
        updated = env_block()
        if isinstance(initial, dict) and initial != updated:
            self.journal["backend_at_start"] = initial
        self.journal["backend"] = updated

    def finish(self, status: str, reason: str = "") -> None:
        """Терминальная запись: heartbeat останавливается ДО журнала.

        ``status`` — ``completed``/``failed``/``not_measured``/``stopped_*``.
        Неизвестное значение — ``failed`` (fail-closed: «завершено» не
        выдаётся за терминальный успех).  Ошибка heartbeat не маскируется:
        она попадает в ``warnings``, а журнал всё равно фиксирует финал.
        """
        if self.finished:
            return
        self.refresh_backend()
        normalized = str(status or "").strip().lower()
        if not is_terminal(normalized):
            self.warnings.append(
                f"статус {status!r} не терминальный — записан failed"
            )
            normalized = STATUS_FAILED
        self.journal["status"] = normalized
        self.journal["reason"] = str(reason or "")
        self.journal["finished_at"] = utc_now()
        heartbeat_status = (
            "done" if normalized == STATUS_COMPLETED else "failed"
        )
        try:
            if self.heartbeat is not None:
                self.heartbeat.stop(heartbeat_status)
        except Exception as exc:  # noqa: BLE001 — финал журнала важнее тика
            self.warnings.append(f"heartbeat: {type(exc).__name__}: {exc}")
        if self.warnings:
            self.journal["warnings"] = list(self.warnings)
        self._write()
        self.finished = True


__all__ = [
    "DEFAULT_MEM_CAP_GIB",
    "FILE_NAME",
    "MEM_CAP_ENV",
    "MEM_FRACTION_ENV",
    "RunJournal",
    "SCHEMA",
    "STATUS_COMPLETED",
    "STATUS_FAILED",
    "STATUS_NOT_MEASURED",
    "STATUS_RUNNING",
    "STOPPED_PREFIX",
    "env_block",
    "is_terminal",
    "utc_now",
]
