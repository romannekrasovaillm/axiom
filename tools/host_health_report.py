#!/usr/bin/env python3
"""H8 — коллектор отчёта host-health (схема ``axiom-host-health/1``).

Пишется **на узле** (GB10) до запуска прогона и коммитится в
``evidence/host-health/<run-ref>.json``; проверяется стражем
``tools/check_host_health.py``.

Источники (HANDOFF-H8 §1):

  * ``journalctl --list-boots`` — индекс, начало и конец каждой загрузки;
  * ``journalctl -b <idx>`` — наличие ``systemd-shutdown`` (штатное
    завершение загрузки); его отсутствие = жёсткий отказ;
  * ``/proc/meminfo`` — ``MemAvailable`` в ГиБ (для правила
    ``mem_available_gib >= mem_cap_gib + headroom``);
  * ``/proc/uptime`` — ``current_uptime_min``;
  * ``dmesg`` (fallback ``journalctl -k``) — тяжёлые события ядра;
  * ``~/experiments/mem_guardian.log`` — последняя строка ``OK`` → ``normal``;
  * AER-correctable — только опцией ``--aer-count`` (0, если доступа нет);
  * ``~/gb10-shared/runs/*/journal.json`` (H14) — GPU-прогоны текущей
    загрузки: ``backend.platform == "gpu"`` и
    ``started_at >= boot_started_at``.

Семантика полей, выбранная этим коллектором (HANDOFF-H8 даёт схему, но не
разложение счётчиков):

  * ``xid_count`` — число строк журнала ядра с тяжёлым событием из набора
    ``Xid``/``NVRM.*error``/``MCE``/``Out of memory``. Класс стража
    ``host-xid`` срабатывает на ``xid_count > 0``, поэтому гейт ловит все
    классы аппаратных отказов из находки 24.11, а не только буквальный Xid;
  * ``thermal_ok`` — ``false`` при строке ``thermal.*critical``;
  * ``boots`` — завершённые загрузки окна (последние ``WINDOW_BOOTS``), текущая
    загрузка исключена: у неё ещё нет shutdown, и ``clean_shutdown=false``
    дал бы ложный ``host-hard-reset`` на каждом здоровом узле;
  * ``mem_cap_gib`` — бюджет памяти прогона: ``--mem-cap-gib``, env
    ``AXIOM_MEM_CAP_GIB`` или константа 40 ГиБ (cap из permit 24.11).

Поля H14 (правило «один GPU-прогон на загрузку»):

  * ``boot_started_at`` — начало текущей загрузки (последняя строка
    ``journalctl --list-boots``, т. е. загрузка с максимальным индексом);
  * ``gpu_runs_since_boot`` — число каталогов в ``--runs-dir`` (по умолчанию
    ``~/gb10-shared/runs``), у которых ``journal.json`` читается как
    JSON-объект, ``backend.platform == "gpu"`` и ``started_at >=
    boot_started_at``. Отсутствие журнала у старых каталогов прогоном не
    считается; отсутствующий ``--runs-dir`` — тоже ноль прогонов;
  * ``gpu_touched_since_boot`` = ``gpu_runs_since_boot > 0``.

Отказ с кодом 2 (пустой отчёт запрещён): не Linux, нет ``journalctl``,
журнал не дал ни одной загрузки, не читаются ``/proc``-файлы, каталог
прогонов существует, но не читается, или не выполнилась команда сбора.

Запуск (на узле)::

    python3 tools/host_health_report.py --run-ref axiom-slice-s1
    python3 tools/host_health_report.py --run-ref axiom-slice-s1 --aer-count 0
    python3 tools/host_health_report.py --run-ref axiom-slice-s1 \
        --runs-dir ~/gb10-shared/runs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCHEMA = "axiom-host-health/1"

DEFAULT_OUT_DIR = Path("evidence/host-health")
DEFAULT_GUARDIAN_LOG = Path.home() / "experiments" / "mem_guardian.log"
DEFAULT_MEM_CAP_GIB = 40.0

#: Каталог прогонов на общем диске (H14): ``<run>/journal.json``.
DEFAULT_RUNS_DIR = Path.home() / "gb10-shared" / "runs"

#: Имя журнала прогона внутри каталога прогона.
RUN_JOURNAL_NAME = "journal.json"

#: Платформа JAX-устройства, означающая GPU-прогон.
GPU_PLATFORM = "gpu"

#: Сколько завершённых загрузок окна попадает в отчёт.
WINDOW_BOOTS = 3

#: Маркер штатного завершения загрузки в журнале systemd.
SHUTDOWN_MARKER = "systemd-shutdown"

COMMAND_TIMEOUT_S = 120

EXIT_OK = 0
EXIT_REFUSED = 2

_RUN_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_INDEX_RE = re.compile(r"^\s*(-?\d+)\b")
_TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_MEMINFO_RE = re.compile(r"^(MemTotal|MemAvailable):\s+(\d+)\s*kB\b")

#: Тяжёлые события ядра (находка 24.11: Xid/NVRM/MCE/OOM).
_SEVERE_RE = re.compile(
    r"\bXid\b|NVRM.*error|\bMCE\b|machine check|out of memory|oom-kill|oom_kill",
    re.IGNORECASE,
)
_THERMAL_RE = re.compile(r"thermal.*critical", re.IGNORECASE)

#: Последняя строка guardian-лога: ``OK`` → normal.
_GUARDIAN_OK_RE = re.compile(r"(?:^|\s)OK(?:\s|[.,;:]|$)")
_GUARDIAN_NOT_OK_RE = re.compile(r"\bNOT\s+OK\b", re.IGNORECASE)


class CollectorError(Exception):
    """Сбор невозможен: отчёт не пишется (код 2)."""


@dataclass(frozen=True)
class BootEntry:
    """Строка ``journalctl --list-boots``: индекс и границы загрузки."""

    index: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class KernelScan:
    """Результат сканирования журнала ядра."""

    xid_count: int
    thermal_ok: bool


def _parse_boot_ts(raw: str) -> datetime:
    """Разбирает метку времени загрузки; без смещения — локальная зона узла.

    ``journalctl`` в C-локали печатает ``Sun 2026-11-24 13:00:00 MSK`` — без
    числового смещения; на самом узле локальная зона и есть зона журнала,
    поэтому наивная метка получает локальное смещение.
    """
    text = raw.strip().replace(",", ".")
    if "T" in text:
        text = text.replace("T", " ", 1)
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CollectorError(f"не разобрано время загрузки: {raw!r}") from exc
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return value


def parse_list_boots(text: str) -> list[BootEntry]:
    """Парсит текстовый вывод ``journalctl --list-boots`` в список загрузок.

    Понимает C-локаль (``Sun 2026-11-24 13:00:00 MSK``) и ISO-метки со
    смещением. Строки без индекса или без меток времени пропускаются.
    """
    boots: list[BootEntry] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        index_match = _INDEX_RE.match(line)
        if index_match is None:
            continue
        timestamps = _TS_RE.findall(line)
        if not timestamps:
            continue
        try:
            start = _parse_boot_ts(timestamps[0])
            end = _parse_boot_ts(timestamps[-1]) if len(timestamps) > 1 else start
        except CollectorError:
            continue
        boots.append(BootEntry(int(index_match.group(1)), start, end))
    return boots


def select_window_boots(
    boots: list[BootEntry], limit: int = WINDOW_BOOTS
) -> list[BootEntry]:
    """Завершённые загрузки окна: все, кроме текущей (максимальный индекс).

    Текущая загрузка исключается: у неё ещё нет ``systemd-shutdown``, и
    ``clean_shutdown=false`` был бы ложным жёстким отказом на здоровом узле.
    """
    if limit <= 0 or not boots:
        return []
    latest = max(boot.index for boot in boots)
    completed = sorted(
        (boot for boot in boots if boot.index != latest), key=lambda boot: boot.index
    )
    return completed[-limit:]


def has_clean_shutdown(journal_text: str) -> bool:
    """Есть ли в журнале загрузки запись ``systemd-shutdown``."""
    return any(SHUTDOWN_MARKER in line for line in journal_text.splitlines())


def parse_meminfo(text: str) -> dict[str, int]:
    """Извлекает ``MemTotal``/``MemAvailable`` из ``/proc/meminfo`` (КиБ)."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        match = _MEMINFO_RE.match(line)
        if match:
            values[match.group(1)] = int(match.group(2))
    if "MemAvailable" not in values:
        raise CollectorError("/proc/meminfo: нет строки MemAvailable")
    return values


def kib_to_gib(kib: int) -> float:
    """КиБ → ГиБ с округлением до 0,1."""
    return round(kib / (1024**2), 1)


def parse_uptime_min(text: str) -> int:
    """``/proc/uptime`` → минуты текущей загрузки (целые)."""
    parts = text.split()
    if not parts:
        raise CollectorError("/proc/uptime: пустой файл")
    try:
        seconds = float(parts[0])
    except ValueError as exc:
        raise CollectorError(f"/proc/uptime: не число: {parts[0]!r}") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise CollectorError(f"/proc/uptime: недостоверное значение: {parts[0]!r}")
    return int(seconds // 60)


def scan_kernel_log(text: str) -> KernelScan:
    """Сканирует журнал ядра: тяжёлые события → ``xid_count``, thermal → флаг.

    Каждая строка считается один раз; Xid/NVRM-error/MCE/OOM агрегируются в
    ``xid_count`` (см. docstring модуля).
    """
    xid_count = 0
    thermal_ok = True
    for line in text.splitlines():
        if _SEVERE_RE.search(line):
            xid_count += 1
        if _THERMAL_RE.search(line):
            thermal_ok = False
    return KernelScan(xid_count=xid_count, thermal_ok=thermal_ok)


def guardian_mode_from_text(text: str) -> str:
    """Режим guardian по последней непустой строке лога.

    ``OK`` → ``normal``; всё остальное (включая ``NOT OK``) → ``degraded``;
    пустой лог → ``unknown`` (гейт всё равно краснеет: ``!= normal``).
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "unknown"
    last = lines[-1]
    if _GUARDIAN_OK_RE.search(last) and not _GUARDIAN_NOT_OK_RE.search(last):
        return "normal"
    return "degraded"


def _read_tail(path: Path, limit: int = 65536) -> str:
    """Читает хвост файла (guardian-лог может быть большим)."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - limit))
        return handle.read().decode("utf-8", errors="replace")


def guardian_mode(path: Path | str) -> str:
    """Режим guardian из файла лога; нет файла/доступа → ``unknown``."""
    path = Path(path)
    if not path.is_file():
        return "unknown"
    try:
        return guardian_mode_from_text(_read_tail(path))
    except OSError:
        return "unknown"


def latest_boot_start(boots: list[BootEntry]) -> datetime:
    """Начало текущей (последней) загрузки — максимальный индекс списка.

    ``journalctl --list-boots`` печатает текущую загрузку последней строкой с
    индексом 0; максимальный индекс устойчив и к иной сортировке вывода.
    """
    if not boots:
        raise CollectorError(
            "journalctl --list-boots не дал ни одной загрузки — "
            "boot_started_at не определён"
        )
    return max(boots, key=lambda boot: boot.index).start


def parse_run_started_at(raw: object) -> datetime | None:
    """``started_at`` журнала прогона → aware-datetime; не читается → ``None``.

    Журналы пишутся ``datetime.now(timezone.utc).isoformat()``; метка без
    смещения трактуется как локальное время узла — как и метки
    ``journalctl`` в :func:`_parse_boot_ts`.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return value


def count_gpu_runs_since_boot(
    runs_dir: Path | str, boot_started_at: datetime
) -> int:
    """Число GPU-прогонов в ``runs_dir``, начатых не раньше ``boot_started_at``.

    Прогоном считается каталог, где ``journal.json`` читается как JSON-объект,
    ``backend.platform == "gpu"`` и ``started_at`` разбирается и не раньше
    начала загрузки (HANDOFF-H14 §1). Каталоги без журнала, с нечитаемым
    журналом, с чужой платформой или со старым ``started_at`` не считаются.
    Отсутствующий ``runs_dir`` — ноль прогонов (свежий узел); существующий,
    но нечитаемый — ``CollectorError``: отчёт без честного счёта запрещён.
    """
    runs_dir = Path(runs_dir)
    try:
        entries = list(runs_dir.iterdir())
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise CollectorError(f"не читается --runs-dir {runs_dir}: {exc}") from exc

    count = 0
    for entry in entries:
        if not entry.is_dir():
            continue
        try:
            data = json.loads(
                (entry / RUN_JOURNAL_NAME).read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        backend = data.get("backend")
        if not isinstance(backend, dict) or backend.get("platform") != GPU_PLATFORM:
            continue
        started = parse_run_started_at(data.get("started_at"))
        if started is None or started < boot_started_at:
            continue
        count += 1
    return count


def build_report(
    *,
    run_ref: str,
    host: str,
    boots: list[dict],
    boot_started_at: datetime,
    gpu_runs_since_boot: int,
    current_uptime_min: int,
    mem_available_gib: float,
    mem_cap_gib: float,
    aer_correctable_delta: int,
    kernel: KernelScan,
    guardian_mode: str,
    now: datetime | None = None,
) -> dict:
    """Собирает отчёт схемы ``axiom-host-health/1`` (без записи на диск)."""
    if now is None:
        now = datetime.now().astimezone()
    return {
        "schema": SCHEMA,
        "generated_at": now.isoformat(timespec="seconds"),
        "host": host,
        "run_ref": run_ref,
        "boots": boots,
        "boot_started_at": boot_started_at.isoformat(timespec="seconds"),
        "gpu_runs_since_boot": gpu_runs_since_boot,
        "gpu_touched_since_boot": gpu_runs_since_boot > 0,
        "current_uptime_min": current_uptime_min,
        "mem_available_gib": mem_available_gib,
        "mem_cap_gib": mem_cap_gib,
        "aer_correctable_delta": aer_correctable_delta,
        "xid_count": kernel.xid_count,
        "thermal_ok": kernel.thermal_ok,
        "mem_guardian_mode": guardian_mode,
    }


def write_report(report: dict, out_dir: Path | str, run_ref: str) -> Path:
    """Пишет отчёт в ``<out_dir>/<run-ref>.json``; возвращает путь."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_ref}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def environment_error() -> str | None:
    """Причина отказа окружения (не Linux / нет journalctl) или ``None``."""
    if sys.platform != "linux":
        return f"коллектор рассчитан на Linux (сейчас {sys.platform})"
    if shutil.which("journalctl") is None:
        return "journalctl не найден в PATH — отчёт без журнала загрузок запрещён"
    return None


def run_command(argv: list[str], timeout: int = COMMAND_TIMEOUT_S) -> str:
    """Выполняет команду с C-локалью; ненулевой код — отказ сбора."""
    environment = dict(os.environ)
    environment["LC_ALL"] = "C"
    try:
        process = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CollectorError(
            f"команда не выполнилась: {' '.join(argv)}: {exc}"
        ) from exc
    if process.returncode != 0:
        details = (process.stderr or "").strip().splitlines()
        detail = details[-1] if details else "без stderr"
        raise CollectorError(
            f"команда вернула {process.returncode}: {' '.join(argv)}: {detail}"
        )
    return process.stdout


def read_proc(path: Path | str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise CollectorError(f"не читается {path}: {exc}") from exc


def collect_boot_data() -> tuple[list[dict], datetime]:
    """Загрузки окна и начало текущей загрузки — из одного вызова journalctl."""
    parsed = parse_list_boots(run_command(["journalctl", "--list-boots", "--no-pager"]))
    if not parsed:
        raise CollectorError(
            "journalctl --list-boots не дал ни одной загрузки — пустой отчёт запрещён"
        )
    boot_started_at = latest_boot_start(parsed)
    boots: list[dict] = []
    for boot in select_window_boots(parsed):
        journal = run_command(
            ["journalctl", "-b", str(boot.index), "--no-pager", "-o", "short"]
        )
        boots.append(
            {
                "index": boot.index,
                "start": boot.start.isoformat(timespec="seconds"),
                "end": boot.end.isoformat(timespec="seconds"),
                "clean_shutdown": has_clean_shutdown(journal),
            }
        )
    return boots, boot_started_at


def read_kernel_log() -> str:
    """Журнал ядра: ``dmesg``, при отказе — ``journalctl -k``."""
    try:
        return run_command(["dmesg"])
    except CollectorError:
        return run_command(["journalctl", "-k", "--no-pager", "-o", "short"])


def resolve_mem_cap(cli_value: float | None) -> float:
    """Бюджет памяти прогона: CLI → env ``AXIOM_MEM_CAP_GIB`` → 40 ГиБ."""
    if cli_value is None:
        raw = os.environ.get("AXIOM_MEM_CAP_GIB")
        if raw is None or not raw.strip():
            return DEFAULT_MEM_CAP_GIB
        try:
            cli_value = float(raw)
        except ValueError as exc:
            raise CollectorError(
                f"AXIOM_MEM_CAP_GIB не число: {raw!r}"
            ) from exc
    if not math.isfinite(cli_value) or cli_value < 0:
        raise CollectorError("mem_cap_gib должен быть конечным числом >= 0")
    return cli_value


def collect_report(
    *,
    run_ref: str,
    host: str,
    out_dir: Path,
    runs_dir: Path,
    mem_cap_gib: float,
    guardian_log: Path,
    aer_count: int,
) -> Path:
    """Полный сбор и запись отчёта; любые отказы — ``CollectorError``."""
    meminfo = parse_meminfo(read_proc("/proc/meminfo"))
    boots, boot_started_at = collect_boot_data()
    gpu_runs_since_boot = count_gpu_runs_since_boot(runs_dir, boot_started_at)
    report = build_report(
        run_ref=run_ref,
        host=host,
        boots=boots,
        boot_started_at=boot_started_at,
        gpu_runs_since_boot=gpu_runs_since_boot,
        current_uptime_min=parse_uptime_min(read_proc("/proc/uptime")),
        mem_available_gib=kib_to_gib(meminfo["MemAvailable"]),
        mem_cap_gib=mem_cap_gib,
        aer_correctable_delta=aer_count,
        kernel=scan_kernel_log(read_kernel_log()),
        guardian_mode=guardian_mode(guardian_log),
    )
    return write_report(report, out_dir, run_ref)


def _refuse(message: str) -> int:
    print(f"host_health_report: отказ: {message}", file=sys.stderr)
    return EXIT_REFUSED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="H8: собрать отчёт host-health (axiom-host-health/1) на узле",
    )
    parser.add_argument(
        "--run-ref",
        required=True,
        help="метка прогона; имя файла отчёта — <run-ref>.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"каталог отчёта (по умолчанию {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="имя узла (по умолчанию hostname)",
    )
    parser.add_argument(
        "--mem-cap-gib",
        type=float,
        default=None,
        help="бюджет памяти прогона, ГиБ (по умолчанию env AXIOM_MEM_CAP_GIB "
        f"или {DEFAULT_MEM_CAP_GIB:g})",
    )
    parser.add_argument(
        "--guardian-log",
        type=Path,
        default=DEFAULT_GUARDIAN_LOG,
        help=f"лог mem_guardian (по умолчанию {DEFAULT_GUARDIAN_LOG})",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="каталог прогонов для счёта GPU-churn "
        f"(по умолчанию {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "--aer-count",
        type=int,
        default=0,
        help="AER-correctable delta; 0, если счётчика нет",
    )
    args = parser.parse_args(argv)

    if _RUN_REF_RE.fullmatch(args.run_ref) is None:
        return _refuse(
            f"недопустимый --run-ref: {args.run_ref!r} "
            "(разрешены буквы, цифры, '.', '_', '-')"
        )
    if args.aer_count < 0:
        return _refuse("--aer-count должен быть >= 0")
    try:
        mem_cap_gib = resolve_mem_cap(args.mem_cap_gib)
    except CollectorError as exc:
        return _refuse(str(exc))

    problem = environment_error()
    if problem is not None:
        return _refuse(problem)

    try:
        path = collect_report(
            run_ref=args.run_ref,
            host=args.host or socket.gethostname() or "unknown",
            out_dir=args.out_dir,
            runs_dir=args.runs_dir,
            mem_cap_gib=mem_cap_gib,
            guardian_log=args.guardian_log,
            aer_count=args.aer_count,
        )
    except (CollectorError, OSError) as exc:
        return _refuse(str(exc))

    print(f"host-health: отчёт записан: {path}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
