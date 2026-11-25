#!/usr/bin/env python3
"""H8 — host-health гейт перед прогоном на GB10 (HANDOFF-H8-HOST-HEALTH).

Повод: два жёстких отказа GB10 24.11 (в журнале загрузки нет
``systemd-shutdown`` — перезагрузка не штатная), которые не видела ни одна
проверка ``pretrain_run`` (AD-7/C-040 смотрит только чужие compute-процессы).
Этот страж проверяет отчёт схемы ``axiom-host-health/1``, который пишет на
узле коллектор ``tools/host_health_report.py`` в
``evidence/host-health/<run-ref>.json`` и коммитит до запуска.

Классы находок (11, контракт HANDOFF-H8 §2 и HANDOFF-H14 §2):

  * ``host-health-missing``      — каталог пуст / нет ни одного отчёта;
  * ``host-health-unverifiable`` — схема/поля/даты не читаются,
    ``generated_at`` в будущем, нет полей H14 (fail-closed);
  * ``host-health-stale``        — отчёт старше ``--max-age-hours``;
  * ``host-hard-reset``          — загрузка завершилась без ``systemd-shutdown``
    (``clean_shutdown=false``) — жёсткий отказ;
  * ``host-short-boot``          — короткая (<5 мин) загрузка без
    ``systemd-shutdown``; штатная короткая перезагрузка — не дефект;
  * ``host-xid``                 — ``xid_count > 0``;
  * ``host-thermal``             — ``thermal_ok != true``;
  * ``host-memory``              — ``mem_available_gib < mem_cap_gib + headroom``;
  * ``host-guardian-degraded``   — ``mem_guardian_mode != "normal"``;
  * ``host-aer-growth``          — ``aer_correctable_delta > 0``;
  * ``host-gpu-churn``           — ``gpu_runs_since_boot > 0`` (H14: один
    GPU-прогон на загрузку, перед длинным прогоном — reboot).

Договор: 0 — PASS, 1 — FAIL, 2 — ошибка входа. Ложный зелёный запрещён:
отсутствие отчёта — FAIL, а не «проверять нечего».

Окно (H8b): ``host-hard-reset`` и ``host-short-boot`` рассматривают только
загрузки, чей ``end`` не старше ``generated_at - max_age_hours``; загрузки
вне окна не участвуют ни в находках, ни в PASS-подтверждениях.

Запуск (из каталога кейса)::

    python3 tools/check_host_health.py --dir evidence/host-health --quiet
    python3 tools/check_host_health.py --selftest        # ≥17 мутантов, killed/total
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

#: Схема отчёта, который проверяет страж.
SCHEMA = "axiom-host-health/1"

DEFAULT_DIR = Path("evidence/host-health")
DEFAULT_MAX_AGE_HOURS = 24.0
DEFAULT_HEADROOM_GIB = 10.0

#: Порог «короткой загрузки» (HANDOFF-H8 §2): находка — только если загрузка
#: ещё и без ``systemd-shutdown`` (HANDOFF-H8b §2).
SHORT_BOOT_SECONDS = 5 * 60

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INPUT_ERROR = 2

FINDING_MISSING = "host-health-missing"
FINDING_UNVERIFIABLE = "host-health-unverifiable"
FINDING_STALE = "host-health-stale"
FINDING_HARD_RESET = "host-hard-reset"
FINDING_SHORT_BOOT = "host-short-boot"
FINDING_XID = "host-xid"
FINDING_THERMAL = "host-thermal"
FINDING_MEMORY = "host-memory"
FINDING_GUARDIAN = "host-guardian-degraded"
FINDING_AER = "host-aer-growth"
FINDING_GPU_CHURN = "host-gpu-churn"
FINDING_RUN_MISMATCH = "host-health-run-mismatch"

#: Полный реестр классов находок (11) — контракт HANDOFF-H8 §2 + H14 §2.
FINDING_CLASSES = (
    FINDING_MISSING,
    FINDING_UNVERIFIABLE,
    FINDING_STALE,
    FINDING_HARD_RESET,
    FINDING_SHORT_BOOT,
    FINDING_XID,
    FINDING_THERMAL,
    FINDING_MEMORY,
    FINDING_GUARDIAN,
    FINDING_AER,
    FINDING_GPU_CHURN,
)


class InputError(Exception):
    """Ошибка входа (код 2): каталог-аргумент непригоден и т. п."""


@dataclass(frozen=True)
class Finding:
    """Одна находка: класс контракта, путь отчёта и человеческая причина."""

    cls: str
    path: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"class": self.cls, "path": self.path, "message": self.message}


def parse_timestamp(raw: Any) -> datetime:
    """Разбирает ISO-8601 со смещением зоны; наивное время — не читается.

    Возраст отчёта нельзя доказать без смещения, поэтому время без зоны
    считается «даты не читаются» (``host-health-unverifiable``), а не
    молчаливым локальным временем.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("время отсутствует/пустое")
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"не ISO-8601: {raw!r}") from exc
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"время без смещения зоны: {raw!r}")
    return value


def _is_number(value: Any) -> bool:
    """Настоящее число (bool не число), конечное."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _unverifiable(path: str, reason: str) -> Finding:
    return Finding(FINDING_UNVERIFIABLE, path, reason)


def check_report(
    data: Any,
    path: str = "<report>",
    *,
    now: datetime,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    headroom_gib: float = DEFAULT_HEADROOM_GIB,
) -> list[Finding]:
    """Проверяет один отчёт (уже разобранный JSON) и возвращает находки.

    Сначала структурная проверка схемы/полей/дат: если что-то не читается,
    отчёт целиком помечается ``host-health-unverifiable`` (значениям
    недоверенного отчёта не выносится вердикт). Затем семантические правила
    из контракта.
    """
    if not isinstance(data, dict):
        return [_unverifiable(path, "отчёт не JSON-объект")]

    problems: list[str] = []

    if data.get("schema") != SCHEMA:
        problems.append(f"schema={data.get('schema')!r} != {SCHEMA!r}")
    for key in ("host", "run_ref"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"поле {key} отсутствует или пустое")

    generated_at: datetime | None = None
    try:
        generated_at = parse_timestamp(data.get("generated_at"))
    except ValueError as exc:
        problems.append(f"generated_at: {exc}")

    boots: list[dict[str, Any]] = []
    boots_raw = data.get("boots")
    if not isinstance(boots_raw, list):
        problems.append("boots не список")
    else:
        for index, boot in enumerate(boots_raw):
            label = f"boots[{index}]"
            if not isinstance(boot, dict):
                problems.append(f"{label} не объект")
                continue
            boot_index = boot.get("index")
            if not isinstance(boot_index, int) or isinstance(boot_index, bool):
                problems.append(f"{label}.index должен быть целым")
            start: datetime | None = None
            end: datetime | None = None
            try:
                start = parse_timestamp(boot.get("start"))
            except ValueError as exc:
                problems.append(f"{label}.start: {exc}")
            try:
                end = parse_timestamp(boot.get("end"))
            except ValueError as exc:
                problems.append(f"{label}.end: {exc}")
            if start is not None and end is not None and end < start:
                problems.append(f"{label}: end раньше start")
            clean = boot.get("clean_shutdown")
            if not isinstance(clean, bool):
                problems.append(f"{label}.clean_shutdown должен быть bool")
            boots.append(
                {"index": boot_index, "start": start, "end": end, "clean_shutdown": clean}
            )

    numeric_keys = (
        "current_uptime_min",
        "mem_available_gib",
        "mem_cap_gib",
        "aer_correctable_delta",
        "xid_count",
    )
    numbers: dict[str, float] = {}
    for key in numeric_keys:
        value = data.get(key)
        if not _is_number(value):
            problems.append(f"поле {key} должно быть числом")
        elif value < 0:
            problems.append(f"поле {key} не может быть отрицательным")
        else:
            numbers[key] = value

    thermal_ok = data.get("thermal_ok")
    if not isinstance(thermal_ok, bool):
        problems.append("thermal_ok должен быть bool")

    guardian_mode = data.get("mem_guardian_mode")
    if not isinstance(guardian_mode, str) or not guardian_mode.strip():
        problems.append("mem_guardian_mode должен быть непустой строкой")

    # H14 §2: поля GPU-churn обязательны; отчёт без них (старая схема) —
    # unverifiable, а не молчаливый PASS (fail-closed).
    try:
        parse_timestamp(data.get("boot_started_at"))
    except ValueError as exc:
        problems.append(f"boot_started_at: {exc}")

    gpu_runs: int | None = data.get("gpu_runs_since_boot")
    if not isinstance(gpu_runs, int) or isinstance(gpu_runs, bool):
        problems.append("поле gpu_runs_since_boot должно быть целым")
        gpu_runs = None
    elif gpu_runs < 0:
        problems.append("поле gpu_runs_since_boot не может быть отрицательным")
        gpu_runs = None

    gpu_touched = data.get("gpu_touched_since_boot")
    if not isinstance(gpu_touched, bool):
        problems.append("gpu_touched_since_boot должен быть bool")
    elif gpu_runs is not None and gpu_touched != (gpu_runs > 0):
        problems.append("gpu_touched_since_boot не согласован с gpu_runs_since_boot")

    if problems:
        return [_unverifiable(path, "; ".join(problems))]

    assert generated_at is not None  # доказано структурной проверкой выше
    assert gpu_runs is not None  # доказано структурной проверкой выше
    if generated_at > now:
        return [
            _unverifiable(
                path,
                f"generated_at в будущем: {generated_at.isoformat()} > {now.isoformat()}",
            )
        ]

    findings: list[Finding] = []

    age_seconds = (now - generated_at).total_seconds()
    if age_seconds > max_age_hours * 3600:
        findings.append(
            Finding(
                FINDING_STALE,
                path,
                f"отчёт старше {max_age_hours:g} ч: generated_at="
                f"{generated_at.isoformat()}, возраст {age_seconds / 3600:.1f} ч",
            )
        )

    # Окно (H8b §1): загрузки с ``end`` старше ``generated_at - max_age_hours``
    # не участвуют ни в находках, ни в PASS-подтверждениях.
    window_start = generated_at - timedelta(hours=max_age_hours)
    for boot in boots:
        start = boot["start"]
        end = boot["end"]
        if start is None or end is None:
            continue
        if end < window_start:
            continue
        duration = (end - start).total_seconds()
        if boot["clean_shutdown"] is False:
            findings.append(
                Finding(
                    FINDING_HARD_RESET,
                    path,
                    f"загрузка {boot['index']} без systemd-shutdown "
                    f"(жёсткий отказ): {start.isoformat()} — {end.isoformat()}",
                )
            )
            # H8b §2: короткая загрузка — дефект только без штатного shutdown;
            # штатная короткая перезагрузка любой длительности — не находка.
            if duration < SHORT_BOOT_SECONDS:
                findings.append(
                    Finding(
                        FINDING_SHORT_BOOT,
                        path,
                        f"загрузка {boot['index']} короче 5 мин без "
                        f"systemd-shutdown: {duration / 60:.1f} мин "
                        f"({start.isoformat()} — {end.isoformat()})",
                    )
                )

    if numbers["xid_count"] > 0:
        findings.append(
            Finding(FINDING_XID, path, f"xid_count={numbers['xid_count']:g} > 0")
        )
    if thermal_ok is not True:
        findings.append(Finding(FINDING_THERMAL, path, "thermal_ok != true"))
    if numbers["mem_available_gib"] < numbers["mem_cap_gib"] + headroom_gib:
        findings.append(
            Finding(
                FINDING_MEMORY,
                path,
                f"mem_available_gib={numbers['mem_available_gib']:g} < "
                f"mem_cap_gib+headroom={numbers['mem_cap_gib'] + headroom_gib:g}",
            )
        )
    if guardian_mode != "normal":
        findings.append(
            Finding(
                FINDING_GUARDIAN,
                path,
                f"mem_guardian_mode={guardian_mode!r} != 'normal'",
            )
        )
    if numbers["aer_correctable_delta"] > 0:
        findings.append(
            Finding(
                FINDING_AER,
                path,
                f"aer_correctable_delta={numbers['aer_correctable_delta']:g} > 0",
            )
        )
    if gpu_runs > 0:
        findings.append(
            Finding(
                FINDING_GPU_CHURN,
                path,
                f"gpu_runs_since_boot={gpu_runs}: GPU уже запускался в этой "
                "загрузке — правило «один GPU-прогон на загрузку»: "
                "reboot перед длинным прогоном",
            )
        )

    return findings


def evaluate_dir(
    directory: Path | str,
    *,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    headroom_gib: float = DEFAULT_HEADROOM_GIB,
    now: datetime | None = None,
    run_ref: str | None = None,
) -> list[Finding]:
    """Проверяет все ``*.json``-отчёты каталога; пусто = PASS.

    Отсутствующий или пустой каталог — находка ``host-health-missing``
    (ложный зелёный запрещён). Каталог-аргумент, который существует, но не
    является каталогом, — ошибка входа (``InputError``, код 2).
    """
    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise InputError("текущее время без смещения зоны")

    directory = Path(directory)
    if directory.exists() and not directory.is_dir():
        raise InputError(f"--dir не каталог: {directory}")
    if not directory.is_dir():
        return [
            Finding(
                FINDING_MISSING,
                str(directory),
                "каталог отчётов host-health отсутствует — гейт не может быть пройден",
            )
        ]

    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        return [
            _unverifiable(
                str(directory), f"каталог отчётов не читается: {exc}"
            )
        ]
    reports = sorted(
        path for path in entries if path.is_file() and path.suffix.lower() == ".json"
    )
    if not reports:
        return [
            Finding(
                FINDING_MISSING,
                str(directory),
                "каталог пуст: нет ни одного отчёта host-health — ложный PASS запрещён",
            )
        ]

    findings: list[Finding] = []
    matched = 0
    for path in reports:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            findings.append(
                _unverifiable(str(path), f"отчёт не читается как JSON: {exc}")
            )
            continue
        if run_ref is not None:
            # Отчёт обязан относиться к ЗАПУСКАЕМОМУ прогону: чужой (пусть и
            # чистый) отчёт не открывает дверь новому запуску. Отчёт другого
            # прогона не участвует и в PASS-подтверждениях, и в находках — он
            # просто не про этот запуск.
            declared = str((data or {}).get("run_ref") or "")
            if declared != run_ref:
                continue
            matched += 1
        findings.extend(
            check_report(
                data,
                str(path),
                now=now,
                max_age_hours=max_age_hours,
                headroom_gib=headroom_gib,
            )
        )
    if run_ref is not None and matched == 0:
        findings.append(
            Finding(
                FINDING_RUN_MISMATCH,
                str(directory),
                f"нет отчёта host-health для прогона {run_ref!r}: "
                "чужой отчёт не считается подтверждением",
            )
        )
    return findings


def _healthy_report(now: datetime) -> dict[str, Any]:
    """Здоровая фикстура selftest: все правила зелёные."""
    start = now.replace(microsecond=0) - timedelta(hours=2)
    end = start + timedelta(minutes=40)
    return {
        "schema": SCHEMA,
        "generated_at": (now - timedelta(minutes=5)).isoformat(timespec="seconds"),
        "host": "spark-selftest",
        "run_ref": "axiom-selftest",
        "boots": [
            {
                "index": -1,
                "start": start.isoformat(timespec="seconds"),
                "end": end.isoformat(timespec="seconds"),
                "clean_shutdown": True,
            }
        ],
        "boot_started_at": (now - timedelta(hours=3)).isoformat(timespec="seconds"),
        "gpu_runs_since_boot": 0,
        "gpu_touched_since_boot": False,
        "current_uptime_min": 12,
        "mem_available_gib": 86,
        "mem_cap_gib": 40,
        "aer_correctable_delta": 0,
        "xid_count": 0,
        "thermal_ok": True,
        "mem_guardian_mode": "normal",
    }


def run_selftest() -> int:
    """Мутанты контракта: ≥17; каждый либо убит своим классом, либо обязан
    остаться PASS (штатная короткая загрузка, старая загрузка вне окна,
    ноль GPU-прогонов, прогоны до начала загрузки).

    Печатает построчный вердикт и финальный счёт ``killed/total`` — этот счёт
    читает ``tools/properties/mutate.py`` (wrapped-страж, ADR-039).
    """
    now = datetime.now(timezone.utc)

    def with_boot(**overrides: Any) -> dict[str, Any]:
        report = _healthy_report(now)
        report.update(overrides)
        return report

    def with_boot_field(**boot_overrides: Any) -> dict[str, Any]:
        report = _healthy_report(now)
        boot = dict(report["boots"][0])
        boot.update(boot_overrides)
        report["boots"] = [boot]
        return report

    def empty_dir(case: Path) -> None:
        return None

    def broken_json(case: Path) -> None:
        (case / "report.json").write_text("{не json", encoding="utf-8")

    def write(report: dict[str, Any]):
        def setup(case: Path) -> None:
            (case / "report.json").write_text(
                json.dumps(report, ensure_ascii=False), encoding="utf-8"
            )

        return setup

    missing_host = _healthy_report(now)
    del missing_host["host"]

    missing_gpu_runs = _healthy_report(now)
    del missing_gpu_runs["gpu_runs_since_boot"]

    missing_boot_started = _healthy_report(now)
    del missing_boot_started["boot_started_at"]

    #: expected=None — мутант обязан остаться PASS (ни одной находки).
    mutants: list[tuple[str, Any, str | None]] = [
        ("каталог пуст", empty_dir, FINDING_MISSING),
        ("отчёт не читается как JSON", broken_json, FINDING_UNVERIFIABLE),
        ("битая схема", write(with_boot(schema="axiom-host-health/0")), FINDING_UNVERIFIABLE),
        ("нет поля host", write(missing_host), FINDING_UNVERIFIABLE),
        (
            "generated_at в будущем",
            write(with_boot(generated_at=(now + timedelta(hours=2)).isoformat(timespec="seconds"))),
            FINDING_UNVERIFIABLE,
        ),
        (
            "отчёт старше 24 ч",
            write(with_boot(generated_at=(now - timedelta(hours=48)).isoformat(timespec="seconds"))),
            FINDING_STALE,
        ),
        (
            "жёсткий отказ (clean_shutdown=false)",
            write(with_boot_field(clean_shutdown=False)),
            FINDING_HARD_RESET,
        ),
        (
            "короткая грязная загрузка (<5 мин, clean_shutdown=false)",
            write(
                with_boot_field(
                    start=(now - timedelta(minutes=30)).isoformat(timespec="seconds"),
                    end=(now - timedelta(minutes=28)).isoformat(timespec="seconds"),
                    clean_shutdown=False,
                )
            ),
            FINDING_SHORT_BOOT,
        ),
        (
            "короткая загрузка с clean_shutdown=true — PASS",
            write(
                with_boot_field(
                    start=(now - timedelta(minutes=30)).isoformat(timespec="seconds"),
                    end=(now - timedelta(minutes=28)).isoformat(timespec="seconds"),
                    clean_shutdown=True,
                )
            ),
            None,
        ),
        (
            "старая аварийная загрузка вне окна — PASS",
            write(
                with_boot_field(
                    start=(now - timedelta(hours=48, minutes=2)).isoformat(
                        timespec="seconds"
                    ),
                    end=(now - timedelta(hours=48)).isoformat(timespec="seconds"),
                    clean_shutdown=False,
                )
            ),
            None,
        ),
        ("Xid в журнале", write(with_boot(xid_count=2)), FINDING_XID),
        ("перегрев", write(with_boot(thermal_ok=False)), FINDING_THERMAL),
        (
            "не хватает памяти под cap+headroom",
            write(with_boot(mem_available_gib=45)),
            FINDING_MEMORY,
        ),
        (
            "guardian не в normal",
            write(with_boot(mem_guardian_mode="degraded")),
            FINDING_GUARDIAN,
        ),
        ("рост AER-correctable", write(with_boot(aer_correctable_delta=5)), FINDING_AER),
        (
            "1 GPU-прогон в загрузке",
            write(with_boot(gpu_runs_since_boot=1, gpu_touched_since_boot=True)),
            FINDING_GPU_CHURN,
        ),
        (
            "0 GPU-прогонов — PASS",
            write(with_boot(gpu_runs_since_boot=0, gpu_touched_since_boot=False)),
            None,
        ),
        (
            "boot_started_at сброшен: прогоны до него не считаются — PASS",
            write(
                with_boot(
                    boot_started_at=(now - timedelta(minutes=10)).isoformat(
                        timespec="seconds"
                    ),
                    gpu_runs_since_boot=0,
                    gpu_touched_since_boot=False,
                )
            ),
            None,
        ),
        (
            "нет поля gpu_runs_since_boot",
            write(missing_gpu_runs),
            FINDING_UNVERIFIABLE,
        ),
        (
            "нет поля boot_started_at",
            write(missing_boot_started),
            FINDING_UNVERIFIABLE,
        ),
        (
            "gpu_touched_since_boot расходится с числом прогонов",
            write(with_boot(gpu_runs_since_boot=1, gpu_touched_since_boot=False)),
            FINDING_UNVERIFIABLE,
        ),
    ]

    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="host-health-selftest-") as tmp:
        root = Path(tmp)

        baseline_dir = root / "baseline"
        baseline_dir.mkdir()
        (baseline_dir / "report.json").write_text(
            json.dumps(_healthy_report(now), ensure_ascii=False), encoding="utf-8"
        )
        baseline_findings = evaluate_dir(baseline_dir, now=now)
        checks.append(
            (
                "здоровый отчёт — PASS",
                baseline_findings == [],
            )
        )

        # Привязка к прогону: чужой отчёт не открывает дверь новому запуску.
        foreign = evaluate_dir(
            baseline_dir, now=now, run_ref="другой-прогон"
        )
        checks.append(
            (
                "чужой run_ref — host-health-run-mismatch",
                any(f.cls == FINDING_RUN_MISMATCH for f in foreign),
            )
        )
        own = evaluate_dir(
            baseline_dir,
            now=now,
            run_ref=str(_healthy_report(now).get("run_ref")),
        )
        checks.append(("свой run_ref — находок нет", own == []))

        killed = 0
        for number, (name, setup, expected) in enumerate(mutants):
            case = root / f"mutant-{number}"
            case.mkdir()
            setup(case)
            findings = evaluate_dir(case, now=now)
            if expected is None:
                ok = not findings
                label = f"мутант «{name}» остаётся PASS"
            else:
                classes = {finding.cls for finding in findings}
                ok = expected in classes
                label = f"мутант «{name}» убит классом {expected}"
            killed += int(ok)
            checks.append((label, ok))

    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"[host-health:selftest] {'OK' if ok else 'FAIL'}: {name}")
    total = len(mutants)
    if failed or killed != total:
        print(f"host-health:selftest: FAIL ({killed}/{total} мутантов убито)")
        return EXIT_FAIL
    print(f"host-health:selftest: OK ({killed}/{total} мутантов убито)")
    return EXIT_PASS


def _print_findings(findings: list[Finding]) -> None:
    for finding in findings:
        print(f"[{finding.cls}] {finding.path}: {finding.message}")


def _input_error(message: str, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {"schema": "host-health-check/1", "status": "error", "error": message},
                ensure_ascii=False,
            )
        )
    else:
        print(f"ОШИБКА ВХОДА: {message}", file=sys.stderr)
    return EXIT_INPUT_ERROR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="H8: host-health гейт перед прогоном на GB10 "
        "(схема axiom-host-health/1)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DIR,
        help=f"каталог отчётов host-health (по умолчанию {DEFAULT_DIR})",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=DEFAULT_MAX_AGE_HOURS,
        help=f"предельный возраст отчёта, ч (по умолчанию {DEFAULT_MAX_AGE_HOURS:g})",
    )
    parser.add_argument(
        "--headroom-gib",
        type=float,
        default=DEFAULT_HEADROOM_GIB,
        help=f"запас памяти сверх mem_cap_gib, ГиБ (по умолчанию {DEFAULT_HEADROOM_GIB:g})",
    )
    parser.add_argument(
        "--run-ref",
        default=None,
        help="отчёт обязан относиться к этому прогону (иначе host-health-run-mismatch)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="прогнать мутанты контракта (≥17) во временном каталоге",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="на PASS молчать; на FAIL печатать только находки",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="машиночитаемый вывод (схема host-health-check/1)",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if not math.isfinite(args.max_age_hours) or args.max_age_hours <= 0:
        return _input_error("--max-age-hours должен быть > 0", args.json)
    if not math.isfinite(args.headroom_gib) or args.headroom_gib < 0:
        return _input_error("--headroom-gib должен быть >= 0", args.json)

    try:
        findings = evaluate_dir(
            args.dir,
            max_age_hours=args.max_age_hours,
            headroom_gib=args.headroom_gib,
            run_ref=args.run_ref,
        )
    except InputError as exc:
        return _input_error(str(exc), args.json)

    if args.json:
        print(
            json.dumps(
                {
                    "schema": "host-health-check/1",
                    "status": "fail" if findings else "pass",
                    "dir": str(args.dir),
                    "findings": [finding.as_dict() for finding in findings],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.quiet:
        _print_findings(findings)
    elif findings:
        _print_findings(findings)
        print(f"host-health: FAIL ({len(findings)} находок)")
    else:
        print("host-health: PASS (находок нет)")

    return EXIT_FAIL if findings else EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
