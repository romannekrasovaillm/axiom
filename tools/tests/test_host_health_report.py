"""Тесты коллектора host-health (tools/host_health_report.py, H8).

Покрытие HANDOFF-H8 §3: парсеры на текстовых фикстурах —
``journalctl --list-boots`` → boots; наличие ``systemd-shutdown`` →
``clean_shutdown``; ``MemAvailable`` → ГиБ; dmesg-строки → Xid/thermal/OOM;
лог guardian → mode. Никаких вызовов journalctl из тестов: тесты — обычные
функции на текстовых фикстурах и временных каталогах.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from tools import check_host_health as chh
from tools import host_health_report as hhr

BOOTS_TEXT = """\
-2 9f1a2b3c4d5e4f6a8b9c0d1e2f3a4b5c Sun 2026-11-24 12:59:00 MSK—Sun 2026-11-24 13:11:04 MSK
-1 8e2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d Sun 2026-11-24 13:37:21 MSK—Sun 2026-11-24 13:37:46 MSK
 0 7d3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e Sun 2026-11-24 13:55:00 MSK—Sun 2026-11-24 14:10:00 MSK
"""

BOOTS_ISO_TEXT = """\
-1 0123456789abcdef0123456789abcdef 2026-11-24T12:59:00+03:00—2026-11-24T13:11:04+03:00
 0 fedcba9876543210fedcba9876543210 2026-11-24T13:55:00+03:00—2026-11-24T14:10:00+03:00
"""

KERNEL_TEXT = """\
[  123.456789] NVRM: Xid (PCI:0000:01:00): 79, pid=1234, name=python3
[  124.000000] NVRM: error in the GPU
[  125.000000] mce: [Hardware Error]: Machine check events logged
[  126.000000] Out of memory: Killed process 4321 (python3) total-vm:1kB
"""

MEMINFO_TEXT = """\
MemTotal:       126849148 kB
MemFree:          1234567 kB
MemAvailable:   90229588 kB
Buffers:          123456 kB
"""


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = hhr.main(argv)
    return code, out.getvalue(), err.getvalue()


# --- journalctl --list-boots ------------------------------------------------


def test_parse_list_boots_c_locale() -> None:
    boots = hhr.parse_list_boots(BOOTS_TEXT)
    assert [boot.index for boot in boots] == [-2, -1, 0]
    assert boots[0].start.year == 2026
    assert boots[0].start.month == 11
    assert boots[0].start.day == 24
    assert boots[0].start.hour == 12 and boots[0].start.minute == 59
    assert boots[0].end.hour == 13 and boots[0].end.minute == 11
    assert boots[0].end - boots[0].start == timedelta(minutes=12, seconds=4)
    assert boots[1].end - boots[1].start == timedelta(seconds=25)


def test_parse_list_boots_iso_offsets() -> None:
    boots = hhr.parse_list_boots(BOOTS_ISO_TEXT)
    assert [boot.index for boot in boots] == [-1, 0]
    assert boots[0].start.utcoffset() == timedelta(hours=3)
    assert boots[0].end - boots[0].start == timedelta(minutes=12, seconds=4)


def test_parse_list_boots_single_timestamp_means_zero_length() -> None:
    boots = hhr.parse_list_boots(" 0 abc Sun 2026-11-24 13:55:00 MSK\n")
    assert len(boots) == 1
    assert boots[0].start == boots[0].end


def test_parse_list_boots_skips_garbage() -> None:
    assert hhr.parse_list_boots("") == []
    assert hhr.parse_list_boots("no boots here\n-- List of boots --\n") == []


def test_select_window_boots_excludes_current() -> None:
    selected = hhr.select_window_boots(hhr.parse_list_boots(BOOTS_TEXT))
    assert [boot.index for boot in selected] == [-2, -1]


def test_select_window_boots_respects_limit() -> None:
    boots = hhr.parse_list_boots(BOOTS_TEXT)
    limited = hhr.select_window_boots(boots, limit=1)
    assert [boot.index for boot in limited] == [-1]
    assert hhr.select_window_boots(boots, limit=0) == []


# --- systemd-shutdown -> clean_shutdown -------------------------------------


def test_has_clean_shutdown_marker() -> None:
    journal = (
        "systemd[1]: Reached target reboot.target\n"
        "systemd-shutdown[1]: Syncing filesystems and block devices.\n"
        "systemd-shutdown[1]: Powering off.\n"
    )
    assert hhr.has_clean_shutdown(journal) is True


def test_hard_reset_has_no_clean_shutdown_marker() -> None:
    journal = "kernel: NVRM: Xid (PCI:0000:01:00): 79\n"
    assert hhr.has_clean_shutdown(journal) is False


# --- /proc/meminfo -> GiB ----------------------------------------------------


def test_parse_meminfo_available_gib() -> None:
    values = hhr.parse_meminfo(MEMINFO_TEXT)
    assert values["MemTotal"] == 126849148
    assert values["MemAvailable"] == 90229588
    gib = hhr.kib_to_gib(values["MemAvailable"])
    assert gib == round(90229588 / (1024**2), 1) == 86.0


def test_parse_meminfo_without_available_raises() -> None:
    try:
        hhr.parse_meminfo("MemTotal: 126849148 kB\n")
    except hhr.CollectorError:
        return
    raise AssertionError("ожидался CollectorError без MemAvailable")


# --- /proc/uptime ------------------------------------------------------------


def test_parse_uptime_min() -> None:
    assert hhr.parse_uptime_min("720.55 123.00\n") == 12
    assert hhr.parse_uptime_min("59.9 1.0\n") == 0


def test_parse_uptime_rejects_garbage() -> None:
    for text in ("", "not-a-number 1.0\n", "-5 1.0\n"):
        try:
            hhr.parse_uptime_min(text)
        except hhr.CollectorError:
            continue
        raise AssertionError(f"ожидался CollectorError для {text!r}")


# --- dmesg/journalctl -k -> Xid/thermal/OOM ---------------------------------


def test_scan_kernel_log_severe_events_aggregate() -> None:
    scan = hhr.scan_kernel_log(KERNEL_TEXT)
    # Строки: Xid, NVRM error, MCE, Out of memory — по одной на строку.
    assert scan.xid_count == 4
    assert scan.thermal_ok is True


def test_scan_kernel_log_thermal_critical() -> None:
    scan = hhr.scan_kernel_log(
        "[  127.000000] thermal thermal_zone0: critical temperature reached\n"
    )
    assert scan.thermal_ok is False
    assert scan.xid_count == 0


def test_scan_kernel_log_clean() -> None:
    scan = hhr.scan_kernel_log("[    0.000000] Booting Linux on physical CPU 0x0\n")
    assert scan == hhr.KernelScan(xid_count=0, thermal_ok=True)


# --- mem_guardian.log -> mode ------------------------------------------------


def test_guardian_mode_last_line_ok() -> None:
    text = "2026-11-24 13:40:00 trimming caches\n2026-11-24 13:50:00 OK\n"
    assert hhr.guardian_mode_from_text(text) == "normal"


def test_guardian_mode_not_ok_is_degraded() -> None:
    assert hhr.guardian_mode_from_text("2026-11-24 13:50:00 NOT OK\n") == "degraded"


def test_guardian_mode_other_line_is_degraded() -> None:
    assert hhr.guardian_mode_from_text("2026-11-24 13:50:00 trimming every 5s\n") == "degraded"


def test_guardian_mode_empty_is_unknown() -> None:
    assert hhr.guardian_mode_from_text("") == "unknown"
    assert hhr.guardian_mode_from_text("\n\n") == "unknown"


def test_guardian_mode_reads_file_tail() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "mem_guardian.log"
        log.write_text("old noise\n" * 1000 + "2026-11-24 13:50:00 OK\n", encoding="utf-8")
        assert hhr.guardian_mode(log) == "normal"


def test_guardian_mode_missing_file_is_unknown() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        assert hhr.guardian_mode(Path(tmp) / "absent.log") == "unknown"


# --- отчёт и его совместимость с валидатором --------------------------------


def _fixture_report(now: datetime) -> dict:
    start = now - timedelta(hours=2)
    end = start + timedelta(minutes=30)
    return hhr.build_report(
        run_ref="axiom-slice-s1",
        host="spark-44c3",
        boots=[
            {
                "index": -1,
                "start": start.isoformat(timespec="seconds"),
                "end": end.isoformat(timespec="seconds"),
                "clean_shutdown": True,
            }
        ],
        current_uptime_min=12,
        mem_available_gib=86.1,
        mem_cap_gib=40.0,
        aer_correctable_delta=0,
        kernel=hhr.KernelScan(xid_count=0, thermal_ok=True),
        guardian_mode="normal",
        now=now,
    )


def test_build_report_matches_schema() -> None:
    now = datetime(2026, 11, 24, 13, 55, 0, tzinfo=timezone.utc)
    report = _fixture_report(now)
    assert report["schema"] == "axiom-host-health/1"
    assert report["generated_at"] == "2026-11-24T13:55:00+00:00"
    assert report["host"] == "spark-44c3"
    assert report["run_ref"] == "axiom-slice-s1"
    assert report["current_uptime_min"] == 12
    assert report["mem_available_gib"] == 86.1
    assert report["mem_cap_gib"] == 40.0
    assert report["aer_correctable_delta"] == 0
    assert report["xid_count"] == 0
    assert report["thermal_ok"] is True
    assert report["mem_guardian_mode"] == "normal"
    assert set(report) == {
        "schema",
        "generated_at",
        "host",
        "run_ref",
        "boots",
        "current_uptime_min",
        "mem_available_gib",
        "mem_cap_gib",
        "aer_correctable_delta",
        "xid_count",
        "thermal_ok",
        "mem_guardian_mode",
    }


def test_built_report_passes_validator() -> None:
    now = datetime(2026, 11, 24, 13, 55, 0, tzinfo=timezone.utc)
    findings = chh.check_report(_fixture_report(now), "collector.json", now=now)
    assert findings == []


def test_write_report_names_file_by_run_ref() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        now = datetime.now(timezone.utc)
        report = _fixture_report(now)
        path = hhr.write_report(report, Path(tmp) / "evidence", "axiom-slice-s1")
        assert path == Path(tmp) / "evidence" / "axiom-slice-s1.json"
        assert json.loads(path.read_text(encoding="utf-8"))["schema"] == hhr.SCHEMA


# --- отказ с кодом 2 (пустой отчёт запрещён) --------------------------------


def test_main_refuses_without_journalctl() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(
            hhr, "environment_error", return_value="journalctl не найден в PATH"
        ):
            code, out, err = _run_main(
                ["--run-ref", "axiom-slice-s1", "--out-dir", tmp]
            )
        assert code == hhr.EXIT_REFUSED
        assert code == 2
        assert "отказ" in err
        assert out == ""
        assert list(Path(tmp).glob("*.json")) == []


def test_main_rejects_path_traversal_run_ref() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = _run_main(["--run-ref", "../evil", "--out-dir", tmp])
        assert code == hhr.EXIT_REFUSED
        assert "run-ref" in err
        assert list(Path(tmp).glob("*.json")) == []


def test_main_rejects_negative_aer_count() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = _run_main(
            ["--run-ref", "axiom-slice-s1", "--aer-count", "-1", "--out-dir", tmp]
        )
        assert code == hhr.EXIT_REFUSED
        assert "aer-count" in err


def test_main_requires_run_ref() -> None:
    try:
        hhr.main([])
    except SystemExit as exc:
        assert exc.code == 2
        return
    raise AssertionError("--run-ref обязателен: ожидался SystemExit(2)")


def test_run_ref_regex_accepts_expected_names() -> None:
    for name in ("axiom-slice-s1", "run_2026.11.24", "A1"):
        assert hhr._RUN_REF_RE.fullmatch(name) is not None
    for name in ("", "../evil", "with space", "-lead", "a/b"):
        assert hhr._RUN_REF_RE.fullmatch(name) is None
