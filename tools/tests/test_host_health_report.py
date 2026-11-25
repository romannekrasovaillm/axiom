"""Тесты коллектора host-health (tools/host_health_report.py, H8/H14).

Покрытие HANDOFF-H8 §3: парсеры на текстовых фикстурах —
``journalctl --list-boots`` → boots; наличие ``systemd-shutdown`` →
``clean_shutdown``; ``MemAvailable`` → ГиБ; dmesg-строки → Xid/thermal/OOM;
лог guardian → mode. Никаких вызовов journalctl из тестов: тесты — обычные
функции на текстовых фикстурах и временных каталогах.

H14 §3: счёт GPU-прогонов с начала загрузки по ``--runs-dir`` — каталоги с
``journal.json`` (``backend.platform == "gpu"``, ``started_at >=
boot_started_at``); прогоны до загрузки и каталоги без журнала не считаются.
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


def _fixture_report(now: datetime, gpu_runs_since_boot: int = 0) -> dict:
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
        boot_started_at=now - timedelta(minutes=5),
        gpu_runs_since_boot=gpu_runs_since_boot,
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
    assert report["boot_started_at"] == "2026-11-24T13:50:00+00:00"
    assert report["gpu_runs_since_boot"] == 0
    assert report["gpu_touched_since_boot"] is False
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
        "boot_started_at",
        "gpu_runs_since_boot",
        "gpu_touched_since_boot",
        "current_uptime_min",
        "mem_available_gib",
        "mem_cap_gib",
        "aer_correctable_delta",
        "xid_count",
        "thermal_ok",
        "mem_guardian_mode",
    }


def test_build_report_gpu_touched_follows_runs() -> None:
    now = datetime(2026, 11, 24, 13, 55, 0, tzinfo=timezone.utc)
    assert _fixture_report(now, gpu_runs_since_boot=0)["gpu_touched_since_boot"] is False
    report = _fixture_report(now, gpu_runs_since_boot=3)
    assert report["gpu_runs_since_boot"] == 3
    assert report["gpu_touched_since_boot"] is True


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


# --- H14: GPU-прогоны с начала загрузки --------------------------------------

BOOT_START = datetime(2026, 11, 24, 13, 55, 0, tzinfo=timezone(timedelta(hours=3)))


def _write_run(
    runs_dir: Path,
    name: str,
    *,
    platform: str | None = "gpu",
    started_at: str | None = "2026-11-24T14:05:00+03:00",
    journal: bool = True,
    raw_journal: str | None = None,
) -> Path:
    """Каталог прогона с ``journal.json`` (или без/битым — для негативов)."""
    run = runs_dir / name
    run.mkdir(parents=True)
    if not journal:
        return run
    if raw_journal is not None:
        (run / hhr.RUN_JOURNAL_NAME).write_text(raw_journal, encoding="utf-8")
        return run
    payload: dict = {"run_ref": name, "started_at": started_at}
    if platform is not None:
        payload["backend"] = {"platform": platform}
    (run / hhr.RUN_JOURNAL_NAME).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return run


def test_count_gpu_runs_only_started_after_boot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp) / "runs"
        _write_run(runs, "before", started_at="2026-11-24T13:54:59+03:00")
        _write_run(runs, "at-boot", started_at="2026-11-24T13:55:00+03:00")
        _write_run(runs, "after", started_at="2026-11-24T14:10:00+03:00")
        # Граница включительна: ровно в момент загрузки — уже прогон.
        assert hhr.count_gpu_runs_since_boot(runs, BOOT_START) == 2


def test_count_gpu_runs_ignores_non_gpu_missing_and_broken_journals() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp) / "runs"
        _write_run(runs, "gpu-ok")
        _write_run(runs, "cpu", platform="cpu")
        _write_run(runs, "no-platform", platform=None)
        _write_run(runs, "no-journal", journal=False)
        _write_run(runs, "broken", raw_journal="{не json")
        _write_run(runs, "not-object", raw_journal="[1, 2, 3]")
        _write_run(runs, "no-started-at", started_at=None)
        _write_run(runs, "bad-started-at", started_at="вчера")
        (runs / "plain-file.json").write_text("{}", encoding="utf-8")
        assert hhr.count_gpu_runs_since_boot(runs, BOOT_START) == 1


def test_count_gpu_runs_missing_dir_is_zero() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        assert hhr.count_gpu_runs_since_boot(Path(tmp) / "absent", BOOT_START) == 0


def test_count_gpu_runs_unreadable_dir_raises() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "runs"
        path.write_text("not a dir", encoding="utf-8")
        try:
            hhr.count_gpu_runs_since_boot(path, BOOT_START)
        except hhr.CollectorError:
            return
        raise AssertionError("ожидался CollectorError для --runs-dir-файла")


def test_latest_boot_start_is_current_boot() -> None:
    latest = hhr.latest_boot_start(hhr.parse_list_boots(BOOTS_TEXT))
    assert (latest.hour, latest.minute, latest.second) == (13, 55, 0)
    try:
        hhr.latest_boot_start([])
    except hhr.CollectorError:
        return
    raise AssertionError("пустой список загрузок должен давать CollectorError")


def test_parse_run_started_at_handles_offsets_and_z() -> None:
    expected = datetime(2026, 11, 24, 11, 5, tzinfo=timezone.utc)
    assert hhr.parse_run_started_at("2026-11-24T14:05:00+03:00") == expected
    assert hhr.parse_run_started_at("2026-11-24T11:05:00Z") == expected
    assert hhr.parse_run_started_at(None) is None
    assert hhr.parse_run_started_at("") is None
    assert hhr.parse_run_started_at("не-дата") is None


def test_default_runs_dir_is_shared_runs() -> None:
    assert hhr.DEFAULT_RUNS_DIR == Path.home() / "gb10-shared" / "runs"


def _patch_collection(fake_run, fake_read_proc):
    return (
        mock.patch.object(hhr, "run_command", side_effect=fake_run),
        mock.patch.object(hhr, "read_proc", side_effect=fake_read_proc),
        mock.patch.object(hhr, "guardian_mode", return_value="normal"),
    )


def test_collect_report_wires_gpu_churn_fields() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = root / "runs"
        _write_run(runs, "after-boot", started_at="2026-11-24T14:05:00+03:00")
        _write_run(runs, "before-boot", started_at="2026-11-24T12:00:00+03:00")
        _write_run(
            runs,
            "cpu-run",
            platform="cpu",
            started_at="2026-11-24T14:30:00+03:00",
        )

        def fake_run(argv: list[str], timeout: int = hhr.COMMAND_TIMEOUT_S) -> str:
            if "--list-boots" in argv:
                return BOOTS_ISO_TEXT
            if argv[0] == "dmesg":
                return "[    0.000000] Booting Linux on physical CPU 0x0\n"
            return "systemd-shutdown[1]: Powering off.\n"

        def fake_read_proc(path: Path | str) -> str:
            if str(path) == "/proc/meminfo":
                return MEMINFO_TEXT
            if str(path) == "/proc/uptime":
                return "720.0 1.0\n"
            raise AssertionError(f"неожиданный proc-файл: {path}")

        run_patch, proc_patch, guardian_patch = _patch_collection(
            fake_run, fake_read_proc
        )
        with run_patch, proc_patch, guardian_patch:
            path = hhr.collect_report(
                run_ref="axiom-slice-s1",
                host="spark-44c3",
                out_dir=root / "evidence",
                runs_dir=runs,
                mem_cap_gib=40.0,
                guardian_log=root / "guardian.log",
                aer_count=0,
            )

        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["boot_started_at"] == "2026-11-24T13:55:00+03:00"
        assert report["gpu_runs_since_boot"] == 1
        assert report["gpu_touched_since_boot"] is True
        findings = chh.check_report(
            report, str(path), now=datetime.now(timezone.utc)
        )
        assert [finding.cls for finding in findings] == [chh.FINDING_GPU_CHURN]


def test_main_passes_runs_dir_to_collect_report() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        captured: dict = {}
        runs_dir = Path(tmp) / "custom-runs"

        def fake_collect_report(**kwargs):
            captured.update(kwargs)
            return Path(tmp) / "report.json"

        with mock.patch.object(hhr, "environment_error", return_value=None), \
                mock.patch.object(
                    hhr, "collect_report", side_effect=fake_collect_report
                ):
            code, out, _ = _run_main(
                [
                    "--run-ref",
                    "axiom-slice-s1",
                    "--out-dir",
                    tmp,
                    "--runs-dir",
                    str(runs_dir),
                ]
            )
        assert code == hhr.EXIT_OK
        assert captured["runs_dir"] == runs_dir
        assert "отчёт записан" in out


def test_main_refuses_when_runs_dir_is_not_a_directory() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runs_file = Path(tmp) / "runs"
        runs_file.write_text("x", encoding="utf-8")

        def fake_run(argv: list[str], timeout: int = hhr.COMMAND_TIMEOUT_S) -> str:
            if "--list-boots" in argv:
                return BOOTS_ISO_TEXT
            return "systemd-shutdown[1]: Powering off.\n"

        def fake_read_proc(path: Path | str) -> str:
            if str(path) == "/proc/meminfo":
                return MEMINFO_TEXT
            return "720.0 1.0\n"

        run_patch, proc_patch, guardian_patch = _patch_collection(
            fake_run, fake_read_proc
        )
        with run_patch, proc_patch, guardian_patch, mock.patch.object(
            hhr, "environment_error", return_value=None
        ):
            code, _, err = _run_main(
                [
                    "--run-ref",
                    "axiom-slice-s1",
                    "--out-dir",
                    tmp,
                    "--runs-dir",
                    str(runs_file),
                ]
            )
        assert code == hhr.EXIT_REFUSED
        assert "runs-dir" in err
        assert list(Path(tmp).glob("*.json")) == []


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
