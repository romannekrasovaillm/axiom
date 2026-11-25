"""Тесты стража host-health (tools/check_host_health.py, H8/H8b/H14).

Покрытие HANDOFF-H8 §3: здоровый отчёт → PASS; каждый мутант краснеет:
пустой/отсутствующий каталог, stale, будущая дата, битая схема, короткая
загрузка, hard reset, Xid, память, guardian, AER.

H8b: загрузки вне окна ``generated_at - max_age_hours`` не участвуют в
находках (старый hard reset не краснеет); ``host-short-boot`` — только при
``clean_shutdown=false``, штатная короткая перезагрузка — PASS.

H14: ``gpu_runs_since_boot > 0`` → ``host-gpu-churn`` (один GPU-прогон на
загрузку); отсутствие полей H14 → ``host-health-unverifiable`` (fail-closed).
Сеть, journalctl и pytest-фикстуры не нужны: тесты — обычные функции на
временных каталогах.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tools import check_host_health as chh

NOW = datetime(2026, 11, 24, 13, 55, 0, tzinfo=timezone.utc)
ALL_CLASSES = {
    "host-health-missing",
    "host-health-unverifiable",
    "host-health-stale",
    "host-hard-reset",
    "host-short-boot",
    "host-xid",
    "host-thermal",
    "host-memory",
    "host-guardian-degraded",
    "host-aer-growth",
    "host-gpu-churn",
}


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _healthy(now: datetime = NOW, **overrides) -> dict:
    start = now - timedelta(hours=2)
    end = start + timedelta(minutes=40)
    report = {
        "schema": chh.SCHEMA,
        "generated_at": _iso(now - timedelta(minutes=5)),
        "host": "spark-selftest",
        "run_ref": "axiom-slice-s1",
        "boots": [
            {
                "index": -1,
                "start": _iso(start),
                "end": _iso(end),
                "clean_shutdown": True,
            }
        ],
        "boot_started_at": _iso(now - timedelta(hours=3)),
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
    report.update(overrides)
    return report


def _write(directory: Path, report: dict, name: str = "report.json") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


def _check(directory: Path, now: datetime = NOW, **kwargs) -> list[chh.Finding]:
    return chh.evaluate_dir(directory, now=now, **kwargs)


def _classes(findings: list[chh.Finding]) -> set[str]:
    return {finding.cls for finding in findings}


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = chh.main(argv)
    return code, out.getvalue(), err.getvalue()


def _dynamic_report(**overrides) -> dict:
    """Отчёт относительно реального времени — для тестов CLI."""
    return _healthy(datetime.now(timezone.utc), **overrides)


# --- контракт классов --------------------------------------------------------


def test_finding_classes_contract_has_exactly_eleven() -> None:
    assert set(chh.FINDING_CLASSES) == ALL_CLASSES
    assert len(chh.FINDING_CLASSES) == 11


def test_exit_code_contract() -> None:
    assert (chh.EXIT_PASS, chh.EXIT_FAIL, chh.EXIT_INPUT_ERROR) == (0, 1, 2)


# --- здоровый отчёт -> PASS --------------------------------------------------


def test_healthy_report_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy())
        assert _check(directory) == []


def test_healthy_report_pass_through_cli_json() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _dynamic_report())
        code, out, _ = _run_main(["--dir", str(directory), "--json"])
        payload = json.loads(out)
        assert code == chh.EXIT_PASS
        assert payload["status"] == "pass"
        assert payload["findings"] == []


def test_healthy_report_default_flags_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _dynamic_report())
        code, out, _ = _run_main(["--dir", str(directory)])
        assert code == chh.EXIT_PASS
        assert "PASS" in out


# --- host-health-missing -----------------------------------------------------


def test_empty_directory_is_missing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        findings = _check(Path(tmp))
        assert _classes(findings) == {chh.FINDING_MISSING}


def test_missing_directory_is_missing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "does-not-exist"
        findings = _check(directory)
        assert _classes(findings) == {chh.FINDING_MISSING}
        code, out, _ = _run_main(["--dir", str(directory), "--quiet"])
        assert code == chh.EXIT_FAIL
        assert chh.FINDING_MISSING in out


# --- host-health-unverifiable ------------------------------------------------


def test_unreadable_json_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        directory.mkdir(exist_ok=True)
        (directory / "broken.json").write_text("{не json", encoding="utf-8")
        findings = _check(directory)
        assert _classes(findings) == {chh.FINDING_UNVERIFIABLE}


def test_schema_mismatch_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(schema="axiom-host-health/0"))
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_missing_required_field_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        report = _healthy()
        del report["host"]
        _write(directory, report)
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_naive_generated_at_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(generated_at="2026-11-24T13:50:00"))
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_future_generated_at_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(generated_at=_iso(NOW + timedelta(hours=1))))
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_bad_boot_dates_are_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(hours=1)
        report = _healthy(
            boots=[
                {
                    "index": -1,
                    "start": _iso(start),
                    "end": _iso(start - timedelta(minutes=10)),
                    "clean_shutdown": True,
                }
            ]
        )
        _write(directory, report)
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


# --- host-health-stale -------------------------------------------------------


def test_stale_report_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(generated_at=_iso(NOW - timedelta(hours=25))))
        assert _classes(_check(directory)) == {chh.FINDING_STALE}


def test_fresh_23h_report_not_stale() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(generated_at=_iso(NOW - timedelta(hours=23))))
        assert _check(directory) == []


def test_stale_respects_max_age_option() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(generated_at=_iso(NOW - timedelta(hours=12))))
        assert chh.FINDING_STALE in _classes(_check(directory, max_age_hours=6.0))
        assert _check(directory, max_age_hours=24.0) == []


# --- host-hard-reset / host-short-boot ---------------------------------------


def test_hard_reset_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        report = _healthy()
        report["boots"][0]["clean_shutdown"] = False
        _write(directory, report)
        assert chh.FINDING_HARD_RESET in _classes(_check(directory))


def _report_with_boot(start: datetime, end: datetime, clean: bool) -> dict:
    report = _healthy()
    report["boots"][0].update(
        start=_iso(start), end=_iso(end), clean_shutdown=clean
    )
    return report


def test_short_dirty_boot_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(minutes=30)
        _write(
            directory,
            _report_with_boot(start, start + timedelta(seconds=25), clean=False),
        )
        classes = _classes(_check(directory))
        assert chh.FINDING_SHORT_BOOT in classes
        assert chh.FINDING_HARD_RESET in classes


def test_short_clean_boot_passes() -> None:
    # H8b §2: штатная короткая перезагрузка (25 с, clean_shutdown=true) — не дефект.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(minutes=30)
        _write(
            directory,
            _report_with_boot(start, start + timedelta(seconds=25), clean=True),
        )
        assert _check(directory) == []


def test_five_minute_boot_is_not_short() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(minutes=30)
        report = _healthy()
        report["boots"][0].update(
            start=_iso(start), end=_iso(start + timedelta(minutes=5))
        )
        _write(directory, report)
        assert _check(directory) == []


# --- окно --max-age-hours (H8b §1) -------------------------------------------


def test_hard_reset_outside_window_passes() -> None:
    # H8b §1: загрузка с end раньше generated_at - 24 ч не участвует вовсе,
    # даже будучи короткой и аварийной.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(hours=50)
        _write(
            directory,
            _report_with_boot(start, start + timedelta(minutes=2), clean=False),
        )
        assert _check(directory) == []


def test_window_is_anchored_to_generated_at() -> None:
    # Отчёт сгенерирован 20 ч назад: загрузка 30 ч назад (25 ч до now) ещё
    # в окне отчёта (cutoff = generated_at - 24 ч = now - 44 ч) → hard reset.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(hours=30)
        report = _report_with_boot(
            start, start + timedelta(minutes=40), clean=False
        )
        report["generated_at"] = _iso(NOW - timedelta(hours=20))
        _write(directory, report)
        assert chh.FINDING_HARD_RESET in _classes(_check(directory))


def test_boot_ending_exactly_at_window_edge_participates() -> None:
    # «Не старше» — включительно: end == generated_at - max_age_hours в окне.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        end = NOW - timedelta(minutes=5) - timedelta(hours=24)
        _write(
            directory,
            _report_with_boot(end - timedelta(minutes=10), end, clean=False),
        )
        assert chh.FINDING_HARD_RESET in _classes(_check(directory))


def test_window_respects_max_age_option() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        start = NOW - timedelta(hours=10)
        _write(
            directory,
            _report_with_boot(start, start + timedelta(minutes=40), clean=False),
        )
        assert chh.FINDING_HARD_RESET in _classes(_check(directory, max_age_hours=12.0))
        assert _check(directory, max_age_hours=6.0) == []


# --- host-xid / host-thermal -------------------------------------------------


def test_xid_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(xid_count=1))
        assert _classes(_check(directory)) == {chh.FINDING_XID}


def test_thermal_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(thermal_ok=False))
        assert _classes(_check(directory)) == {chh.FINDING_THERMAL}


# --- host-memory -------------------------------------------------------------


def test_low_memory_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(mem_available_gib=49.9))
        assert _classes(_check(directory)) == {chh.FINDING_MEMORY}


def test_memory_at_cap_plus_headroom_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(mem_available_gib=50))
        assert _check(directory) == []


def test_memory_respects_headroom_option() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(mem_available_gib=55))
        assert _check(directory, headroom_gib=20.0)
        assert _check(directory, headroom_gib=10.0) == []


# --- host-guardian-degraded / host-aer-growth --------------------------------


def test_guardian_degraded_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(mem_guardian_mode="trim-cache"))
        assert _classes(_check(directory)) == {chh.FINDING_GUARDIAN}


def test_aer_growth_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(aer_correctable_delta=3))
        assert _classes(_check(directory)) == {chh.FINDING_AER}


# --- host-gpu-churn (H14) ----------------------------------------------------


def test_zero_gpu_runs_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(
            directory,
            _healthy(gpu_runs_since_boot=0, gpu_touched_since_boot=False),
        )
        assert _check(directory) == []


def test_one_gpu_run_fails_with_churn() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(
            directory,
            _healthy(gpu_runs_since_boot=1, gpu_touched_since_boot=True),
        )
        findings = _check(directory)
        assert _classes(findings) == {chh.FINDING_GPU_CHURN}
        assert "gpu_runs_since_boot=1" in findings[0].message
        assert "reboot перед длинным прогоном" in findings[0].message


def test_multiple_gpu_runs_message_names_count() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(
            directory,
            _healthy(gpu_runs_since_boot=3, gpu_touched_since_boot=True),
        )
        findings = _check(directory)
        assert _classes(findings) == {chh.FINDING_GPU_CHURN}
        assert "gpu_runs_since_boot=3" in findings[0].message


def test_missing_gpu_runs_field_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        report = _healthy()
        del report["gpu_runs_since_boot"]
        _write(directory, report)
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_missing_boot_started_at_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        report = _healthy()
        del report["boot_started_at"]
        _write(directory, report)
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_missing_gpu_touched_field_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        report = _healthy()
        del report["gpu_touched_since_boot"]
        _write(directory, report)
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_negative_gpu_runs_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(
            directory,
            _healthy(gpu_runs_since_boot=-1, gpu_touched_since_boot=False),
        )
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_non_integer_gpu_runs_is_unverifiable() -> None:
    for value in (1.0, True, "1", None):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _write(
                directory,
                _healthy(gpu_runs_since_boot=value, gpu_touched_since_boot=True),
            )
            assert _classes(_check(directory)) == {
                chh.FINDING_UNVERIFIABLE
            }, f"gpu_runs_since_boot={value!r}"


def test_inconsistent_gpu_touched_is_unverifiable() -> None:
    for runs, touched in ((1, False), (0, True)):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _write(
                directory,
                _healthy(
                    gpu_runs_since_boot=runs, gpu_touched_since_boot=touched
                ),
            )
            assert _classes(_check(directory)) == {
                chh.FINDING_UNVERIFIABLE
            }, f"runs={runs}, touched={touched}"


def test_naive_boot_started_at_is_unverifiable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(boot_started_at="2026-11-24T10:00:00"))
        assert _classes(_check(directory)) == {chh.FINDING_UNVERIFIABLE}


def test_gpu_churn_fails_cli_json() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(
            directory,
            _dynamic_report(gpu_runs_since_boot=1, gpu_touched_since_boot=True),
        )
        code, out, _ = _run_main(["--dir", str(directory), "--json"])
        payload = json.loads(out)
        assert code == chh.EXIT_FAIL
        assert payload["status"] == "fail"
        assert payload["findings"][0]["class"] == chh.FINDING_GPU_CHURN


# --- агрегация и CLI-контракт ------------------------------------------------


def test_multiple_reports_any_bad_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _healthy(), name="good.json")
        _write(directory, _healthy(xid_count=2), name="bad.json")
        code, out, _ = _run_main(["--dir", str(directory), "--quiet"])
        assert code == chh.EXIT_FAIL
        assert chh.FINDING_XID in out


def test_quiet_pass_is_silent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _dynamic_report())
        code, out, err = _run_main(["--dir", str(directory), "--quiet"])
        assert code == chh.EXIT_PASS
        assert out == ""
        assert err == ""


def test_json_failure_payload() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write(directory, _dynamic_report(xid_count=2))
        code, out, _ = _run_main(["--dir", str(directory), "--json"])
        payload = json.loads(out)
        assert code == chh.EXIT_FAIL
        assert payload["status"] == "fail"
        assert payload["findings"][0]["class"] == chh.FINDING_XID
        assert set(payload["findings"][0]) == {"class", "path", "message"}


def test_input_error_when_dir_is_file() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "not-a-dir"
        path.write_text("x", encoding="utf-8")
        code, _, err = _run_main(["--dir", str(path)])
        assert code == chh.EXIT_INPUT_ERROR
        assert "ОШИБКА ВХОДА" in err


def test_input_error_negative_headroom() -> None:
    code, _, err = _run_main(["--headroom-gib", "-1"])
    assert code == chh.EXIT_INPUT_ERROR
    assert "ОШИБКА ВХОДА" in err


def test_input_error_non_positive_max_age() -> None:
    code, _, err = _run_main(["--max-age-hours", "0"])
    assert code == chh.EXIT_INPUT_ERROR
    assert "ОШИБКА ВХОДА" in err


# --- selftest ----------------------------------------------------------------


def test_selftest_green_and_at_least_seventeen_mutants() -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = chh.run_selftest()
    text = out.getvalue()
    assert code == chh.EXIT_PASS, text
    matches = re.findall(r"(\d+)\s*/\s*(\d+)", text)
    assert matches, "selftest не публикует счёт killed/total"
    killed, total = (int(value) for value in matches[-1])
    assert total >= 17
    assert killed == total


def test_selftest_covers_passthrough_mutants() -> None:
    # H8b §3 + H14 §2: PASS-мутанты (короткая чистая загрузка, старая загрузка
    # вне окна, ноль GPU-прогонов, прогоны до начала загрузки) обязаны
    # присутствовать в selftest, а не только в тестах.
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = chh.run_selftest()
    text = out.getvalue()
    assert code == chh.EXIT_PASS, text
    assert "короткая загрузка с clean_shutdown=true" in text
    assert "старая аварийная загрузка вне окна" in text
    assert "0 GPU-прогонов — PASS" in text
    assert "boot_started_at сброшен: прогоны до него не считаются — PASS" in text


def test_selftest_covers_gpu_churn_mutants() -> None:
    # H14 §2: убивающие мутанты churn и отсутствия поля — в selftest.
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = chh.run_selftest()
    text = out.getvalue()
    assert code == chh.EXIT_PASS, text
    assert "1 GPU-прогон в загрузке" in text
    assert chh.FINDING_GPU_CHURN in text
    assert "нет поля gpu_runs_since_boot" in text
    assert "нет поля boot_started_at" in text
