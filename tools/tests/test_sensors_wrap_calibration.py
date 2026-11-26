"""S-015 wrap_calibration — тесты датчика."""

import json

import pytest

from tools.sensors import wrap_calibration as mod


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _env_v1_report(*, pinning=None, cells=None, aggregate=None):
    """Отчёт производителя env-v1 (``python3 -m env.main calibrate``)."""
    report = {
        "calibration_id": "calib-jaxlm-7",
        "model": "jaxlm",
        "model_seed": 7,
        "env_version": "environment-v1",
        "pinning": pinning if pinning is not None else {"arch_ml_build": "ab" * 32},
        "matrix": {
            "jaxlm": cells if cells is not None else [
                {"task_id": "task-l0-a", "source": "real", "level": "L0", "pass": True},
                {"task_id": "task-l0-b", "source": "real", "level": "L0", "pass": False},
                {"task_id": "task-l1-a", "source": "real", "level": "L1", "pass": True},
                {"task_id": "task-l1-b", "source": "real", "level": "L1", "pass": False},
                {"task_id": "task-l1-c", "source": "real", "level": "L1", "pass": True},
            ],
        },
        "aggregate": aggregate if aggregate is not None else {"pass_rate": 0.6},
        "readiness": {"ready": True, "pass_rate_range": [0.1, 0.9]},
    }
    return report


def test_selftest_green():
    assert mod.run_selftest() == 0


def test_missing_report_unverified(tmp_path):
    written = mod.measure(tmp_path / "nope.json", out_dir=tmp_path)
    assert written["pass_rate"]["status"] == "unverified"


def test_reads_calibration_on_repo(tmp_path):
    written = mod.measure(out_dir=tmp_path)
    # На репозитории есть evidence/track2-stage-a-*/calibration.json.
    assert written["pass_rate"]["value"] is not None
    assert "aggregate" in written["pass_rate"]["value"]


def test_env_v1_per_level_and_aggregate(tmp_path):
    """(а) env-v1: доли pass по уровням и aggregate из aggregate.pass_rate."""
    report = _write(tmp_path / "calibration-jaxlm.json", _env_v1_report())
    written = mod.measure(report, out_dir=tmp_path)
    value = written["pass_rate"]["value"]
    assert written["pass_rate"]["status"] == "ok"
    assert value["L0"] == 0.5
    assert value["L1"] == pytest.approx(2 / 3)
    # aggregate берётся из отчёта, а не пересчитывается по ячейкам (2/3).
    assert value["aggregate"] == 0.6
    assert set(value) == {"L0", "L1", "aggregate"}


def test_env_v1_pinning_checkpoint_ok_and_defects_unverified(tmp_path):
    """(б) env-v1 + pinning: чекпойнт ok, defects unverified (не пустой список)."""
    sha = "cd" * 32
    report = _write(
        tmp_path / "calibration-jaxlm.json",
        _env_v1_report(pinning={"arch_ml_build": "ab" * 32, "model_checkpoint_sha256": sha}),
    )
    written = mod.measure(report, out_dir=tmp_path)
    assert written["model_checkpoint_sha256"]["status"] == "ok"
    assert written["model_checkpoint_sha256"]["value"] == sha
    assert written["defects"]["status"] == "unverified"
    assert written["defects"]["value"] is None
    assert written["defects"]["note"] == "env-v1 отчёт не несёт списка дефектов"


def test_unknown_schema_fail_closed(tmp_path):
    """(в) ни matrix+aggregate, ни metrics.pass_rate_L* → unverified, не «0.0»."""
    report = _write(
        tmp_path / "calibration-unknown.json",
        {"model": "x", "pinning": {}, "readiness": {"ready": False}},
    )
    written = mod.measure(report, out_dir=tmp_path)
    assert written["pass_rate"]["status"] == "unverified"
    assert written["pass_rate"]["value"] is None
    assert written["pass_rate"]["note"]


def test_track2_branch_preserved(tmp_path):
    """(г) документ Track-2 читается прежним путём (metrics + subject + defects)."""
    report = _write(
        tmp_path / "calibration.json",
        {
            "metrics": {"pass_rate_L0": 0.25, "pass_rate_L1": 0.5, "aggregate_pass_rate": 0.375},
            "subject_of_measurement": {"gguf_sha256": "ab" * 32, "model_name_in_report": "ext"},
            "defects": [{"id": "DEF-1"}, "DEF-2"],
        },
    )
    written = mod.measure(report, out_dir=tmp_path)
    assert written["pass_rate"]["status"] == "ok"
    assert written["pass_rate"]["value"] == {"L0": 0.25, "L1": 0.5, "aggregate": 0.375}
    assert written["model_checkpoint_sha256"]["value"] == "ab" * 32
    assert written["defects"]["value"] == ["DEF-1", "DEF-2"]


def test_checkpoint_pin_conflict_unverified(tmp_path):
    """Расхождение subject- и pinning-пинов — конфликт, а не выбор одного."""
    payload = _env_v1_report(pinning={"model_checkpoint_sha256": "cd" * 32})
    payload["subject_of_measurement"] = {"checkpoint_sha256": "ef" * 32}
    report = _write(tmp_path / "calibration-jaxlm.json", payload)
    written = mod.measure(report, out_dir=tmp_path)
    assert written["model_checkpoint_sha256"]["status"] == "unverified"
    assert written["model_checkpoint_sha256"]["value"] is None
    assert "конфликт" in written["model_checkpoint_sha256"]["note"]
    assert "cd" * 32 in written["model_checkpoint_sha256"]["note"]
    assert "ef" * 32 in written["model_checkpoint_sha256"]["note"]


def test_dual_schema_prefers_track2_with_note(tmp_path):
    """metrics и matrix одновременно → ветка Track-2 + note о двойной схеме."""
    payload = _env_v1_report()
    payload["metrics"] = {"pass_rate_L0": 1.0, "aggregate_pass_rate": 1.0}
    report = _write(tmp_path / "calibration-dual.json", payload)
    written = mod.measure(report, out_dir=tmp_path)
    assert written["pass_rate"]["value"] == {"L0": 1.0, "aggregate": 1.0}
    assert "двойная схема" in written["pass_rate"]["note"]


def test_env_v1_unknown_level_listed_in_note(tmp_path):
    """Неизвестный уровень не попадает в значение, но перечислен в note."""
    cells = [
        {"task_id": "task-l0-a", "level": "L0", "pass": True},
        {"task_id": "task-l9-a", "level": "L9", "pass": True},
    ]
    report = _write(
        tmp_path / "calibration-jaxlm.json",
        _env_v1_report(cells=cells, aggregate={"pass_rate": 1.0}),
    )
    written = mod.measure(report, out_dir=tmp_path)
    value = written["pass_rate"]["value"]
    assert value["L0"] == 1.0
    assert "L9" not in value
    assert "L9" in written["pass_rate"]["note"]
