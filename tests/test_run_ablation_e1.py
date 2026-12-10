"""Раннер сетки E1: логика вердикта и защита от чужого железа/корпуса.

Тесты не обучают модель: проверяются правила, которые превращают числа точек в
вердикт (research/jev-jax/E1-RUNBOOK.md §2, §5) и отказ стартовать, если конфиг
точки смотрит не на тот корпус (AD-8: гиперпараметры и данные — из конфига).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    path = ROOT / "scripts" / "run_ablation_e1.py"
    spec = importlib.util.spec_from_file_location("run_ablation_e1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(point: str, val_loss: float, tokens: int, status: str = "ok") -> dict:
    return {"point": point, "status": status, "val_loss": val_loss, "tokens_seen": tokens}


def test_verdict_incomplete_when_budget_below_floor(runner) -> None:
    results = [
        _row("baseline", 4.70, 50_000_000),
        _row("muon", 4.60, 50_000_000),
    ]
    analysis = runner.analyse(results, "baseline", min_tokens=100_000_000, points_total=2)
    assert analysis["verdict"].startswith("INCOMPLETE")
    assert "ниже минимума" in analysis["verdict"]


def test_verdict_rejected_when_gain_below_two_percent(runner) -> None:
    results = [
        _row("baseline", 4.70, 100_000_000),
        _row("muon", 4.65, 100_000_000),
    ]
    analysis = runner.analyse(results, "baseline", min_tokens=100_000_000, points_total=2)
    assert analysis["verdict"].startswith("E1 REJECTED")
    assert analysis["best"] == {"point": "muon", "delta_val_pct": -1.064}


def test_verdict_accepted_when_gain_reaches_two_percent(runner) -> None:
    results = [
        _row("baseline", 4.70, 100_000_000),
        _row("wsd", 4.60, 100_000_000),
    ]
    analysis = runner.analyse(results, "baseline", min_tokens=100_000_000, points_total=2)
    assert analysis["verdict"].startswith("E1 ACCEPTED")
    assert "отдельного ADR" in analysis["verdict"]


def test_verdict_incomplete_when_point_failed(runner) -> None:
    results = [
        _row("baseline", 4.70, 100_000_000),
        _row("muon", 0.0, 0, status="failed"),
    ]
    analysis = runner.analyse(results, "baseline", min_tokens=100_000_000, points_total=2)
    assert analysis["verdict"].startswith("INCOMPLETE")
    assert "не выполнены точки: muon" in analysis["verdict"]


def test_point_meta_refuses_foreign_corpus(runner, tmp_path: Path) -> None:
    config = {
        "run_id": "probe",
        "checkpoint": {"out_dir": str(tmp_path / "out")},
        "data": {"manifest": "data/manifests/skeleton-corpus.yaml"},
        "optimizer": {"name": "adamw", "schedule": "cosine", "lr": 6e-4},
        "training": {"epochs": 1, "max_steps": 10},
        "seed": 1,
    }
    cfg_path = tmp_path / "point.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        runner.point_meta(cfg_path, (ROOT / "data/manifests/e1-corpus.yaml").resolve())
    assert "data.manifest" in str(excinfo.value)


def test_merge_results_keeps_previous_and_replaces_same_point(runner) -> None:
    existing = [_row("baseline", 4.70, 100_000_000), _row("muon", 4.60, 100_000_000)]
    rows = [_row("muon", 4.55, 100_000_000), _row("wsd", 4.50, 100_000_000)]
    merged = runner.merge_results(existing, rows)
    assert [r["point"] for r in merged] == ["baseline", "muon", "wsd"]
    assert merged[1]["val_loss"] == 4.55
    assert len(merged) == 3


def test_only_selects_requested_points_and_keeps_grid_size(runner, capsys) -> None:
    rc = runner.main(["--dry-run", "--only", "wsd-adamw-lr6e-4,muon-lr6e-4"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "точек 2" in out
    assert "wsd-adamw-lr6e-4" in out and "muon-lr6e-4" in out
    assert "cosine-adamw-lr6e-4" not in out
