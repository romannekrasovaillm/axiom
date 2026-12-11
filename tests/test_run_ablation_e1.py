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


def test_with_seed_reuses_base_seed_and_derives_others(runner, tmp_path: Path) -> None:
    corpus = (ROOT / "data/manifests/e1-corpus.yaml").resolve()
    cfg_path = ROOT / "configs/ablations/e1/cosine-adamw-lr6e-4.yaml"
    meta = runner.point_meta(cfg_path, corpus)

    same_cfg, same_meta = runner.with_seed(cfg_path, meta, 1337, corpus)
    assert same_cfg == cfg_path
    assert same_meta["point_base"] == "cosine-adamw-lr6e-4"
    assert same_meta["seed"] == 1337

    derived_cfg, derived_meta = runner.with_seed(cfg_path, meta, 2024, corpus)
    assert derived_cfg != cfg_path
    derived = yaml.safe_load(derived_cfg.read_text(encoding="utf-8"))
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert derived["seed"] == 2024
    assert derived["run_id"].endswith("-s2024")
    assert derived["checkpoint"]["out_dir"].endswith("-s2024")
    assert derived["eval"]["report"].endswith("-s2024.json")
    # гиперпараметры и данные — из исходного конфига (AD-8)
    assert derived["optimizer"] == base["optimizer"]
    assert derived["training"] == base["training"]
    assert derived["data"] == base["data"]
    assert derived_meta["point_base"] == "cosine-adamw-lr6e-4"
    assert derived_meta["seed"] == 2024
    assert derived_meta["name"] == "cosine-adamw-lr6e-4-s2024"


def test_dry_run_expands_points_over_requested_seeds(runner, capsys) -> None:
    rc = runner.main(
        ["--dry-run", "--only", "cosine-adamw-qknorm", "--seeds", "1337,2024,7"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "точек 3" in out
    assert "cosine-adamw-qknorm-s2024" in out and "cosine-adamw-qknorm-s7" in out
    assert "out=" in out


def _seed_row(point: str, point_base: str, val_loss: float, seed: int) -> dict:
    return {
        "point": point,
        "point_base": point_base,
        "status": "ok",
        "val_loss": val_loss,
        "tokens_seen": 100_000_000,
        "seed": seed,
    }


def test_seed_aggregate_reports_noise_and_significance(runner) -> None:
    noisy = [
        _seed_row("base", "base", 4.700, 1337),
        _seed_row("base", "base", 4.710, 2024),
        _seed_row("base", "base", 4.695, 7),
        _seed_row("qk", "qk", 4.695, 1337),
        _seed_row("qk", "qk", 4.705, 2024),
        _seed_row("qk", "qk", 4.690, 7),
    ]
    block = runner.seed_aggregate(noisy, "base")
    assert block["groups"]["base"]["n"] == 3
    assert block["comparisons"]["qk"]["significant_2sigma"] is False

    clear = [
        _seed_row("base", "base", 4.700, 1337),
        _seed_row("base", "base", 4.702, 2024),
        _seed_row("base", "base", 4.699, 7),
        _seed_row("qk", "qk", 4.660, 1337),
        _seed_row("qk", "qk", 4.662, 2024),
        _seed_row("qk", "qk", 4.659, 7),
    ]
    block = runner.seed_aggregate(clear, "base")
    assert block["comparisons"]["qk"]["significant_2sigma"] is True
    assert block["comparisons"]["qk"]["delta_mean_pct"] < -0.5


def test_verdict_names_noise_between_seeds(runner) -> None:
    rows = [
        _seed_row("base", "base", 4.700, 1337),
        _seed_row("base", "base", 4.710, 2024),
        _seed_row("base", "base", 4.695, 7),
        _seed_row("qk", "qk", 4.695, 1337),
        _seed_row("qk", "qk", 4.705, 2024),
        _seed_row("qk", "qk", 4.690, 7),
    ]
    analysis = runner.analyse(rows, "base", min_tokens=100_000_000, points_total=6)
    assert "в пределах разброса между сидами" in analysis["verdict"]
    assert analysis["seed_check"]["groups"]["qk"]["n"] == 3


def test_single_seed_keeps_point_level_verdict(runner) -> None:
    rows = [_row("baseline", 4.70, 100_000_000), _row("muon", 4.65, 100_000_000)]
    analysis = runner.analyse(rows, "baseline", min_tokens=100_000_000, points_total=2)
    assert "seed_check" not in analysis
    assert analysis["verdict"].startswith("E1 REJECTED")


def test_done_points_skips_only_completed_with_full_budget(runner) -> None:
    rows = [
        _row("done", 4.70, 100_000_000),
        _row("short", 4.70, 14_780_000),
        {"point": "failed", "status": "failed", "val_loss": None, "tokens_seen": 0},
    ]
    assert runner.done_points(rows, 100_000_000) == {"done"}
