#!/usr/bin/env python3
"""Тесты training/replicate_summary.py на синтетике (pair delta, bootstrap, вердикты).

Запуск:
  /home/roman/venv-axiom-0112cpu-py312/bin/python training/test_replicate_summary.py
или:
  pytest training/test_replicate_summary.py -q
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replicate_summary as rs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _slice(name, ok, n):
    return {"slice": name, "n": n, "model_seeds": [f"{ok}/{n} = {ok / n:.3f}"]}


def full_slices(abstain_plain=7, abstain_hard=8, hard=32, traj=17, r2_other=4,
                r4=9, r9=15, carve_n=131, carve_ok=None, paraphrase_v11=25,
                paraphrase_v1=21, distractor=7):
    """Синтетические срезы в формате ax199_slices_3seed.py."""
    ab = abstain_plain + abstain_hard
    # r2_call = abstain + hard + traj+... — здесь важен только tool-call = r2_call - abstain.
    # Собираем r2_call так, чтобы tool-call был задан отдельно через r2_other/остаток.
    r2_call = 85
    n_r2 = 100
    if carve_ok is None:
        carve_ok = r2_call + r4 + r9
    return {
        rs.R2_CALL: _slice(rs.R2_CALL, r2_call, n_r2),
        rs.R4: _slice(rs.R4, r4, 16),
        rs.R9: _slice(rs.R9, r9, 15),
        rs.PARAPHRASE_V11: _slice(rs.PARAPHRASE_V11, paraphrase_v11, 26),
        rs.PARAPHRASE_V1: _slice(rs.PARAPHRASE_V1, paraphrase_v1, 26),
        rs.DISTRACTOR: _slice(rs.DISTRACTOR, distractor, 7),
        rs.ABSTAIN_PLAIN: _slice(rs.ABSTAIN_PLAIN, abstain_plain, 8),
        rs.ABSTAIN_HARD: _slice(rs.ABSTAIN_HARD, abstain_hard, 10),
        rs.R2_OTHER: _slice(rs.R2_OTHER, r2_other, 5),
        rs.TRAJ: _slice(rs.TRAJ, traj, 18),
        rs.HARD: _slice(rs.HARD, hard, 33),
        rs.CARVEOUT: _slice(rs.CARVEOUT, carve_ok, carve_n),
    }


def write_result(path, slices, runs=None):
    payload = {
        "ts": "2026-12-15T00:00:00+00:00",
        "protocol": "think stripped before verify",
        "slices": list(slices.values()),
        "runs": runs or [],
        "baseline_runs": [],
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- unit

def test_parse_model_counts_and_derived_guards():
    rec = {"n": 100, "model_seeds": ["87/100 = 0.870"], "model_mean": 0.87}
    assert rs.parse_model_counts(rec) == (87.0, 100)
    rec2 = {"n": 16, "model_seeds": ["10/16 = 0.625", "12/16 = 0.750"]}
    assert rs.parse_model_counts(rec2) == (11.0, 16)
    rec3 = {"n": 8, "model_mean": 0.5}
    assert rs.parse_model_counts(rec3) == (4.0, 8)

    metrics = rs.metric_counts_for_result({"slices": [
        _slice(rs.R2_CALL, 80, 100),
        _slice(rs.ABSTAIN_PLAIN, 7, 8),
        _slice(rs.ABSTAIN_HARD, 8, 10),
        _slice(rs.R4, 6, 16),
        _slice(rs.R9, 15, 15),
    ]})
    assert metrics[rs.DERIVED_ABSTAIN] == {"ok": 15.0, "n": 18}
    assert metrics[rs.DERIVED_TOOL_CALL] == {"ok": 65.0, "n": 82}
    guards = rs.extract_guard_counts(metrics)
    assert guards == {"abstain": 15.0, "hard": None, "traj": None,
                      "tool_call": 65.0, "r4": 6.0, "r9": 15.0, "carve_out": None}


def test_paired_task_deltas():
    recipe = [
        {"a": 1, "b": 0, "c": 1, "only_recipe": 1},
        {"a": 1, "b": 1, "c": 0},
    ]
    control = [
        {"a": 0, "b": 0, "c": 0},
        {"a": 0, "b": 0, "c": 1, "only_control": 1},
    ]
    d = rs.paired_task_deltas(recipe, control)
    assert d == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert rs.paired_task_deltas([], []) == {}
    assert rs.paired_task_deltas(recipe, []) == {}


def test_bootstrap_deterministic_and_bounds():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    a = rs.bootstrap_mean_ci(vals, n_boot=2000, seed=1337)
    b = rs.bootstrap_mean_ci(vals, n_boot=2000, seed=1337)
    assert a == b, "bootstrap должен быть детерминирован при одном seed"
    assert abs(a["mean"] - 0.6) < 1e-12
    assert a["ci_lo"] <= a["mean"] <= a["ci_hi"]
    assert 0.0 <= a["ci_lo"] <= a["ci_hi"] <= 1.0
    # порядок входа не влияет (внутри сортировка)
    c = rs.bootstrap_mean_ci(list(reversed(vals)), n_boot=2000, seed=1337)
    assert a == c
    # вырожденные случаи
    ones = rs.bootstrap_mean_ci([1.0] * 7, n_boot=200, seed=1)
    assert ones["mean"] == 1.0 and ones["ci_lo"] == 1.0 and ones["ci_hi"] == 1.0
    assert rs.bootstrap_mean_ci([], n_boot=100) is None
    # другой seed тоже детерминирован сам по себе
    d1 = rs.bootstrap_mean_ci(vals, n_boot=500, seed=99)
    d2 = rs.bootstrap_mean_ci(vals, n_boot=500, seed=99)
    assert d1 == d2


def test_verdict_go():
    g = {"abstain": 15.0, "hard": 32.0, "traj": 17.0, "tool_call": 70.0,
         "r4": 9.0, "r9": 15.0, "carve_out": 100.0}
    v = rs.decide_verdict(g, complete=True)
    assert v["verdict"] == "GO"
    assert v["failed_guards"] == []
    # ровно на границах порогов — GO
    boundary = {"abstain": 14.0, "hard": 31.0, "traj": 16.0, "tool_call": 64.0,
                "r4": 8.0, "r9": 14.0, "carve_out": 92.0}
    assert rs.decide_verdict(boundary, complete=True)["verdict"] == "GO"


def test_verdict_tune_and_stop():
    base = {"abstain": 15.0, "hard": 32.0, "traj": 17.0, "tool_call": 70.0,
            "r4": 9.0, "r9": 15.0, "carve_out": 100.0}
    # не GO по не-abstain гарду при abstain >= 14 -> TUNE
    g = dict(base, r4=6.0, traj=15.0)
    v = rs.decide_verdict(g, complete=True)
    assert v["verdict"] == "TUNE"
    assert set(v["failed_guards"]) == {"r4", "traj"}
    # abstain 9..13 -> TUNE (ADR-019:115)
    assert rs.decide_verdict(dict(base, abstain=13.0), complete=True)["verdict"] == "TUNE"
    assert rs.decide_verdict(dict(base, abstain=9.0), complete=True)["verdict"] == "TUNE"
    # abstain <= 8 -> STOP (ADR-019:116), даже если прочие гарды пройдены
    v_stop = rs.decide_verdict(dict(base, abstain=8.0), complete=True)
    assert v_stop["verdict"] == "STOP"
    assert rs.decide_verdict(dict(base, abstain=0.0), complete=True)["verdict"] == "STOP"


def test_verdict_not_ready_on_partial_seeds():
    g = {"abstain": 15.0, "hard": 32.0, "traj": 17.0, "tool_call": 70.0,
         "r4": 9.0, "r9": 15.0, "carve_out": 100.0}
    v = rs.decide_verdict(g, complete=False)
    assert v["verdict"] == "NOT READY"
    assert v["provisional"] == "GO"
    assert rs.decide_verdict({}, complete=True)["verdict"] == "NOT READY"


# --------------------------------------------------------------------------- integration (синтетические файлы)

def test_summarize_two_seeds_is_not_ready_and_supports_control_pairing():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results = td / "results"
        runs = td / "runs"
        results.mkdir()
        runs.mkdir()
        # 2 полные пары (1337, 2027); третий сид отсутствует.
        for seed in (1337, 2027):
            r_recipe = full_slices(abstain_plain=7, abstain_hard=8, r4=6, traj=15,
                                   carve_ok=108)
            r_ctrl = full_slices(abstain_plain=6, abstain_hard=6, r4=5, traj=16,
                                 carve_ok=91)
            if seed == 2027:
                r_recipe = full_slices(abstain_plain=8, abstain_hard=9, r4=6, traj=15,
                                       carve_ok=108)
            write_result(results / f"ax199_abstain_s{seed}-t5c.json", r_recipe,
                         runs=[f"ax199-abstain-s{seed}-t5c-prefill"])
            write_result(results / f"ax199_sft1463c_s{seed}.json", r_ctrl,
                         runs=[f"ax199-sft1463c-s{seed}-prefill"])
        # у 2027 рецепта baseline_runs указывает на чужой сид — скрипт не должен на это опираться
        p = results / "ax199_abstain_s2027-t5c.json"
        d = json.loads(p.read_text())
        d["baseline_runs"] = ["ax199-sft1463c-s1337-prefill"]
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

        s = rs.summarize(results, runs, seeds=(1337, 2027, 31337), n_boot=200)
        assert s["status"] == "NOT READY"
        assert s["paired_seeds"] == [1337, 2027]
        assert any("31337" in m for m in s["missing"])
        # средние по 2 сидам: abstain = (15 + 17) / 2 = 16, tool-call = (85-15 + 85-17)/2 = 69
        assert abs(s["guard_means"]["abstain"] - 16.0) < 1e-12
        assert abs(s["guard_means"]["tool_call"] - 69.0) < 1e-12
        # контроль: abstain = 12, r4 = 5, traj = 16
        assert abs(s["control_guard_means"]["abstain"] - 12.0) < 1e-12
        # дельта carve-out: рецепт 108/131, контроль 91/131 -> +13.0 п.п.
        ms = s["metrics_stats"][rs.CARVEOUT]
        assert ms["delta_pp"] is not None and abs(ms["delta_pp"] - (108 - 91) / 131 * 100) < 1e-9
        assert ms["ci95_pp"] is None  # сырых прогонов нет — CI не считается
        # предварительный вердикт по 2 парам: r4=6<8, traj=15<16 -> TUNE
        assert s["verdict"]["verdict"] == "NOT READY"
        assert s["verdict"]["provisional"] == "TUNE"
        assert set(s["verdict"]["failed_guards"]) == {"r4", "traj"}
        md = rs.render_markdown(s)
        assert "NOT READY" in md
        assert "TUNE" in md


def test_summarize_ready_go_and_t5cv1_name():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results = td / "results"
        runs = td / "runs"
        results.mkdir()
        runs.mkdir()
        good = full_slices(abstain_plain=7, abstain_hard=8, r4=9, traj=17)
        # r2_call 85, abstain 15 -> tool-call 70 >= 64; hard 32; r9 15; carve-out 108
        for seed in (1337, 2027):
            write_result(results / f"ax199_abstain_s{seed}-t5c.json", good)
            write_result(results / f"ax199_sft1463c_s{seed}.json",
                         full_slices(abstain_plain=6, abstain_hard=6, r4=5, traj=16))
        # третий сид приходит под именем -t5cv1.json
        write_result(results / "ax199_abstain_s31337-t5cv1.json", good)
        write_result(results / "ax199_sft1463c_s31337.json",
                     full_slices(abstain_plain=6, abstain_hard=6, r4=5, traj=16))
        s = rs.summarize(results, runs, seeds=(1337, 2027, 31337), n_boot=100)
        assert s["status"] == "READY"
        assert s["paired_seeds"] == [1337, 2027, 31337]
        assert s["verdict"]["verdict"] == "GO"
        assert next(r for r in s["seed_rows"] if r["seed"] == 31337)["recipe_name"] == \
            "ax199_abstain_s31337-t5cv1.json"


def test_raw_loader_and_bootstrap_pipeline():
    """load_raw_map: occ-ключи, ok -> 0/1, затем paired_task_deltas + bootstrap."""
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td)
        rows_r = [
            {"id": "a", "role": "r2_call", "ok": True},
            {"id": "a", "role": "r2_call", "ok": False},
            {"id": "b", "role": "r2_call", "ok": True},
        ]
        rows_c = [
            {"id": "a", "role": "r2_call", "ok": False},
            {"id": "a", "role": "r2_call", "ok": False},
            {"id": "b", "role": "r2_call", "ok": False},
        ]
        (runs / "rec-prefill-thinkeval.json").write_text(json.dumps({"rows": rows_r}), encoding="utf-8")
        (runs / "ctrl-prefill-thinkeval.json").write_text(json.dumps({"rows": rows_c}), encoding="utf-8")
        mr = rs.load_raw_map(["rec-prefill"], runs)
        mc = rs.load_raw_map(["ctrl-prefill"], runs)
        assert mr == {"a#0": 1.0, "a#1": 0.0, "b#0": 1.0}
        assert mc == {"a#0": 0.0, "a#1": 0.0, "b#0": 0.0}
        assert rs.load_raw_map(["missing"], runs) is None
        deltas = rs.paired_task_deltas([mr], [mc])
        assert deltas == {"a#0": 1.0, "a#1": 0.0, "b#0": 1.0}
        ci = rs.bootstrap_mean_ci(list(deltas.values()), n_boot=500, seed=1337)
        assert abs(ci["mean"] - 2 / 3) < 1e-12
        assert ci["ci_lo"] <= ci["mean"] <= ci["ci_hi"]


def test_slice_index_matches_result_json_denominators():
    idx = rs.build_slice_task_index(ROOT)
    assert len(idx[rs.R2_CALL]) == 100
    assert len(idx[rs.R4]) == 16
    assert len(idx[rs.R9]) == 15
    assert len(idx[rs.TRAJ]) == 18
    assert len(idx[rs.HARD]) == 33
    assert len(idx[rs.DERIVED_ABSTAIN]) == 18
    assert len(idx[rs.DERIVED_TOOL_CALL]) == 82
    assert len(idx[rs.CARVEOUT]) == 146  # 131 carve-out + 15 decide_next_step (отсекутся по raw keys)


def main():
    tests = [
        test_parse_model_counts_and_derived_guards,
        test_paired_task_deltas,
        test_bootstrap_deterministic_and_bounds,
        test_verdict_go,
        test_verdict_tune_and_stop,
        test_verdict_not_ready_on_partial_seeds,
        test_summarize_two_seeds_is_not_ready_and_supports_control_pairing,
        test_summarize_ready_go_and_t5cv1_name,
        test_raw_loader_and_bootstrap_pipeline,
        test_slice_index_matches_result_json_denominators,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"OK: {len(tests)} tests passed")


if __name__ == "__main__":
    main()
