#!/usr/bin/env python3
"""Юнит-тесты training/hybrid_router_score.py на синтетических предсказаниях (stdlib, без GPU/сети).

  pytest training/test_hybrid_router_score.py -q
  python3 training/test_hybrid_router_score.py   # локальный runner без pytest
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import hybrid_router_score as H  # noqa: E402


def _row(rid, ok, raw, role="r2_call", subtype="paraphrase_v1.1", slice_name=None):
    d = {"id": rid, "role": role, "subtype": subtype, "ok": ok, "raw": raw}
    if slice_name is not None:
        d["slice"] = slice_name
    return d


def _pair(rid, rule_ok, model_ok, raw, slice_name="synth", role="r2_call", subtype="paraphrase_v1.1"):
    """Пара предсказаний (правило + модель) с явным срезом."""
    rules = [_row(rid, rule_ok, raw, role=role, subtype=subtype, slice_name=slice_name)]
    model = [_row(rid, model_ok, "model-raw", role=role, subtype=subtype)]
    joined = H.join_predictions(rules, model, subtype_ctx={"prompt_by_key": {}, "by_prompt": {}})
    return joined["pairs"][0]


# ---------------------------------------------------------------------------
# Синтетика: три обязательных класса исходов
# правило право / модель не права; правило не совпало / модель права; оба неправы
# ---------------------------------------------------------------------------
def test_synthetic_cases_and_strategies():
    pairs = [
        # 1. правило право (exact), модель не права: harm для model-only; hybrid оставляет правило
        _pair("case/1", True, False, '{"name":"mode_status","arguments":{"path":"."}}'),
        # 2. правило не совпало (raw null) / модель права: gain для model-only и hybrid
        _pair("case/2", False, True, "null"),
        # 3. правило ошиблось на exact, модель права: gain только model-only, hybrid не трогает exact
        _pair("case/3", False, True, '{"name":"fitness_check","arguments":{"path":".","no_exec":true}}'),
        # 4. правило право (exact abstain null), модель не права: harm для model-only и hybrid
        _pair("case/4", True, False, "null"),
        # 5. оба неправы (exact): ни harm, ни gain
        _pair("case/5", False, False, '{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}}'),
        # 6. оба правы (raw null, маршрут к модели, но модель тоже права)
        _pair("case/6", True, True, "null"),
        # 7. правило не совпало / модель права: ещё один gain hybrid
        _pair("case/7", False, True, "null"),
    ]
    slices = H.score_pairs(pairs, subtype_ctx={"prompt_by_key": {}, "by_prompt": {}}, n_boot=100, seed=7)
    assert len(slices) == 1
    s = slices[0]
    assert s["slice"] == "synth"
    assert s["n"] == 7
    assert s["routed"] == {"count": 4, "frac": round(4 / 7, 4)}  # raw null: 2,4,6,7

    r = s["strategies"]["rules_only"]
    m = s["strategies"]["model_only"]
    h = s["strategies"]["hybrid"]

    # rules-only верно на 1,4,6 (3/7); model-only на 2,3,6,7 (4/7)
    # hybrid: 1(rule),2(model),3(rule wrong),4(model wrong),5(wrong),6(model),7(model) = 1,2,6,7 (4/7)
    assert math.isclose(r["accuracy"], 3 / 7, abs_tol=1e-4)
    assert math.isclose(m["accuracy"], 4 / 7, abs_tol=1e-4)
    assert math.isclose(h["accuracy"], 4 / 7, abs_tol=1e-4)

    # harm = правило верно, модель не права; gain = правило не право, модель права
    assert m["harm"] == 2 and m["gain"] == 3  # harm: 1,4; gain: 2,3,7
    assert h["harm"] == 1 and h["gain"] == 2  # hybrid harm: 4 (routed); gain: 2,7 (routed)
    assert r["harm"] == 0 and r["gain"] == 0  # модель не используется

    # тождество Δ = (gain - harm)/n
    assert math.isclose(h["delta_vs_rules_pp"], (h["gain"] - h["harm"]) / 7 * 100, abs_tol=0.02)
    assert math.isclose(m["delta_vs_rules_pp"], (m["gain"] - m["harm"]) / 7 * 100, abs_tol=0.02)
    assert math.isclose(h["accuracy"] - r["accuracy"], (h["gain"] - h["harm"]) / 7, abs_tol=1e-4)
    # CI присутствуют и упорядочены
    for st in (r, m, h):
        assert st["accuracy_ci95"][0] <= st["accuracy_ci95"][1]
        assert st["delta_vs_rules_ci95_pp"][0] <= st["delta_vs_rules_ci95_pp"][1]
        assert st["harm_ci95"][0] <= st["harm_ci95"][1]
        assert st["gain_ci95"][0] <= st["gain_ci95"][1]


def test_both_wrong_contributes_nothing():
    pairs = [_pair("bw/1", False, False, "null"), _pair("bw/2", False, False, "{}")]
    s = H.score_items([
        {"rule_ok": p["rule_ok"], "model_ok": p["model_ok"], "route": p["route"]} for p in pairs
    ], n_boot=50, seed=1)
    assert s["strategies"]["rules_only"]["accuracy"] == 0.0
    assert s["strategies"]["model_only"]["accuracy"] == 0.0
    assert s["strategies"]["hybrid"]["accuracy"] == 0.0
    for k in ("rules_only", "model_only", "hybrid"):
        assert s["strategies"][k]["harm"] == 0 and s["strategies"][k]["gain"] == 0


def test_rule_exact_match_signal_does_not_use_labels():
    exact = _row("a", False, '{"name":"mode_status","arguments":{"path":"."}}')
    abstain = _row("b", True, "null")
    assert H.rule_exact_match(exact) is True
    assert H.rule_exact_match(abstain) is False
    # метка ok не должна влиять на сигнал
    exact2 = dict(exact, ok=True)
    abstain2 = dict(abstain, ok=False)
    assert H.rule_exact_match(exact2) is True and H.rule_exact_match(abstain2) is False
    assert H.routes_to_model(exact) is False and H.routes_to_model(abstain) is True
    # разные представления abstain
    for raw in ("null", " null ", "", None):
        assert H.rule_exact_match({"raw": raw}) is False
    assert H.rule_exact_match({"raw": "[]"}) is True  # валидный пустой JSON r4 — точный ответ
    assert H.rule_exact_match({"exact_match": False}) is False
    assert H.rule_exact_match({"abstain": True}) is False
    try:
        H.routes_to_model(exact, signal="unknown")
        raise AssertionError("должен быть ValueError")
    except ValueError:
        pass


def test_duplicate_ids_align_by_occurrence():
    rules = [
        _row("dup", False, "null"),
        _row("dup", True, '{"name":"mode_status","arguments":{"path":"."}}'),
        _row("ok", True, '{"name":"fitness_check","arguments":{"path":".","no_exec":true}}'),
    ]
    model = [
        _row("dup", True, "m1"),
        _row("dup", False, "m2"),
        _row("ok", True, "m3"),
    ]
    keys = H.occurrence_keys(rules)
    assert keys == ["dup#occ0", "dup#occ1", "ok#occ0"]
    joined = H.join_predictions(rules, model, subtype_ctx={"prompt_by_key": {}, "by_prompt": {}})
    assert joined["n_matched"] == 3 and joined["unmatched_rules"] == 0 and joined["unmatched_model"] == 0
    by_key = {p["key"]: p for p in joined["pairs"]}
    assert by_key["dup#occ0"]["rule_ok"] == 0.0 and by_key["dup#occ0"]["model_ok"] == 1.0
    assert by_key["dup#occ1"]["rule_ok"] == 1.0 and by_key["dup#occ1"]["model_ok"] == 0.0
    # выравнивание по вхождению, а не last-wins по id
    assert by_key["dup#occ0"]["route"] is True and by_key["dup#occ1"]["route"] is False


# ---------------------------------------------------------------------------
# Парный bootstrap: >=2000 по умолчанию, фиксированный seed, воспроизводимость
# ---------------------------------------------------------------------------
def test_bootstrap_defaults_and_determinism():
    assert H.DEFAULT_BOOTSTRAP >= 2000
    assert H.DEFAULT_SEED == 1337
    items = [
        {"rule_ok": 1.0, "model_ok": 0.0, "route": False},
        {"rule_ok": 0.0, "model_ok": 1.0, "route": True},
        {"rule_ok": 1.0, "model_ok": 1.0, "route": True},
        {"rule_ok": 0.0, "model_ok": 0.0, "route": False},
        {"rule_ok": 1.0, "model_ok": 0.0, "route": True},
        {"rule_ok": 0.0, "model_ok": 1.0, "route": False},
    ]
    a = H.score_items(items, n_boot=300, seed=H.DEFAULT_SEED)
    b = H.score_items(items, n_boot=300, seed=H.DEFAULT_SEED)
    assert a == b, "фиксированный seed должен давать идентичный результат"
    assert a["bootstrap"]["n_resamples"] == 300 and a["bootstrap"]["seed"] == H.DEFAULT_SEED
    # значения по умолчанию — 4000 ресэмплов, seed 1337
    d = H.score_items(items, n_boot=H.DEFAULT_BOOTSTRAP, seed=H.DEFAULT_SEED)
    assert d["bootstrap"]["n_resamples"] >= 2000 and d["bootstrap"]["seed"] == 1337
    # парность: Δ hybrid−rules = разность точностей (в п.п.)
    h = d["strategies"]["hybrid"]
    r = d["strategies"]["rules_only"]
    assert math.isclose(h["delta_vs_rules_pp"], round((h["accuracy"] - r["accuracy"]) * 100, 2), abs_tol=0.02)
    # другой seed может дать другой CI (не обязан, но детерминизм на одном seed проверен выше)
    c = H.score_items(items, n_boot=300, seed=999)
    assert c["bootstrap"]["seed"] == 999


def test_bootstrap_degenerate_ci_matches_point():
    items = [{"rule_ok": 1.0, "model_ok": 1.0, "route": True} for _ in range(5)]
    s = H.score_items(items, n_boot=100, seed=1337)
    for k in ("rules_only", "model_only", "hybrid"):
        st = s["strategies"][k]
        assert st["accuracy"] == 1.0
        assert st["accuracy_ci95"] == [1.0, 1.0]
        assert st["harm"] == 0 and st["gain"] == 0
        assert st["harm_ci95"] == [0, 0] and st["gain_ci95"] == [0, 0]


# ---------------------------------------------------------------------------
# Чтение сохранённых результатов (json slices) и CLI
# ---------------------------------------------------------------------------
def test_load_json_slices_format_and_cli():
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        rules_payload = {
            "predictor": "rules-synth",
            "slices": [
                {"name": "synth_a", "rows": [
                    _row("s/1", True, '{"name":"mode_status","arguments":{"path":"."}}'),
                    _row("s/2", False, "null"),
                ]},
                {"name": "synth_b", "rows": [
                    _row("s/3", False, "{}"),
                    _row("s/4", True, "null"),
                ]},
            ],
        }
        # модель в формате json slices (dict среза -> {rows: [...]})
        model_payload = {
            "predictor": "model-synth",
            "seed": 1,
            "slices": {
                "synth_a": {"rows": [_row("s/1", False, "m"), _row("s/2", True, "m")]},
                "synth_b": {"rows": [_row("s/3", True, "m"), _row("s/4", False, "m")]},
            },
        }
        (t / "rules.json").write_text(json.dumps(rules_payload), encoding="utf-8")
        (t / "model.json").write_text(json.dumps(model_payload), encoding="utf-8")
        rows, meta = H.load_predictions_file(t / "model.json")
        assert len(rows) == 4 and meta["predictor"] == "model-synth" and meta["seed"] == 1
        assert {r["slice"] for r in rows} == {"synth_a", "synth_b"}

        rc = H.main([
            "--root", str(t), "--rules", str(t / "rules.json"), "--model", str(t / "model.json"),
            "--n-boot", "100", "--seed", "7",
            "--out-json", str(t / "out.json"), "--out-report", str(t / "out.md"),
        ])
        assert rc == 0
        out = json.loads((t / "out.json").read_text(encoding="utf-8"))
        by_name = {s["slice"]: s for s in out["slices"]}
        assert set(by_name) == {"synth_a", "synth_b"}
        a = by_name["synth_a"]
        assert a["n"] == 2 and a["routed"]["count"] == 1
        # synth_a: 1 — правило право/модель нет (exact → hybrid право), 2 — null/правило нет/модель да
        assert a["strategies"]["hybrid"]["accuracy"] == 1.0
        assert a["strategies"]["hybrid"]["harm"] == 0 and a["strategies"]["hybrid"]["gain"] == 1
        b = by_name["synth_b"]
        # synth_b: 3 — exact правило нет/модель да (гибрид не трогает exact → ошибка),
        #          4 — null правило да/модель нет (гибрид маршрутизирует → ошибка)
        assert b["strategies"]["hybrid"]["accuracy"] == 0.0
        assert b["strategies"]["hybrid"]["harm"] == 1 and b["strategies"]["hybrid"]["gain"] == 0
        report = (t / "out.md").read_text(encoding="utf-8")
        assert "гибрид" in report.lower() and "raw == \"null\"" in report
        assert "ADR-018/D4" in report


def test_load_rejects_aggregated_slices_without_rows():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "agg.json"
        p.write_text(json.dumps({"slices": [{"slice": "x", "n": 10, "model_seeds": ["1/10"]}]}), encoding="utf-8")
        try:
            H.load_predictions_file(p)
            raise AssertionError("должен быть ValueError")
        except ValueError as exc:
            assert "rows" in str(exc)


# ---------------------------------------------------------------------------
# Автообнаружение 3 сидов ckpt1658 и доступных сидов
# ---------------------------------------------------------------------------
def test_discover_final_3seed_and_available():
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        runs = t / "training/runs"
        runs.mkdir(parents=True)
        # доступны два валидных сида TUNE-5c; s31337 отсутствует (INVALID NaN)
        for s in (1337, 2027):
            (runs / f"ax199-abstain-s{s}-t5c-prefill-thinkeval.json").write_text("{}")
        paths, group = H.discover_model_runs(t)
        assert group == "tune5c" and [p.name for p in paths] == [
            "ax199-abstain-s1337-t5c-prefill-thinkeval.json",
            "ax199-abstain-s2027-t5c-prefill-thinkeval.json",
        ]
        # final_only требует все три
        try:
            H.discover_model_runs(t, final_only=True)
            raise AssertionError("должен быть FileNotFoundError")
        except FileNotFoundError as exc:
            assert "ckpt1658" in str(exc) and "ax199-final-s31337" in str(exc)
        rc = H.main(["--root", str(t), "--final-3seed"])
        assert rc == 2
        # появились два из трёх финальных — авто всё ещё на доступных t5c
        for s in (1337, 2027):
            (runs / f"ax199-final-s{s}-prefill-thinkeval.json").write_text("{}")
        paths2, group2 = H.discover_model_runs(t)
        assert group2 == "tune5c"
        # появился третий — авто выбирает финальные 3 сида
        (runs / "ax199-final-s31337-prefill-thinkeval.json").write_text("{}")
        paths3, group3 = H.discover_model_runs(t)
        assert group3 == "ckpt1658-final-3seed"
        assert [p.name for p in paths3] == [f"ax199-final-s{s}-prefill-thinkeval.json" for s in (1337, 2027, 31337)]
        paths4, group4 = H.discover_model_runs(t, final_only=True)
        assert group4 == "ckpt1658-final-3seed" and len(paths4) == 3


# ---------------------------------------------------------------------------
# Интеграция на реальных сохранённых предсказаниях доступного сида
# ---------------------------------------------------------------------------
def test_actual_saved_predictions_available_seed():
    rules_path = ROOT / "training/results/rules_carveout.json"
    model_path = ROOT / "training/runs/ax199-abstain-s1337-t5c-prefill-thinkeval.json"
    assert rules_path.exists() and model_path.exists()
    out = H.build_output(
        rules_path, [model_path], "explicit-available-seed",
        n_boot=200, seed=H.DEFAULT_SEED, root=ROOT,
    )
    by_key = {s["slice_key"]: s for s in out["slices"]}
    overall = by_key["overall"]
    assert overall["n"] == 131
    assert overall["routed"]["count"] == 46
    assert overall["strategies"]["rules_only"]["accuracy"] == round(83 / 131, 4)
    assert overall["strategies"]["model_only"]["accuracy"] == round(108 / 131, 4)
    assert overall["strategies"]["hybrid"]["accuracy"] == round(112 / 131, 4)
    assert overall["strategies"]["model_only"]["harm"] == 22
    assert overall["strategies"]["model_only"]["gain"] == 47
    assert overall["strategies"]["hybrid"]["harm"] == 3
    assert overall["strategies"]["hybrid"]["gain"] == 32
    # срезы и размеры как в ax199_slices_3seed.py / ADR-020
    assert {k: by_key[k]["n"] for k in (
        "r2_call", "r4_findings", "r9_contract", "paraphrase_v1.1", "paraphrase_v1",
        "distractor", "abstain_plain", "abstain_hard", "r2_v1_other", "traj-step", "hard", "abstain",
    )} == {
        "r2_call": 100, "r4_findings": 16, "r9_contract": 15,
        "paraphrase_v1.1": 26, "paraphrase_v1": 26, "distractor": 7,
        "abstain_plain": 8, "abstain_hard": 10, "r2_v1_other": 5, "traj-step": 18,
        "hard": 33, "abstain": 18,
    }
    # на доступном сиде D4 не подтверждён (abstain n=18 < 30, сидов < 3)
    assert out["adr018_d4"]["met"] is False
    assert "abstain_model_only_n>=30" in out["adr018_d4"]["failed_criteria_model_only"]
    assert "seeds>=3" in out["adr018_d4"]["failed_criteria_model_only"]
    report = H.render_report(out)
    assert "НЕ ВЫПОЛНЯЕТСЯ" in report
    assert "46/131" in report


# ---------------------------------------------------------------------------
# Политика v2: маршрутизация по match_type (четыре типа совпадения)
# ---------------------------------------------------------------------------
def _typed_pair(rid, rule_ok, model_ok, raw, match_type, slice_name="synth",
                role="r2_call", subtype="r2_call", **rule_extra):
    r = _row(rid, rule_ok, raw, role=role, subtype=subtype, slice_name=slice_name)
    r["match_type"] = match_type
    r.update(rule_extra)
    m = _row(rid, model_ok, "model-raw", role=role, subtype=subtype)
    joined = H.join_predictions([r], [m], subtype_ctx={"prompt_by_key": {}, "by_prompt": {},
                                                       "task_by_key": {}, "refusal_ok_by_key": {}})
    return joined["pairs"][0]


def test_v2_policy_routes_each_match_type():
    tool_raw = '{"name":"mode_status","arguments":{"path":"."}}'
    # exact_template: правила (даже если модель ошибается)
    p_exact = _typed_pair("v2/exact", True, False, tool_raw, "exact_template")
    # inferred: модель (даже если правило право/не право)
    p_inf = _typed_pair("v2/inferred", False, True, tool_raw, "inferred")
    # abstain: отказ без модели (правило вернуло null верно, модель ошибается)
    p_abs = _typed_pair("v2/abstain", True, False, "null", "abstain")
    # no_match: модель
    p_nomatch = _typed_pair("v2/nomatch", False, True, "null", "no_match")
    # r4/r9 → правила независимо от типа
    p_r4 = _typed_pair("v2/r4", True, False, '[]', "no_match", role="r4_findings", subtype="lint")
    p_r9 = _typed_pair("v2/r9", True, False, '{"status":"complete"}', "no_match",
                       role="r9_contract", subtype="r9")

    assert p_exact["action_v2"] == "rule" and p_exact["route_v2"] is False
    assert p_exact["hybrid_ok_v2"] == 1.0
    assert p_inf["action_v2"] == "model" and p_inf["route_v2"] is True
    assert p_inf["hybrid_ok_v2"] == 1.0
    assert p_abs["action_v2"] == "abstain" and p_abs["route_v2"] is False
    assert p_abs["hybrid_ok_v2"] == 1.0  # отказ = null правила, а не ошибочный ответ модели
    assert p_nomatch["action_v2"] == "model" and p_nomatch["route_v2"] is True
    assert p_nomatch["hybrid_ok_v2"] == 1.0
    assert p_r4["action_v2"] == "rule" and p_r4["route_v2"] is False
    assert p_r9["action_v2"] == "rule" and p_r9["route_v2"] is False
    assert p_r4["hybrid_ok_v2"] == 1.0 and p_r9["hybrid_ok_v2"] == 1.0

    # v1 на тех же парах ведёт себя иначе: inferred с не-null raw остаётся правилу
    assert p_inf["route_v1"] is False and p_inf["hybrid_ok_v1"] == 0.0
    # abstain (raw null) в v1 уходит модели и портится
    assert p_abs["route_v1"] is True and p_abs["hybrid_ok_v1"] == 0.0

    # helper-функции
    row_abs = {"role": "r2_call", "match_type": "abstain", "raw": "null", "ok": True}
    assert H.v2_action("abstain", "r2_call") == "abstain"
    assert H.route_action(row_abs, "v2") == "abstain"
    assert H.routes_to_model(row_abs, policy="v2") is False
    assert H.v2_action("inferred", "r2_call") == "model"
    assert H.v2_action("no_match", "r2_call") == "model"
    assert H.v2_action("exact_template", "r2_call") == "rule"
    assert H.v2_action("inferred", "r4_findings") == "rule"
    assert H.v2_action("no_match", "r9_contract") == "rule"
    try:
        H.route_action(row_abs, "v3")
        raise AssertionError("должен быть ValueError")
    except ValueError:
        pass

    pairs = [p_exact, p_inf, p_abs, p_nomatch, p_r4, p_r9]
    slices = H.score_pairs(pairs, subtype_ctx={"prompt_by_key": {}, "by_prompt": {}},
                           n_boot=100, seed=7, policy="v2")
    assert len(slices) == 1
    s = slices[0]
    assert s["actions"] == {"rule": 3, "model": 2, "abstain": 1}  # exact+r4+r9 / inferred+no_match / abstain
    assert s["routed"]["count"] == 2
    assert s["strategies"]["hybrid"]["accuracy"] == 1.0
    assert s["strategies"]["hybrid"]["harm"] == 0
    assert s["strategies"]["rules_only"]["accuracy"] == round(4 / 6, 4)


def test_v2_abstain_refusal_never_calls_model():
    # правило верно воздержалось, модель ошибается — v2 не зовёт модель, вреда нет
    p_ok = _typed_pair("abs/ok", True, False, "null", "abstain")
    # правило воздержалось неверно (refusal_ok=False), модель права — v2 всё равно отказ
    p_bad = _typed_pair("abs/bad", False, True, "null", "abstain", refusal_ok=False)
    slices = H.score_pairs([p_ok, p_bad], subtype_ctx={"prompt_by_key": {}, "by_prompt": {}},
                           n_boot=50, seed=1, policy="v2")
    s = slices[0]
    assert s["actions"] == {"rule": 0, "model": 0, "abstain": 2}
    assert s["routed"]["count"] == 0
    assert s["strategies"]["hybrid"]["accuracy"] == 0.5
    assert s["strategies"]["hybrid"]["harm"] == 0 and s["strategies"]["hybrid"]["gain"] == 0
    # refusal_ok в строке имеет приоритет над rule_ok (raw null, ok=True, refusal_ok=False)
    p_override = _typed_pair("abs/ovr", True, False, "null", "abstain", refusal_ok=False)
    assert p_override["hybrid_ok_v2"] == 0.0


def test_v2_cli_and_report():
    tool_raw = '{"name":"mode_status","arguments":{"path":"."}}'
    rules_payload = {"predictor": "rules-synth", "rows": [
        dict(_row("a/1", True, tool_raw, slice_name="overall"), match_type="exact_template"),
        dict(_row("a/2", False, "null", slice_name="overall"), match_type="abstain", refusal_ok=True),
        dict(_row("a/3", False, "null", slice_name="overall"), match_type="no_match"),
        dict(_row("a/4", False, tool_raw, slice_name="overall"), match_type="inferred"),
    ]}
    model_payload = {"predictor": "model-synth", "seed": 1, "rows": [
        _row("a/1", False, "m", slice_name="overall"),
        _row("a/2", False, "m", slice_name="overall"),
        _row("a/3", True, "m", slice_name="overall"),
        _row("a/4", True, "m", slice_name="overall"),
    ]}
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "rules.json").write_text(json.dumps(rules_payload), encoding="utf-8")
        (t / "model.json").write_text(json.dumps(model_payload), encoding="utf-8")
        rc = H.main([
            "--root", str(t), "--rules", str(t / "rules.json"), "--model", str(t / "model.json"),
            "--policy", "v2", "--n-boot", "100", "--seed", "7",
            "--out-json", str(t / "v2.json"), "--out-report", str(t / "v2.md"),
        ])
        assert rc == 0
        out = json.loads((t / "v2.json").read_text(encoding="utf-8"))
        assert out["policy"] == "v2"
        assert set(out["slices_by_policy"]) == {"v1", "v2"}
        s2 = out["slices_by_policy"]["v2"][0]
        # a/1 правило, a/2 отказ, a/3+a/4 модель → все 4 верны
        assert s2["strategies"]["hybrid"]["accuracy"] == 1.0
        assert s2["actions"] == {"rule": 1, "model": 2, "abstain": 1}
        assert out["v2_acceptance"]["met"] is True
        report = (t / "v2.md").read_text(encoding="utf-8")
        assert "v2" in report.lower() and "match_type" in report and "abstain" in report
        assert "hybrid_router_score.py --policy v2 --final-3seed" in report
        assert "--policy v2" in report


def test_actual_saved_predictions_v2():
    rules_path = ROOT / "training/results/rules_carveout.json"
    model_paths = [
        ROOT / "training/runs/ax199-abstain-s1337-t5c-prefill-thinkeval.json",
        ROOT / "training/runs/ax199-abstain-s2027-t5c-prefill-thinkeval.json",
    ]
    rows = json.loads(rules_path.read_text(encoding="utf-8"))["rows"]
    by_id = {r["id"]: r for r in rows}
    assert all(r.get("match_type") in H.MATCH_TYPES for r in rows)
    # типы на сохранённых предсказаниях
    assert by_id["traj/train/033/A#s1"]["match_type"] == "inferred"
    assert by_id["r4/train/022/lint"]["match_type"] == "inferred"
    assert by_id["r2/train/031/mode_status"]["match_type"] == "exact_template"
    out = H.build_output(
        rules_path, model_paths, "explicit-available-seeds",
        n_boot=200, seed=H.DEFAULT_SEED, root=ROOT, policy="v2",
    )
    v2 = {s["slice_key"]: s for s in out["slices_by_policy"]["v2"]}
    v1 = {s["slice_key"]: s for s in out["slices_by_policy"]["v1"]}
    overall = v2["overall"]
    assert overall["n"] == 131
    assert overall["actions"] == {"rule": 62, "model": 51, "abstain": 18}
    assert overall["routed"]["count"] == 51
    assert overall["strategies"]["hybrid"]["accuracy"] >= 0.98
    assert overall["strategies"]["hybrid"]["harm"] <= 2  # pooled по 2 сидам: 1.5
    # v1 сохранена обратная совместимость: те же числа, что в ADR-020 (2 сида TUNE-5c)
    assert v1["overall"]["routed"]["count"] == 46
    assert v1["overall"]["strategies"]["hybrid"]["accuracy"] == round(114 / 131, 4)
    assert v1["overall"]["strategies"]["rules_only"]["accuracy"] == round(83 / 131, 4)
    # abstain-срез v2: все 18 — отказ без модели, 1.0
    abst = v2["abstain"]
    assert abst["actions"] == {"rule": 0, "model": 0, "abstain": 18}
    assert abst["strategies"]["hybrid"]["accuracy"] == 1.0
    # на каждом срезе v2 не хуже max(rules, model) в пределах 95 % CI
    assert all(x["passed"] for x in out["v2_acceptance"]["per_slice"])
    assert out["v2_acceptance"]["met"] is True
    report = H.render_report_v2(out)
    assert "Критерий приёмки v2" in report
    assert "hybrid_router_score.py --policy v2 --final-3seed" in report


def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"FAIL {name}: {exc!r}")
    if failed:
        print(f"\n{len(failed)}/{len(tests)} FAILED")
        return 1
    print(f"\n{len(tests)}/{len(tests)} PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
