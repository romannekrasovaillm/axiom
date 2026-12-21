#!/usr/bin/env python3
"""Гейт D7 (ADR-021): можно ли переключать router.mode в hybrid.

Условие предрегистрировано в ADR-021, D7:
  на 3 сидах ckpt1658:
   * на каждом срезе не хуже max(rules, model) в пределах 95 % CI парного bootstrap;
   * вред <= 2 задач на carve-out 131;
   * abstain >= 0.80 на >= 30 задачах;
   * трудный срез >= +5 п.п. над правилами на >= 30 задачах, CI разности без нуля;
   * 3 сида.

Запуск (после появления всех трёх ax199-final-s*-prefill-thinkeval.json):
  python3 training/router_gate_3seed.py
  python3 training/router_gate_3seed.py --score-json training/results/hybrid_router_v2_score.json   # проверка логики на сохранённых данных
Выход: training/results/router_gate_3seed.json ({"passed": 0|1, ...}), код 0 при passed=1, 3 при passed=0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "training" / "results"
DEFAULT_OUT = RES / "router_gate_3seed.json"
DEFAULT_SCORE = RES / "hybrid_router_v2_final3seed.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_checks(d: dict) -> tuple[dict, list[str]]:
    """Возвращает (checks, failed). checks — {имя: {value, threshold, passed}}."""
    checks: dict[str, dict] = {}
    sl = {s["slice_key"]: s for s in d.get("slices") or []}

    n_seeds = int(d.get("n_seeds") or (d.get("pooled") or {}).get("n_seeds") or 0)
    checks["seeds>=3"] = {"value": n_seeds, "threshold": ">=3", "passed": n_seeds >= 3}

    # v2_acceptance: не хуже max(rules, model) на каждом срезе (CI95), carve-out >=0.90, вред <=2.
    va = d.get("v2_acceptance") or {}
    va_checks = va.get("checks") or {}
    for name, ch in va_checks.items():
        checks[f"v2.{name}"] = {"value": ch.get("value"), "threshold": ch.get("threshold"),
                                "passed": bool(ch.get("passed"))}

    def acc(key: str, strat: str) -> float | None:
        s = sl.get(key)
        if not s:
            return None
        return (s.get("strategies") or {}).get(strat, {}).get("accuracy")

    # abstain: >=0.80 на >=30 задачах (carve-out plain+hard 18 + расширенный eval_ext 17 = 35);
    # расширенный срез обязан присутствовать — без него n=18 < 30 и гейт не проходит.
    absl = sl.get("abstain")
    abse = sl.get("abstain_ext")
    ext_n = int(abse.get("n") or 0) if abse is not None else 0
    checks["abstain_ext_n>=17"] = {"value": ext_n, "threshold": ">=17", "passed": ext_n >= 17}
    if absl is not None:
        n = int(absl.get("n") or 0)
        a = acc("abstain", "hybrid")
        checks["abstain_n>=30"] = {"value": n, "threshold": ">=30", "passed": n >= 30}
        checks["abstain_acc>=0.80"] = {"value": a, "threshold": ">=0.80", "passed": a is not None and a >= 0.80}
        ae = acc("abstain_ext", "hybrid") if abse is not None else None
        checks["abstain_ext_acc>=0.80"] = {"value": ae, "threshold": ">=0.80", "passed": ae is not None and ae >= 0.80}
    else:
        checks["abstain_n>=30"] = {"value": None, "threshold": ">=30", "passed": False}
        checks["abstain_acc>=0.80"] = {"value": None, "threshold": ">=0.80", "passed": False}
        checks["abstain_ext_acc>=0.80"] = {"value": None, "threshold": ">=0.80", "passed": False}

    # трудный срез: >= +5 п.п. над правилами, n >= 30, CI разности без нуля
    hard = sl.get("hard")
    if hard is not None:
        n = int(hard.get("n") or 0)
        st = (hard.get("strategies") or {}).get("hybrid", {})
        delta = st.get("delta_vs_rules_pp")
        ci = st.get("delta_vs_rules_ci95_pp") or [0, 0]
        checks["hard_n>=30"] = {"value": n, "threshold": ">=30", "passed": n >= 30}
        checks["hard_delta>=+5pp"] = {"value": delta, "threshold": ">=+5.0",
                                      "passed": delta is not None and delta >= 5.0}
        checks["hard_ci95_excludes_zero"] = {"value": ci, "threshold": "ci_low > 0",
                                             "passed": bool(ci) and ci[0] > 0}
    else:
        checks["hard_n>=30"] = {"value": None, "threshold": ">=30", "passed": False}
        checks["hard_delta>=+5pp"] = {"value": None, "threshold": ">=+5.0", "passed": False}
        checks["hard_ci95_excludes_zero"] = {"value": None, "threshold": "ci_low > 0", "passed": False}

    # вред <= 2 на carry-out 131 (pooled hybrid harm)
    pooled = d.get("pooled") or {}
    overall = next((s for s in pooled.get("slices") or [] if s.get("slice_key") == "overall"), None)
    harm = None
    if overall:
        harm = ((overall.get("strategies") or {}).get("hybrid") or {}).get("harm")
    if harm is None:
        h = acc("overall", "hybrid")
        # fallback: если pooled нет — берём harm из полного среза overall в slices
        ov = sl.get("overall")
        if ov:
            harm = ((ov.get("strategies") or {}).get("hybrid") or {}).get("harm")
    checks["harm<=2"] = {"value": harm, "threshold": "<=2", "passed": harm is not None and harm <= 2}

    failed = [k for k, v in checks.items() if not v["passed"]]
    return checks, failed


def leak_hygiene_check(root: Path) -> dict:
    """Гигиена утечки eval→претрейн (L4): вердикт training/check_eval_leak.py.

    Читает training/results/eval_leak_gate.json; без него проверка не пройдена (гейт не молчит).
    """
    p = root / "training/results/eval_leak_gate.json"
    if not p.exists():
        return {"value": None, "threshold": "<=0 док. с >20% k-грамм (вне exclude_roles)", "passed": False,
                "note": "eval_leak_gate.json нет — запусти python3 training/check_eval_leak.py"}
    d = json.loads(p.read_text(encoding="utf-8"))
    s = d.get("summary") or {}
    excluded = set(d.get("excluded_roles") or [])
    n_leaked_gated = sum(v.get("n_leaked", 0) for k, v in (s.get("slices") or {}).items()
                         if k not in excluded)
    return {
        "value": n_leaked_gated,
        "value_all_slices": s.get("n_leaked"),
        "threshold": "<=0 док. с >%s k-грамм (вне exclude_roles=%s)" % (s.get("leak_threshold"), sorted(excluded)),
        "passed": bool(d.get("passed")),
        "failed_roles": d.get("failed_roles") or [],
        "inputs": [{"path": str(p.relative_to(root)), "sha256": sha(p)}],
    }


def eval_stand_hygiene_check(root: Path, d: dict, allow_legacy: bool) -> dict:
    """ADR-024/025: предсказания сняты на стенде с восстановленными fixtures (carve-out) и в IEEE fp32.

    Файлы без полей fixtures_sha256 / matmul_precision сняты до 2026-12-18 (default GPU, без доказательства
    состояния стенда); для исторических данных — --allow-legacy-eval (PASS с пометкой legacy_allowed).
    """
    sha = d.get("inputs_sha256") or {}
    carve = list((sha.get("model_predictions") or {}).keys())
    ext = list((sha.get("ext_model_predictions") or {}).keys())
    if not carve:
        return {"value": None, "threshold": "score JSON с inputs_sha256 (ADR-023) и файлы с fixtures_sha256/matmul_precision",
                "passed": bool(allow_legacy), "legacy_allowed": bool(allow_legacy),
                "note": "в score-JSON нет inputs_sha256 — предсказания сняты до ADR-023; пересканируй hybrid_router_score.py"}
    no_fix = [f for f in carve if not _json_field(root / f, "fixtures_sha256")]
    no_prec = [f for f in carve + ext if _json_field(root / f, "matmul_precision") is None]
    precs = sorted({str(_json_field(root / f, "matmul_precision")) for f in carve + ext} - {"None"})
    strict_ok = not no_fix and not no_prec and set(precs) <= {"highest"}
    return {
        "value": {"matmul_precision": precs, "n_without_fixtures_sha": len(no_fix), "n_without_precision": len(no_prec)},
        "threshold": "carve-out: fixtures_sha256 есть; все: matmul_precision=highest (ADR-024/025)",
        "passed": bool(strict_ok or allow_legacy),
        "legacy_allowed": bool(allow_legacy and not strict_ok),
        "missing_fixtures_sha256": no_fix[:6],
        "missing_matmul_precision": no_prec[:6],
    }


def _json_field(path: Path, field: str):
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(field)
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Гейт D7 (ADR-021): router.mode=hybrid допускается только при passed=1")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--score-json", default="", help="сохранённый JSON гибрида v2 (иначе — запустить скоринг --final-3seed)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--allow-legacy-eval", action="store_true",
                    help="исторические предсказания без fixtures_sha256/matmul_precision не считаются нарушением (ADR-024/025)")
    a = ap.parse_args(argv)
    root = Path(a.root)

    if a.score_json:
        score_path = Path(a.score_json) if Path(a.score_json).is_absolute() else root / a.score_json
    else:
        score_path = root / "training/results/hybrid_router_v2_final3seed.json"
        cmd = [sys.executable, str(root / "training/hybrid_router_score.py"), "--policy", "v2", "--final-3seed",
               "--out-json", str(score_path.relative_to(root)),
               "--out-report", "training/results/hybrid_router_v2_final3seed_report.md"]
        print("→ " + " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=root)
        if r.returncode != 0:
            print(f"скоринг --final-3seed не выполнен (код {r.returncode}): три сида ckpt1658 ещё не готовы", flush=True)
            return r.returncode

    d = json.load(open(score_path))
    checks, failed = build_checks(d)
    checks["leak_hygiene"] = leak_hygiene_check(root)
    if not checks["leak_hygiene"]["passed"]:
        failed = failed + ["leak_hygiene"]
    checks["eval_stand_hygiene"] = eval_stand_hygiene_check(root, d, a.allow_legacy_eval)
    if not checks["eval_stand_hygiene"]["passed"]:
        failed = failed + ["eval_stand_hygiene"]
    passed = 1 if not failed else 0
    out = {
        "gate": "D7/ADR-021",
        "criterion": "3 сида ckpt1658: на каждом срезе не хуже max(rules, model) в CI95; вред<=2 на 131; "
                     "abstain>=0.80 на >=30 (carve-out 18 + расширенный eval_ext 17 = 35; eval_ext >=0.80); "
                     "трудный срез >=+5 п.п. над правилами на >=30, CI без нуля; 3 сида",
        "passed": passed,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "failed": failed,
        "checks": checks,
        "group": d.get("group"),
        "n_seeds": d.get("n_seeds") or (d.get("pooled") or {}).get("n_seeds"),
        "inputs": [{"path": str(score_path.relative_to(root)) if score_path.is_relative_to(root) else str(score_path),
                    "sha256": sha(score_path)}],
        "how": "python3 training/router_gate_3seed.py" + (f" --score-json {a.score_json}" if a.score_json else ""),
    }
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"гейт D7: passed={passed} · failed={failed or 'нет'} → {outp}", flush=True)
    return 0 if passed == 1 else 3


if __name__ == "__main__":
    raise SystemExit(main())
