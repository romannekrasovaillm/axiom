"""Golden-проверка пути правил роутера: бенч 67/67 и вектор ok = rules_carveout.json.

  pytest tests/test_router_rules_golden.py -q
  python3 tests/test_router_rules_golden.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
EVAL_V1 = ROOT / "evals" / "archspine-sim" / "v1"
if str(EVAL_V1) not in sys.path:
    sys.path.insert(0, str(EVAL_V1))
TRAINING = ROOT / "training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.rules import MATCH_TYPES, classify_prompt, predict  # noqa: E402

CARVEOUT = ROOT / "training" / "data" / "sft_carveout.jsonl"
RULES_REF = ROOT / "training" / "results" / "rules_carveout.json"
GOLDEN_REPORT = ROOT / "training" / "results" / "router_rules_golden.json"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_archspine_bench_router_test", ROOT / "training" / "eval_archspine_bench.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_rules_path_reproduces_bench_67_of_67():
    import subprocess

    with tempfile.TemporaryDirectory(prefix="router-bench-golden-") as tmp:
        out_json = Path(tmp) / "bench.json"
        out_md = Path(tmp) / "bench.md"
        proc = subprocess.run(
            [
                sys.executable, "training/eval_archspine_bench.py", "--rules-baseline",
                "--name", "router_rules_golden_test",
                "--out-json", str(out_json), "--out-md", str(out_md),
            ],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert "67/67" in proc.stdout, proc.stdout
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["overall"]["ok"] == 67, summary["overall"]
    assert summary["overall"]["n"] == 67
    assert summary["overall"]["acc"] == 1.0
    assert summary["milestones"]["M1"]["passed"], summary["milestones"]["M1"]
    assert summary["milestones"]["M2"]["passed"], summary["milestones"]["M2"]
    assert summary["milestones"]["M3_measured_A_recall"]["passed"]


def test_rules_vector_matches_rules_carveout():
    import build_sim as B
    import sim as S

    grammar = {
        t["name"]: t
        for t in json.loads(
            (EVAL_V1 / "harness" / "grammar-mcp-0.8.31.json").read_text(encoding="utf-8")
        )["tools"]
    }
    rows = [json.loads(line) for line in CARVEOUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    ref = json.loads(RULES_REF.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == len(ref) == 146
    catalog = load_catalog(repo_root=ROOT)

    old_sandbox = B.SANDBOX
    with tempfile.TemporaryDirectory(prefix="archspine-sim-fixtures-") as tmp:
        sandbox = Path(tmp)
        B.SANDBOX = sandbox
        made: set[str] = set()
        try:
            for row, ref_row in zip(rows, ref):
                fixture = (row.get("task") or {}).get("fixture")
                if fixture and fixture not in made:
                    split, _, repo_name = fixture.partition("/")
                    if repo_name.startswith("repo") and repo_name[4:].isdigit():
                        B.gen_fixture(sandbox, split, int(repo_name[4:]))
                        made.add(fixture)
                raw = predict(row["role"], row["prompt"])
                if row["role"] == "decide_next_step":
                    verdict = S.verify_dns(row["task"], "null" if raw == "null" else raw)
                else:
                    verdict = S.verify(row["task"], raw, grammar, None)
                assert bool(verdict["ok"]) == bool(ref_row["ok"]), (
                    row["id"], verdict["ok"], ref_row["ok"], verdict.get("checks")
                )
                decision = classify_prompt(row["role"], row["prompt"], catalog=catalog)
                assert decision.match_type in MATCH_TYPES, decision.match_type
                assert decision.raw == raw
        finally:
            B.SANDBOX = old_sandbox


def test_golden_report_present_and_consistent():
    assert GOLDEN_REPORT.is_file(), f"нет отчёта {GOLDEN_REPORT}"
    report = json.loads(GOLDEN_REPORT.read_text(encoding="utf-8"))
    assert report["bench_ok"] >= 67, report.get("bench_ok")
    assert report["bench_n"] == 67
    assert report["vector_matches_rules_carveout"] is True
    assert report["carveout"]["n"] == 146


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK  {name}")
        except unittest.SkipTest as exc:
            print(f"SKIP {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
