#!/usr/bin/env python3
"""Golden-отчёт пути правил роутера: bench 67/67 + вектор ok = rules_carveout.json.

  python3 scripts/router_rules_golden.py
  → training/results/router_rules_golden.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))
sys.path.insert(0, str(ROOT / "evals" / "archspine-sim" / "v1"))
sys.path.insert(0, str(ROOT / "training"))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.rules import MATCH_TYPES, classify_prompt, predict  # noqa: E402


def _eval_module():
    spec = importlib.util.spec_from_file_location("eval_archspine_bench_router", ROOT / "training" / "eval_archspine_bench.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    E = _eval_module()
    _meta, tasks, bench_sha = E.load_bench(str(ROOT / "docs" / "plans" / "archspine_bench.json"))
    preds = E.rules_predict(tasks, repo=str(ROOT))
    items = E.evaluate(tasks, preds, repo=str(ROOT))
    summary = E.summarize(tasks, items, repo=str(ROOT))
    bench_ok = int(summary["overall"]["ok"])

    import build_sim as B
    import sim as S

    grammar = {
        t["name"]: t
        for t in json.loads(
            (ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text(encoding="utf-8")
        )["tools"]
    }
    rows = [
        json.loads(line)
        for line in (ROOT / "training/data/sft_carveout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ref_doc = json.loads((ROOT / "training/results/rules_carveout.json").read_text(encoding="utf-8"))
    ref_rows = ref_doc["rows"]
    catalog = load_catalog(repo_root=ROOT)

    vector: list[bool] = []
    ref_vector: list[bool] = []
    mismatched: list[str] = []
    raw_prefix_mismatched: list[str] = []
    by_role: dict[str, list[int]] = {}
    match_types: dict[str, int] = {mt: 0 for mt in MATCH_TYPES}
    old_sandbox = B.SANDBOX
    with tempfile.TemporaryDirectory(prefix="archspine-sim-golden-") as tmp:
        sandbox = Path(tmp)
        B.SANDBOX = sandbox
        made: set[str] = set()
        try:
            for row, ref_row in zip(rows, ref_rows):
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
                ok = bool(verdict["ok"])
                vector.append(ok)
                ref_vector.append(bool(ref_row["ok"]))
                if ok != bool(ref_row["ok"]):
                    mismatched.append(row["id"])
                if str(raw)[:120] != str(ref_row.get("raw")):
                    raw_prefix_mismatched.append(row["id"])
                slot = by_role.setdefault(row["role"], [0, 0])
                slot[0] += int(ok)
                slot[1] += 1
                decision = classify_prompt(row["role"], row["prompt"], catalog=catalog)
                match_types[decision.match_type] = match_types.get(decision.match_type, 0) + 1
        finally:
            B.SANDBOX = old_sandbox

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bench_command": "python3 training/eval_archspine_bench.py --rules-baseline",
        "bench_sha256": bench_sha,
        "bench_ok": bench_ok,
        "bench_n": int(summary["overall"]["n"]),
        "bench_acc": summary["overall"]["acc"],
        "bench_by_group": summary["by_group"],
        "bench_milestones": summary["milestones"],
        "vector_matches_rules_carveout": vector == ref_vector,
        "carveout": {
            "n": len(vector),
            "ok": int(sum(vector)),
            "by_role": {role: f"{ok}/{n}" for role, (ok, n) in sorted(by_role.items())},
            "vector_equal": vector == ref_vector,
            "mismatched_ids": mismatched,
            "raw_prefix_mismatched_ids": raw_prefix_mismatched,
            "match_type_counts": match_types,
            "reference": "training/results/rules_carveout.json",
            "reference_data_sha256": ref_doc.get("data_sha256"),
            "reference_config_hash": ref_doc.get("config_hash"),
        },
        "golden_vector": vector,
        "reference_vector": ref_vector,
    }
    out = ROOT / "training/results/router_rules_golden.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "bench_ok": bench_ok,
                "bench_n": report["bench_n"],
                "vector_matches": report["vector_matches_rules_carveout"],
                "carveout": report["carveout"]["by_role"],
                "out": str(out.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
