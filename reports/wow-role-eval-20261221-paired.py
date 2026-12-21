#!/usr/bin/env python3
"""Paired comparison of independently reverified ArchSpine role-eval rows."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
candidate = json.loads((REPORTS / "wow-role-eval-20261221-soup3-reverify.json").read_text())
baseline = json.loads((REPORTS / "wow-role-eval-20261221-baseline-reverify.json").read_text())
alternative = json.loads((REPORTS / "wow-role-eval-20261221-tune1665-reverify.json").read_text())
assert [r["id"] for r in candidate["rows"]] == [r["id"] for r in baseline["rows"]]
assert [r["id"] for r in candidate["rows"]] == [r["id"] for r in alternative["rows"]]

result = {"n": len(candidate["rows"]), "paired_id_order": True}
for key in ("ok", "ok_raw"):
    candidate_n = sum(bool(r[key]) for r in candidate["rows"])
    baseline_n = sum(bool(r[key]) for r in baseline["rows"])
    candidate_only = sum(bool(c[key]) and not bool(b[key]) for c, b in zip(candidate["rows"], baseline["rows"]))
    baseline_only = sum(not bool(c[key]) and bool(b[key]) for c, b in zip(candidate["rows"], baseline["rows"]))
    discordant = candidate_only + baseline_only
    if discordant:
        k = min(candidate_only, baseline_only)
        p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(k + 1)) / 2**discordant)
    else:
        p = 1.0
    result[key] = {
        "candidate_correct": candidate_n,
        "baseline_correct": baseline_n,
        "delta_pp": 100 * (candidate_n - baseline_n) / len(candidate["rows"]),
        "candidate_only": candidate_only,
        "baseline_only": baseline_only,
        "mcnemar_exact_two_sided_p": p,
    }
result["alternative_tune1665"] = {
    "correct_think_stripped": sum(bool(r["ok"]) for r in alternative["rows"]),
    "correct_raw": sum(bool(r["ok_raw"]) for r in alternative["rows"]),
    "think_stripped_discordant_vs_selected": sum(
        bool(c["ok"]) != bool(a["ok"]) for c, a in zip(candidate["rows"], alternative["rows"])
    ),
}
out = REPORTS / "wow-role-eval-20261221-paired.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
