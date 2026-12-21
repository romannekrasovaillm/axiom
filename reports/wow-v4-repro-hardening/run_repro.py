#!/usr/bin/env python3
"""Offer-37: read-only source audit; writes only this report directory."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/wow-v4-repro-hardening"
REPORT = ROOT / "reports/wow-v4-repro-hardening.json"
VALIDATOR = "reports/validate_wow_strong_examples_20261221.py"
EXAMPLES = "reports/wow-strong-examples-20261221.jsonl"
ARTIFACTS = {
    "sim": "evals/archspine-sim/v1/sim.py",
    "validator": VALIDATOR,
    "grammar": "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json",
    "model_manifest": "training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json",
    "sft_carveout": "training/data/sft_carveout.jsonl",
    "strong_examples": EXAMPLES,
    "generation_artifact": "training/results/deep1665/eval_tune1463_soup3_tokDS.f32h.json",
    "build_sim": "evals/archspine-sim/v1/build_sim.py",
    "restore_fixtures": "evals/archspine-sim/v1/restore_fixtures.py",
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact_facts() -> dict:
    return {
        key: {"path": rel, "bytes": (ROOT / rel).stat().st_size,
              "sha256": sha_file(ROOT / rel)}
        for key, rel in ARTIFACTS.items()
    }


def command_text(argv: list[str]) -> str:
    return "PYTHONDONTWRITEBYTECODE=1 " + shlex.join(argv)


def execute(label: str, argv: list[str], expected: int | None = None) -> dict:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=False)
    stem = label.replace("/", "_")
    (OUT / f"{stem}.stdout").write_bytes(proc.stdout)
    (OUT / f"{stem}.stderr").write_bytes(proc.stderr)
    result = {
        "command": command_text(argv), "argv": argv, "cwd": str(ROOT),
        "returncode": proc.returncode,
        "stdout_sha256": sha_bytes(proc.stdout), "stderr_sha256": sha_bytes(proc.stderr),
        "stdout_bytes": len(proc.stdout), "stderr_bytes": len(proc.stderr),
        "stdout": proc.stdout.decode("utf-8", errors="replace"),
        "stderr": proc.stderr.decode("utf-8", errors="replace"),
        "stdout_log": f"reports/wow-v4-repro-hardening/{stem}.stdout",
        "stderr_log": f"reports/wow-v4-repro-hardening/{stem}.stderr",
    }
    if expected is not None:
        result["expected_returncode"] = expected
        result["actual_returncode"] = proc.returncode
        result["expected_rc_observed"] = proc.returncode == expected
    return result


def fixture_tree() -> dict:
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    import build_sim as B
    root = Path(B.SANDBOX)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    rows = []
    total = 0
    for p in files:
        rel = p.relative_to(root).as_posix()
        data = p.read_bytes()
        total += len(data)
        h.update(rel.encode("utf-8") + b"\0" + data + b"\0")
        rows.append(f"{sha_bytes(data)}  {rel}\n")
    manifest = OUT / "fixture-files.sha256"
    manifest.write_text("".join(rows), encoding="utf-8")
    recorded = (ROOT / "evals/archspine-sim/v1/fixtures.sha256").read_text(
        encoding="utf-8").split()
    check_argv = ["python3", "evals/archspine-sim/v1/restore_fixtures.py", "--check"]
    check = execute("fixture-check", check_argv, 0)
    return {
        "root": str(root), "algorithm": "sha256(relative_path_utf8 + NUL + file_bytes + NUL), sorted by relative path",
        "sha256": h.hexdigest(), "files": len(files), "total_file_bytes": total,
        "directories": sum(p.is_dir() for p in root.rglob("*")),
        "symlinks": sum(p.is_symlink() for p in root.rglob("*")),
        "recorded_sha256": recorded[0], "recorded_files": int(recorded[1].split("=")[1]),
        "matches_recorded_sha256": h.hexdigest() == recorded[0],
        "matches_recorded_file_count": len(files) == int(recorded[1].split("=")[1]),
        "per_file_manifest": "reports/wow-v4-repro-hardening/fixture-files.sha256",
        "per_file_manifest_sha256": sha_file(manifest),
        "check": check,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    before = artifact_facts()
    fixtures = fixture_tree()
    positive = []
    positive_argv = ["python3", VALIDATOR, EXAMPLES]
    for number in (1, 2):
        run = execute(f"positive-{number}", positive_argv, 0)
        run["run"] = number
        run["passed"] = sum(line.startswith("PASS ") for line in run["stdout"].splitlines())
        run["total"] = 6
        run["final_line"] = run["stdout"].splitlines()[-1] if run["stdout"].splitlines() else ""
        positive.append(run)
    source_lines = (ROOT / EXAMPLES).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in source_lines if line.strip()]
    variants = {
        "truncated": ("only first 3 of 6 canonical records retained", records[:3]),
        "duplicate": ("record 2 replaced by an exact semantic duplicate of record 1; six records total",
                      [copy.deepcopy(records[0]), copy.deepcopy(records[0])] + copy.deepcopy(records[2:])),
        "raw_corruption": ("append CORRUPTED to record 1 raw_output", copy.deepcopy(records)),
        "expected_corruption": ("add unexpected key to record 1 expected", copy.deepcopy(records)),
        "stale_machine_check": ("flip record 1 stored machine_check.passed true -> false", copy.deepcopy(records)),
    }
    variants["raw_corruption"][1][0]["raw_output"] += "\nCORRUPTED"
    variants["expected_corruption"][1][0]["expected"]["__corruption__"] = True
    variants["stale_machine_check"][1][0]["machine_check"]["passed"] = False
    controls = {}
    for name, (mutation, rows) in variants.items():
        path = OUT / f"negative-{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                                for row in rows), encoding="utf-8")
        argv = ["python3", VALIDATOR, str(path.relative_to(ROOT))]
        run = execute(f"negative-{name}", argv, 1)
        run.update({"mutation": mutation, "input": str(path.relative_to(ROOT)),
                    "input_sha256": sha_file(path), "records": len(rows),
                    "rejected": run["returncode"] != 0})
        controls[name] = run
    after = artifact_facts()
    ok = (all(r["returncode"] == 0 and r["passed"] == 6 for r in positive)
          and positive[0]["stdout_sha256"] == positive[1]["stdout_sha256"]
          and all(r["actual_returncode"] == 1 for r in controls.values())
          and before == after and fixtures["matches_recorded_sha256"]
          and fixtures["matches_recorded_file_count"] and fixtures["check"]["returncode"] == 0)
    report = {
        "schema": "axiom-wow-v4-repro-hardening/1",
        "offer": "offer-37", "task": "wow-v4-repro",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "PASS (self-graded)" if ok else "FAIL", "report_role": "auditor_draft",
        "claim": {"from": "repro-v4", "task": "wow-v4-repro", "granted": False,
                  "error": "config: агент 'repro-v4' не зарегистрирован в profiles.yaml",
                  "continuation": "explicit parent assignment; no manual Board/profiles edits"},
        "python": {"version": sys.version, "version_info": list(sys.version_info),
                   "implementation": platform.python_implementation(), "executable": sys.executable},
        "commands": {"runner": "PYTHONDONTWRITEBYTECODE=1 python3 reports/wow-v4-repro-hardening/run_repro.py",
                     "hash_artifacts": "sha256sum " + " ".join(ARTIFACTS.values()),
                     "fixture_check": fixtures["check"]["command"], "positive": positive[0]["command"],
                     "negative_controls": {k: v["command"] for k, v in controls.items()}},
        "sha256": before, "fixture_tree": fixtures,
        "positive_runs": positive,
        "positive_stdout_byte_identical": positive[0]["stdout_sha256"] == positive[1]["stdout_sha256"],
        "negative_controls": controls,
        "source_artifacts_unchanged": before == after,
        "scope": ["artifact/scoring reproducibility only; no model inference or fresh generation",
                  "selected positives are not a quality average or independent holdout"],
        "board": {"finding": None},
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(REPORT.relative_to(ROOT)),
                      "positive": [[r["returncode"], r["passed"]] for r in positive],
                      "negative_rc": {k: v["returncode"] for k, v in controls.items()}}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
