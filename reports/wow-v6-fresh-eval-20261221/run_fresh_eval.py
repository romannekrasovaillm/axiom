#!/usr/bin/env python3
"""Fresh greedy CUDA evaluation for v6 using the real AXIOM generator.

Examples (from repository root; no model is loaded by dataset validation):
  python reports/wow-v6-fresh-eval-20261221/protocol_selftest.py
  python reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --validate-dataset
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python \
    reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --model candidate
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python \
    reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --model baseline
  python reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --finalize

Raw decoded generations are never replaced by expected strings.  One protocol
parser feeds JSON/schema/L1; L2 is NOT_MEASURED unless a real MCP is supplied.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports/wow-v6-fresh-eval-20261221"
DATASET = ROOT / "training/data/wow-v6-fresh-tasks-20261221.jsonl"
REPORT = OUT / "fresh_eval_report.json"
AXIOM = Path(os.environ.get("AXIOM_DIR", "/home/roman/axiom-r5"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))

import build_sim as B  # noqa: E402
import sim as ORIGINAL_SIM  # noqa: E402
import protocol as P  # noqa: E402

MODELS = {
    "candidate": {
        "label": "deep1665-soup3-1463-tokDS",
        "checkpoint": "training/runs/deep1665-soup3-1463-tokDS.pkl",
        "checkpoint_sha256": None,
        "checkpoint_sha256_prefix": "38213c90",
        "tokenizer": "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model",
        "tokenizer_format": "sentencepiece",
        "tokenizer_sha256": None,
        "tokenizer_sha256_prefix": "03277bf1",
    },
    "baseline": {
        "label": "ax199-hard1-s1337",
        "checkpoint": "training/runs/ax199-hard1-s1337.pkl",
        "checkpoint_sha256": None,
        "checkpoint_sha256_prefix": "f600bbb5",
        "tokenizer": "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json",
        "tokenizer_format": "hf_tokenizers_json",
        "tokenizer_sha256": None,
        "tokenizer_sha256_prefix": "91bc1f07",
    },
}
SETTINGS = {
    "max_new_tokens": 320, "temperature": 0.0, "seed": 0, "top_p": 1.0,
    "prefill_ids": [], "matmul_precision": "highest", "jax_platform": "cuda",
    "chunk_size": 256,
    "compile_cache_dir": "reports/wow-v6-fresh-eval-20261221/jax_cache",
}
LEVELS = ("json_parseable", "schema_valid", "semantic_l1")
TASK_TYPES = ("route", "findings", "contracts")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def safe_id(task_id: str) -> str:
    return task_id.replace("/", "__")


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 24 and len({row["id"] for row in rows}) == len(rows)
    counts = Counter(row["task_type"] for row in rows)
    assert all(counts[k] >= 8 for k in TASK_TYPES), counts
    assert all(row["id"].startswith("offer41/") for row in rows)
    assert all(row["task"]["fixture"].startswith("offer41-v6-fresh/") for row in rows)
    return rows


def grammar() -> dict:
    path = ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
    return {tool["name"]: tool for tool in json.loads(path.read_text())["tools"]}


def evaluate_gold(row: dict, tools: dict) -> dict:
    return P.evaluate_response(
        row["target"], row["task"], tools, input_text=row["prompt"],
        fixture_root=B.SANDBOX / row["task"]["fixture"], mcp=None,
    )


def gold_preflight(rows: list[dict]) -> dict:
    """Validate gold at all L1 layers without loading a checkpoint/model."""
    B.SANDBOX = OUT / "fixtures"
    assert B.SANDBOX.is_dir(), f"missing fixtures: {B.SANDBOX}; run build_fresh_tasks.py"
    tools = grammar()
    results = []
    for row in rows:
        verdict = evaluate_gold(row, tools)
        ok = all(verdict[level] for level in LEVELS)
        results.append({
            "id": row["id"], "ok": ok,
            **{level: verdict[level] for level in LEVELS},
            "original_sim_verify": verdict["original_sim_verify"],
            "executed_l2": verdict["executed_l2"]["status"],
            "schema_errors": verdict["schema_errors"],
            "semantic_l1_checks": verdict["semantic_l1_checks"],
        })
    assert all(item["ok"] for item in results), results
    assert all(item["executed_l2"] == "NOT_MEASURED" for item in results)
    return {
        "original_sim_verify_gold": {
            "passed": sum(item["original_sim_verify"] for item in results),
            "n": len(results), "rows": results,
        },
        "protocol_gold": {"passed": len(results), "n": len(results), "levels": list(LEVELS)},
    }


def preflight(rows: list[dict]) -> dict:
    result = gold_preflight(rows)
    for model in MODELS.values():
        for key in ("checkpoint", "tokenizer"):
            path = Path(model[key])
            if not path.is_absolute():
                path = ROOT / path
            assert path.is_file(), path
            actual = sha256_file(path)
            prefix = model[key + "_sha256_prefix"]
            assert actual.startswith(prefix), (str(path), actual[:16], prefix)
            model[key + "_sha256"] = actual
    return result


def level_metrics(records: list[dict]) -> dict:
    """Return separate level counts; unexecuted L2 never enters pass rate."""
    n = len(records)
    result = {}
    for level in LEVELS:
        passed = sum(bool(record.get(level)) for record in records)
        result[level] = {"passed": passed, "n": n, "rate": passed / n if n else None}
    statuses = Counter((record.get("executed_l2") or {}).get("status", "NOT_MEASURED")
                       for record in records)
    measured = statuses["PASS"] + statuses["FAIL"]
    result["executed_l2"] = {
        "status": "NOT_MEASURED" if measured == 0 else ("MEASURED" if measured == n else "PARTIAL"),
        "passed": statuses["PASS"], "failed": statuses["FAIL"], "measured": measured,
        "not_measured": statuses["NOT_MEASURED"], "n": n,
        "rate": statuses["PASS"] / measured if measured else None,
        "coverage_rate": measured / n if n else None,
    }
    return result


def score_records(records: list[dict], expected_n: int) -> dict:
    n = len(records)
    levels = level_metrics(records)
    result = {
        "n_completed": n, "n_expected": expected_n,
        "level_metrics": levels,
        "generated_tokens": sum(record["generated_tokens"] for record in records),
        "generation_cap_hits": sum(bool(record.get("generation_cap_hit")) for record in records),
        "wall_s": round(sum(record["wall_s"] for record in records), 6),
        "by_type": {},
    }
    for level in LEVELS:
        result[level] = levels[level]["passed"]
        result[level + "_rate"] = levels[level]["rate"]
    for task_type in TASK_TYPES:
        subset = [record for record in records if record["task_type"] == task_type]
        result["by_type"][task_type] = {
            "n": len(subset), "level_metrics": level_metrics(subset),
            "generation_cap_hits": sum(bool(record.get("generation_cap_hit")) for record in subset),
        }
    return result


def read_records(model_key: str) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((OUT / model_key).glob("*.verify.json"))]


def run_model(model_key: str, rows: list[dict], overwrite: bool = False) -> dict:
    # Must be set before importing JAX.  CPU fallback would be a different run,
    # not an implicit relaxation of the v6 evaluation setting.
    os.environ["JAX_PLATFORMS"] = "cuda"
    if str(AXIOM) not in sys.path:
        sys.path.insert(0, str(AXIOM))
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"JAX_PLATFORMS=cuda requested, got backend {jax.default_backend()!r}")
    import ax_sft as A
    from net import infer

    spec = MODELS[model_key]
    A.TOKENIZER = spec["tokenizer"]
    tok = A.tok_load()
    cfg = A.load_cfg()
    tokenizer_vocab_size = tok.hf.get_vocab_size()
    assert tokenizer_vocab_size == cfg.vocab_size, (tokenizer_vocab_size, cfg.vocab_size)
    assert cfg.attn_dense_reference, "generate_fast requires dense reference attention"
    checkpoint = ROOT / spec["checkpoint"]
    env = {
        "model_key": model_key, "model_label": spec["label"], "started_at": now(),
        "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "jax_version": jax.__version__, "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "jax_platforms": os.environ["JAX_PLATFORMS"],
        "axiom_dir": str(AXIOM), "infer_file": str(Path(infer.__file__).resolve()),
        "config_file": str(AXIOM / "net/config-arch195m.json"),
        "config_vocab_size": cfg.vocab_size, "tokenizer_vocab_size": tokenizer_vocab_size,
        "settings": SETTINGS,
    }
    dump(OUT / model_key / "environment.json", env)
    import pickle
    started_load = time.perf_counter()
    with checkpoint.open("rb") as stream:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(stream))
    load_s = time.perf_counter() - started_load
    dump(OUT / model_key / "environment.json", {**env, "checkpoint_load_and_adapt_s": round(load_s, 6)})

    B.SANDBOX = OUT / "fixtures"
    tools = grammar()
    started = now()
    for index, row in enumerate(rows, 1):
        stem = safe_id(row["id"])
        model_dir = OUT / model_key
        prompt_path = model_dir / f"{stem}.prompt.txt"
        raw_path = model_dir / f"{stem}.raw.txt"
        expected_path = model_dir / f"{stem}.expected.json"
        verify_path = model_dir / f"{stem}.verify.json"
        if verify_path.exists() and raw_path.exists() and not overwrite:
            print(f"[{model_key} {index}/{len(rows)}] resume-skip {row['id']}", flush=True)
            continue
        task_started = now()
        prompt_path.write_text(row["prompt"], encoding="utf-8")
        dump(expected_path, row["expected"])
        # Byte-for-byte prompt-token construction used by training/ax_eval.py.
        prompt_ids = (tok.encode("<|user|>") + tok.encode(row["prompt"]) + [A.EOS]
                      + tok.encode("<|assistant|>"))
        dump(model_dir / f"{stem}.prompt_tokens.json", prompt_ids)
        generation_started = time.perf_counter()
        generated = infer.generate_fast(
            params, cfg, [A.BOS] + prompt_ids,
            max_new_tokens=SETTINGS["max_new_tokens"], temperature=SETTINGS["temperature"],
            seed=SETTINGS["seed"], top_p=SETTINGS["top_p"], chunk_size=A.CE_CHUNK,
            compile_cache_dir=str(OUT / "jax_cache"),
        )
        wall_s = time.perf_counter() - generation_started
        # Actual full decode: no truncation, substring rescue or gold substitution.
        raw = tok.decode(generated)
        raw_path.write_text(raw, encoding="utf-8")
        verdict = P.evaluate_response(
            raw, row["task"], tools, input_text=row["prompt"],
            fixture_root=B.SANDBOX / row["task"]["fixture"], mcp=None,
        )
        original = verdict["original_sim_verdict"] or {}
        record = {
            "task_id": row["id"], "task_type": row["task_type"], "role": row["role"],
            "model_key": model_key, "model_label": spec["label"],
            "started_at": task_started, "finished_at": now(),
            "json_parseable": verdict["json_parseable"],
            "json_error": verdict["json_error"],
            "schema_valid": verdict["schema_valid"],
            "schema_errors": verdict["schema_errors"],
            "semantic_l1": verdict["semantic_l1"],
            "semantic_l1_checks": verdict["semantic_l1_checks"],
            "original_sim_verify": verdict["original_sim_verify"],
            "original_sim_verify_checks": original.get("checks"),
            "original_sim_verify_error": verdict["original_sim_error"],
            "executed_l2": verdict["executed_l2"],
            "had_think": verdict["had_think"],
            "final_sha256": hashlib.sha256(verdict["final"].encode("utf-8")).hexdigest(),
            "prompt_tokens": len(prompt_ids), "generated_tokens": len(generated),
            "generation_cap_hit": len(generated) >= SETTINGS["max_new_tokens"],
            "wall_s": round(wall_s, 6),
            "prompt_sha256": sha256_file(prompt_path), "raw_sha256": sha256_file(raw_path),
            "expected_sha256": sha256_file(expected_path),
            "prompt_file": str(prompt_path.relative_to(ROOT)),
            "raw_file": str(raw_path.relative_to(ROOT)),
            "expected_file": str(expected_path.relative_to(ROOT)),
            "checkpoint_sha256": spec["checkpoint_sha256"],
            "tokenizer_sha256": spec["tokenizer_sha256"], "generation": SETTINGS,
        }
        dump(verify_path, record)
        summary = score_records(read_records(model_key), len(load_rows()))
        dump(model_dir / "summary.json", {"model": spec, "metrics": summary, "updated_at": now()})
        print(
            f"[{model_key} {index}/{len(rows)}] {row['id']} "
            f"json={verdict['json_parseable']} schema={verdict['schema_valid']} "
            f"L1={verdict['semantic_l1']} L2={verdict['executed_l2']['status']} "
            f"tokens={len(generated)} wall={wall_s:.2f}s", flush=True,
        )
    records = read_records(model_key)
    result = {
        "model": spec, "metrics": score_records(records, len(load_rows())),
        "started_at": started, "finished_at": now(),
        "checkpoint_load_and_adapt_s": round(load_s, 6),
        "pending_ids": sorted({row["id"] for row in load_rows()} - {record["task_id"] for record in records}),
    }
    dump(OUT / model_key / "summary.json", result)
    del params
    gc.collect()
    return result


def finalize(rows: list[dict]) -> dict:
    audit = json.loads((OUT / "dataset_audit.json").read_text(encoding="utf-8"))
    expected_ids = {row["id"] for row in rows}
    runs, metrics, missing = {}, {}, {}
    for model_key, spec in MODELS.items():
        records = [record for record in read_records(model_key) if record["task_id"] in expected_ids]
        by_id = {record["task_id"]: record for record in records}
        absent = sorted(expected_ids - set(by_id))
        missing[model_key] = absent
        metrics[model_key] = score_records(records, len(rows))
        compact_records = []
        for row in rows:
            record = by_id.get(row["id"])
            compact_records.append({
                "task_id": row["id"], "task_type": row["task_type"],
                "completed": record is not None,
                **{level: record.get(level) if record else None for level in LEVELS},
                "executed_l2": record.get("executed_l2") if record else None,
                "generation_cap_hit": record.get("generation_cap_hit") if record else None,
                "generated_tokens": record.get("generated_tokens") if record else None,
                "wall_s": record.get("wall_s") if record else None,
                "prompt_file": record.get("prompt_file") if record else None,
                "raw_file": record.get("raw_file") if record else None,
                "expected_file": record.get("expected_file") if record else None,
                "raw_sha256": record.get("raw_sha256") if record else None,
            })
        runs[model_key] = {
            "label": spec["label"], "checkpoint": spec["checkpoint"],
            "checkpoint_sha256": spec["checkpoint_sha256"],
            "tokenizer": spec["tokenizer"], "tokenizer_format": spec["tokenizer_format"],
            "tokenizer_sha256": spec["tokenizer_sha256"],
            "artifact_dir": f"reports/wow-v6-fresh-eval-20261221/{model_key}",
            "records": compact_records,
        }
    complete = all(not ids for ids in missing.values()) and all(
        metrics[key]["n_completed"] == len(rows) for key in MODELS)
    paired = None
    if complete:
        candidate = {record["task_id"]: record for record in read_records("candidate")}
        baseline = {record["task_id"]: record for record in read_records("baseline")}
        paired = {
            "n": len(rows),
            "both_pass": sum(candidate[i]["semantic_l1"] and baseline[i]["semantic_l1"] for i in expected_ids),
            "candidate_only_pass": sum(candidate[i]["semantic_l1"] and not baseline[i]["semantic_l1"] for i in expected_ids),
            "baseline_only_pass": sum(baseline[i]["semantic_l1"] and not candidate[i]["semantic_l1"] for i in expected_ids),
            "both_fail": sum(not candidate[i]["semantic_l1"] and not baseline[i]["semantic_l1"] for i in expected_ids),
        }
        for level in LEVELS:
            paired[f"candidate_minus_baseline_{level}_rate"] = (
                metrics["candidate"][level + "_rate"] - metrics["baseline"][level + "_rate"])
        metrics["paired"] = paired

    gold = gold_preflight(rows)
    hashes = {
        "dataset": sha256_file(DATASET), "fixtures_tree": tree_sha(OUT / "fixtures"),
        "checkpoint_candidate": MODELS["candidate"]["checkpoint_sha256"],
        "checkpoint_baseline": MODELS["baseline"]["checkpoint_sha256"],
        "tokenizer_candidate": MODELS["candidate"]["tokenizer_sha256"],
        "tokenizer_baseline": MODELS["baseline"]["tokenizer_sha256"],
        "axiom_config_arch195m": sha256_file(AXIOM / "net/config-arch195m.json"),
        "original_sim_verify": sha256_file(ROOT / "evals/archspine-sim/v1/sim.py"),
        "protocol": sha256_file(OUT / "protocol.py"),
        "protocol_selftest": sha256_file(OUT / "protocol_selftest.py"),
        "generation_infer": sha256_file(AXIOM / "net/infer.py"),
        "reference_ax_eval": sha256_file(ROOT / "training/ax_eval.py"),
        "runner": sha256_file(Path(__file__)),
        "dataset_builder": sha256_file(OUT / "build_fresh_tasks.py"),
    }
    assert hashes["dataset"] == audit["dataset_sha256"]
    assert hashes["fixtures_tree"] == audit["fixtures_sha256"]
    title = f"offer-40 fresh CUDA eval v6: candidate vs ax199 baseline ({len(rows)} tasks)"
    if complete:
        summary_text = (
            f"FRESH greedy CUDA, {len(rows)} source-disjoint tasks; semantic L1 "
            f"candidate {metrics['candidate']['semantic_l1']}/{len(rows)}, baseline "
            f"{metrics['baseline']['semantic_l1']}/{len(rows)}. JSON/schema/L1 are separate; "
            "executed L2 is NOT_MEASURED because no real MCP was supplied. Full raw outputs and hashes saved."
        )
        blocker = None
    else:
        summary_text = f"offer-40 v6 fresh evaluation incomplete; missing generations: {missing}."
        blocker = {
            "kind": "incomplete_fresh_generation", "missing_by_model": missing,
            "message": "No expected output was substituted for a generation. Rerun missing models.",
        }
    report = {
        "schema": "offer40/fresh-greedy-eval/v6",
        "offer": "offer-40", "status": "complete" if complete else "blocked",
        "generated_at": now(),
        "execution": {
            "fresh_inference": True, "simulated_generation": False, "device": "CUDA",
            "jax_platforms": "cuda", "generator": "net.infer.generate_fast",
            "decode": "greedy temperature=0.0, seed=0, top_p=1.0", "settings": SETTINGS,
            "checkpoint_loaded_once_per_model": True,
            "raw_output_policy": "full tokenizer decode; no truncation, substring extraction or gold substitution",
            "think_final_parser": "reports/wow-v6-fresh-eval-20261221/protocol.py::split_think_final",
            "original_verifier": "evals/archspine-sim/v1/sim.py::verify on parsed final text",
            "executed_l2": "NOT_MEASURED: runner passes mcp=None and performs no MCP tools/call",
        },
        "assumptions": [
            "route maps to r2_call, findings to r4_findings, contracts to r9_contract.",
            "Contract IDs are allowed only from their declared input sections; finding quotes must start at the declared line.",
            "Correct JSON null after a closed think block is parsed as final null, not as reasoning text.",
            "Small paired samples are descriptive, not statistical evidence of generalization.",
        ],
        "dataset": {
            "path": "training/data/wow-v6-fresh-tasks-20261221.jsonl", "n": len(rows),
            "by_type": dict(Counter(row["task_type"] for row in rows)),
            "ids": [row["id"] for row in rows],
            "audit": "reports/wow-v6-fresh-eval-20261221/dataset_audit.json",
            "source_disjoint": audit["reference_audit"], "construction": audit["construction"],
            **gold,
        },
        "runs": runs, "metrics": metrics,
        "level_metrics": {key: metrics[key]["level_metrics"] for key in MODELS},
        "metric_definitions": {
            "json_parseable": "strict json.loads consumes the entire post-think final text; JSON null is parseable",
            "schema_valid": "route/findings/contracts role schema including required keys and primitive types; independent of task semantics",
            "semantic_l1": "original sim.verify on final text AND input-ID/quote-line grounding gates; no MCP execution",
            "executed_l2": "PASS/FAIL only for an actual original-sim L2 MCP call; otherwise NOT_MEASURED, passed=null, rate=null",
            "per_type_rate": "passes/completed at that level; null for zero denominator",
            "generation_cap_hit": "generated token count reached max_new_tokens; reported separately from semantic failure",
        },
        "sha256": hashes, "blocker": blocker,
        "board_finding": {
            "title": title, "summary": summary_text,
            "evidence": [
                "reports/wow-v6-fresh-eval-20261221/fresh_eval_report.json",
                "reports/wow-v6-fresh-eval-20261221/dataset_audit.json",
                "training/data/wow-v6-fresh-tasks-20261221.jsonl",
            ],
        },
        "board_publication": {"status": "pending"},
        "reproduce": [
            "python reports/wow-v6-fresh-eval-20261221/protocol_selftest.py",
            "AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --model candidate",
            "AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --model baseline",
            "python reports/wow-v6-fresh-eval-20261221/run_fresh_eval.py --finalize",
        ],
    }
    dump(REPORT, report)
    print(json.dumps({
        "status": report["status"], "level_metrics": report["level_metrics"], "missing": missing,
    }, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "both"])
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-dataset", action="store_true")
    args = parser.parse_args()
    assert args.model or args.finalize or args.validate_dataset
    rows = load_rows()
    if args.validate_dataset:
        result = gold_preflight(rows)
        dump(OUT / "dataset_protocol_validation.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    preflight_result = preflight(rows)
    dump(OUT / "preflight.json", {"checks": preflight_result, "at": now(), "settings": SETTINGS})
    if args.model:
        selected = list(MODELS) if args.model == "both" else [args.model]
        for model_key in selected:
            run_model(model_key, rows, overwrite=args.overwrite)
    if args.finalize:
        finalize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
