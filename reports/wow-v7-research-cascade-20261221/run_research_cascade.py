#!/usr/bin/env python3
"""Article-inspired elastic-depth evaluation for v7 (Dory/UT/ACT).

Per task, generate at k=1, then escalate to k=2 and k=4 only if the current
response is not structurally good. Selection uses no expected answers or
original_sim_verify: schema, input-grounded gates, repetition/cap hygiene and
compute budget. The v6 single-pass results are the baseline comparison.

Examples (from repository root):
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python \
    reports/wow-v7-research-cascade-20261221/run_research_cascade.py --model candidate
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cuda python \
    reports/wow-v7-research-cascade-20261221/run_research_cascade.py --model baseline
  python reports/wow-v7-research-cascade-20261221/run_research_cascade.py --finalize
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports/wow-v7-research-cascade-20261221"
REPORT = ROOT / "reports/wow-v7-research-cascade-20261221.json"
V6 = ROOT / "reports/wow-v6-fresh-eval-20261221"
sys.path.insert(0, str(HERE))

spec = importlib.util.spec_from_file_location("r6", V6 / "run_fresh_eval.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
import research_cascade as RC  # noqa: E402

MODELS = {
    "candidate": {
        "label": "looped-step1880-elastic-k1-k2-k4",
        "checkpoint": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001910",
        "checkpoint_sha256": None,
        "checkpoint_sha256_prefix": None,
        "config": "/home/roman/axiom-looped/net/config-pretrain-199m-48k-looped.json",
        "tokenizer": "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model",
        "tokenizer_format": "sentencepiece",
        "tokenizer_sha256": None,
        "tokenizer_sha256_prefix": "03277bf1",
    },
    "baseline": {
        "label": "looped-step1880-single-pass-k1",
        "checkpoint": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001910",
        "checkpoint_sha256": None,
        "checkpoint_sha256_prefix": None,
        "config": "/home/roman/axiom-looped/net/config-pretrain-199m-48k-looped.json",
        "tokenizer": "/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model",
        "tokenizer_format": "sentencepiece",
        "tokenizer_sha256": None,
        "tokenizer_sha256_prefix": "03277bf1",
        "single_pass": True,
    },
}
DATASET = R.DATASET
SETTINGS = dict(R.SETTINGS)
SETTINGS["compile_cache_dir"] = str(OUT / "jax_cache")
LEVELS = R.LEVELS
TASK_TYPES = R.TASK_TYPES
DEPTHS = (1, 2, 4)
EARLY_STOP = False  # all depths are evaluated to avoid premature shallow bias


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_records(model_key: str) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((OUT / model_key).glob("*.verify.json"))]


def preflight() -> None:
    R.gold_preflight(R.load_rows())
    for model in MODELS.values():
        for key in ("checkpoint", "tokenizer"):
            path = Path(model[key])
            if not path.is_absolute():
                path = ROOT / path
            if path.is_dir():
                actual = R.tree_sha(path)
            elif path.is_file():
                actual = R.sha256_file(path)
            else:
                raise AssertionError(path)
            prefix = model.get(key + "_sha256_prefix")
            if prefix:
                assert actual.startswith(prefix), (path, actual[:16], prefix)
            model[key + "_sha256"] = actual


def run_model(model_key: str, rows: list[dict], overwrite: bool = False) -> dict:
    os.environ["JAX_PLATFORMS"] = "cuda"
    if str(R.AXIOM) not in sys.path:
        sys.path.insert(0, str(R.AXIOM))
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"JAX_PLATFORMS=cuda requested, got {jax.default_backend()}")
    import ax_sft as A
    from net import infer

    spec = MODELS[model_key]
    A.TOKENIZER = spec["tokenizer"]
    tok = A.tok_load()
    if spec.get("config"):
        from net.config import load_config, validate_config
        config_path = Path(spec["config"])
        if not config_path.exists():
            config_path = ROOT / "docs/looped-leg-config-from-spark.json"
        cfg = load_config(config_path)
        validate_config(cfg)
    else:
        cfg = A.load_cfg()
    assert tok.hf.get_vocab_size() == cfg.vocab_size
    assert cfg.attn_dense_reference
    checkpoint = Path(spec["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    env = {
        "model_key": model_key, "model_label": spec["label"], "started_at": now(),
        "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "jax_version": jax.__version__, "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "jax_platforms": os.environ["JAX_PLATFORMS"],
        "settings": SETTINGS, "depths": list(DEPTHS),
        "selection": "non-gold schema + input-grounded gates + repetition/cap + compute k",
    }
    dump(OUT / model_key / "environment.json", env)
    started_load = time.perf_counter()
    if checkpoint.is_dir():
        import orbax.checkpoint as ocp
        from net import checkpoint as net_checkpoint, model as net_model
        dev = jax.devices()[0]
        params = net_model.init_params(jax.random.PRNGKey(0), cfg)
        pdir = checkpoint / "params" if (checkpoint / "params").is_dir() else checkpoint
        restore_args = jax.tree_util.tree_map(
            lambda x: ocp.ArrayRestoreArgs(
                sharding=jax.sharding.SingleDeviceSharding(dev),
                dtype=jax.dtypes.result_type(x)), params)
        params = ocp.PyTreeCheckpointer().restore(str(pdir), item=params, restore_args=restore_args)
        params = net_checkpoint.cast_tree(params, "fp32")
    else:
        import pickle
        with checkpoint.open("rb") as stream:
            params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(stream))
    dump(OUT / model_key / "environment.json", {**env, "checkpoint_load_and_adapt_s": round(time.perf_counter() - started_load, 6)})

    R.B.SANDBOX = R.OUT / "fixtures"
    tools = R.grammar()
    started = now()
    for index, row in enumerate(rows, 1):
        stem = R.safe_id(row["id"])
        model_dir = OUT / model_key
        prompt_path = model_dir / f"{stem}.prompt.txt"
        raw_path = model_dir / f"{stem}.raw.txt"
        expected_path = model_dir / f"{stem}.expected.json"
        verify_path = model_dir / f"{stem}.verify.json"
        attempts_path = model_dir / f"{stem}.attempts.json"
        if verify_path.exists() and raw_path.exists() and attempts_path.exists() and not overwrite:
            try:
                existing = json.loads(verify_path.read_text(encoding="utf-8"))
                if existing.get("model_label") == spec["label"] and existing.get("checkpoint_sha256") == spec.get("checkpoint_sha256"):
                    print(f"[{model_key} {index}/{len(rows)}] resume-skip {row['id']}", flush=True)
                    continue
            except Exception:
                pass
        task_started = now()
        prompt_path.write_text(row["prompt"], encoding="utf-8")
        dump(expected_path, row["expected"])
        prompt_ids = (tok.encode("<|user|>") + tok.encode(row["prompt"]) + [A.EOS]
                      + tok.encode("<|assistant|>"))
        dump(model_dir / f"{stem}.prompt_tokens.json", prompt_ids)

        attempts = []
        chosen = None
        for k in ((1,) if spec.get("single_pass") else DEPTHS):
            generation_started = time.perf_counter()
            generated = infer.generate_fast(
                params, cfg, [A.BOS] + prompt_ids,
                max_new_tokens=SETTINGS["max_new_tokens"], temperature=SETTINGS["temperature"],
                seed=SETTINGS["seed"], top_p=SETTINGS["top_p"], chunk_size=A.CE_CHUNK,
                compile_cache_dir=SETTINGS["compile_cache_dir"], loops=k,
            )
            wall_s = time.perf_counter() - generation_started
            raw = tok.decode(generated)
            (model_dir / f"{stem}.k{k}.raw.txt").write_text(raw, encoding="utf-8")
            verdict = R.P.evaluate_response(
                raw, row["task"], tools, input_text=row["prompt"],
                fixture_root=R.B.SANDBOX / row["task"]["fixture"], mcp=None,
            )
            selection = RC.evaluate_without_gold(verdict, raw, k)
            attempt = {
                "k": k, "raw_file": str((model_dir / f"{stem}.k{k}.raw.txt").relative_to(ROOT)),
                "generated_tokens": len(generated), "generation_cap_hit": len(generated) >= SETTINGS["max_new_tokens"],
                "wall_s": round(wall_s, 6), "selection": selection,
                "json_parseable": verdict["json_parseable"], "schema_valid": verdict["schema_valid"],
                "semantic_l1": verdict["semantic_l1"],
            }
            attempts.append(attempt)
            if EARLY_STOP and RC.stop_good(verdict, raw):
                break
        chosen = RC.select_attempt([
            {"k": a["k"], "raw": (ROOT / a["raw_file"]).read_text(encoding="utf-8"),
             "verdict": R.P.evaluate_response(
                 (ROOT / a["raw_file"]).read_text(encoding="utf-8"), row["task"], tools,
                 input_text=row["prompt"], fixture_root=R.B.SANDBOX / row["task"]["fixture"], mcp=None)}
            for a in attempts
        ])
        chosen_k = chosen["k"]
        raw = (ROOT / chosen["raw_file"]).read_text(encoding="utf-8") if "raw_file" in chosen else chosen["raw"]
        # selected attempt from the same loop; recover the verdict once for the final record
        selected_attempt = next(a for a in attempts if a["k"] == chosen_k)
        raw_path.write_text(raw, encoding="utf-8")
        verdict = R.P.evaluate_response(
            raw, row["task"], tools, input_text=row["prompt"],
            fixture_root=R.B.SANDBOX / row["task"]["fixture"], mcp=None,
        )
        original = verdict["original_sim_verdict"] or {}
        dump(attempts_path, attempts)
        record = {
            "task_id": row["id"], "task_type": row["task_type"], "role": row["role"],
            "model_key": model_key, "model_label": spec["label"],
            "started_at": task_started, "finished_at": now(),
            "json_parseable": verdict["json_parseable"], "json_error": verdict["json_error"],
            "schema_valid": verdict["schema_valid"], "schema_errors": verdict["schema_errors"],
            "semantic_l1": verdict["semantic_l1"], "semantic_l1_checks": verdict["semantic_l1_checks"],
            "original_sim_verify": verdict["original_sim_verify"],
            "original_sim_verify_checks": original.get("checks"),
            "original_sim_verify_error": verdict["original_sim_error"],
            "executed_l2": verdict["executed_l2"], "had_think": verdict["had_think"],
            "final_sha256": hashlib.sha256(verdict["final"].encode("utf-8")).hexdigest(),
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": sum(a["generated_tokens"] for a in attempts),
            "selected_generated_tokens": selected_attempt["generated_tokens"],
            "generation_cap_hit": any(a["generation_cap_hit"] for a in attempts),
            "selected_generation_cap_hit": selected_attempt["generation_cap_hit"],
            "wall_s": round(sum(a["wall_s"] for a in attempts), 6),
            "selected_k": chosen_k,
            "attempts_file": str(attempts_path.relative_to(ROOT)),
            "depth_trace": [{"k": a["k"], "stop_good": a["selection"]["stop_good"],
                             "json_parseable": a["json_parseable"], "schema_valid": a["schema_valid"],
                             "semantic_l1": a["semantic_l1"], "wall_s": a["wall_s"]} for a in attempts],
            "prompt_sha256": R.sha256_file(prompt_path), "raw_sha256": R.sha256_file(raw_path),
            "expected_sha256": R.sha256_file(expected_path),
            "prompt_file": str(prompt_path.relative_to(ROOT)), "raw_file": str(raw_path.relative_to(ROOT)),
            "expected_file": str(expected_path.relative_to(ROOT)),
            "checkpoint_sha256": spec["checkpoint_sha256"], "tokenizer_sha256": spec["tokenizer_sha256"],
            "generation": {**SETTINGS, "elastic_depths": list(DEPTHS)},
        }
        dump(verify_path, record)
        dump(model_dir / "summary.json", {"model": spec, "metrics": R.score_records(read_records(model_key), len(rows)), "updated_at": now()})
        print(f"[{model_key} {index}/{len(rows)}] {row['id']} k={chosen_k} json={verdict['json_parseable']} "
              f"schema={verdict['schema_valid']} L1={verdict['semantic_l1']} attempts={len(attempts)}", flush=True)
    records = read_records(model_key)
    result = {"model": spec, "metrics": R.score_records(records, len(rows)),
              "started_at": started, "finished_at": now(),
              "pending_ids": sorted({row["id"] for row in rows} - {record["task_id"] for record in records})}
    dump(model_dir / "summary.json", result)
    del params
    gc.collect()
    return result


def finalize(rows: list[dict]) -> dict:
    audit = json.loads((R.OUT / "dataset_audit.json").read_text(encoding="utf-8"))
    expected_ids = {row["id"] for row in rows}
    runs, metrics, missing = {}, {}, {}
    for model_key, spec in MODELS.items():
        records = [record for record in read_records(model_key) if record["task_id"] in expected_ids]
        by_id = {record["task_id"]: record for record in records}
        missing[model_key] = sorted(expected_ids - set(by_id))
        metrics[model_key] = R.score_records(records, len(rows))
        compact = []
        for row in rows:
            record = by_id.get(row["id"])
            compact.append({
                "task_id": row["id"], "task_type": row["task_type"], "completed": record is not None,
                **{level: record.get(level) if record else None for level in LEVELS},
                "executed_l2": record.get("executed_l2") if record else None,
                "selected_k": record.get("selected_k") if record else None,
                "depth_trace": record.get("depth_trace") if record else None,
                "generation_cap_hit": record.get("generation_cap_hit") if record else None,
                "generated_tokens": record.get("generated_tokens") if record else None,
                "wall_s": record.get("wall_s") if record else None,
                "prompt_file": record.get("prompt_file") if record else None,
                "raw_file": record.get("raw_file") if record else None,
                "expected_file": record.get("expected_file") if record else None,
                "raw_sha256": record.get("raw_sha256") if record else None,
            })
        runs[model_key] = {"label": spec["label"], "checkpoint": spec["checkpoint"],
                           "checkpoint_sha256": spec["checkpoint_sha256"],
                           "tokenizer": spec["tokenizer"], "tokenizer_sha256": spec["tokenizer_sha256"],
                           "artifact_dir": f"reports/wow-v7-research-cascade-20261221/{model_key}",
                           "records": compact}
    complete = all(not ids for ids in missing.values()) and all(metrics[k]["n_completed"] == len(rows) for k in MODELS)
    for model_key in MODELS:
        metrics[model_key]["levels"] = metrics[model_key]["level_metrics"]
    # v6 single-pass baseline comparison (same dataset, same checkpoints).
    v6_report = json.loads((ROOT / "reports/wow-v6-fresh-eval-20261221.json").read_text(encoding="utf-8"))
    baseline_comparison = {"schema": "v6-single-pass-vs-v7-elastic-depth", "v6": v6_report["metrics"]}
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
        metrics["paired"] = paired
        baseline_comparison["paired_v7"] = paired
        baseline_comparison["note"] = "no cross-checkpoint delta: v6 used other models; v7 candidate and baseline share the same looped checkpoint"
        baseline_comparison["v6_single_pass_vs_v7_elastic"] = {
            model: {
                "v6_semantic_l1": v6_report["metrics"][model]["semantic_l1"],
                "v7_semantic_l1": metrics[model]["semantic_l1"],
                "v6_schema_valid": v6_report["metrics"][model]["schema_valid"],
                "v7_schema_valid": metrics[model]["schema_valid"],
                "v6_json_parseable": v6_report["metrics"][model]["json_parseable"],
                "v7_json_parseable": metrics[model]["json_parseable"],
            } for model in MODELS
        }
    report = {
        "schema": "offer41/research-elastic-depth-eval/v7", "status": "complete" if complete else "blocked",
        "generated_at": now(),
        "execution": {
            "fresh_inference": True, "simulated_generation": False, "device": "CUDA",
            "generator": "net.infer.generate_fast", "elastic_depths": list(DEPTHS),
            "selection": "non-gold schema + input-grounded gates + repetition/cap hygiene + compute k",
            "baseline_single_pass": "reports/wow-v6-fresh-eval-20261221.json",
            "executed_l2": "NOT_MEASURED: no real MCP supplied",
        },
        "dataset": {"path": "training/data/wow-v6-fresh-tasks-20261221.jsonl", "n": len(rows),
                    "by_type": dict(Counter(row["task_type"] for row in rows)),
                    "audit": "reports/wow-v6-fresh-eval-20261221/dataset_audit.json",
                    "source_disjoint": audit["reference_audit"], "construction": audit.get("construction")},
        "runs": runs, "metrics": metrics, "baseline_comparison": baseline_comparison,
        "sha256": {
            "dataset": R.sha256_file(DATASET), "fixtures_tree": R.tree_sha(R.OUT / "fixtures"),
            "checkpoint_candidate": MODELS["candidate"]["checkpoint_sha256"],
            "checkpoint_baseline": MODELS["baseline"]["checkpoint_sha256"],
            "tokenizer_candidate": MODELS["candidate"]["tokenizer_sha256"],
            "tokenizer_baseline": MODELS["baseline"]["tokenizer_sha256"],
            "protocol": R.sha256_file(HERE / "research_cascade.py"),
            "runner": R.sha256_file(Path(__file__)),
        },
        "blocker": None if complete else {"kind": "incomplete_fresh_generation", "missing_by_model": missing},
    }
    dump(REPORT, report)
    print(json.dumps({"status": report["status"], "metrics": metrics}, ensure_ascii=False, indent=2)[:5000])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "both"])
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    assert args.model or args.finalize
    rows = R.load_rows()
    preflight()
    if args.model:
        for model_key in (list(MODELS) if args.model == "both" else [args.model]):
            run_model(model_key, rows, overwrite=args.overwrite)
    if args.finalize:
        finalize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
