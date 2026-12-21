#!/usr/bin/env python3
"""Fresh greedy CPU evaluation for offer-40 using the real AXIOM generator.

Examples (from repository root, CPU Python):
  python reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --validate-dataset
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cpu python \
    reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --model candidate
  AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cpu python \
    reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --model baseline
  python reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --finalize

Raw decoded generations are never replaced by expected strings. Verification is
performed by evals/archspine-sim/v1/sim.py itself, not a reimplementation.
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
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/wow-v5-fresh-eval-20261221"
DATASET = ROOT / "training/data/wow-v5-fresh-tasks-20261221.jsonl"
REPORT = OUT / "fresh_eval_report.json"
AXIOM = Path(os.environ.get("AXIOM_DIR", "/home/roman/axiom-r5"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
sys.path.insert(0, str(AXIOM))

import build_sim as B
import sim as ORIGINAL_SIM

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
SETTINGS = {"max_new_tokens": 320, "temperature": 0.0, "seed": 0, "top_p": 1.0,
            "prefill_ids": [], "matmul_precision": "highest", "jax_platform": "cpu",
            "chunk_size": 256, "compile_cache_dir": "reports/wow-v5-fresh-eval-20261221/jax_cache"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def safe_id(task_id: str) -> str:
    return task_id.replace("/", "__")


def load_rows() -> list[dict]:
    rows = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) >= 24 and len({r["id"] for r in rows}) == len(rows)
    counts = Counter(r["task_type"] for r in rows)
    assert all(counts[k] >= 8 for k in ("route", "findings", "contracts")), counts
    assert all(r["id"].startswith("offer40/") for r in rows)
    assert all(r["task"]["fixture"].startswith("offer40-v5-fresh/") for r in rows)
    return rows


def grammar() -> dict:
    path = ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
    return {t["name"]: t for t in json.loads(path.read_text())["tools"]}


def gold_preflight(rows: list[dict]) -> dict:
    """Validate all gold targets without loading checkpoints or generating."""
    B.SANDBOX = OUT / "fixtures"
    assert B.SANDBOX.is_dir(), f"missing fixtures: {B.SANDBOX}; run build_fresh_tasks.py"
    g = grammar()
    results = []
    for row in rows:
        verdict = ORIGINAL_SIM.verify(row["task"], row["target"], g, None)
        results.append({"id": row["id"], "ok": bool(verdict["ok"])})
    assert all(x["ok"] for x in results), results
    return {"original_sim_verify_gold": {"passed": len(results), "n": len(results), "rows": results}}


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
            # Store the digest measured from the actual artifact used in this run.
            model[key + "_sha256"] = actual
    return result


def strict_json(raw: str, role: str) -> tuple[bool, str, object]:
    # Same think-stripping rule as ax_eval, but no permissive substring extraction.
    import ax_eval as E
    cleaned = E.strip_think(raw).strip()
    try:
        value = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}", None
    valid_type = ((role == "r2_call" and (value is None or isinstance(value, dict))) or
                  (role == "r4_findings" and isinstance(value, list)) or
                  (role == "r9_contract" and isinstance(value, dict)))
    return bool(valid_type), "ok" if valid_type else "unexpected top-level JSON type", value


def score_records(records: list[dict], expected_n: int) -> dict:
    n = len(records)
    by_type = {}
    for task_type in ("route", "findings", "contracts"):
        subset = [r for r in records if r["task_type"] == task_type]
        by_type[task_type] = {
            "n": len(subset),
            "strict_json": sum(r["strict_json"] for r in subset),
            "strict_json_rate": sum(r["strict_json"] for r in subset) / len(subset) if subset else None,
            "original_sim_verify": sum(r["original_sim_verify"] for r in subset),
            "original_sim_verify_rate": sum(r["original_sim_verify"] for r in subset) / len(subset) if subset else None,
        }
    return {
        "n_completed": n, "n_expected": expected_n,
        "strict_json": sum(r["strict_json"] for r in records),
        "strict_json_rate": sum(r["strict_json"] for r in records) / n if n else None,
        "original_sim_verify": sum(r["original_sim_verify"] for r in records),
        "original_sim_verify_rate": sum(r["original_sim_verify"] for r in records) / n if n else None,
        "generated_tokens": sum(r["generated_tokens"] for r in records),
        "wall_s": round(sum(r["wall_s"] for r in records), 6),
        "by_type": by_type,
    }


def read_records(model_key: str) -> list[dict]:
    records = []
    for path in sorted((OUT / model_key).glob("*.verify.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def run_model(model_key: str, rows: list[dict,], overwrite: bool = False) -> dict:
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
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
        "jax_devices": [str(x) for x in jax.devices()],
        "axiom_dir": str(AXIOM), "infer_file": str(Path(infer.__file__).resolve()),
        "config_file": str(AXIOM / "net/config-arch195m.json"),
        "config_vocab_size": cfg.vocab_size, "tokenizer_vocab_size": tokenizer_vocab_size,
        "settings": SETTINGS,
    }
    dump(OUT / model_key / "environment.json", env)
    import pickle
    t0 = time.perf_counter()
    with checkpoint.open("rb") as f:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))
    load_s = time.perf_counter() - t0
    (OUT / model_key / "environment.json").write_text(
        json.dumps({**env, "checkpoint_load_and_adapt_s": round(load_s, 6)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    B.SANDBOX = OUT / "fixtures"
    g = grammar()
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
        pids = tok.encode("<|user|>") + tok.encode(row["prompt"]) + [A.EOS] + tok.encode("<|assistant|>")
        dump(model_dir / f"{stem}.prompt_tokens.json", pids)
        t0 = time.perf_counter()
        gen = infer.generate_fast(params, cfg, [A.BOS] + pids,
                                  max_new_tokens=SETTINGS["max_new_tokens"],
                                  temperature=SETTINGS["temperature"], seed=SETTINGS["seed"],
                                  top_p=SETTINGS["top_p"], chunk_size=A.CE_CHUNK,
                                  compile_cache_dir=str(OUT / "jax_cache"))
        wall_s = time.perf_counter() - t0
        # This is the actual decoded generator output, in full, with no gold substitution.
        raw = tok.decode(gen)
        raw_path.write_text(raw, encoding="utf-8")
        strict, strict_detail, _ = strict_json(raw, row["role"])
        try:
            verdict = ORIGINAL_SIM.verify(row["task"], raw, g, None)
            verify_ok = bool(verdict["ok"])
            verify_checks = verdict["checks"]
            verify_error = None
        except Exception as exc:
            verify_ok, verify_checks, verify_error = False, [], f"{type(exc).__name__}: {exc}"
        record = {
            "task_id": row["id"], "task_type": row["task_type"], "role": row["role"],
            "model_key": model_key, "model_label": spec["label"],
            "started_at": task_started, "finished_at": now(),
            "strict_json": strict, "strict_json_detail": strict_detail,
            "original_sim_verify": verify_ok, "original_sim_verify_checks": verify_checks,
            "original_sim_verify_error": verify_error,
            "prompt_tokens": len(pids), "generated_tokens": len(gen), "wall_s": round(wall_s, 6),
            "prompt_sha256": sha256_file(prompt_path), "raw_sha256": sha256_file(raw_path),
            "expected_sha256": sha256_file(expected_path),
            "prompt_file": str(prompt_path.relative_to(ROOT)), "raw_file": str(raw_path.relative_to(ROOT)),
            "expected_file": str(expected_path.relative_to(ROOT)),
            "checkpoint_sha256": spec["checkpoint_sha256"], "tokenizer_sha256": spec["tokenizer_sha256"],
            "generation": SETTINGS,
        }
        dump(verify_path, record)
        summary = score_records(read_records(model_key), len(load_rows()))
        dump(model_dir / "summary.json", {"model": spec, "metrics": summary, "updated_at": now()})
        print(f"[{model_key} {index}/{len(rows)}] {row['id']} json={strict} verify={verify_ok} "
              f"tokens={len(gen)} wall={wall_s:.2f}s", flush=True)
    finished = now()
    records = read_records(model_key)
    summary = score_records(records, len(load_rows()))
    result = {"model": spec, "metrics": summary, "started_at": started, "finished_at": finished,
              "checkpoint_load_and_adapt_s": round(load_s, 6),
              "pending_ids": sorted({r["id"] for r in load_rows()} - {r["task_id"] for r in records})}
    dump(OUT / model_key / "summary.json", result)
    del params
    gc.collect()
    return result


def finalize(rows: list[dict]) -> dict:
    audit = json.loads((OUT / "dataset_audit.json").read_text(encoding="utf-8"))
    expected_ids = {r["id"] for r in rows}
    runs, metrics = {}, {}
    missing = {}
    for model_key, spec in MODELS.items():
        records = [r for r in read_records(model_key) if r["task_id"] in expected_ids]
        by_id = {r["task_id"]: r for r in records}
        absent = sorted(expected_ids - set(by_id))
        missing[model_key] = absent
        metrics[model_key] = score_records(records, len(rows))
        compact_records = []
        for row in rows:
            rec = by_id.get(row["id"])
            compact_records.append({
                "task_id": row["id"], "task_type": row["task_type"],
                "completed": rec is not None,
                "strict_json": rec.get("strict_json") if rec else None,
                "original_sim_verify": rec.get("original_sim_verify") if rec else None,
                "generated_tokens": rec.get("generated_tokens") if rec else None,
                "wall_s": rec.get("wall_s") if rec else None,
                "prompt_file": rec.get("prompt_file") if rec else None,
                "raw_file": rec.get("raw_file") if rec else None,
                "expected_file": rec.get("expected_file") if rec else None,
                "raw_sha256": rec.get("raw_sha256") if rec else None,
            })
        runs[model_key] = {
            "label": spec["label"], "checkpoint": spec["checkpoint"],
            "checkpoint_sha256": spec["checkpoint_sha256"],
            "tokenizer": spec["tokenizer"], "tokenizer_format": spec["tokenizer_format"],
            "tokenizer_sha256": spec["tokenizer_sha256"],
            "artifact_dir": f"reports/wow-v5-fresh-eval-20261221/{model_key}",
            "records": compact_records,
        }
    complete = all(not x for x in missing.values()) and all(
        metrics[k]["n_completed"] == len(rows) for k in MODELS)
    paired = None
    if complete:
        c = {r["task_id"]: r for r in read_records("candidate")}
        b = {r["task_id"]: r for r in read_records("baseline")}
        paired = {
            "n": len(rows),
            "both_pass": sum(c[i]["original_sim_verify"] and b[i]["original_sim_verify"] for i in expected_ids),
            "candidate_only_pass": sum(c[i]["original_sim_verify"] and not b[i]["original_sim_verify"] for i in expected_ids),
            "baseline_only_pass": sum(b[i]["original_sim_verify"] and not c[i]["original_sim_verify"] for i in expected_ids),
            "both_fail": sum(not c[i]["original_sim_verify"] and not b[i]["original_sim_verify"] for i in expected_ids),
            "candidate_minus_baseline_verify_rate": metrics["candidate"]["original_sim_verify_rate"] - metrics["baseline"]["original_sim_verify_rate"],
            "candidate_minus_baseline_strict_json_rate": metrics["candidate"]["strict_json_rate"] - metrics["baseline"]["strict_json_rate"],
        }
        metrics["paired"] = paired
    gold = gold_preflight(rows)["original_sim_verify_gold"]
    hashes = {
        "dataset": sha256_file(DATASET),
        "fixtures_tree": tree_sha(OUT / "fixtures"),
        "checkpoint_candidate": MODELS["candidate"]["checkpoint_sha256"],
        "checkpoint_baseline": MODELS["baseline"]["checkpoint_sha256"],
        "tokenizer_candidate": MODELS["candidate"]["tokenizer_sha256"],
        "tokenizer_baseline": MODELS["baseline"]["tokenizer_sha256"],
        "axiom_config_arch195m": sha256_file(AXIOM / "net/config-arch195m.json"),
        "original_sim_verify": sha256_file(ROOT / "evals/archspine-sim/v1/sim.py"),
        "generation_infer": sha256_file(AXIOM / "net/infer.py"),
        "reference_ax_eval": sha256_file(ROOT / "training/ax_eval.py"),
        "runner": sha256_file(Path(__file__)),
        "dataset_builder": sha256_file(OUT / "build_fresh_tasks.py"),
    }
    assert hashes["dataset"] == audit["dataset_sha256"]
    assert hashes["fixtures_tree"] == audit["fixtures_sha256"]
    title = "offer-40 fresh CPU eval: candidate vs ax199 baseline (24 new tasks)"
    if complete:
        summary_text = (
            f"FRESH greedy CPU, 24 original source-disjoint tasks (8 route/8 findings/8 contracts), "
            f"candidate={MODELS['candidate']['label']}, baseline={MODELS['baseline']['label']}. "
            f"original sim.verify candidate {metrics['candidate']['original_sim_verify']}/24 "
            f"({metrics['candidate']['original_sim_verify_rate']:.1%}), baseline "
            f"{metrics['baseline']['original_sim_verify']}/24 ({metrics['baseline']['original_sim_verify_rate']:.1%}); "
            f"strict JSON candidate {metrics['candidate']['strict_json']}/24, baseline "
            f"{metrics['baseline']['strict_json']}/24. Paired: both={paired['both_pass']}, "
            f"candidate-only={paired['candidate_only_pass']}, baseline-only={paired['baseline_only_pass']}, "
            f"both-fail={paired['both_fail']}. Prompts, full raw outputs, expected, per-task verdicts and SHA-256 are saved.")
        blocker = None
    else:
        summary_text = f"offer-40 fresh evaluation incomplete; missing generations: {missing}."
        blocker = {"kind": "incomplete_fresh_generation", "missing_by_model": missing,
                   "message": "No expected output was substituted for a generation. Rerun run_fresh_eval.py for missing models."}
    report = {
        "schema": "offer40/fresh-greedy-eval/v1",
        "offer": "offer-40",
        "board_claim": {"from": "dataset-v5", "task": "wow-v5-dataset",
                        "status": "rejected_unregistered_profile", "offer_id": "offer-40", "claim_id": None},
        "status": "complete" if complete else "blocked",
        "generated_at": now(),
        "execution": {
            "fresh_inference": True, "simulated_generation": False, "device": "CPU",
            "generator": "net.infer.generate_fast", "decode": "greedy temperature=0.0, seed=0, top_p=1.0",
            "settings": SETTINGS, "checkpoint_loaded_once_per_model": True,
            "raw_output_policy": "full tokenizer decode of generated token ids; no truncation and no gold substitution",
            "original_verifier": "evals/archspine-sim/v1/sim.py::verify",
        },
        "assumptions": [
            "route maps to r2_call, findings to r4_findings, contracts to r9_contract (parent mapping).",
            "baseline ax199 uses tokenizer-v4-48k as established by its manifest and paired-eval preflight; candidate uses DS SentencePiece tokenizer.",
            "Empty prefill and at most 320 generated tokens; no constrained decoding or tool/schema forcing.",
            "Small paired sample (n=24): rates are descriptive, not statistical evidence of generalization.",
        ],
        "dataset": {
            "path": "training/data/wow-v5-fresh-tasks-20261221.jsonl", "n": len(rows),
            "by_type": dict(Counter(r["task_type"] for r in rows)),
            "ids": [r["id"] for r in rows],
            "audit": "reports/wow-v5-fresh-eval-20261221/dataset_audit.json",
            "source_disjoint": audit["reference_audit"],
            "construction": audit["construction"],
            "original_sim_verify_gold": gold,
        },
        "runs": runs,
        "metrics": metrics,
        "metric_definitions": {
            "strict_json": "json.loads consumes the entire think-stripped decoded response and its top-level type matches the role; no substring extraction.",
            "original_sim_verify": "boolean ok returned by the unmodified original sim.verify; its own parse_json_pred may be permissive, so this is reported separately.",
            "per_type_rate": "passes/completed in that type; null when denominator is zero.",
        },
        "sha256": hashes,
        "blocker": blocker,
        "board_finding": {"title": title, "summary": summary_text,
                          "evidence": ["reports/wow-v5-fresh-eval-20261221/fresh_eval_report.json",
                                       "reports/wow-v5-fresh-eval-20261221/dataset_audit.json",
                                       "training/data/wow-v5-fresh-tasks-20261221.jsonl"]},
        "board_publication": {"status": "pending"},
        "reproduce": [
            "/home/roman/venv-axiom-0112cpu-py312/bin/python reports/wow-v5-fresh-eval-20261221/build_fresh_tasks.py",
            "AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cpu /home/roman/venv-axiom-0112cpu-py312/bin/python reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --model candidate",
            "AXIOM_DIR=/home/roman/axiom-r5 JAX_PLATFORMS=cpu /home/roman/venv-axiom-0112cpu-py312/bin/python reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --model baseline",
            "/home/roman/venv-axiom-0112cpu-py312/bin/python reports/wow-v5-fresh-eval-20261221/run_fresh_eval.py --finalize",
        ],
    }
    dump(REPORT, report)
    print(json.dumps({"status": report["status"], "metrics": metrics, "missing": missing}, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["candidate", "baseline", "all"])
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--validate-dataset", action="store_true", help="verify gold only; no model files or inference")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", action="append", default=[], help="exact task id; repeatable")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    all_rows = load_rows()
    if args.validate_dataset:
        if args.model or args.finalize or args.only or args.limit:
            parser.error("--validate-dataset cannot be combined with generation/finalize selectors")
        result = gold_preflight(all_rows)
        result.update({"n": len(all_rows), "by_type": dict(Counter(r["task_type"] for r in all_rows)),
                       "candidate": MODELS["candidate"]["checkpoint"],
                       "baseline": MODELS["baseline"]["checkpoint"], "inference_performed": False})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    preflight(all_rows)
    if args.finalize:
        finalize(all_rows)
        return
    if not args.model:
        parser.error("choose --model candidate|baseline|all, --finalize or --validate-dataset")
    rows = [r for r in all_rows if not args.only or r["id"] in args.only]
    if args.only:
        assert len(rows) == len(set(args.only)), "an --only id was not found or repeated"
    if args.limit:
        rows = rows[:args.limit]
    assert rows, "no tasks selected"
    for model_key in (("candidate", "baseline") if args.model == "all" else (args.model,)):
        run_model(model_key, rows, args.overwrite)
    if not args.only and not args.limit:
        finalize(all_rows)


if __name__ == "__main__":
    main()
