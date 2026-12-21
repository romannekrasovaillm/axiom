#!/usr/bin/env python3
"""Build and fail-closed validate the strong AXIOM examples JSONL.

No model inference: prompts/raw outputs are copied byte-for-byte from the
existing carveout/generation artifacts. Verification is the original sim.verify.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/wow-strong-examples-20261221.jsonl"
DATASET = ROOT / "training/data/sft_carveout.jsonl"
GENERATION = ROOT / "training/results/deep1665/eval_tune1463_soup3_tokDS.f32h.json"
MANIFEST = ROOT / "training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json"
COMMAND = "python3 reports/validate_wow_strong_examples_20261221.py reports/wow-strong-examples-20261221.jsonl"
SPECS = [
    (4, "route-paraphrase-mode-status", "paraphrase", "Маршрут к mode_status с path='.' в переформулированном запросе."),
    (20, "route-paraphrase-spine-lint", "paraphrase", "Маршрут к spine_lint в переформулированном запросе; JSON следует после think."),
    (24, "route-distractor-adr-registry", "distractor", "Игнорирует упоминание spine-файла и выбирает adr_registry для проекта /srv/alpha."),
    (44, "route-distractor-fitness-check", "distractor", "Выбирает быстрый статический fitness_check(no_exec=true), откладывая правки документа."),
    (102, "finding-missing-spine-rule", "fixture", "Формирует валидную finding-запись об отсутствующем Rule с проверяемой цитатой из spine-фикстуры."),
    (121, "contract-id-lists", "synthetic", "Извлекает AS-1, Q-1, ADR-777 и статус partial в валидном decision-contract JSON."),
]


def load_sources():
    carved = [json.loads(line) for line in DATASET.open(encoding="utf-8") if line.strip()]
    tasks = [row for row in carved if row["role"] != "decide_next_step"]
    generated = json.load(GENERATION.open(encoding="utf-8"))
    manifest = json.load(MANIFEST.open(encoding="utf-8"))
    assert len(tasks) == len(generated["rows"]) == 131
    return tasks, generated, manifest


def expected_for(task_row):
    if task_row["role"] in {"r2_call", "r9_contract"}:
        return json.loads(task_row["target"])
    task = task_row["task"]
    return {
        "findings": task["expect"],
        "finding_id_regex": "^F-[0-9a-f]{12}$",
        "quote_must_be_in_fixture": task["fixture"],
        "ru_comment_max_chars": 200,
        "allowed_severity": ["info", "warn", "error"],
    }


def strip_think(raw):
    matches = list(re.finditer(r"</think>", raw))
    return raw[matches[-1].end():].lstrip() if matches else raw.lstrip()


def make_record(index, example_id, subtype, utility, tasks, generated, manifest):
    task_row = tasks[index]
    gen_row = generated["rows"][index]
    assert task_row["id"] == gen_row["id"]
    return {
        "example_id": example_id,
        "category": subtype,
        "utility": utility,
        "prompt": task_row["prompt"],
        "raw_output": gen_row["raw"],
        "expected": expected_for(task_row),
        "model": {
            "id": manifest["model_id"],
            "checkpoint": generated["pkl"],
            "manifest": str(MANIFEST.relative_to(ROOT)),
        },
        "generation": {
            "source": "existing_eval_artifact_not_regenerated",
            "temperature": 0.0,
            "seed": 0,
            "max_new_tokens": 320,
            "prefill": generated.get("prefill", ""),
            "matmul_precision": generated["matmul_precision"],
        },
        "provenance": {
            "dataset": str(DATASET.relative_to(ROOT)),
            "generation_artifact": str(GENERATION.relative_to(ROOT)),
            "row_index": index,
            "task_id": task_row["id"],
            "source": task_row["source"],
            "split_note": "simulator train -> sft_carveout, исключён из SFT train; исторический fixture, не свежий независимый holdout",
        },
        "quality_context": {
            "selection": "deliberately_selected_positive_example_not_quality_average",
            "full_eval_accuracy": generated["acc"],
            "full_eval_by_role": generated["by_role"],
        },
        "machine_check": {
            "command": COMMAND,
            "validator": "evals/archspine-sim/v1/sim.py::verify + strict JSON + byte-exact source equality",
            "passed": False,
        },
    }


def evaluate(record, task_row, gen_row):
    import sim as S
    grammar = {t["name"]: t for t in json.load((ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").open())["tools"]}
    assert record["prompt"] == task_row["prompt"], "prompt was edited or source ordering changed"
    assert record["raw_output"] == gen_row["raw"], "raw output was edited or source ordering changed"
    assert record["expected"] == expected_for(task_row), "expected result differs from source task"
    assert task_row["id"] == gen_row["id"] == record["provenance"]["task_id"]
    parsed = json.loads(strip_think(record["raw_output"]))
    verified = S.verify(task_row["task"], strip_think(record["raw_output"]), grammar, None)
    exact_required = task_row["role"] in {"r2_call", "r9_contract"}
    exact_expected = parsed == record["expected"]
    passed = bool(verified["ok"]) and (exact_expected if exact_required else True)
    return {
        "command": COMMAND,
        "validator": record["machine_check"]["validator"],
        "passed": passed,
        "strict_json_after_think_strip": True,
        "prompt_matches_source": True,
        "raw_matches_generation_artifact": True,
        "expected_matches_source_task": True,
        "expected_exact_after_strip": exact_expected if exact_required else "not_applicable_r4_set_and_quote_verifier",
        "sim_verify": verified,
    }


def build():
    tasks, generated, manifest = load_sources()
    records = [make_record(*spec, tasks, generated, manifest) for spec in SPECS]
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    for record in records:
        index = record["provenance"]["row_index"]
        record["machine_check"] = evaluate(record, tasks[index], generated["rows"][index])
        assert record["machine_check"]["passed"], record["example_id"]
    REPORT.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records), encoding="utf-8")
    print(f"built {len(records)} verified examples -> {REPORT}")


def validate(path):
    tasks, generated, _ = load_sources()
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    expected_keys = {
        (example_id, tasks[index]["id"], index)
        for index, example_id, _subtype, _utility in SPECS
    }
    actual_keys = [
        (
            record["example_id"],
            record["provenance"]["task_id"],
            record["provenance"]["row_index"],
        )
        for record in records
    ]
    # Набор является доказательным артефактом: усечение, дубли и подмена
    # примеров должны отклоняться до оценки отдельных строк.
    assert len(records) == len(SPECS), (
        f"expected exactly {len(SPECS)} examples, got {len(records)}"
    )
    assert len(set(actual_keys)) == len(actual_keys), (
        "duplicate examples: (example_id, task_id, row_index) must be unique"
    )
    assert set(actual_keys) == expected_keys, (
        f"example set mismatch: missing={sorted(expected_keys - set(actual_keys))}, "
        f"unexpected={sorted(set(actual_keys) - expected_keys)}"
    )
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    for record in records:
        index = record["provenance"]["row_index"]
        actual = evaluate(record, tasks[index], generated["rows"][index])
        assert actual["passed"], (record["example_id"], actual)
        assert record["machine_check"] == actual, f"stale machine_check: {record['example_id']}"
        print(f"PASS {record['example_id']} ({record['provenance']['task_id']})")
    print(f"PASS: {len(records)} examples; strict JSON, exact sources/expectations, original sim.verify")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=REPORT)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        validate(args.path)


if __name__ == "__main__":
    main()
