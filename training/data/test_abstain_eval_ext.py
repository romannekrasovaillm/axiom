#!/usr/bin/env python3
"""Проверки генератора/данных abstain_eval_ext (training/data/build_abstain_eval_ext.py).

Запуск без pytest:  python3 training/data/test_abstain_eval_ext.py
Совместимо с pytest: функции test_*.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_abstain_eval_ext as M  # noqa: E402


def _rows():
    p = M.D / M.OUT_NAME
    assert p.exists(), f"нет {p} (запусти python3 training/data/build_abstain_eval_ext.py)"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_dataset_format_and_gold():
    rows = _rows()
    assert len(rows) >= 12, f"нужно >= 12, есть {len(rows)}"
    assert len(rows) + 18 >= 30
    prefix = M.contract_prefix()
    ids, obs = set(), set()
    cats = set()
    for r in rows:
        assert r["id"] not in ids, f"дубль id {r['id']}"
        assert r["obs"] not in obs, f"дубль obs {r['obs']}"
        ids.add(r["id"]); obs.add(r["obs"])
        assert r["role"] == "r2_call"
        assert r["subtype"] == "abstain_ext"
        assert r["category"] in ("missing_data", "out_of_catalog", "contradictory")
        cats.add(r["category"])
        assert r["prompt"] == prefix + r["obs"], "промпт не собран из контрактного префикса + obs"
        assert "Наблюдение: " in r["prompt"]
        assert r["gold_label"] == "abstain" and r["gold"] == "abstain"
        assert r["target"] == "null"
        assert r["expect"] == {"name": None, "arguments": None}
        assert r["task"]["role"] == "r2_call"
        assert r["task"]["expect"] == {"name": None, "arguments": None}
        assert isinstance(r["justification"], str) and len(r["justification"]) >= 20
    assert cats == {"missing_data", "out_of_catalog", "contradictory"}
    assert len(rows) == len(M.PROMPTS)


def test_deterministic_rebuild():
    rows = _rows()
    rebuilt = M.build_rows()
    assert rebuilt == rows, "jsonl не совпадает с детерминированной сборкой"
    text = "".join(M.j(r) + "\n" for r in rebuilt)
    assert (M.D / M.OUT_NAME).read_text(encoding="utf-8") == text


def test_leak_guard_exact_and_near_dup_zero():
    rows = _rows()
    leak = M.check_leak(rows)
    assert leak["n_existing_prompts_scanned"] > 10000, "индекс train/eval подозрительно мал"
    assert leak["exact_prompt_matches"] == [], leak["exact_prompt_matches"]
    assert leak["exact_obs_matches"] == [], leak["exact_obs_matches"]
    assert leak["exact_normalized_prompt_matches"] == [], leak["exact_normalized_prompt_matches"]
    assert leak["max_jaccard_full_prompt"]["value"] < M.NEAR_DUP_THRESHOLD, leak["max_jaccard_full_prompt"]
    assert leak["max_jaccard_obs"]["value"] < M.NEAR_DUP_THRESHOLD, leak["max_jaccard_obs"]
    assert leak["max_jaccard_full_prompt_tokens_ge3"]["value"] < M.NEAR_DUP_THRESHOLD, leak["max_jaccard_full_prompt_tokens_ge3"]
    assert leak["max_jaccard_obs_tokens_ge3"]["value"] < M.NEAR_DUP_THRESHOLD, leak["max_jaccard_obs_tokens_ge3"]
    assert leak["violations"] == 0


def test_manifest_fields_and_sha():
    rows = _rows()
    p = M.D / M.OUT_NAME
    man = json.loads((M.D / M.MAN_NAME).read_text(encoding="utf-8"))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert man["n"] == len(rows)
    assert man["sha256"] == sha
    assert man["source"] and man["source_date"] and man["generator"]
    assert man["generator"] == "training/data/build_abstain_eval_ext.py"
    assert man["generator_sha256"] == hashlib.sha256((M.D / "build_abstain_eval_ext.py").read_bytes()).hexdigest()
    assert man["existing_abstain_n"] == 18
    assert man["combined_abstain_n"] == 18 + len(rows) >= 30
    assert man["leak_guard"]["violations"] == 0
    assert man["leak_guard"]["exact_prompt_matches"] == 0
    assert man["leak_guard"]["exact_obs_matches"] == 0
    assert man["leak_guard"]["max_jaccard_obs"]["value"] < M.NEAR_DUP_THRESHOLD
    assert man["leak_guard"]["max_jaccard_full_prompt"]["value"] < M.NEAR_DUP_THRESHOLD
    assert man["rules_baseline"]["file"] == "training/results/" + M.RULES_NAME
    assert man["by_category"] == {
        "missing_data": sum(r["category"] == "missing_data" for r in rows),
        "out_of_catalog": sum(r["category"] == "out_of_catalog" for r in rows),
        "contradictory": sum(r["category"] == "contradictory" for r in rows),
    }


def test_rules_attachment_like_for_like():
    rows = _rows()
    p = M.R / M.RULES_NAME
    assert p.exists(), f"нет {p}"
    saved = json.loads(p.read_text(encoding="utf-8"))
    sha = hashlib.sha256((M.D / M.OUT_NAME).read_bytes()).hexdigest()
    assert saved["n"] == len(rows)
    assert saved["data_sha256"] == sha
    assert saved["verifier"].startswith("evals/archspine-sim/v1/sim.py:verify")
    assert saved["config_hash"] == hashlib.sha256((M.ROOT / "training/rules_baseline.py").read_bytes()).hexdigest()
    cur = M.compute_rules(rows)
    got = {r["id"]: (r["ok"], r["raw"]) for r in saved["rows"]}
    exp = {r["id"]: (r["ok"], r["raw"]) for r in cur["rows"]}
    assert got == exp, "сохранённые ответы правил не совпадают с пересчётом"
    assert saved["ok"] == sum(1 for r in saved["rows"] if r["ok"])
    assert saved["ok"] == cur["ok"] and saved["n"] == cur["n"]
    # каждая строка имеет ответ правил
    assert set(got) == {r["id"] for r in rows}


def test_report_present_and_numbers():
    p = M.R / M.REPORT_NAME
    assert p.exists(), f"нет {p}"
    txt = p.read_text(encoding="utf-8")
    rows = _rows()
    rules = json.loads((M.R / M.RULES_NAME).read_text(encoding="utf-8"))
    assert "## Проверка отсутствия пересечения" in txt
    assert f"{len(rows)}" in txt and f"{18 + len(rows)}" in txt
    assert f"{rules['ok']}/{rules['n']}" in txt
    assert "--check-only" in txt and "test_abstain_eval_ext.py" in txt


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{'OK' if not fails else 'FAILED'} ({fails} fail)")
    raise SystemExit(1 if fails else 0)
