#!/usr/bin/env python3
"""Проверки генератора r4_extra_v3 (training/data/build_r4_extra_v3.py).

Запуск без pytest:  python3 training/data/test_r4_extra_v3.py
Совместимо с pytest: функции test_*.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_r4_extra_v3 as M  # noqa: E402


def _carve():
    rows = [json.loads(l) for l in (M.D / "sft_carveout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [r["prompt"] for r in rows if r.get("prompt")]
    return rows, {M.norm(p) for p in prompts}, [M.shingles(p) for p in prompts]


def test_parse_roundtrip_carveout():
    rows, _, _ = _carve()
    n_lint = 0
    for r in rows:
        p = r.get("prompt", "")
        if r.get("role") == "r4_findings" and p.startswith("Инструмент spine_lint вернул:"):
            lint, excerpt, body = M.parse_prompt(p)
            assert lint["issue_count"] == len(lint["issues"])
            for line in excerpt.splitlines():
                assert "→" in line
            for e in json.loads(r["target"]):
                assert e["quote"] in body
            n_lint += 1
    assert n_lint >= 10, f"ожидалось ≥10 carve-out lint-строк, найдено {n_lint}"


def test_generate_small_verified_and_deterministic():
    carve_rows, carve_norm, carve_sh = _carve()
    existing, _ = M.existing_prompt_index()
    rows1, _ = M.generate(12, 7, 0.5)
    rows2, _ = M.generate(12, 7, 0.5)
    assert [r["prompt"] for r in rows1] == [r["prompt"] for r in rows2], "генерация не детерминирована"
    assert [r["target"] for r in rows1] == [r["target"] for r in rows2]
    assert len({r["id"] for r in rows1}) == 12
    res = M.verify_rows(rows1, carve_norm, carve_sh, existing, 0.5)
    assert res["n_ok"] == 12 and res["max_carve_jaccard"] < 0.5

    # план стратифицирован: все kind/k из build_plan(12) присутствуют
    want = {(d, k) for d, k, _ in M.build_plan(12)}
    got = {M.row_cell(r) for r in rows1}
    assert want <= got, f"нет ячеек {want - got}"

    # dup_ad_id: формулировка carve-out и правило dup_ad_id присутствуют
    dup_msgs = []
    for r in rows1:
        if M.row_cell(r)[0] == "dup_ad_id":
            lint, _, _ = M.parse_prompt(r["prompt"])
            it = lint["issues"][0]
            assert it["rule"] == "dup_ad_id"
            dup_msgs.append(it["message"])
    assert dup_msgs and all(m.startswith("повторное определение AD-") and "(первое — строка " in m for m in dup_msgs)


def test_cell_coverage_vs_carveout():
    """Ключевые непокрытые ячейки r4_lint_analysis §3 есть в сгенерированном наборе."""
    carve_rows, _, _ = _carve()
    cells_carve = M.carveout_cells(carve_rows)
    assert ("rule", 1) in cells_carve and ("rule", 3) in cells_carve
    assert ("dup_ad_id", 3) in cells_carve and ("prevents", 4) in cells_carve
    got = set(M.build_plan(180))
    for kind, k in cells_carve:
        assert any(d == kind and kk == k for d, kk, _ in got), f"план n=180 не покрывает carve-ячейку {(kind, k)}"
    # dup_ad_id для carve k=3 должен быть не менее чем в 4 строках плана (k=2..5, 2 варианта seq)
    assert sum(1 for d, k, _ in M.build_plan(180) if d == "dup_ad_id" and k == 3) >= 4


def test_leak_guard_rejects_exact_carveout():
    carve_rows, carve_norm, carve_sh = _carve()
    existing, _ = M.existing_prompt_index()
    carve_lint = next(r for r in carve_rows if r.get("role") == "r4_findings" and r["prompt"].startswith("Инструмент spine_lint вернул:"))
    assert M.norm(carve_lint["prompt"]) in carve_norm
    # точный промпт carve-out не пройдёт внутри generate/verify_rows
    try:
        M.verify_rows([dict(carve_lint, id="x", source="aug2x-r4-v3")], carve_norm, carve_sh, existing, 0.5)
    except AssertionError as e:
        assert "утечка" in str(e)
    else:
        raise AssertionError("verify_rows не отклонил точный промпт carve-out")


def test_written_dataset_if_present():
    p = M.D / M.OUT_NAME
    if not p.exists():
        print("skip: r4_extra_v3_clean.jsonl отсутствует (запусти build_r4_extra_v3.py)")
        return
    _, carve_norm, carve_sh = _carve()
    existing, _ = M.existing_prompt_index()
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    res = M.verify_rows(rows, carve_norm, carve_sh, existing, 0.5)
    assert res["n_ok"] == len(rows)
    man = json.loads((M.D / M.MAN_NAME).read_text(encoding="utf-8"))
    import hashlib
    assert hashlib.sha256(p.read_bytes()).hexdigest() == man["sha256"], "sha256 не совпадает с манифестом"
    assert man["n_total"] == len(rows)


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
