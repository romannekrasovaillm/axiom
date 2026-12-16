#!/usr/bin/env python3
"""Проверка находок reports/swarm/turnkey-training-adversarial.md на снимке HEAD 60606e1.

Запуск: python3 reports/swarm/turnkey-training-check.py
Ничего не меняет; только читает файлы репозитория.
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWARM = ROOT / "reports" / "swarm"
DATA = ROOT / "training" / "data"


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"{name}: FAIL {detail}")
    print(f"OK  {name}")


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def main() -> int:
    # ---------- T1: watcher vs state ----------
    state = json.loads(text("training/results/ax199_abstain_final.json"))
    watch = text("training/watch_spark_then_sft.sh")
    check("T1 state verdict STOP", state.get("verdict") == "STOP", str(state.get("verdict")))
    check("T1 state key recipe_extra_for_final", "recipe_extra_for_final" in state and state["recipe_extra_for_final"] == [])
    check("T1 state has no extra_for_final", "extra_for_final" not in state)
    check("T1 state has no lr_schedule_for_final", "lr_schedule_for_final" not in state)
    check("T1 watcher reads extra_for_final", "d.get('extra_for_final')" in watch)
    check("T1 watcher reads lr_schedule_for_final", "d.get('lr_schedule_for_final')" in watch)
    check("T1 watcher STATE points to ax199_abstain_final.json",
          "STATE=training/results/ax199_abstain_final.json" in watch)
    check("T1 watcher FINAL step-00001658", "FINAL=\"$RUN_DIR/checkpoints/step-00001658\"" in watch)
    check("T1 watcher comment/next mentions 1570 (stale)",
          "1658→1570" in watch and "ckpt1570" in json.dumps(state, ensure_ascii=False))
    check("T1 state decided before 3/3 summary",
          state["decided_at"] < "2026-12-15T19:09:47+00:00", state["decided_at"])
    sft = text("training/ax_sft.py")
    check("T1 ax_sft default lr-schedule const", "--lr-schedule\", choices=(\"const\", \"cosine\"), default=\"const\"" in sft)
    run_s = text("training/run_abstain_seed.sh")
    check("T1 run_abstain default EXTRA only-if-unset", 'EXTRA="${EXTRA-abstain_train_clean.jsonl}"' in run_s)
    check("T1 run_abstain omits lr-schedule when LR_SCHED empty",
          '[ -n "${LR_SCHED:-}" ] && LR_ARG=(--lr-schedule "$LR_SCHED")' in run_s)

    # ---------- T1: numbers from replication summary ----------
    rep = text("training/results/replicate_t5c_summary.md")
    check("T1 summary READY 3/3", "**Статус: READY** — полных пар «рецепт ↔ контроль»: 3/3" in rep)
    check("T1 summary verdict TUNE", "**TUNE** (по средним 3 сидов против 3 парных контролей)." in rep)
    check("T1 summary only r4 guard fails", "Не пройдены гарды: r4_findings 6.0/16 = 0.375 < 8/16." in rep)
    carve_rec = (108 + 119 + 114) / 3
    carve_ctrl = (91 + 88 + 87) / 3
    check("T1 carve-out means", round(carve_rec, 1) == 113.7 and round(carve_ctrl, 1) == 88.7,
          f"{carve_rec:.2f}/{carve_ctrl:.2f}")
    check("T1 carve-out acc", round(carve_rec / 131, 3) == 0.868 and round(carve_ctrl / 131, 3) == 0.677)
    ab_rec = (15 + 18 + 17) / 3
    ab_ctrl = (12 + 2 + 6) / 3
    check("T1 abstain means", round(ab_rec, 1) == 16.7 and round(ab_ctrl, 1) == 6.7,
          f"{ab_rec:.2f}/{ab_ctrl:.2f}")
    check("T1 summary delta carve +19.1 CI", "| carve-out | ≥ 92/131 | 113.7/131 = 0.868 | 88.7/131 = 0.677 | +19.1 [+13.5; +24.9] | да |" in rep)
    check("T1 unique prompt delta no-prefill CI crosses 0",
          "| no-prefill (eval_after) | 90 | 77.3/90 = 0.859 | 71.7/90 = 0.796 | +6.3 [-1.1; +13.7] |" in rep)

    # ---------- T2: data reproducibility ----------
    for name in ("abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "r4_extra_clean_v1.jsonl"):
        check(f"T2 absent in worktree: {name}", not (DATA / name).exists())
    check("T2 training/.gitignore ignores data/*.jsonl", "data/*.jsonl" in text("training/.gitignore"))
    man_ab = json.loads(text("training/data/manifest_abstain.json"))
    man_r4 = json.loads(text("training/data/manifest_r4_extra.json"))
    man_clean = json.loads(text("training/data/manifest_clean.json"))
    check("T2 manifest_abstain n_total 604 n_per_cat 40", man_ab["n_total"] == 604 and man_ab["n_per_cat"] == 40)
    build_ab = text("training/build_abstain.py")
    m = re.search(r"--n-per-cat\",\s*type=int,\s*default=(\d+)", build_ab)
    check("T2 build_abstain default n-per-cat 70", bool(m) and int(m.group(1)) == 70)
    default_rows = 24 + 7 * 70 + 4 * 75
    check("T2 default abstain build would be 814 != 604", default_rows == 814 and default_rows != man_ab["n_total"])
    build_r4 = text("training/build_r4_extra.py")
    m1 = re.search(r"--n-lint-rich\",\s*type=int,\s*default=(\d+)", build_r4)
    m2 = re.search(r"--n-lint\",\s*type=int,\s*default=(\d+)", build_r4)
    m3 = re.search(r"--n-registry\",\s*type=int,\s*default=(\d+)", build_r4)
    check("T2 build_r4 defaults differ from manifest flags",
          bool(m1 and m2 and m3) and int(m2.group(1)) == 120 and man_r4["by_kind"]["lint"] == 11,
          f"lint default={m2.group(1) if m2 else '?'} manifest={man_r4['by_kind']['lint']}")
    check("T2 build_r4 writes r4_extra.jsonl not clean",
          '(D / "r4_extra.jsonl").write_text' in build_r4 and "r4_extra_clean.jsonl" not in build_r4)
    check("T2 clean_split consumes r4_extra.jsonl -> r4_extra_clean.jsonl",
          'load("r4_extra.jsonl")' in text("training/clean_split.py") and '("r4_extra_clean.jsonl", A5)' in text("training/clean_split.py"))
    check("T2 raw vs clean sha differ (4b01852d vs fa372065)",
          man_r4["sha256"].startswith("4b01852d") and
          man_clean["files"]["r4_extra_clean.jsonl"]["sha256"].startswith("fa372065"))
    check("T2 clean manifest has extras", man_clean["files"]["abstain_train_clean.jsonl"]["n"] == 604 and
          man_clean["files"]["r4_extra_clean.jsonl"]["n"] == 431)
    read_rows_body = sft[sft.index("def read_rows"):sft.index("def answer_text")]
    check("T2 read_rows does not check sha256/manifest",
          "sha256" not in read_rows_body and "manifest" not in read_rows_body)
    adr = text("docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md")
    check("T2 ADR references chain_after_repl.sh but file absent",
          "chain_after_repl.sh" in adr and not (ROOT / "training/chain_after_repl.sh").exists())
    check("T2 ADR documents v1/v2 overwrite incident (3872 vs 3572)",
          "3872" in adr and "3572" in adr and "r4_extra_clean_v1.jsonl" in adr)

    # ---------- T3: delivery / serving ----------
    serve = text("training/serve.py")
    check("T3 serve.py is PyTorch 32M .pt", "import torch" in serve and "SFT.load_base()" in serve and
          'f"{a.run}.pt"' in serve and "jev-slm-32m-sft" in serve)
    for word in ("pkl", "arch195", "ax199", "prefill"):
        check(f"T3 serve.py lacks {word}", word not in serve)
    hits = []
    for base in ("packages", "integrations", "deploy", "scripts"):
        p = ROOT / base
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if f.is_file() and f.suffix in {".py", ".sh", ".md", ".json", ".yaml", ".yml"}:
                try:
                    t = f.read_text(encoding="utf-8")
                except Exception:
                    continue
                if any(w in t for w in ("ax199", "arch195", "ax_sft")):
                    hits.append(str(f.relative_to(ROOT)))
    check("T3 no ax199/arch195/ax_sft refs in delivery dirs", not hits, str(hits[:5]))
    check("T3 slm.api.openai_compat module absent",
          "slm.api.openai_compat" in text("integrations/gigacode/README.md") and
          not (ROOT / "packages/slm/src/slm/api").exists())
    art = text("packages/mcp-server/src/mcp_server/backends/artifact.py")
    check("T3 artifact backend requires manifest fields",
          "REQUIRED_MANIFEST_FIELDS" in art and "weights_sha256" in art and "tokenizer_sha256" in art)
    check("T3 artifact backend always ModelUnavailable (no adapter)",
          "адаптер артефакта для" in art and "не подключён" in art)
    check("T3 ax_sft saves pickle without manifest/sha fields",
          "pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)" in sft and
          "weights_sha256" not in sft and "tokenizer_sha256" not in sft and "manifest.json" not in sft)
    stack = text("docs/spec/stack-tradeoffs.md")
    check("T3 stack-tradeoffs: PyTorch delivery / JAX research / JAX serving violates AD-17",
          "PyTorch — контур поставки" in stack and "JAX — исследовательский трек" in stack and
          "нарушает AD-17" in stack and "Никаких рантайм-артефактов между стеками" in stack)
    cm = text("docs/spec/component-model.md")
    check("T3 component-model: MoE out of v1, GQA+SwiGLU, manifest required",
          "**Вне области v1:**" in cm and "MoE" in cm and
          "decoder-only, pre-RMSNorm + RoPE + GQA + SwiGLU" in cm and
          "Артефакт без манифеста не существует" in cm)
    slm_model = text("packages/slm/src/slm/model.py")
    check("T3 slm delivery model has no KDA/MLA/MoE",
          all(w not in slm_model for w in ("KDA", "MLA", "MoE", "LatentMoE")) and "SwiGLU" in slm_model)
    check("T3 ax_sft depends on external Axiom arch195m config/tokenizer",
          'AXIOM = Path("/home/roman/axiom")' in sft and "config-arch195m.json" in sft and
          'TOKENIZER = "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json"' in sft)
    check("T3 canonical eval uses prefill",
          "PARG=(--prefill $'<think>\\n\\n</think>\\n')" in text("training/eval_abstain_seed.sh"))

    # ---------- T4: bench & carve-out ----------
    bench = json.loads(text("docs/plans/archspine_bench.json"))
    check("T4 bench n=67 and 7 families", bench["meta"]["n"] == 67 and bench["meta"]["by_family"] ==
          {"A": 5, "B": 12, "C": 12, "D": 8, "E": 10, "F": 10, "G": 10})
    fam = collections.Counter(t["family"] for t in bench["tasks"])
    chk = collections.Counter(t["checker"]["type"] for t in bench["tasks"])
    check("T4 bench families/checkers counts", len(fam) == 7 and len(chk) == 6 and sum(chk.values()) == 67)
    refs = subprocess.run(
        ["grep", "-rl", "archspine_bench", "--include=*.py", "--include=*.sh",
         "training", "evals", "packages", "scripts", "docs"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.split()
    refs = sorted(x.lstrip("./") for x in refs)
    expected_refs = [
        "docs/plans/build_archspine_bench.py",
        "docs/plans/build_masked_j.py",
        "docs/plans/j_volume_analysis.py",
    ]
    check("T4 no bench runner (only generator/analysis references)", refs == expected_refs, str(refs))
    check("T4 OWN-MODEL-PLAN has M1-M3 thresholds",
          "M1. Роутинг" in text("docs/plans/OWN-MODEL-PLAN-20261214.md") and
          "M2. Извлечение с RAG" in text("docs/plans/OWN-MODEL-PLAN-20261214.md") and
          "M3. Суждения" in text("docs/plans/OWN-MODEL-PLAN-20261214.md"))
    rows = [json.loads(l) for l in text("training/data/sft_carveout.jsonl").splitlines() if l.strip()]
    ev = [r for r in rows if r["role"] != "decide_next_step"]
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    check("T4 carve-out 146 total / 131 eval / 100-16-15",
          len(rows) == 146 and len(ev) == 131 and
          collections.Counter(r["role"] for r in ev) == {"r2_call": 100, "r4_findings": 16, "r9_contract": 15})
    check("T4 carve-out unique ids 119 / prompts 90",
          len({r["id"] for r in ev}) == 119 and len({norm(r["prompt"]) for r in ev}) == 90)
    lint = [r for r in ev if r["role"] == "r4_findings" and "spine_lint" in r.get("prompt", "")]
    check("T4 carve-out lint rows 10 / unique 6", len(lint) == 10 and len({norm(r["prompt"]) for r in lint}) == 6)

    # ---------- T5: TUNE-6 residual gaps ----------
    dup_carve = sum(json.dumps(r, ensure_ascii=False).count("dup_ad_id") for r in ev)
    check("T5 carve-out has 2 dup_ad_id tasks", dup_carve == 2, str(dup_carve))
    check("T5 generators lack dup_ad_id (only duplicate_id)",
          "dup_ad_id" not in build_r4 and "dup_ad_id" not in text("training/augment2.py") and
          "duplicate_id" in build_r4 and "duplicate_id" in text("training/augment2.py"))
    check("T5 r4_lint_rich task fixture=None", '"fixture": None' in build_r4)
    r4a = text("training/results/r4_lint_analysis.md")
    check("T5 r4_lint_analysis: prefill 0/10 vs no-prefill 4/10",
          "prefill убивает lint полностью" in r4a and "0/10" in r4a and "4/10" in r4a)
    check("T5 post_repl TUNE-6 uses r4_extra_clean.jsonl",
          'EXTRA="abstain_train_clean.jsonl,r4_extra_clean.jsonl"' in text("training/post_repl.sh") and
          "ax199-abstain-s1337-t6" in text("training/post_repl.sh"))

    print("\nOK: все утверждения turnkey-training-adversarial.md подтверждены на снимке HEAD 60606e1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
