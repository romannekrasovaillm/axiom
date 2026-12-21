#!/usr/bin/env python3
"""Аудит покрытия словаря SFT-таргетами по стадиям (скилл tokenizer-vocab-health, библиотека Ариадны).

Sparse Token Forgetting (MiniMax): токены с <5 вхождениями в таргетах SFT дрейфуют в lm_head →
модель теряет их генерацию (забывание r2_call, хрупкость lint). Скрипт собирает таргеты каждой
стадии конвейера (ADR-026) в формат библиотечного audit_token_coverage.py и запускает его:

  python3 training/vocab_coverage_audit.py --out training/results/deep1665/vocab_coverage.json

Аудит: считается только текст ответа (thought + target), токенизатор — tokenizer.model (ADR-022).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AUDIT = Path("/home/roman/experiments/agents/0710-ariadna/plugins/postrain/skills/tokenizer-vocab-health/scripts/audit_token_coverage.py")
TOK_DS = Path("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
D = REPO / "training/data"

STAGES = {
    "stage1_TUNE6": ["sft_train_clean.jsonl", "abstain_train_clean.jsonl", "r4_extra_clean.jsonl"],
    "stage2_extfix_noreplay": ["abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "abstain_ext_train.jsonl", "abstain_ext_train_v2.jsonl"],
    "stage2_extfixR_replay": ["sft_train_clean.jsonl", "abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "abstain_ext_train.jsonl", "abstain_ext_train_v2.jsonl"],
    "stage3_hard1_noreplay": ["abstain_hard_replay.jsonl"],
    "stage3_hard1R_replay": ["sft_train_clean.jsonl", "abstain_hard_replay.jsonl"],
}


def build_tokenizer_dir(tmp: Path) -> Path:
    d = tmp / "tok_ds"
    d.mkdir()
    (d / "tokenizer.json").write_bytes(TOK_DS.read_bytes())
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 8192, "add_bos_token": False,
                                                          "add_eos_token": False}), encoding="utf-8")
    return d


def stage_targets(files: list[str], out: Path) -> Path:
    n = 0
    with open(out, "w", encoding="utf-8") as w:
        for f in files:
            for line in open(D / f, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                text = ((r.get("thought") or "") + "\n" + (r.get("target") or "")).strip()
                if text:
                    w.write(json.dumps({"response": text}, ensure_ascii=False) + "\n")
                    n += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "training/results/deep1665/vocab_coverage.json"))
    ap.add_argument("--threshold", type=int, default=5)
    a = ap.parse_args()
    if not AUDIT.exists():
        print(f"нет {AUDIT}", file=sys.stderr)
        return 2
    summary = {"tokenizer": str(TOK_DS), "threshold": a.threshold, "stages": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tokdir = build_tokenizer_dir(Path(tmp))
        for stage, files in STAGES.items():
            ds = stage_targets(files, Path(tmp) / f"{stage}.jsonl")
            rep = Path(tmp) / f"{stage}_report.json"
            subprocess.run([sys.executable, str(AUDIT), "--tokenizer", str(tokdir), "--dataset", str(ds),
                            "--threshold", str(a.threshold), "--out", str(rep), "--top-missing", "40"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = json.loads(rep.read_text(encoding="utf-8"))
            summary["stages"][stage] = {
                "files": files, "n_targets": r["n_target_texts"], "total_target_tokens": r["total_target_tokens"],
                "coverage_pct": r["coverage_pct"], "starving_tokens": r["starving_tokens"],
                "never_seen_tokens": r["never_seen_tokens"], "starving_by_script": r["starving_by_script"],
                "special_tokens": [(s["token"], s["count_in_targets"]) for s in r["special_tokens"]],
                "sample_starving_decoded": r.get("sample_starving_decoded", [])[:25],
            }
            print(f"{stage:26s} targets={r['n_target_texts']:5d} tok={r['total_target_tokens']:7d} "
                  f"coverage={r['coverage_pct']:6.2f}% starving={r['starving_tokens']:5d} never={r['never_seen_tokens']:5d} "
                  f"specials={summary['stages'][stage]['special_tokens'][:6]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
