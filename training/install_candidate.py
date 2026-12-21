#!/usr/bin/env python3
"""Установка кандидата в training/runs/ в стандартном именовании скоринга/гейта (ADR-026).

Копирует pkl, кладёт eval-JSON (carve-out и abstain-ext) под именами
  runs/<name>-prefill-thinkeval.json
  runs/<name>-abstain-ext-prefill-thinkeval.json
и пишет runs/<name>.pkl.manifest.json (sha256 весов, токенизатора, данных; конвейер; eval_after).

Имя должно содержать сид в формате -s<число>- (hybrid_router_score извлекает сид регуляркой
`-s(\\d{3,6})(?:-|\\.|$)`), иначе сид в отчёте не определится.

  python3 training/install_candidate.py --pkl runs/deep1665-soup3-tokDS.pkl --name ax199-soup3-s1337-tokDS \
      --carveout-eval results/deep1665/eval_tune1463_s1337_soup3.f32h.json \
      --ext-eval results/deep1665/eval_ext_tune1463_s1337_soup3.f32h.json \
      --data data/sft_train_clean.jsonl data/abstain_ext_train.jsonl ... --note "конвейер ADR-026"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOK_DS = Path("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
TOK_V4 = "/home/roman/gb10-shared/datasets/axiom-pretrain-domain-48k/tokenizer-v4-48k/tokenizer.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--name", required=True, help="например ax199-soup3-s1337-tokDS (сид в имени)")
    ap.add_argument("--carveout-eval", required=True)
    ap.add_argument("--ext-eval", required=True)
    ap.add_argument("--tokenizer", default=str(TOK_DS), help="tokenizer.model (DS) или v4 json")
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--pipeline-json", default="", help="JSON-файл с описанием run (иначе минимум)")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    runs = REPO / "training/runs"
    runs.mkdir(exist_ok=True)
    pkl_src = (REPO / a.pkl) if not Path(a.pkl).is_absolute() else Path(a.pkl)
    pkl_dst = runs / f"{a.name}.pkl"
    if pkl_src.resolve() != pkl_dst.resolve():
        shutil.copyfile(pkl_src, pkl_dst)
    for suffix, src in (("-prefill-thinkeval.json", a.carveout_eval), ("-abstain-ext-prefill-thinkeval.json", a.ext_eval)):
        p = (REPO / src) if not Path(src).is_absolute() else Path(src)
        d = json.loads(p.read_text(encoding="utf-8"))
        d["pkl"] = f"training/runs/{a.name}.pkl"
        d["source_eval"] = str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
        (runs / f"{a.name}{suffix}").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    cv = json.loads((runs / f"{a.name}-prefill-thinkeval.json").read_text(encoding="utf-8"))
    ext = json.loads((runs / f"{a.name}-abstain-ext-prefill-thinkeval.json").read_text(encoding="utf-8"))
    prev = json.loads((runs / "ax199-hard1-s1337.pkl.manifest.json").read_text(encoding="utf-8"))
    run = json.loads(Path(a.pipeline_json).read_text(encoding="utf-8")) if a.pipeline_json else {"note": a.note or "см. ADR-026"}
    manifest = {
        "schema": "archspine/model-artifact-manifest/v1",
        "model_id": f"jev-ax199-arch195m-sft/{a.name}",
        "weights_sha256": sha(pkl_dst), "weight_file": pkl_dst.name, "weight_bytes": pkl_dst.stat().st_size,
        "checkpoint_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "data_mix_id": a.note or "pipeline ADR-026 (TUNE-6 → extfixR → hard1R → soup3)",
        "tokenizer_sha256": sha(Path(a.tokenizer)),
        "tokenizer_file": str(a.tokenizer),
        "config_sha256": prev["config_sha256"],
        "data_manifest_sha256": [sha(REPO / d) for d in a.data],
        "data_files": a.data,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run,
        "eval_after": {k: v for k, v in cv.items() if k != "rows"},
        "eval_ext_after": {k: v for k, v in ext.items() if k != "rows"},
        "decisions": ["ADR-022", "ADR-024", "ADR-025", "ADR-026"],
    }
    (runs / f"{a.name}.pkl.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"installed {a.name}: sha {manifest['weights_sha256'][:12]}… eval {cv.get('acc')} {cv.get('by_role')} | ext {ext.get('acc')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
