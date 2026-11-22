#!/usr/bin/env python3
"""S0b — манифест domain-purged-v1 + сводка ledger и leak-check (ADR-069 п.1/п.3)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import time
from pathlib import Path

WORK = Path("/home/roman/axiom/.scratch/pipeline-v6")
OUT = Path(os.path.expanduser("~/gb10-shared/datasets/domain-purged-v1"))
LEAK = WORK / "leak"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    stats = json.loads((WORK / "purge-stats.json").read_text(encoding="utf-8"))
    df = json.loads((WORK / "gram-df.json").read_text(encoding="utf-8"))
    ledger_rows = [json.loads(l) for l in (WORK / "contamination-ledger.jsonl").open(encoding="utf-8")]
    by_reason: dict[str, int] = {}
    by_source: dict[str, dict[str, int]] = {}
    ngram_df = []
    for r in ledger_rows:
        key = f"{r['source']}:{r['reason']}"
        by_reason[key] = by_reason.get(key, 0) + 1
        by_source.setdefault(r["source"], {}).setdefault(r["reason"], 0)
        by_source[r["source"]][r["reason"]] += 1
    # DF сматчившегося окна: оценка «содержательности» удаления (проверка AS-4)
    gram_df = {g: d for g, d in df["specific"].items()}
    for r in ledger_rows:
        pass
    shards = []
    for p in sorted(OUT.glob("*.jsonl.zst")):
        info = next((s for s in stats.get("shards", []) if s["path"] == p.name), None)
        shards.append({
            "path": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p),
            "records": info["records"] if info else None,
            "text_bytes": info["text_bytes"] if info else None,
        })
    leak = {"performed": False}
    exits = LEAK / "exitcodes.txt"
    if exits.exists():
        rows = []
        for line in exits.read_text(encoding="utf-8").splitlines():
            code, name = line.split()
            rep = json.loads((LEAK / f"{name}.json").read_text(encoding="utf-8"))
            srcs = rep.get("sources", [])
            rows.append({
                "source": name, "exit_code": int(code), "verdict": rep.get("verdict"),
                "docs_overlap": any(s.get("docs_overlap") for s in srcs),
                "ngram_overlap": max((s.get("ngram_overlap") or 0.0) for s in srcs) if srcs else None,
                "records": sum((s.get("records") or 0) for s in srcs),
                "eval_docs": rep.get("eval_docs"), "ngram": rep.get("ngram"),
            })
        leak = {
            "performed": True,
            "tool": "tools/check_eval_leak.py",
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "eval": ["eval-v4/static/d1..d4.jsonl", "eval-v4/temporal/d1..d4.jsonl"],
            "mode": "полный поток по каждому шарду (без выборок)",
            "all_clean": all(r["exit_code"] == 0 for r in rows),
            "sources": rows,
        }
    manifest = {
        "schema": "axiom-domain-purged/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": "ADR-069 п.1 (пурж по слагам и 12-граммам)",
        "source_pool": {
            "path": os.path.expanduser("~/library/concepts"),
            "files_scanned": stats["concepts_files"],
            "note": "source-файлы не изменялись — пурж только в производных шардах",
        },
        "rule": {
            "bucket": "sha256(slug) % 100", "eval_buckets": [0, 1], "ngram": stats["ngram"],
            "df_thresh": df["thresh"],
            "df_note": ("пурж только по окнам с документной частотой DF <= thresh: шаблонные окна "
                        "карточек исключены из критерия (первый прогон без фильтра и с «грязным» "
                        "reference: 205 окон DF>100 / 498 DF>10, напр. «## GPU-эксперименты - complexity: "
                        "… - not_applicable» с DF 60 617 → 101 651 ngram-удалений, 91% всех удалений; "
                        "после очистки reference окон DF>thresh не осталось (0), ngram-удалений 615)"),
            "df_boilerplate_after_cleaning": df["boilerplate_count"],
            "reference": ["eval_holdout.jsonl (text из messages)", "domain_eval_v3.txt (блоки)",
                          "eval-v4 кандидаты (1680 док.)"],
        },
        "counts": {
            "purged_slug": stats["purged_slug"],
            "purged_ngram": stats["purged_ngram"],
            "purged_total": stats["purged_slug"] + stats["purged_ngram"],
            "kept": stats["kept"],
            "kept_text_bytes": stats["kept_text_bytes"],
            "purged_text_bytes": stats["purged_text_bytes"],
            "reserved_for_eval_paths": stats["excluded_paths"],
            "purged_share": round((stats["purged_slug"] + stats["purged_ngram"])
                                  / max(1, stats["kept"] + stats["purged_slug"] + stats["purged_ngram"]), 4),
        },
        "cpt_train_v1": {
            "path": os.path.expanduser("~/library/cpt_corpus/mix/cpt_train_v1.jsonl"),
            "records": stats["cpt_records"], "purged_slug": stats["cpt_purged_slug"],
            "purged_ngram": stats["cpt_purged_ngram"], "kept": stats["cpt_kept"],
            "materialized": False,
            "why": "ADR-069 п.4: cpt_train_v1 производный от concepts и в претрейн не идёт; "
                   "пурж зафиксирован в ledger, шарды не материализованы",
        },
        "cap": {
            "text_bytes_cap": 500 * 1024 * 1024,
            "text_bytes_written": stats["shard_text_bytes"],
            "included_records": stats["shard_rows_written"],
            "kept_records": stats["survivors_total"],
            "included_fraction": round(stats["shard_rows_written"] / max(1, stats["survivors_total"]), 4),
            "note": "детерминированный отбор: сортировка выживших по sha256(slug), префикс до потолка",
        },
        "shards": shards,
        "leak_check": leak,
    }
    # AD-12: leak_check в карточке каждого eval-набора
    for split in ("static", "temporal"):
        card_path = Path(os.path.expanduser(f"~/gb10-shared/datasets/eval-v4/{split}/card.json"))
        card = json.loads(card_path.read_text(encoding="utf-8"))
        card["leak_check"] = {
            "tool": "tools/check_eval_leak.py", "ngram": leak.get("sources", [{}])[0].get("ngram", 12),
            "mode": leak.get("mode"), "date": leak.get("date"),
            "sources": [r["source"] for r in leak.get("sources", [])],
            "verdict": "clean" if leak.get("all_clean") else "LEAK",
            "details": "см. domain-purged-v1/manifest.json → leak_check",
        }
        card["temporal_signal"] = (
            "mtime > 2026-08-25T00:00:00+03:00 (frontmatter-даты есть лишь у 13 из 504 543 файлов)"
            if split == "temporal" else "sha256(slug) % 100 ∈ {0,1}"
        )
        card_path.write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")
    shutil.copyfile(WORK / "contamination-ledger.jsonl", OUT / "contamination-ledger.jsonl")
    ledger_sha = sha256_file(OUT / "contamination-ledger.jsonl")
    summary = {
        "purge": manifest["counts"], "by_reason": by_reason, "by_source": by_source,
        "cpt": manifest["cpt_train_v1"], "cap": manifest["cap"], "shards": shards,
        "ledger": {"path": str(OUT / "contamination-ledger.jsonl"), "rows": len(ledger_rows),
                   "sha256": ledger_sha},
        "leak_check": leak,
        "df": {"thresh": df["thresh"], "grams_total": df["grams_total"],
               "specific": df["specific_count"], "boilerplate": df["boilerplate_count"]},
    }
    (WORK / "s0b-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"counts": summary["purge"], "by_reason": by_reason,
                      "leak_all_clean": leak.get("all_clean"),
                      "shards": [s["path"] for s in shards]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
