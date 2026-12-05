"""Замер базы «без модели» для роли R5: сколько источников проходит приёмку
при экстрактивной стратегии «все ID + ближайшие числа, обрезка по бюджету».

Архитекторский замер (W4-4 волны 4): инструмент лежит в evidence, не в tools,
потому что линия W4-4 не смогла стартовать (блокер output_guard, см. отчёт).
Детерминирован: корпус и порядок фиксированы, два прогона дают один sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import r5_oracle as oracle  # noqa: E402

CORPUS = [
    *sorted((REPO / "evidence/facts").glob("*.json")),
    *sorted((REPO / "docs/research").glob("*.md")),
    *sorted((REPO / "model").glob("*.md")),
]
LIMIT = 12000  # прокси «≤3K токенов» (len/4), §1 миссии


def baseline_summary(source: str) -> str:
    """Экстрактивная база: все ID источника + числа при них, обрезка по бюджету."""
    budget = oracle.length_budget(source)
    lines = []
    for line in source.splitlines():
        ids = oracle.key_ids(line)
        if not ids:
            continue
        pairs = oracle.facts(line)
        if pairs:
            for fact in pairs:
                lines.append(f"{fact['id']}: {fact['value']}")
        else:
            lines.append(", ".join(ids))
        text = "\n".join(lines)
        if len(text) > budget:
            break
    return "\n".join(lines)[:budget]


def main() -> None:
    rows = []
    for path in CORPUS:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")[:LIMIT]
        except OSError:
            continue
        source_ids = oracle.key_ids(text)
        if not source_ids:
            continue
        summary = baseline_summary(text)
        verdict = oracle.verdict(summary, text)
        rows.append(
            {
                "file": str(path.relative_to(REPO)),
                "source_ids": len(source_ids),
                "source_facts": len(oracle.facts(text)),
                "id_coverage": verdict.get("id_coverage"),
                "facts_coverage": verdict.get("facts_coverage"),
                "invented_ids": len(verdict.get("invented_ids") or []),
                "invented_facts": len(verdict.get("invented_facts") or []),
                "length": len(summary),
                "budget": oracle.length_budget(text),
                "passed": verdict.get("passed"),
            }
        )

    n = len(rows)
    ids = [r["id_coverage"] for r in rows if r["id_coverage"] is not None]
    facts = [r["facts_coverage"] for r in rows if r["facts_coverage"] is not None]
    ceiling = sum(
        1
        for r in rows
        if (r["id_coverage"] or 0) >= 1.0 and (r["facts_coverage"] or 0) >= 1.0
    )
    payload = {
        "schema": "axiom/r5-baseline-measure/v1",
        "date": "2026-12-01",
        "produced_by": "architect (W4-4 выполнена архитектором: линия r5-eval не стартовала, блокер output_guard)",
        "corpus": "evidence/facts/*.json + docs/research/*.md + model/*.md, первые 12000 символов",
        "baseline": "все ID источника + ближайшие числа, обрезка по length_budget; без модели",
        "n_docs": n,
        "n_at_ceiling": ceiling,
        "id_coverage_median": median(ids) if ids else None,
        "id_coverage_mean": round(sum(ids) / len(ids), 4) if ids else None,
        "facts_coverage_median": median(facts) if facts else None,
        "facts_coverage_mean": round(sum(facts) / len(facts), 4) if facts else None,
        "passed_docs": sum(1 for r in rows if r["passed"]),
        "invented_ids_total": sum(r["invented_ids"] for r in rows),
        "invented_facts_total": sum(r["invented_facts"] for r in rows),
        "rows": rows,
    }
    body = json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True)
    out = REPO / "evidence/facts/r5-baseline-2026-12-01.json"
    out.write_text(body + "\n", encoding="utf-8")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    print(
        f"n_docs={n} n_at_ceiling={ceiling} passed={payload['passed_docs']} "
        f"id_median={payload['id_coverage_median']} facts_median={payload['facts_coverage_median']} "
        f"invented_ids={payload['invented_ids_total']} invented_facts={payload['invented_facts_total']}"
    )
    print("sha256(body)=", digest)
    print("written:", out.relative_to(REPO))


if __name__ == "__main__":
    main()
