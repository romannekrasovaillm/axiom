#!/usr/bin/env python3
"""Build 12 original offer-36 tasks; never reads model weights or generates answers.

The generic prompt envelope and output schemas intentionally match archspine-sim.
Observations, decision documents, findings, IDs and fixture trees are new content.
Only the requested dataset and this report's artifact directory are written.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/wow-v4-fresh-eval-20261221"
DATASET = ROOT / "training/data/wow-v4-fresh-tasks-20261221.jsonl"
FIXTURES = OUT / "fixtures"

ROUTE_HEADER = """Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
{tools}
Формат ответа — строго JSON: {{"name": <инструмент>, "arguments": {{...}}}} или null, если ни один инструмент не подходит.

Наблюдение (шаг 1): {observation}"""
CONTRACT_SUFFIX = "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}."


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def add(rows, task_id, task_type, role, source, prompt, expected, task_expect,
        fixture, fixture_files):
    task = {"role": role, "expect": task_expect, "fixture": fixture}
    row = {
        "id": task_id,
        "task_type": task_type,
        "role": role,
        "source": f"offer-36/original/{source}",
        "source_disjoint": True,
        "prompt": prompt,
        "thought": "",
        "expected": expected,
        "target": compact(expected),
        "task": task,
        "fixture_files": fixture_files,
    }
    rows.append(row)


def route(rows, slug, tools, observation, name, arguments, files=None):
    fixture = f"offer36-fresh/{slug}"
    expected = None if name is None else {"name": name, "arguments": arguments}
    expect = {"name": None, "arguments": {}} if name is None else {"name": name, "arguments": arguments}
    add(rows, f"offer36/route/{slug}", "route", "r2_call", f"route-{slug}",
        ROUTE_HEADER.format(tools=tools, observation=observation), expected, expect,
        fixture, files or {"TASK.md": f"# Новая задача offer-36: {slug}\n\n{observation}\n"})


def numbered(text: str) -> str:
    return "\n".join(f"{i:4}→{line}" for i, line in enumerate(text.splitlines(), 1))


def finding(rows, slug, file_name, file_text, needle, quote, message, rule, severity, comment):
    lines = file_text.splitlines()
    line = lines.index(needle) + 1
    assert quote in file_text and len(quote) >= 20
    issue = {"file": file_name, "line": line, "message": message, "rule": rule, "severity": severity}
    tool_name = {"duplicate_ad_id": "spine_lint", "mutable_image": "fitness_check",
                 "broken_schema_ref": "asyncapi_lint", "placeholder": "adr_registry"}[rule]
    tool_result = {"error_count": int(severity == "error"), "warn_count": int(severity == "warn"),
                   "issue_count": 1, "issues": [issue], "passed": False,
                   "summary": f"offer36 fresh fixture: 1 находка ({severity})"}
    prompt = (f"Инструмент {tool_name} вернул:\n{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n\n"
              f"Файл (нумерация строк):\n{numbered(file_text)}\n\n"
              "Формат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].")
    task_id = f"offer36/findings/{slug}"
    expected = [{"file": file_name, "line": line, "quote": quote, "severity": severity,
                 "finding_id": "F-" + hashlib.sha256(task_id.encode()).hexdigest()[:12],
                 "ru_comment": comment}]
    add(rows, task_id, "findings", "r4_findings", f"finding-{slug}", prompt, expected,
        [{"file": file_name, "line": line, "quote": quote, "severity": severity}],
        f"offer36-fresh/{slug}", {file_name: file_text})


def contract(rows, slug, title, context, assumptions=(), questions=(), conflicts=(), blocked=""):
    status = "blocked" if blocked else ("partial" if questions or conflicts else "complete")
    doc = f"# Решение {title}\n\n## Context\n\n{context}\n\n## Допущения\n\n"
    doc += "".join(f"- {x}\n" for x in assumptions) + "\n## Открытые вопросы\n\n"
    doc += "".join(f"- {x}\n" for x in questions) + "\n## Конфликты с прошлыми решениями\n\n"
    doc += "".join(f"- {x}\n" for x in conflicts)
    if blocked:
        doc += f"\n**BLOCKED:** {blocked}\n"
    prompt = "Прочитай решение и верни контракт.\n\n" + doc + CONTRACT_SUFFIX
    ids = lambda values, prefix: [re.match(rf"({prefix}-[\w-]+)", x).group(1) for x in values]
    conflict_ids = [re.search(r"ADR-[\w-]+", x).group(0) for x in conflicts]
    expected = {"assumptions": ids(assumptions, "AS"), "open_questions": ids(questions, "Q"),
                "status": status, "conflicts_with_prior_decisions": conflict_ids}
    task_expect = {"assumptions": expected["assumptions"], "open_questions": expected["open_questions"],
                   "status": status, "conflicts": conflict_ids}
    add(rows, f"offer36/contracts/{slug}", "contracts", "r9_contract", f"contract-{slug}",
        prompt, expected, task_expect, f"offer36-fresh/{slug}", {"decision.md": doc})


def build() -> list[dict]:
    rows: list[dict] = []
    route(rows, "ledger-trace",
          "- trace_check(path:string); обязательные: path\n"
          "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path\n"
          "- kb_search(limit:integer, query:string); обязательные: query\n"
          "- spine_lint(path:string); обязательные: path",
          "Проверь сквозную трассировку возможностей и компонентов именно в стенде offer36-fresh/ledger-trace; свод ADR сейчас не нужен.",
          "trace_check", {"path": "offer36-fresh/ledger-trace"},
          {"model/SYS-001.yaml": "id: SYS-001\nname: ledger-trace-offer36\ncapabilities: [CAP-LEDGER-36]\n",
           "model/CAP-LEDGER-36.yaml": "id: CAP-LEDGER-36\nname: fresh ledger trace\nrealized_by: [CMP-LEDGER-36]\n"})
    route(rows, "event-contract-diff",
          "- contract_diff(old:string, new:string, semantic:boolean); обязательные: old, new\n"
          "- arch_diff(base:string, path:string); обязательные: base, path\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path",
          "Сравни семантику двух локальных AsyncAPI-файлов offer36-fresh/event-contract-diff/old.asyncapi.yaml и offer36-fresh/event-contract-diff/new.asyncapi.yaml, а не git-ревизии.",
          "contract_diff", {"old": "offer36-fresh/event-contract-diff/old.asyncapi.yaml",
                             "new": "offer36-fresh/event-contract-diff/new.asyncapi.yaml", "semantic": True},
          {"old.asyncapi.yaml": "asyncapi: 2.6.0\ninfo:\n  title: offer36-old\n  version: 1.0.0\nchannels:\n  ledger.settled:\n    publish:\n      message:\n        payload:\n          type: object\n",
           "new.asyncapi.yaml": "asyncapi: 2.6.0\ninfo:\n  title: offer36-new\n  version: 2.0.0\nchannels:\n  ledger.settled:\n    publish:\n      message:\n        payload:\n          type: object\n          required: [settlement_id]\n"})
    route(rows, "retry-fast-fitness",
          "- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path\n"
          "- spine_lint(path:string); обязательные: path\n"
          "- trace_check(path:string); обязательные: path\n"
          "- kb_search(limit:integer, query:string); обязательные: query",
          "Запусти быстрый статический контроль правил offer36-fresh/retry-fast-fitness/CONSTRAINTS.yaml для корня offer36-fresh/retry-fast-fitness без выполнения команд.",
          "fitness_check", {"path": "offer36-fresh/retry-fast-fitness",
                             "constraints": "offer36-fresh/retry-fast-fitness/CONSTRAINTS.yaml", "no_exec": True},
          {"CONSTRAINTS.yaml": "version: 1\nrules:\n  - id: OFFER36-NO-LATEST\n    kind: must_not_contain\n    glob: deploy/*.yaml\n    pattern: ':latest'\n",
           "deploy/service.yaml": "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: offer36-retry\n"})
    route(rows, "unavailable-sequence-render",
          "- spine_lint(path:string); обязательные: path\n"
          "- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path\n"
          "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path\n"
          "- trace_check(path:string); обязательные: path",
          "Отрисуй PNG с sequence-диаграммой согласования платежа и верни готовое изображение; анализировать правила или реестр решений не требуется.",
          None, {})

    finding(rows, "duplicate-ledger-ad", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — контур offer36

## AD-610. Единый журнал расчётных событий
- Binds: CMP-LEDGER-WRITER
- Prevents: двойная запись расчётного события
- Rule: `test -f model/SYS-LEDGER.yaml`
- [ADOPTED]

## AD-611. Отдельный бюджет повторной доставки
- Binds: CMP-RETRY-WORKER
- Prevents: неограниченный поток повторов
- Rule: `test -f policies/retry-budget.yaml`
- [ADOPTED]

## AD-610. Повторная регистрация решения о журнале
- Binds: CMP-LEDGER-READER
- Prevents: расхождение идентификаторов решений
- Rule: `test -f docs/adr/ADR-610-ledger.md`
- [PROPOSED]
""", "## AD-610. Повторная регистрация решения о журнале",
            "## AD-610. Повторная регистрация решения о журнале\n- Binds: CMP-LEDGER-READER",
            "AD-610 зарегистрирован повторно в независимом блоке", "duplicate_ad_id", "error",
            "Переименуй повторный AD и сохрани единственный идентификатор решения.")

    finding(rows, "mutable-dispatcher-image", "deploy/dispatcher.yaml", """apiVersion: apps/v1
kind: Deployment
metadata:
  name: offer36-settlement-dispatcher
spec:
  template:
    spec:
      containers:
        - name: dispatcher
          image: registry.example.local/payments/dispatcher:latest
          env:
            - name: OFFER36_RETRY_LIMIT
              value: "4"
""", "          image: registry.example.local/payments/dispatcher:latest",
            "          image: registry.example.local/payments/dispatcher:latest\n          env:",
            "образ dispatcher закреплён на изменяемый тег latest", "mutable_image", "error",
            "Закрепи неизменяемый digest образа вместо latest.")

    finding(rows, "dangling-payment-schema", "specs/payment-events.asyncapi.yaml", """asyncapi: 2.6.0
info:
  title: Offer36 payment events
  version: 3.1.0
channels:
  payment.authorized:
    publish:
      message:
        payload:
          $ref: "#/components/schemas/PaymentEventV99"
components:
  schemas:
    PaymentEventV2:
      type: object
      properties:
        payment_id:
          type: string
""", "          $ref: \"#/components/schemas/PaymentEventV99\"",
            "          $ref: \"#/components/schemas/PaymentEventV99\"\ncomponents:",
            "ссылка указывает на отсутствующую схему PaymentEventV99", "broken_schema_ref", "error",
            "Исправь ссылку на объявленную схему или добавь PaymentEventV99.")

    finding(rows, "reversibility-placeholder", "docs/adr/ADR-731-retry-budget.md", """# ADR-731. Бюджет повторов расчётного контура

## Context
В новом стенде offer36 повторная доставка ограничена бюджетом.

## Decision
После четырёх попыток событие переводится в очередь ручного разбора.

## Consequences
Ручная очередь требует наблюдаемости и владельца.

## Reversibility
- Reversibility: TBD — владелец не описал восстановление после миграции
""", "- Reversibility: TBD — владелец не описал восстановление после миграции",
            "- Reversibility: TBD — владелец не описал восстановление после миграции",
            "обязательный план обратимости оставлен заглушкой TBD", "placeholder", "warn",
            "Замени TBD проверяемыми шагами восстановления и владельцем отката.")

    contract(rows, "settlement-complete", "D-SET-36: отдельное хранение расчётных ключей",
             "Ключ идемпотентности расчёта хранится рядом с записью журнала; решение не затрагивает внешнюю схему события.",
             ["AS-41: все расчётные события уже содержат стабильный settlement_id",
              "AS-42: миграция журнала выполняется без одновременной записи старой схемы"])
    contract(rows, "outbox-partial", "D-OUT-36: ретенция опубликованных outbox-событий",
             "Опубликованные события удаляются отложенной задачей после подтверждения брокера.",
             ["AS-53: подтверждение брокера означает успешную запись в нужный topic"],
             ["Q-91: какой срок хранения обязателен для расследования споров",
              "Q-92: кто владеет метрикой отставания отложенной задачи"])
    contract(rows, "routing-conflict", "D-ROUTE-36: новый приоритет ручного разбора",
             "Операционная очередь ручного разбора получает приоритет над автоматическим повтором.",
             ["AS-64: ручной разбор доступен круглосуточно"],
             ["Q-17: какой предельный срок ожидания допустим для платежа"],
             ["Конфликтует с ADR-684 по приоритету автоматического повторного запуска"])
    contract(rows, "custody-blocked", "D-CUST-36: перенос архива ключей шифрования",
             "Архив ключей должен переехать в отдельное хранилище до включения нового контура.",
             ["AS-88: резервная копия архива прошла контрольное восстановление"],
             blocked="ожидается решение владельца о допуске к новому хранилищу ключей")
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fixture_tree_sha(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main():
    rows = build()
    assert len(rows) == 12
    assert Counter(r["task_type"] for r in rows) == {"route": 4, "findings": 4, "contracts": 4}
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["source"] for r in rows}) == len(rows)
    assert len({r["task"]["fixture"] for r in rows}) == len(rows)

    if FIXTURES.exists():
        import shutil
        shutil.rmtree(FIXTURES)
    for row in rows:
        base = FIXTURES / row["task"]["fixture"]
        base.mkdir(parents=True, exist_ok=True)
        for name, content in row["fixture_files"].items():
            rel = Path(name)
            assert not rel.is_absolute() and ".." not in rel.parts
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text("".join(compact(r) + "\n" for r in rows), encoding="utf-8")

    reference_files = sorted(p for p in (ROOT / "training/data").glob("*.jsonl") if p != DATASET)
    ref_ids, ref_prompts, ref_fixtures, ref_sources = set(), set(), set(), set()
    ref_count = 0
    for path in reference_files:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    ref = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ref_count += 1
                ref_ids.add(ref.get("id"))
                ref_prompts.add(norm(ref.get("prompt", "")))
                ref_sources.add(ref.get("source"))
                if isinstance(ref.get("task"), dict):
                    ref_fixtures.add(ref["task"].get("fixture"))
    overlap = {
        "id": sorted({r["id"] for r in rows} & ref_ids),
        "normalized_full_prompt": sorted({r["id"] for r in rows if norm(r["prompt"]) in ref_prompts}),
        "fixture": sorted({r["task"]["fixture"] for r in rows} & ref_fixtures),
        "source": sorted({r["source"] for r in rows} & ref_sources),
    }
    assert not any(overlap.values()), overlap

    import sys
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    import build_sim as B
    import sim as S
    B.SANDBOX = FIXTURES
    grammar = {t["name"]: t for t in json.loads((ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text())["tools"]}
    gold = []
    for row in rows:
        verdict = S.verify(row["task"], row["target"], grammar, None)
        gold.append({"id": row["id"], "ok": bool(verdict["ok"]), "checks": verdict["checks"]})
    assert all(x["ok"] for x in gold), gold

    audit = {
        "schema": "offer36/fresh-dataset-audit/v1",
        "dataset": str(DATASET.relative_to(ROOT)),
        "dataset_sha256": sha256_file(DATASET),
        "n": len(rows),
        "by_type": dict(Counter(r["task_type"] for r in rows)),
        "unique_ids": len({r["id"] for r in rows}),
        "unique_sources": len({r["source"] for r in rows}),
        "unique_fixtures": len({r["task"]["fixture"] for r in rows}),
        "fixtures_sha256": fixture_tree_sha(FIXTURES),
        "reference_audit": {
            "files": [str(p.relative_to(ROOT)) for p in reference_files],
            "rows_read": ref_count,
            "exact_overlap": overlap,
            "passed": not any(overlap.values()),
            "scope": "exact ID/source/fixture/normalized-full-prompt disjointness against existing training/data/*.jsonl; not a claim of semantic near-duplicate absence",
        },
        "construction": "All observations, source documents, findings, IDs and fixture trees were authored for offer-36. Only generic prompt envelopes and sim.verify schemas are reused; no sft_carveout row is copied.",
        "original_sim_verify_gold": {"passed": len(gold), "n": len(gold), "rows": gold},
    }
    (OUT / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(rows), "by_type": audit["by_type"], "gold": "12/12",
                      "dataset_sha256": audit["dataset_sha256"], "fixtures_sha256": audit["fixtures_sha256"],
                      "reference_rows": ref_count}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
