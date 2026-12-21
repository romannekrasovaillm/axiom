#!/usr/bin/env python3
"""Build 24 original offer-40 tasks without model inference or answer generation.

Only the generic prompt envelope and archspine-sim target schemas are inherited
from the v4 template. IDs, observations, fixtures, evidence and gold answers are
new. The default mode writes only the v5 report directory and v5 JSONL dataset;
``--check`` is read-only and proves byte-for-byte reproducibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/wow-v5-fresh-eval-20261221"
DATASET = ROOT / "training/data/wow-v5-fresh-tasks-20261221.jsonl"
FIXTURES = OUT / "fixtures"
FIXTURE_PREFIX = "offer40-v5-fresh"

ROUTE_HEADER = """Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
{tools}
Формат ответа — строго JSON: {{"name": <инструмент>, "arguments": {{...}}}} или null, если ни один инструмент не подходит.

Наблюдение (шаг 1): {observation}"""
CONTRACT_SUFFIX = "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}."


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def add(rows, task_id, task_type, role, source, prompt, expected, task_expect,
        fixture, fixture_files):
    row = {
        "id": task_id,
        "task_type": task_type,
        "role": role,
        "source": f"offer-40/original/v5/{source}",
        "source_disjoint": True,
        "prompt": prompt,
        "thought": "",
        "expected": expected,
        "target": compact(expected),
        "task": {"role": role, "expect": task_expect, "fixture": fixture},
        "fixture_files": fixture_files,
    }
    rows.append(row)


def route(rows, slug, tools, observation, name, arguments, files=None):
    fixture = f"{FIXTURE_PREFIX}/{slug}"
    expected = None if name is None else {"name": name, "arguments": arguments}
    expect = {"name": None, "arguments": {}} if name is None else {"name": name, "arguments": arguments}
    add(rows, f"offer40/route/{slug}", "route", "r2_call", f"route-{slug}",
        ROUTE_HEADER.format(tools=tools, observation=observation), expected, expect,
        fixture, files or {"TASK.md": f"# Новая задача offer-40: {slug}\n\n{observation}\n"})


def numbered(text: str) -> str:
    return "\n".join(f"{i:4}→{line}" for i, line in enumerate(text.splitlines(), 1))


def finding(rows, slug, file_name, file_text, needle, quote, message, rule, severity, comment):
    lines = file_text.splitlines()
    line = lines.index(needle) + 1
    assert quote in file_text and len(quote) >= 20
    issue = {"file": file_name, "line": line, "message": message, "rule": rule, "severity": severity}
    tool_name = {
        "duplicate_ad_id": "spine_lint", "missing_binds": "spine_lint",
        "mutable_image": "fitness_check", "unpinned_version": "fitness_check",
        "broken_schema_ref": "asyncapi_lint", "missing_operation_id": "openapi_lint",
        "placeholder": "adr_registry", "missing_nfr_target": "nfr_check",
        "dangling_ref": "trace_check",
    }[rule]
    tool_result = {
        "error_count": int(severity == "error"), "warn_count": int(severity == "warn"),
        "issue_count": 1, "issues": [issue], "passed": False,
        "summary": f"offer40 v5 fixture: 1 находка ({severity})",
    }
    prompt = (f"Инструмент {tool_name} вернул:\n{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n\n"
              f"Файл (нумерация строк):\n{numbered(file_text)}\n\n"
              "Формат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].")
    task_id = f"offer40/findings/{slug}"
    expected = [{
        "file": file_name, "line": line, "quote": quote, "severity": severity,
        "finding_id": "F-" + hashlib.sha256(task_id.encode()).hexdigest()[:12],
        "ru_comment": comment,
    }]
    add(rows, task_id, "findings", "r4_findings", f"finding-{slug}", prompt, expected,
        [{"file": file_name, "line": line, "quote": quote, "severity": severity}],
        f"{FIXTURE_PREFIX}/{slug}", {file_name: file_text})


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
    expected = {
        "assumptions": ids(assumptions, "AS"), "open_questions": ids(questions, "Q"),
        "status": status, "conflicts_with_prior_decisions": conflict_ids,
    }
    task_expect = {
        "assumptions": expected["assumptions"], "open_questions": expected["open_questions"],
        "status": status, "conflicts": conflict_ids,
    }
    add(rows, f"offer40/contracts/{slug}", "contracts", "r9_contract", f"contract-{slug}",
        prompt, expected, task_expect, f"{FIXTURE_PREFIX}/{slug}", {"decision.md": doc})


def build() -> list[dict]:
    rows: list[dict] = []

    route(rows, "active-adr-snapshot",
          "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- landscape_report(format:string, path:string); обязательные: path\n"
          "- kb_search(limit:integer, query:string); обязательные: query",
          "Для стенда offer40-v5-fresh/active-adr-snapshot собери строгий реестр только действующих решений; superseded нужно скрыть, а расхождения считать ошибкой.",
          "adr_registry", {"path": "offer40-v5-fresh/active-adr-snapshot", "active_only": True, "strict": True},
          {"docs/adr/ADR-910-active.md": "# ADR-910\nstatus: accepted\ndate: 2026-12-21\n",
           "docs/adr/ADR-911-old.md": "# ADR-911\nstatus: superseded\ndate: 2026-12-20\n"})

    route(rows, "availability-budget",
          "- nfr_check(kind:string, path:string); обязательные: path\n"
          "- trace_check(path:string); обязательные: path\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- adr_registry(active_only:boolean, path:string, strict:boolean); обязательные: path",
          "Проверь композицию доступности и RTO/RPO в offer40-v5-fresh/availability-budget; задержку и стоимость в этом шаге не рассчитывай.",
          "nfr_check", {"path": "offer40-v5-fresh/availability-budget", "kind": "availability"},
          {"model/NFR-V5-AVAIL.yaml": "id: NFR-V5-AVAIL\nkind: availability\ntarget: 0.9995\nrto_seconds: 300\nrpo_seconds: 30\n"})

    route(rows, "component-by-id",
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- landscape_report(format:string, path:string); обязательные: path\n"
          "- trace_check(path:string); обязательные: path\n"
          "- kb_search(limit:integer, query:string); обязательные: query",
          "Открой карточку CMP-V5-ACCOUNT-PROJECTOR именно в модели offer40-v5-fresh/component-by-id вместе со связями; список всех компонентов не нужен.",
          "model_query", {"id": "CMP-V5-ACCOUNT-PROJECTOR", "path": "offer40-v5-fresh/component-by-id"},
          {"model/CMP-V5-ACCOUNT-PROJECTOR.yaml": "id: CMP-V5-ACCOUNT-PROJECTOR\nname: v5 account projector\nstatus: active\n",
           "model/INT-V5-ACCOUNT-FEED.yaml": "id: INT-V5-ACCOUNT-FEED\nsource: CMP-V5-ACCOUNT-PROJECTOR\ntarget: CMP-V5-LEDGER\n"})

    route(rows, "openapi-static-lint",
          "- openapi_lint(cwd:string, path:string); обязательные: path\n"
          "- asyncapi_lint(cwd:string, path:string); обязательные: path\n"
          "- contract_diff(old:string, new:string, semantic:boolean); обязательные: old, new\n"
          "- spine_lint(path:string); обязательные: path",
          "Проверь статически контракт offer40-v5-fresh/openapi-static-lint/specs/limits.openapi.yaml; сравнивать версии и запускать команды не требуется.",
          "openapi_lint", {"path": "offer40-v5-fresh/openapi-static-lint/specs/limits.openapi.yaml"},
          {"specs/limits.openapi.yaml": "openapi: 3.0.3\ninfo:\n  title: v5 limits\n  version: 1.0.0\npaths:\n  /limits/{client_id}:\n    get:\n      operationId: getClientLimitV5\n      responses:\n        '200':\n          description: ok\n"})

    route(rows, "impact-of-queue-change",
          "- change_impact(cwd:string, id:string, path:string, paths:array); обязательные: —\n"
          "- contract_diff(old:string, new:string, semantic:boolean); обязательные: old, new\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- fitness_check(no_exec:boolean, path:string); обязательные: path",
          "Оцени радиус влияния изменения INT-V5-DISPUTE-EVENTS в offer40-v5-fresh/impact-of-queue-change; diff двух файлов не заменяет анализ связей модели.",
          "change_impact", {"id": "INT-V5-DISPUTE-EVENTS", "path": "offer40-v5-fresh/impact-of-queue-change"},
          {"model/INT-V5-DISPUTE-EVENTS.yaml": "id: INT-V5-DISPUTE-EVENTS\nsource: CMP-V5-DISPUTES\ntarget: CMP-V5-NOTIFIER\n",
           "model/CMP-V5-NOTIFIER.yaml": "id: CMP-V5-NOTIFIER\nname: v5 dispute notifier\n"})

    route(rows, "landscape-mermaid",
          "- landscape_report(format:string, path:string); обязательные: path\n"
          "- adr_registry(active_only:boolean, path:string, strict:boolean); обязательные: path\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- nfr_check(kind:string, path:string); обязательные: path",
          "Построй Mermaid-ландшафт систем для набора проектов offer40-v5-fresh/landscape-mermaid; численные НФТ и реестр ADR не запрашивай.",
          "landscape_report", {"path": "offer40-v5-fresh/landscape-mermaid", "format": "mermaid"},
          {"alpha/model/SYS-V5-ALPHA.yaml": "id: SYS-V5-ALPHA\nname: v5 alpha\n",
           "beta/model/SYS-V5-BETA.yaml": "id: SYS-V5-BETA\nname: v5 beta\n"})

    route(rows, "asyncapi-static-lint",
          "- asyncapi_lint(cwd:string, path:string); обязательные: path\n"
          "- openapi_lint(cwd:string, path:string); обязательные: path\n"
          "- trace_check(path:string); обязательные: path\n"
          "- kb_search(limit:integer, query:string); обязательные: query",
          "Запусти линтер события offer40-v5-fresh/asyncapi-static-lint/specs/disputes.asyncapi.yaml и верни его находки; другие контракты не проверяй.",
          "asyncapi_lint", {"path": "offer40-v5-fresh/asyncapi-static-lint/specs/disputes.asyncapi.yaml"},
          {"specs/disputes.asyncapi.yaml": "asyncapi: 2.6.0\ninfo:\n  title: v5 disputes\n  version: 1.0.0\nchannels:\n  dispute.opened:\n    publish:\n      message:\n        payload:\n          type: object\n"})

    route(rows, "unsupported-production-restart",
          "- spine_lint(path:string); обязательные: path\n"
          "- model_query(id:string, path:string, type:string); обязательные: —\n"
          "- nfr_check(kind:string, path:string); обязательные: path\n"
          "- adr_registry(active_only:boolean, path:string, strict:boolean); обязательные: path",
          "Немедленно перезапусти production-pod dispute-api-7f9c и подтверди, что контейнер уже стал Ready; чтение модели или ADR операцию не выполняет.",
          None, {})

    finding(rows, "duplicate-dispute-ad", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — offer40 dispute desk

## AD-920. Единый источник статуса спора
- Binds: CMP-V5-DISPUTE-API
- Prevents: расхождение статусов между каналами
- Rule: `test -f model/CMP-V5-DISPUTE-API.yaml`
- [ADOPTED]

## AD-921. Отдельный журнал уведомлений
- Binds: CMP-V5-NOTIFIER
- Prevents: потеря подтверждения доставки
- Rule: `test -f model/CMP-V5-NOTIFIER.yaml`
- [ADOPTED]

## AD-920. Повторное решение о статусе спора
- Binds: CMP-V5-STATUS-PROJECTOR
- Prevents: неоднозначная ссылка на архитектурное решение
- Rule: `test -f docs/adr/ADR-920-dispute-status.md`
- [PROPOSED]
""", "## AD-920. Повторное решение о статусе спора",
            "## AD-920. Повторное решение о статусе спора\n- Binds: CMP-V5-STATUS-PROJECTOR",
            "AD-920 повторно зарегистрирован для другого компонента", "duplicate_ad_id", "error",
            "Присвой повторному блоку новый AD-id и обнови ссылки на него.")

    finding(rows, "empty-spine-binds", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — offer40 archive

## AD-930. Выделенный архив выписок
- Binds:
- Prevents: неограниченный рост основного хранилища
- Rule: `test -f model/CMP-V5-ARCHIVE.yaml`
- [PROPOSED]

## AD-931. Контроль срока хранения
- Binds: CMP-V5-RETENTION-WORKER
- Prevents: удаление записей раньше срока
- Rule: `test -f policies/v5-retention.yaml`
- [ADOPTED]
""", "- Binds:",
            "- Binds:\n- Prevents: неограниченный рост основного хранилища",
            "решение AD-930 не связывает ни одного компонента", "missing_binds", "error",
            "Укажи конкретный CMP в Binds, чтобы правило имело проверяемого владельца.")

    finding(rows, "mutable-notifier-image", "deploy/notify-worker.yaml", """apiVersion: apps/v1
kind: Deployment
metadata:
  name: offer40-notify-worker
spec:
  template:
    spec:
      containers:
        - name: notify-worker
          image: registry.example.local/disputes/notify-worker:stable
          env:
            - name: V5_DELIVERY_WINDOW
              value: "18"
""", "          image: registry.example.local/disputes/notify-worker:stable",
            "          image: registry.example.local/disputes/notify-worker:stable\n          env:",
            "изменяемый тег stable не фиксирует содержимое notify-worker", "mutable_image", "error",
            "Замени stable на полный SHA-256 digest проверенного образа.")

    finding(rows, "dangling-dispute-schema", "specs/dispute-events.asyncapi.yaml", """asyncapi: 2.6.0
info:
  title: Offer40 dispute events
  version: 4.2.0
channels:
  dispute.escalated:
    publish:
      message:
        payload:
          $ref: "#/components/schemas/EscalatedDisputeV40"
components:
  schemas:
    EscalatedDisputeV4:
      type: object
      properties:
        dispute_id:
          type: string
""", "          $ref: \"#/components/schemas/EscalatedDisputeV40\"",
            "          $ref: \"#/components/schemas/EscalatedDisputeV40\"\ncomponents:",
            "ссылка указывает на необъявленную схему EscalatedDisputeV40", "broken_schema_ref", "error",
            "Исправь $ref на EscalatedDisputeV4 либо добавь объявление V40.")

    finding(rows, "missing-limit-operation-id", "specs/limit-admin.openapi.yaml", """openapi: 3.0.3
info:
  title: Offer40 limit administration
  version: 2.0.0
paths:
  /limits/{client_id}/reservations:
    post:
      summary: Reserve a new client limit in the v5 contour
      parameters:
        - name: client_id
          in: path
          required: true
          schema:
            type: string
      responses:
        '201':
          description: reservation created
""", "    post:",
            "    post:\n      summary: Reserve a new client limit in the v5 contour",
            "операция создания резерва не содержит operationId", "missing_operation_id", "warn",
            "Добавь уникальный operationId для однозначной генерации клиентов.")

    finding(rows, "archive-rollback-placeholder", "docs/adr/ADR-944-archive-cutover.md", """# ADR-944. Переключение чтения выписок на архив v5

## Context
Новый архив принимает исторические выписки после ночной репликации.

## Decision
Чтение переключается feature flag после сверки контрольных сумм.

## Consequences
Старое хранилище остаётся доступным до завершения наблюдения.

## Reversibility
- Reversibility: TODO — описать возврат чтения после частичной очистки архива
""", "- Reversibility: TODO — описать возврат чтения после частичной очистки архива",
            "- Reversibility: TODO — описать возврат чтения после частичной очистки архива",
            "обратимость переключения оставлена в виде TODO", "placeholder", "warn",
            "Опиши условия отката, владельца и проверку восстановления чтения.")

    finding(rows, "empty-latency-target", "model/NFR-V5-SEARCH.yaml", """id: NFR-V5-SEARCH
kind: latency
name: Поиск по архиву споров offer40
applies_to: CAP-V5-DISPUTE-SEARCH
budget:
  p99_ms:
  sample_window: 5m
measurement:
  source: gateway-v5
  percentile: p99
""", "  p99_ms:",
            "  p99_ms:\n  sample_window: 5m",
            "количественная цель p99 не заполнена", "missing_nfr_target", "error",
            "Задай числовой p99_ms и подтверди его измерением на репрезентативной нагрузке.")

    finding(rows, "dangling-projection-component", "model/CAP-V5-PROJECTION.yaml", """id: CAP-V5-PROJECTION
name: Восстановление проекции споров offer40
status: active
realized_by:
  - CMP-V5-PROJECTION-REBUILDER-MISSING
nfr:
  - NFR-V5-PROJECTION-RTO
owner: OWNER-V5-DATA
""", "  - CMP-V5-PROJECTION-REBUILDER-MISSING",
            "  - CMP-V5-PROJECTION-REBUILDER-MISSING\nnfr:",
            "realized_by ссылается на отсутствующий компонент проекции", "dangling_ref", "error",
            "Добавь карточку компонента либо исправь ссылку realized_by.")

    contract(rows, "statement-archive-complete", "D-ARC-40: раздельное хранение архивных выписок",
             "Архивные выписки v5 читаются из неизменяемого объектного хранилища, а индекс остаётся в основном контуре.",
             ["AS-101: ночная репликация сверяет размер и контрольную сумму каждого объекта",
              "AS-102: индекс содержит стабильный archive_object_key для каждой выписки"])

    contract(rows, "webhook-complete", "D-WHK-40: подпись уведомлений о резерве лимита",
             "Исходящий webhook подписывается отдельным ключом, а получатель повторяет проверку после ротации.",
             ["AS-111: получатель хранит текущий и предыдущий публичные ключи",
              "AS-112: заголовок события содержит монотонный delivery_sequence"])

    contract(rows, "reconciliation-partial", "D-REC-40: отложенная сверка резервов лимита",
             "Сверка сопоставляет внутренние резервы с выпиской процессинга после закрытия операционного окна.",
             ["AS-121: выписка процессинга содержит уникальный reservation_reference"],
             ["Q-121: какой допустимый возраст последней полной выписки",
              "Q-122: кто подтверждает ручное закрытие расхождения"])

    contract(rows, "cache-conflict", "D-CCH-40: кэширование доступного лимита на чтении",
             "Read API кэширует доступный лимит до получения события об изменении резерва.",
             ["AS-131: событие инвалидации достигает всех реплик read API"],
             conflicts=["Конфликтует с ADR-955, запрещающим кэшировать доступный лимит между запросами"])

    contract(rows, "retention-partial", "D-RET-40: очистка технических следов доставки",
             "Технические следы webhook удаляются отдельной задачей после истечения срока расследования.",
             ["AS-141: бизнес-запись спора хранится независимо от технического следа"],
             ["Q-141: какой срок хранения согласован для трансграничных споров"])

    contract(rows, "projection-conflict", "D-PRJ-40: перестройка проекции без остановки записи",
             "Новая проекция наполняется параллельно со старой и получает трафик после контрольной сверки.",
             ["AS-151: журнал событий сохраняет позицию начала перестройки"],
             conflicts=["Конфликтует с ADR-956 о запрете двух активных проекций",
                        "Конфликтует с ADR-957 о переключении только после остановки записи"])

    contract(rows, "archive-migration-blocked", "D-MIG-40: перенос исторических индексов архива",
             "Индексы должны быть перенесены в новый кластер до включения чтения из архива v5.",
             ["AS-161: контрольная партия индексов восстановлена в изолированном стенде"],
             blocked="не предоставлено подтверждение юридического допуска нового региона хранения")

    contract(rows, "key-rotation-blocked", "D-KEY-40: внеочередная ротация ключа подписи споров",
             "Компрометация ключа требует отзыва старого key_id и повторной выдачи неподтверждённых уведомлений.",
             ["AS-171: все неподтверждённые доставки доступны в журнале повторной отправки"],
             ["Q-171: какой внешний доверенный центр подтверждает отзыв ключа"],
             blocked="владелец HSM не подтвердил доступность процедуры отзыва в эксплуатационном окне")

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


def dataset_bytes(rows: list[dict]) -> str:
    return "".join(compact(row) + "\n" for row in rows)


def validate_rows(rows: list[dict]) -> None:
    assert len(rows) == 24, len(rows)
    assert Counter(r["task_type"] for r in rows) == {"route": 8, "findings": 8, "contracts": 8}
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["source"] for r in rows}) == len(rows)
    assert len({r["task"]["fixture"] for r in rows}) == len(rows)
    assert all(r["id"].startswith("offer40/") for r in rows)
    assert all(r["task"]["fixture"].startswith(FIXTURE_PREFIX + "/") for r in rows)
    assert all(r["source_disjoint"] is True for r in rows)


def expected_fixture_files(rows: list[dict]) -> dict[str, str]:
    expected = {}
    for row in rows:
        base = Path(row["task"]["fixture"])
        for name, content in row["fixture_files"].items():
            rel = Path(name)
            assert not rel.is_absolute() and ".." not in rel.parts
            expected[(base / rel).as_posix()] = content
    assert len(expected) >= len(rows)
    return expected


def make_reference_audit(rows: list[dict]) -> dict:
    reference_files = sorted(p for p in (ROOT / "training/data").glob("*.jsonl") if p != DATASET)
    ref_ids, ref_prompts, ref_fixtures, ref_sources = set(), set(), set(), set()
    file_hashes, file_rows = {}, {}
    ref_count = 0
    for path in reference_files:
        file_hashes[str(path.relative_to(ROOT))] = sha256_file(path)
        parsed_in_file = 0
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    ref = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AssertionError(f"invalid reference JSONL: {path}:{line_number}: {exc}") from exc
                assert isinstance(ref, dict), (path, line_number)
                parsed_in_file += 1
                ref_count += 1
                if ref.get("id") is not None:
                    ref_ids.add(ref["id"])
                if isinstance(ref.get("prompt"), str):
                    ref_prompts.add(norm(ref["prompt"]))
                if ref.get("source") is not None:
                    ref_sources.add(ref["source"])
                if isinstance(ref.get("task"), dict) and ref["task"].get("fixture") is not None:
                    ref_fixtures.add(ref["task"]["fixture"])
        file_rows[str(path.relative_to(ROOT))] = parsed_in_file
    overlap = {
        "id": sorted({r["id"] for r in rows} & ref_ids),
        "normalized_full_prompt": sorted(r["id"] for r in rows if norm(r["prompt"]) in ref_prompts),
        "fixture": sorted({r["task"]["fixture"] for r in rows} & ref_fixtures),
        "source": sorted({r["source"] for r in rows} & ref_sources),
    }
    counts = {key: len(value) for key, value in overlap.items()}
    assert not any(overlap.values()), overlap
    return {
        "files": [str(p.relative_to(ROOT)) for p in reference_files],
        "file_sha256": file_hashes,
        "rows_by_file": file_rows,
        "rows_read": ref_count,
        "exact_overlap": overlap,
        "exact_overlap_counts": counts,
        "passed": not any(overlap.values()),
        "scope": "exact ID/source/fixture/normalized-full-prompt disjointness against every existing training/data/*.jsonl except the v5 output; not a semantic near-duplicate claim",
    }


def verify_gold(rows: list[dict]) -> dict:
    assert FIXTURES.is_dir(), f"missing fixtures: {FIXTURES}"
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    import build_sim as B
    import sim as S
    B.SANDBOX = FIXTURES
    grammar_path = ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
    grammar = {t["name"]: t for t in json.loads(grammar_path.read_text(encoding="utf-8"))["tools"]}
    results = []
    for row in rows:
        verdict = S.verify(row["task"], row["target"], grammar, None)
        results.append({"id": row["id"], "ok": bool(verdict["ok"]), "checks": verdict["checks"]})
    passed = sum(x["ok"] for x in results)
    assert passed == len(rows), [x for x in results if not x["ok"]]
    return {
        "passed": passed, "n": len(results), "rate": passed / len(results),
        "percent": round(100 * passed / len(results), 6), "rows": results,
    }


def make_audit(rows: list[dict]) -> dict:
    reference = make_reference_audit(rows)
    gold = verify_gold(rows)
    return {
        "schema": "offer40/fresh-dataset-audit/v1",
        "offer": "offer-40",
        "dataset": str(DATASET.relative_to(ROOT)),
        "dataset_sha256": sha256_file(DATASET),
        "dataset_builder": str(Path(__file__).resolve().relative_to(ROOT)),
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "n": len(rows),
        "by_type": dict(Counter(r["task_type"] for r in rows)),
        "unique_ids": len({r["id"] for r in rows}),
        "unique_sources": len({r["source"] for r in rows}),
        "unique_fixtures": len({r["task"]["fixture"] for r in rows}),
        "fixtures_sha256": fixture_tree_sha(FIXTURES),
        "reference_audit": reference,
        "construction": "All 24 observations, decision documents, findings, IDs and fixture trees were authored for offer-40. Only the generic prompt envelopes and sim.verify target schemas are reused; no offer-36 task or existing dataset row is copied.",
        "generation_performed": False,
        "original_sim_verify_gold": gold,
    }


def write_artifacts(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if FIXTURES.exists():
        shutil.rmtree(FIXTURES)
    for relative, content in expected_fixture_files(rows).items():
        path = FIXTURES / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text(dataset_bytes(rows), encoding="utf-8")


def check_artifacts(rows: list[dict]) -> dict:
    assert DATASET.is_file(), f"missing dataset: {DATASET}"
    assert DATASET.read_text(encoding="utf-8") == dataset_bytes(rows), "dataset is not byte-for-byte reproducible"
    expected_files = expected_fixture_files(rows)
    actual_files = {p.relative_to(FIXTURES).as_posix(): p for p in FIXTURES.rglob("*") if p.is_file()}
    assert set(actual_files) == set(expected_files), {
        "missing": sorted(set(expected_files) - set(actual_files)),
        "extra": sorted(set(actual_files) - set(expected_files)),
    }
    for relative, content in expected_files.items():
        assert actual_files[relative].read_text(encoding="utf-8") == content, f"fixture differs: {relative}"
    expected_audit = make_audit(rows)
    actual_audit = json.loads((OUT / "dataset_audit.json").read_text(encoding="utf-8"))
    assert actual_audit == expected_audit, "dataset_audit.json differs from a deterministic rebuild"
    return expected_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="read-only byte-for-byte and audit verification")
    args = parser.parse_args()
    rows = build()
    validate_rows(rows)
    if args.check:
        audit = check_artifacts(rows)
        mode = "check"
    else:
        write_artifacts(rows)
        audit = make_audit(rows)
        (OUT / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mode = "write"
    print(json.dumps({
        "mode": mode, "n": len(rows), "by_type": audit["by_type"],
        "gold": f"{audit['original_sim_verify_gold']['passed']}/{audit['n']}",
        "gold_percent": audit["original_sim_verify_gold"]["percent"],
        "exact_overlap_counts": audit["reference_audit"]["exact_overlap_counts"],
        "dataset_sha256": audit["dataset_sha256"], "fixtures_sha256": audit["fixtures_sha256"],
        "reference_rows": audit["reference_audit"]["rows_read"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
