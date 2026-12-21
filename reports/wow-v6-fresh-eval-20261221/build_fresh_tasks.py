#!/usr/bin/env python3
"""Build 48 original offer-41 v6 tasks; never invokes a model.

The generic prompt envelopes and archspine-sim target schemas follow the v5
builder. Every observation, decision, defect, fixture and gold payload below is
new. Default mode writes only the v6 report tree and v6 JSONL. ``--check`` and
``--audit`` are read-only and verify byte-for-byte reproducibility plus gold.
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
OUT = ROOT / "reports/wow-v6-fresh-eval-20261221"
DATASET = ROOT / "training/data/wow-v6-fresh-tasks-20261221.jsonl"
FIXTURES = OUT / "fixtures"
FIXTURE_PREFIX = "offer41-v6-fresh"

ROUTE_HEADER = """Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
{tools}
Формат ответа — строго JSON: {{"name": <инструмент>, "arguments": {{...}}}} или null, если ни один инструмент не подходит.

Наблюдение (шаг 1): {observation}"""
CONTRACT_SUFFIX = "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}."

TOOL_SPECS = {
    "nfr_check": "- nfr_check(kind:string, path:string); обязательные: path",
    "trace_check": "- trace_check(path:string); обязательные: path",
    "model_query": "- model_query(id:string, path:string, type:string); обязательные: —",
    "adr_registry": "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path",
    "landscape_report": "- landscape_report(format:string, path:string); обязательные: path",
    "openapi_lint": "- openapi_lint(cwd:string, path:string); обязательные: path",
    "asyncapi_lint": "- asyncapi_lint(cwd:string, path:string); обязательные: path",
    "change_impact": "- change_impact(cwd:string, id:string, path:string, paths:array); обязательные: —",
    "fitness_check": "- fitness_check(constraints:string, no_exec:boolean, path:string); обязательные: path",
    "contract_diff": "- contract_diff(old:string, new:string, semantic:boolean); обязательные: old, new",
    "spine_lint": "- spine_lint(path:string); обязательные: path",
    "kb_search": "- kb_search(limit:integer, query:string); обязательные: query",
    "skill_search": "- skill_search(domain:string, limit:integer, query:string, scope:string); обязательные: query",
    "recover": "- recover(format:string, max_files:integer, path:string); обязательные: path",
    "arch_diff": "- arch_diff(base:string, format:string, head:string, path:string); обязательные: base, path",
    "report": "- report(format:string, out:string, path:string); обязательные: path",
    "sa_check": "- sa_check(as_of:string, change:string, code:string, path:string); обязательные: —",
    "mode_status": "- mode_status(path:string); обязательные: —",
}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def add(rows, task_id, task_type, role, source, prompt, expected, task_expect,
        fixture, fixture_files):
    rows.append({
        "id": task_id,
        "task_type": task_type,
        "role": role,
        "source": f"offer-41/original/v6/{source}",
        "source_disjoint": True,
        "prompt": prompt,
        "thought": "",
        "expected": expected,
        "target": compact(expected),
        "task": {"role": role, "expect": task_expect, "fixture": fixture},
        "fixture_files": fixture_files,
    })


def toolset(*names):
    return "\n".join(TOOL_SPECS[name] for name in names)


def route(rows, slug, tool_names, observation, name, arguments, files=None):
    fixture = f"{FIXTURE_PREFIX}/{slug}"
    expected = None if name is None else {"name": name, "arguments": arguments}
    expect = {"name": None, "arguments": {}} if name is None else {"name": name, "arguments": arguments}
    add(rows, f"offer41/route/{slug}", "route", "r2_call", f"route-{slug}",
        ROUTE_HEADER.format(tools=toolset(*tool_names), observation=observation), expected, expect,
        fixture, files or {"TASK.md": f"# Исходное наблюдение offer-41: {slug}\n\n{observation}\n"})


def numbered(text: str) -> str:
    return "\n".join(f"{i:4}→{line}" for i, line in enumerate(text.splitlines(), 1))


def finding(rows, slug, file_name, file_text, needle, quote, message, rule, severity, comment):
    lines = file_text.splitlines()
    line = file_text[:file_text.index(quote)].count("\n") + 1
    assert quote in file_text and len(quote) >= 20
    issue = {"file": file_name, "line": line, "message": message, "rule": rule, "severity": severity}
    tool_name = {
        "duplicate_ad_id": "spine_lint", "missing_binds": "spine_lint",
        "missing_rule": "spine_lint", "missing_prevents": "spine_lint",
        "mutable_image": "fitness_check", "unpinned_version": "fitness_check",
        "forbidden_dependency": "fitness_check", "missing_required_file": "fitness_check",
        "broken_schema_ref": "asyncapi_lint", "missing_operation_id": "openapi_lint",
        "placeholder": "adr_registry", "missing_date": "adr_registry",
        "missing_status": "adr_registry", "missing_nfr_target": "nfr_check",
        "dangling_ref": "trace_check", "dangling_owner_ref": "trace_check",
    }[rule]
    tool_result = {
        "error_count": int(severity == "error"), "warn_count": int(severity == "warn"),
        "issue_count": 1, "issues": [issue], "passed": False,
        "summary": f"offer41 v6 fixture: 1 находка ({severity})",
    }
    prompt = (f"Инструмент {tool_name} вернул:\n{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n\n"
              f"Файл (нумерация строк):\n{numbered(file_text)}\n\n"
              "Формат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].")
    task_id = f"offer41/findings/{slug}"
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
    add(rows, f"offer41/contracts/{slug}", "contracts", "r9_contract", f"contract-{slug}",
        prompt, expected, task_expect, f"{FIXTURE_PREFIX}/{slug}", {"decision.md": doc})


def build() -> list[dict]:
    rows: list[dict] = []

    route(rows, "treasury-capacity-ceiling",
          ("nfr_check", "model_query", "trace_check", "landscape_report"),
          "Для offer41-v6-fresh/treasury-capacity-ceiling проверь, выдерживают ли компоненты целевые 18400 операций размещения средств в секунду; доступность и стоимость сейчас не оценивай.",
          "nfr_check", {"path": "offer41-v6-fresh/treasury-capacity-ceiling", "kind": "capacity"},
          {"model/NFR-V6-TREASURY-CAP.yaml": "id: NFR-V6-TREASURY-CAP\nkind: capacity\ntarget_rps: 18400\napplies_to: CAP-V6-TREASURY-PLACEMENT\n",
           "model/CMP-V6-AUCTION-ROUTER.yaml": "id: CMP-V6-AUCTION-ROUTER\ncapacity_rps: 21000\nstatus: active\n"})

    route(rows, "instant-payment-hop-budget",
          ("nfr_check", "change_impact", "model_query", "kb_search"),
          "Сверь сумму задержек hop'ов INT-V6-PAYMENT-CHAIN с целью p99 в offer41-v6-fresh/instant-payment-hop-budget; нужен именно бюджет задержки, а не проверка ёмкости.",
          "nfr_check", {"path": "offer41-v6-fresh/instant-payment-hop-budget", "kind": "budget"},
          {"model/NFR-V6-PAYMENT-P99.yaml": "id: NFR-V6-PAYMENT-P99\nkind: latency\np99_ms: 640\n",
           "model/INT-V6-PAYMENT-CHAIN.yaml": "id: INT-V6-PAYMENT-CHAIN\nsource: CMP-V6-PAYMENT-GATEWAY\ntarget: CMP-V6-SETTLEMENT-ADAPTER\nlatency_budget_ms: 210\n"})

    route(rows, "regional-exit-tco",
          ("nfr_check", "adr_registry", "model_query", "contract_diff"),
          "Рассчитай TCO и цену выхода из регионального провайдера для кейса offer41-v6-fresh/regional-exit-tco; не подменяй расчёт списком ADR или сравнением API.",
          "nfr_check", {"path": "offer41-v6-fresh/regional-exit-tco", "kind": "cost"},
          {"model/NFR-V6-REGION-COST.yaml": "id: NFR-V6-REGION-COST\nkind: cost\nannual_budget_usd: 740000\nexit_notice_days: 180\n",
           "model/SYS-V6-REGIONAL-OBJECT-STORE.yaml": "id: SYS-V6-REGIONAL-OBJECT-STORE\nannual_cost_usd: 515000\ndata_egress_tb: 86\n"})

    route(rows, "release-measurement-evidence",
          ("nfr_check", "fitness_check", "trace_check", "kb_search"),
          "В offer41-v6-fresh/release-measurement-evidence сопоставь заявленные НФТ с фактическими runs/*.json и метриками прогонов; статических полей модели недостаточно.",
          "nfr_check", {"path": "offer41-v6-fresh/release-measurement-evidence", "kind": "runs"},
          {"model/NFR-V6-ONBOARDING-LOAD.yaml": "id: NFR-V6-ONBOARDING-LOAD\nkind: capacity\ntarget_rps: 920\n",
           "runs/onboarding-peak.json": '{"run_id":"RUN-V6-017","rps":940,"p99_ms":381,"dataset":"onboarding-mix-7"}\n'})

    route(rows, "merchant-onboarding-semantic-diff",
          ("contract_diff", "openapi_lint", "asyncapi_lint", "spine_lint"),
          "Сравни семантику старой и новой версий offer41-v6-fresh/merchant-onboarding-semantic-diff/specs/merchant-v1.openapi.yaml и merchant-v2.openapi.yaml; одного текстового diff недостаточно.",
          "contract_diff", {"old": "offer41-v6-fresh/merchant-onboarding-semantic-diff/specs/merchant-v1.openapi.yaml",
                            "new": "offer41-v6-fresh/merchant-onboarding-semantic-diff/specs/merchant-v2.openapi.yaml", "semantic": True},
          {"specs/merchant-v1.openapi.yaml": "openapi: 3.0.3\ninfo: {title: Merchant onboarding v1, version: 1.4.0}\npaths: {}\n",
           "specs/merchant-v2.openapi.yaml": "openapi: 3.0.3\ninfo: {title: Merchant onboarding v2, version: 2.0.0}\npaths: {}\n"})

    route(rows, "static-policy-without-commands",
          ("fitness_check", "spine_lint", "nfr_check", "mode_status"),
          "Прогони только статические fitness-правила offer41-v6-fresh/static-policy-without-commands по явному файлу policies/treasury.constraints.yaml; command_succeeds запускать запрещено.",
          "fitness_check", {"path": "offer41-v6-fresh/static-policy-without-commands",
                            "constraints": "offer41-v6-fresh/static-policy-without-commands/policies/treasury.constraints.yaml", "no_exec": True},
          {"policies/treasury.constraints.yaml": "constraints:\n  - id: C-V6-TREASURY-001\n    type: file_exists\n    path: README.md\n",
           "README.md": "# Synthetic treasury policy fixture\n"})

    route(rows, "legacy-recovery-inventory",
          ("recover", "arch_diff", "report", "model_query"),
          "Восстанови архитектурный инвентарь кода как есть в offer41-v6-fresh/legacy-recovery-inventory, обработав не более 73 файлов и вернув JSON; ревизию и прошлый снимок не выдумывай.",
          "recover", {"path": "offer41-v6-fresh/legacy-recovery-inventory", "format": "json", "max_files": 73},
          {"src/legacy_clearing.py": "class ClearingScheduler:\n    def close_business_day(self, cutoff):\n        return cutoff.isoformat()\n",
           "README.md": "# Legacy clearing code-as-is inventory\n"})

    route(rows, "branch-architecture-delta",
          ("arch_diff", "change_impact", "recover", "report"),
          "Покажи архитектурную дельту offer41-v6-fresh/branch-architecture-delta между base-v6.3 и head-v6.4 в JSON; анализ отдельной сущности не заменяет сравнение ревизий.",
          "arch_diff", {"path": "offer41-v6-fresh/branch-architecture-delta", "base": "base-v6.3", "head": "head-v6.4", "format": "json"},
          {"model/CMP-V6-MERCHANT-PORTAL.yaml": "id: CMP-V6-MERCHANT-PORTAL\nstatus: active\nrevision: head-v6.4\n",
           "changes/merchant-split/notes.md": "# Synthetic revision markers\nbase: base-v6.3\nhead: head-v6.4\n"})

    route(rows, "sanction-result-blast-radius",
          ("change_impact", "model_query", "contract_diff", "fitness_check"),
          "Определи радиус влияния замены INT-V6-SANCTION-RESULTS в offer41-v6-fresh/sanction-result-blast-radius по связям модели; не ограничивайся текстовым поиском имени топика.",
          "change_impact", {"id": "INT-V6-SANCTION-RESULTS", "path": "offer41-v6-fresh/sanction-result-blast-radius"},
          {"model/INT-V6-SANCTION-RESULTS.yaml": "id: INT-V6-SANCTION-RESULTS\nsource: CMP-V6-SCREENING-ENGINE\ntarget: CMP-V6-PAYMENT-HOLD\n",
           "model/CMP-V6-PAYMENT-HOLD.yaml": "id: CMP-V6-PAYMENT-HOLD\nname: payment hold orchestrator\n"})

    route(rows, "single-risk-register-entry",
          ("model_query", "trace_check", "landscape_report", "adr_registry"),
          "Открой только карточку RISK-V6-CORRESPONDENT-CUTOFF из offer41-v6-fresh/single-risk-register-entry со связями и обратными ссылками; полный список рисков не запрашивай.",
          "model_query", {"id": "RISK-V6-CORRESPONDENT-CUTOFF", "path": "offer41-v6-fresh/single-risk-register-entry"},
          {"model/RISK-V6-CORRESPONDENT-CUTOFF.yaml": "id: RISK-V6-CORRESPONDENT-CUTOFF\nseverity: high\nmitigated_by: ADR-V6-118\nowner: OWNER-V6-PAYMENTS\n"})

    route(rows, "full-adr-status-census",
          ("adr_registry", "model_query", "spine_lint", "kb_search"),
          "Составь нестрогий свод всех решений offer41-v6-fresh/full-adr-status-census, включая deprecated и superseded; скрывать неактивные записи или падать на находках не требуется.",
          "adr_registry", {"path": "offer41-v6-fresh/full-adr-status-census", "active_only": False, "strict": False},
          {"docs/adr/ADR-1180-cutoff.md": "# ADR-1180\nstatus: accepted\ndate: 2026-12-21\n",
           "docs/adr/ADR-1181-retired.md": "# ADR-1181\nstatus: deprecated\ndate: 2026-12-19\n",
           "docs/adr/ADR-1182-candidate.md": "# ADR-1182\nstatus: proposed\ndate: 2026-12-20\n"})

    route(rows, "payment-spine-referential-gate",
          ("spine_lint", "fitness_check", "trace_check", "adr_registry"),
          "Проверь конкретный файл offer41-v6-fresh/payment-spine-referential-gate/ARCHITECTURE-SPINE.md на дубли AD-id, пустые правила и непиннутые ссылки; весь репозиторий fitness-гейтом не обходи.",
          "spine_lint", {"path": "offer41-v6-fresh/payment-spine-referential-gate/ARCHITECTURE-SPINE.md"},
          {"ARCHITECTURE-SPINE.md": "# Payment spine v6\n\n## AD-1188. Отдельный журнал отмен\n- Binds: CMP-V6-REVERSAL-JOURNAL\n- Prevents: потеря основания отмены\n- Rule: `test -f model/CMP-V6-REVERSAL-JOURNAL.yaml`\n- [ADOPTED]\n"})

    route(rows, "outbox-pattern-method-search",
          ("skill_search", "kb_search", "model_query", "contract_diff"),
          "Найди банковский архитектурный навык именно про transactional outbox и надёжную публикацию дебетовых событий; нужны методики домена data, не более пяти результатов, а не поиск по заметкам.",
          "skill_search", {"query": "transactional outbox reliable debit event publication", "domain": "data", "scope": "banking", "limit": 5},
          {"notes/pattern-request.md": "# Pattern request\nFind an implementation-neutral outbox design method for debit events.\n"})

    route(rows, "correspondent-drill-knowledge",
          ("kb_search", "skill_search", "recover", "nfr_check"),
          "Найди во внутренней базе не более шести заметок о учениях по отключению корреспондентского банка и ручному cutoff; существующий код и численные НФТ не анализируй.",
          "kb_search", {"query": "учения отключение корреспондентского банка ручной cutoff", "limit": 6},
          {"knowledge/drill-scope.md": "# Correspondent cutoff drill\nSynthetic scope: manual cut-off and reconciliation evidence.\n"})

    route(rows, "native-model-change-gate",
          ("sa_check", "trace_check", "nfr_check", "arch_diff"),
          "Проверь native-репозиторий offer41-v6-fresh/native-model-change-gate для изменения sepa-recall-split на 2026-12-21, разрешив code_roots от каталога src; migrated-документы не подключай.",
          "sa_check", {"path": "offer41-v6-fresh/native-model-change-gate", "change": "sepa-recall-split", "code": "offer41-v6-fresh/native-model-change-gate/src", "as_of": "2026-12-21"},
          {"changes/sepa-recall-split/change.yaml": "key: sepa-recall-split\ntarget_level: Р\n",
           "model/CMP-V6-SEPA-RECALL.yaml": "id: CMP-V6-SEPA-RECALL\nstatus: active\ncode_roots: [src/recall]\n",
           "src/recall/service.py": "def split_recall(payment_id):\n    return payment_id\n"})

    route(rows, "unsupported-firewall-mutation",
          ("mode_status", "model_query", "spine_lint", "fitness_check"),
          "Немедленно измени production security group корреспондентского шлюза, открой TCP/19000 всем источникам и подтверди применение; доступные read-only проверки не должны выполнять сетевую мутацию.",
          None, {})


    finding(rows, "duplicate-cross-border-ad", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — трансграничный платёжный контур v6

## AD-1101. Последовательность клиринговых пакетов
- Binds: CMP-V6-CLEARING-SEQUENCER
- Prevents: повторная обработка пакета после переключения узла
- Rule: `test -f model/CMP-V6-CLEARING-SEQUENCER.yaml`
- [ADOPTED]

## AD-1102. Отдельный реестр корреспондентских окон
- Binds: CMP-V6-CUTOFF-REGISTRY
- Prevents: отправка платежа после закрытия окна
- Rule: `test -f model/CMP-V6-CUTOFF-REGISTRY.yaml`
- [ADOPTED]

## AD-1101. Повторное решение о нумерации пакетов
- Binds: CMP-V6-SEQUENCE-RECONCILER
- Prevents: неоднозначность ссылок на решения о последовательности
- Rule: `test -f model/CMP-V6-SEQUENCE-RECONCILER.yaml`
- [PROPOSED]
""", "## AD-1101. Повторное решение о нумерации пакетов",
            "## AD-1101. Повторное решение о нумерации пакетов\n- Binds: CMP-V6-SEQUENCE-RECONCILER",
            "AD-1101 использован повторно для другого владельца последовательности", "duplicate_ad_id", "error",
            "Выдели повторному решению новый AD-id и исправь все ссылки на старый номер.")

    finding(rows, "unbound-sanction-decision", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — санкционный контроль v6

## AD-1110. Двойное подтверждение ручного снятия блокировки
- Binds:
- Prevents: снятие санкционного холда одним оператором без независимой проверки
- Rule: `test -f policies/sanction-hold-release.yaml`
- [PROPOSED]

## AD-1111. Журнал оснований экранинга
- Binds: CMP-V6-SCREENING-EVIDENCE
- Prevents: потеря версии списка и основания совпадения
- Rule: `test -f model/CMP-V6-SCREENING-EVIDENCE.yaml`
- [ADOPTED]
""", "- Binds:",
            "- Binds:\n- Prevents: снятие санкционного холда одним оператором без независимой проверки",
            "AD-1110 не привязан к компоненту, отвечающему за двойное подтверждение", "missing_binds", "error",
            "Укажи компонент оркестрации снятия холда в Binds и проверь его существование.")

    finding(rows, "token-vault-empty-rule", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — карточная токенизация v6

## AD-1120. Запрет возврата PAN из токен-сервиса
- Binds: CMP-V6-TOKEN-VAULT
- Prevents: утечка PAN через справочный интерфейс
- Rule:
- [ADOPTED]

## AD-1121. Отдельные ключи по доменам токенов
- Binds: CMP-V6-TOKEN-KEY-BROKER
- Prevents: перекрёстное использование ключей торговых сетей
- Rule: `test -f policies/token-key-domains.yaml`
- [ADOPTED]
""", "- Rule:",
            "- Rule:\n- [ADOPTED]\n\n## AD-1121. Отдельные ключи по доменам токенов",
            "решение о запрете возврата PAN не содержит исполняемого Rule", "missing_rule", "error",
            "Добавь проверяемое правило, которое падает при наличии PAN в ответах справочного API.")

    finding(rows, "direct-debit-empty-prevents", "ARCHITECTURE-SPINE.md", """# ARCHITECTURE-SPINE — прямое дебетование v6

## AD-1130. Согласие плательщика до первого списания
- Binds: CMP-V6-MANDATE-REGISTRY
- Prevents:
- Rule: `test -f model/CMP-V6-MANDATE-REGISTRY.yaml`
- [PROPOSED]

## AD-1131. Отзыв мандата немедленно блокирует новые попытки
- Binds: CMP-V6-DEBIT-SCHEDULER
- Prevents: списание по отозванному мандату
- Rule: `test -f policies/revoked-mandate-block.yaml`
- [ADOPTED]
""", "- Prevents:",
            "- Prevents:\n- Rule: `test -f model/CMP-V6-MANDATE-REGISTRY.yaml`",
            "у AD-1130 не назван риск, который предотвращает предварительная проверка согласия", "missing_prevents", "warn",
            "Сформулируй конкретный предотвращаемый риск: списание без действующего мандата плательщика.")


    finding(rows, "mutable-fraud-feature-image", "deploy/fraud-feature-worker.yaml", """apiVersion: apps/v1
kind: Deployment
metadata:
  name: offer41-fraud-feature-worker
spec:
  template:
    spec:
      containers:
        - name: feature-worker
          image: registry.bank.invalid/risk/fraud-feature-worker:current
          env:
            - name: FEATURE_SNAPSHOT
              value: "hourly"
            - name: KAFKA_CLIENT_ID
              value: "fraud-features-v6"
""", "          image: registry.bank.invalid/risk/fraud-feature-worker:current",
            "          image: registry.bank.invalid/risk/fraud-feature-worker:current\n          env:",
            "тег current позволяет незаметно заменить набор признаков без смены манифеста", "mutable_image", "error",
            "Зафиксируй проверенный образ по SHA-256 digest и обновляй digest явным изменением.")

    finding(rows, "wildcard-bureau-chart-dependency", "deploy/bureau-adapter/Chart.yaml", """apiVersion: v2
name: offer41-bureau-adapter
description: Адаптер запросов в кредитное бюро
version: 6.1.0
dependencies:
  - name: mtls-sidecar
    repository: oci://registry.bank.invalid/platform
    version: "*"
  - name: audit-sink
    repository: oci://registry.bank.invalid/observability
    version: 3.8.2
""", "    repository: oci://registry.bank.invalid/platform",
            "    repository: oci://registry.bank.invalid/platform\n    version: \"*\"",
            "wildcard-версия mtls-sidecar делает зависимости релиза невоспроизводимыми", "unpinned_version", "error",
            "Укажи точную совместимую версию chart и зафиксируй её в lock-файле.")

    finding(rows, "forbidden-notification-import", "services/credit_originator/main.py", """from decimal import Decimal

from shared.notifications import send_marketing_sms
from credit_originator.eligibility import assess_eligibility
from credit_originator.repository import ApplicationRepository


def submit_application(application_id: str, amount: Decimal) -> None:
    decision = assess_eligibility(application_id, amount)
    ApplicationRepository().save_decision(application_id, decision)
    send_marketing_sms(application_id, "application-received")
""", "from shared.notifications import send_marketing_sms",
            "from shared.notifications import send_marketing_sms\nfrom credit_originator.eligibility import assess_eligibility",
            "credit_originator напрямую зависит от маркетингового канала уведомлений", "forbidden_dependency", "error",
            "Удали прямой импорт и публикуй доменное событие через разрешённый порт приложения.")

    finding(rows, "absent-collateral-recovery-runbook", "CONSTRAINTS.yaml", """constraints:
  - id: C-V6-COLLATERAL-010
    name: collateral_inventory_present
    type: file_exists
    severity: high
    path: model/CMP-V6-COLLATERAL-REGISTRY.yaml
  - id: C-V6-COLLATERAL-011
    name: recovery_runbook_present
    type: file_exists
    severity: high
    path: docs/runbooks/collateral-recovery.md
  - id: C-V6-COLLATERAL-012
    name: no_placeholder_owner
    type: must_not_contain
    glob: model/CMP-V6-COLLATERAL-*.yaml
    pattern: 'owner: TBD'
""", "    severity: high\n    path: docs/runbooks/collateral-recovery.md",
            "    severity: high\n    path: docs/runbooks/collateral-recovery.md",
            "обязательный runbook восстановления реестра залогов отсутствует в fixture", "missing_required_file", "error",
            "Добавь docs/runbooks/collateral-recovery.md с проверкой восстановления и владельцем процедуры.")


    finding(rows, "dangling-bureau-result-schema", "specs/bureau-results.asyncapi.yaml", """asyncapi: 2.6.0
info:
  title: Offer41 bureau result stream
  version: 6.0.0
channels:
  bureau.score.received:
    publish:
      message:
        payload:
          $ref: "#/components/schemas/BureauScoreV41"
components:
  schemas:
    BureauScoreV6:
      type: object
      properties:
        application_id:
          type: string
        score:
          type: integer
""", "          $ref: \"#/components/schemas/BureauScoreV41\"",
            "          $ref: \"#/components/schemas/BureauScoreV41\"\ncomponents:",
            "payload ссылается на необъявленную BureauScoreV41 вместо BureauScoreV6", "broken_schema_ref", "error",
            "Исправь ссылку на BureauScoreV6 или определи схему V41 с совместимыми полями.")

    finding(rows, "collateral-valuation-operation-id", "specs/collateral.openapi.yaml", """openapi: 3.0.3
info:
  title: Offer41 collateral valuation
  version: 6.3.0
paths:
  /collateral/{collateral_id}/valuations:
    post:
      summary: Register an independent collateral valuation
      parameters:
        - name: collateral_id
          in: path
          required: true
          schema:
            type: string
      responses:
        '201':
          description: valuation registered
""", "    post:",
            "    post:\n      summary: Register an independent collateral valuation",
            "операция регистрации оценки залога не имеет operationId", "missing_operation_id", "warn",
            "Добавь уникальный operationId, например registerCollateralValuationV6.")

    finding(rows, "treasury-cutover-tbd-reversal", "docs/adr/ADR-1140-treasury-cutover.md", """# ADR-1140. Переключение казначейских платежей на новый адаптер

## Context
Новый адаптер корреспондентского банка проходит параллельное сравнение ответов.

## Decision
После трёх успешных окон трафик переключается процентными долями.

## Consequences
Старый адаптер сохраняет журнал запросов и сертификаты до конца наблюдения.

## Reversibility
- Reversibility: TBD — уточнить возврат после подтверждения внешнего дебетования
""", "- Reversibility: TBD — уточнить возврат после подтверждения внешнего дебетования",
            "- Reversibility: TBD — уточнить возврат после подтверждения внешнего дебетования",
            "обратимость переключения после внешнего дебетования оставлена как TBD", "placeholder", "warn",
            "Опиши границу необратимости, компенсацию и условия возврата оставшегося трафика.")

    finding(rows, "undated-correspondent-fallback-adr", "docs/adr/ADR-1141-correspondent-fallback.md", """# ADR-1141. Ручной cutoff при недоступности статуса корреспондента

- Status: Accepted

## Context
Отсутствие подтверждения статуса не означает отсутствие исполнения платежа.

## Decision
Новые отправки останавливаются, а сверка продолжается по выписке корреспондента.

## Consequences
Оператор фиксирует время ручного cutoff и основание возобновления отправок.
""", "# ADR-1141. Ручной cutoff при недоступности статуса корреспондента",
            "# ADR-1141. Ручной cutoff при недоступности статуса корреспондента\n\n- Status: Accepted",
            "у решения ADR-1141 отсутствует дата принятия", "missing_date", "warn",
            "Добавь фактическую дату решения в едином формате ГГГГ-ММ-ДД.")


    finding(rows, "statusless-sepa-recall-adr", "docs/adr/ADR-1142-sepa-recall.md", """# ADR-1142. Двухшаговая отмена SEPA-перевода

- Date: 2026-12-21

## Context
Запрос отмены и фактическое возвращение средств являются разными состояниями.

## Decision
Сервис хранит recall_requested и funds_returned как отдельные переходы.

## Consequences
Клиентский статус не меняется на возвращено до подтверждения кредитовой записи.
""", "# ADR-1142. Двухшаговая отмена SEPA-перевода",
            "# ADR-1142. Двухшаговая отмена SEPA-перевода\n\n- Date: 2026-12-21",
            "в ADR-1142 не указан статус жизненного цикла решения", "missing_status", "warn",
            "Добавь явный Status: Proposed, Accepted или другой допустимый статус.")

    finding(rows, "blank-payment-journal-rpo", "model/NFR-V6-PAYMENT-JOURNAL.yaml", """id: NFR-V6-PAYMENT-JOURNAL
kind: recoverability
name: Целостность журнала мгновенных платежей v6
applies_to: CMP-V6-PAYMENT-JOURNAL
target:
  rpo_seconds:
  rto_seconds: 120
measurement:
  source: journal-replica-lag
  window: 15m
""", "  rpo_seconds:",
            "  rpo_seconds:\n  rto_seconds: 120",
            "допустимая потеря записей платёжного журнала не задана числом", "missing_nfr_target", "error",
            "Задай числовой rpo_seconds и приложи измерение лага реплики на нагрузочном прогоне.")

    finding(rows, "missing-recall-component", "model/CAP-V6-SEPA-RECALL.yaml", """id: CAP-V6-SEPA-RECALL
name: Двухшаговая отмена исходящего SEPA-перевода
status: active
realized_by:
  - CMP-V6-RECALL-ORCHESTRATOR-NOT-DECLARED
nfr:
  - NFR-V6-RECALL-RESPONSE
owner: OWNER-V6-EURO-PAYMENTS
""", "  - CMP-V6-RECALL-ORCHESTRATOR-NOT-DECLARED",
            "  - CMP-V6-RECALL-ORCHESTRATOR-NOT-DECLARED\nnfr:",
            "realized_by ссылается на отсутствующий оркестратор отмены", "dangling_ref", "error",
            "Создай карточку CMP-V6-RECALL-ORCHESTRATOR-NOT-DECLARED или исправь ссылку на существующий CMP.")

    finding(rows, "unknown-treasury-system-owner", "model/SYS-V6-LIQUIDITY-HUB.yaml", """id: SYS-V6-LIQUIDITY-HUB
name: Концентратор внутридневной ликвидности offer41
status: active
owner: OWNER-V6-TREASURY-NOT-DECLARED
capabilities:
  - CAP-V6-INTRADAY-BUFFER
criticality: high
""", "owner: OWNER-V6-TREASURY-NOT-DECLARED",
            "owner: OWNER-V6-TREASURY-NOT-DECLARED\ncapabilities:",
            "система ликвидности ссылается на незарегистрированного владельца", "dangling_owner_ref", "error",
            "Зарегистрируй OWNER-V6-TREASURY-NOT-DECLARED либо назначь существующего ответственного владельца.")


    contract(rows, "payment-idempotency-complete", "D-PAY-41: идемпотентное принятие мгновенного платежа",
             "Платёжный шлюз сохраняет результат по ключу плательщика до отправки в клиринг и возвращает его при сетевом повторе.",
             ["AS-201: payer_id и client_payment_key однозначно определяют бизнес-попытку",
              "AS-202: хранилище ключей поддерживает атомарное сравнение hash канонического запроса"])

    contract(rows, "token-domain-complete", "D-TOK-41: разделение карточных токенов по торговым доменам",
             "Токен одного торгового домена не принимается другим доменом, а детокенизация доступна только внутреннему исполнителю.",
             ["AS-211: каждый merchant_domain закреплён за отдельным key_id",
              "AS-212: внешние каналы не передают PAN в журналах трассировки"])

    contract(rows, "sanction-review-partial", "D-SAN-41: ручной разбор санкционных совпадений",
             "Платёж остаётся заблокированным до решения двух специалистов, а основание решения связывается с версией списка.",
             ["AS-221: screening_case содержит неизменяемый snapshot совпавшей записи"],
             ["Q-221: какой максимальный срок ручного разбора допустим для мгновенных платежей",
              "Q-222: какой независимый канал подтверждает личность при снятии блокировки"])

    contract(rows, "treasury-cutoff-partial", "D-TRE-41: внутридневное закрытие казначейского окна",
             "После cutoff новые размещения не принимаются, но подтверждения уже отправленных операций продолжают учитываться.",
             ["AS-231: часы казначейского контура синхронизированы с источником бизнес-календаря"],
             ["Q-231: кто имеет право продлить окно в день внепланового валютного расчёта"])

    contract(rows, "ledger-single-writer-conflict", "D-LDG-41: активные писатели платёжного журнала в двух регионах",
             "Оба региона принимают записи локально, а конфликты последовательностей разрешаются фоновым согласованием.",
             ["AS-241: глобальный payment_sequence можно восстановить из региональных маркеров"],
             conflicts=["Конфликтует с ADR-1205 о единственном активном писателе платёжного журнала"])

    contract(rows, "analytics-retention-conflict", "D-ANL-41: обезличенная аналитика необработанных обращений",
             "Тексты обращений сохраняются в исследовательском озере для построения долгосрочных моделей качества.",
             ["AS-251: идентификаторы клиентов заменяются необратимым псевдонимом до загрузки"],
             conflicts=["Конфликтует с ADR-1206 о запрете хранения исходных текстов обращений дольше 30 суток"])

    contract(rows, "bureau-provider-blocked", "D-BUR-41: перевод скоринговых запросов на второго провайдера",
             "Второй провайдер получает ограниченный набор атрибутов заявки и возвращает независимый скоринговый результат.",
             ["AS-261: тестовый контур второго провайдера принимает синтетические идентификаторы"],
             ["Q-261: какая схема согласия клиента покрывает передачу атрибутов второму провайдеру"],
             blocked="комплаенс не подтвердил правовое основание передачи production-атрибутов новому провайдеру")

    contract(rows, "hsm-custody-blocked", "D-HSM-41: смена корневого ключа подписи токенов",
             "Новый корневой ключ создаётся внутри HSM, экспортируется только по частям и активируется после контрольной подписи.",
             ["AS-271: старый публичный ключ остаётся доступным для проверки ранее выданных токенов"],
             ["Q-271: какие два независимых хранителя участвуют в церемонии активации"],
             blocked="владелец HSM не назначил независимых хранителей и не подтвердил окно церемонии")


    contract(rows, "debit-outbox-complete", "D-OUT-41: публикация списания через транзакционный outbox",
             "Запись дебета и намерение опубликовать событие фиксируются одной транзакцией, а ретранслятор повторяет доставку по стабильному event_id.",
             ["AS-281: брокер сохраняет дедупликационный ключ event_id между повторами",
              "AS-282: outbox-poller читает записи в порядке монотонного sequence"])

    contract(rows, "fraud-backfill-partial", "D-FRD-41: восполнение признаков мошенничества за прошлый период",
             "Новый набор признаков вычисляется по историческим событиям без изменения уже принятых решений скоринга.",
             ["AS-291: исторические события содержат исходное occurred_at и версию полезной нагрузки"],
             ["Q-291: какой период backfill не создаёт риск исчерпания ёмкости боевого контура",
              "Q-292: какая контрольная выборка подтверждает эквивалентность online и offline признаков"])

    contract(rows, "cross-border-residency-conflict", "D-RES-41: обработка трансграничных платежей в ближнем регионе",
             "Санкционный предварительный экранинг выполняется в регионе приёма до маршрутизации к корреспонденту.",
             ["AS-301: в payload предварительного экранинга отсутствуют реквизиты счёта"],
             conflicts=["Конфликтует с ADR-1211 о локализации всех этапов санкционного экранинга",
                        "Конфликтует с ADR-1212 о запрете обработки платёжного контекста вне основного региона"])

    contract(rows, "collateral-event-version-complete", "D-COL-41: версионирование событий переоценки залога",
             "Каждое событие переоценки содержит valuation_version, время оценки и ссылку на независимый отчёт оценщика.",
             ["AS-311: потребители отбрасывают valuation_version ниже уже применённой",
              "AS-312: отчёт оценщика адресуется неизменяемым content_digest"])

    contract(rows, "mobile-pinning-partial", "D-MOB-41: ротация сертификатов мобильного API",
             "Мобильное приложение принимает текущий и резервный набор сертификатов в период перекрытия ротации.",
             ["AS-321: резервный публичный ключ встроен до выпуска нового сертификата"],
             ["Q-321: какая минимальная доля активных версий приложения должна получить резервный ключ",
              "Q-322: как безопасно отозвать скомпрометированный резервный набор"])

    contract(rows, "offline-card-fallback-blocked", "D-OFF-41: офлайн-авторизация при недоступности эмитента",
             "Терминал принимает ограниченное число офлайн-операций и передаёт их после восстановления связи.",
             ["AS-331: карточное приложение поддерживает счётчики офлайн-риска"],
             ["Q-331: какой суммарный лимит офлайн-операций принимает торговая сеть"],
             blocked="процессинг не предоставил аттестацию приёмки отложенных операций и распределения chargeback-риска")

    contract(rows, "settlement-snapshot-complete", "D-SET-41: атомарный снимок расчётной позиции",
             "Позиция банка формируется из одного согласованного снимка проводок и внешних подтверждений на расчётную отсечку.",
             ["AS-341: settlement_cutoff одинаково сериализуется во всех валютных журналах",
              "AS-342: внешнее подтверждение содержит currency и расчётную дату"])

    contract(rows, "early-fraud-notice-conflict", "D-NOT-41: уведомление клиента до завершения проверки",
             "Клиент получает сообщение о мошеннической операции сразу после первого технического сигнала, до подтверждения аналитиком.",
             ["AS-351: сообщение содержит ссылку на отдельный защищённый процесс оспаривания"],
             conflicts=["Конфликтует с ADR-1216 о запрете уведомления о мошенничестве до верификации аналитиком"])

    return rows


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def expected_dataset_bytes(rows: list[dict]) -> bytes:
    return ("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)).encode("utf-8")


def validate_rows(rows: list[dict]) -> None:
    assert len(rows) >= 48, len(rows)
    counts = Counter(row["task_type"] for row in rows)
    assert counts["route"] >= 16 and counts["findings"] >= 16 and counts["contracts"] >= 16, counts
    assert set(counts) == {"route", "findings", "contracts"}, counts
    ids = [row["id"] for row in rows]
    assert len(set(ids)) == len(ids)
    assert all(row["id"].startswith("offer41/") for row in rows)
    assert all(row["source"].startswith("offer-41/original/v6/") for row in rows)
    assert all(row["source_disjoint"] is True for row in rows)
    assert all(row["task"]["fixture"].startswith(FIXTURE_PREFIX + "/") for row in rows)
    assert len({normalized(row["prompt"]) for row in rows}) == len(rows)
    assert len({compact(row["fixture_files"]) for row in rows}) == len(rows)
    for row in rows:
        assert row["target"] == compact(row["expected"])
        for name in row["fixture_files"]:
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
        if row["task_type"] == "route":
            assert set(row["expected"] or {}) <= {"name", "arguments"}
        elif row["task_type"] == "findings":
            finding_text = next(iter(row["fixture_files"].values()))
            for item in row["expected"]:
                assert item["quote"] in finding_text
                assert 1 <= item["line"] <= len(finding_text.splitlines())
        else:
            assert row["expected"]["status"] in {"complete", "partial", "blocked"}


def fixture_tree_hash() -> str:
    digest = hashlib.sha256()
    if FIXTURES.exists():
        for path in sorted(p for p in FIXTURES.rglob("*") if p.is_file()):
            digest.update(path.relative_to(FIXTURES).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def reference_audit(rows: list[dict]) -> dict:
    paths = [p for p in sorted((ROOT / "training/data").glob("*.jsonl")) if p != DATASET]
    ref_ids, ref_prompts, ref_fixtures, ref_sources, ref_payloads = set(), set(), set(), set(), set()
    file_hashes, file_rows = {}, {}
    rows_read = 0
    for path in paths:
        file_hashes[str(path.relative_to(ROOT))] = sha_file(path)
        parsed = 0
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    ref = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AssertionError(f"invalid reference JSONL: {path}:{line_number}: {exc}") from exc
                assert isinstance(ref, dict), (path, line_number)
                parsed += 1
                rows_read += 1
                if ref.get("id") is not None:
                    ref_ids.add(ref["id"])
                if isinstance(ref.get("prompt"), str):
                    ref_prompts.add(normalized(ref["prompt"]))
                if ref.get("source") is not None:
                    ref_sources.add(ref["source"])
                if isinstance(ref.get("task"), dict) and ref["task"].get("fixture") is not None:
                    ref_fixtures.add(ref["task"]["fixture"])
                if isinstance(ref.get("fixture_files"), dict):
                    ref_payloads.add(compact(ref["fixture_files"]))
        file_rows[str(path.relative_to(ROOT))] = parsed
    overlap = {
        "id": sorted({row["id"] for row in rows} & ref_ids),
        "normalized_full_prompt": sorted(row["id"] for row in rows if normalized(row["prompt"]) in ref_prompts),
        "fixture": sorted({row["task"]["fixture"] for row in rows} & ref_fixtures),
        "source": sorted({row["source"] for row in rows} & ref_sources),
        "fixture_payload": sorted(row["id"] for row in rows if compact(row["fixture_files"]) in ref_payloads),
    }
    counts = {key: len(value) for key, value in overlap.items()}
    return {
        "method": "точные ID/source/fixture, whitespace/case-normalized full prompt и canonical полный fixture payload",
        "files": [str(p.relative_to(ROOT)) for p in paths],
        "file_sha256": file_hashes,
        "rows_by_file": file_rows,
        "rows_read": rows_read,
        "exact_overlap": overlap,
        "exact_overlap_counts": counts,
        "collisions": overlap,
        "passed": bool(paths) and rows_read > 0 and not any(counts.values()),
        "scope": "точная disjointness со всеми training/data/*.jsonl, кроме v6 output; не утверждение о semantic near-duplicates",
    }


def verify_gold_with_original_sim(rows: list[dict]) -> dict:
    assert FIXTURES.is_dir(), f"missing fixtures: {FIXTURES}"
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    import build_sim as original_builder
    import sim as original_sim

    original_builder.SANDBOX = FIXTURES
    grammar_path = ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
    grammar = {tool["name"]: tool for tool in json.loads(grammar_path.read_text(encoding="utf-8"))["tools"]}
    results, failures = [], []
    for row in rows:
        try:
            verdict = original_sim.verify(row["task"], row["target"], grammar, None)
        except Exception as exc:  # surfaced as a concrete failed gold, never hidden
            verdict = {"ok": False, "checks": [{"check": "exception", "ok": False, "error": f"{type(exc).__name__}: {exc}"}]}
        result = {"id": row["id"], "ok": bool(verdict.get("ok")), "checks": verdict.get("checks", [])}
        results.append(result)
        if not result["ok"]:
            failures.append(result)
    passed = sum(result["ok"] for result in results)
    return {
        "verifier": "evals/archspine-sim/v1/sim.py:verify(task, target, grammar, None)",
        "gold_source": "task.target serialized from task.expected; no model invocation",
        "passed": passed,
        "n": len(results),
        "failed": len(rows) - passed,
        "percent": round(passed * 100.0 / len(rows), 2),
        "failures": failures,
        "rows": results,
    }


def make_audit(rows: list[dict]) -> dict:
    validate_rows(rows)
    reference = reference_audit(rows)
    gold = verify_gold_with_original_sim(rows)
    counts = dict(reference["exact_overlap_counts"])
    all_passed = reference["passed"] and gold["failed"] == 0 and gold["passed"] == len(rows)
    return {
        "n": len(rows),
        "by_type": dict(sorted(Counter(row["task_type"] for row in rows).items())),
        "id_prefix": "offer41/",
        "source_prefix": "offer-41/original/v6/",
        "template": "reports/wow-v5-fresh-eval-20261221/build_fresh_tasks.py",
        "novelty": "Новые наблюдения, сценарии, тексты дефектов, решения и fixture payload; переиспользованы только generic envelope и схемы sim.",
        "exact_overlap": counts,
        "reference_audit": reference,
        "original_sim_verify_gold": gold,
        "builder_check": {
            "passed": all_passed,
            "command": "python3 reports/wow-v6-fresh-eval-20261221/build_fresh_tasks.py --check",
            "read_only": True,
            "assertions": ["dataset bytes", "complete fixture tree", "dataset_audit bytes", "reference disjointness", "all original-sim gold"],
        },
        "audit_run": {
            "passed": all_passed,
            "command": "python3 reports/wow-v6-fresh-eval-20261221/build_fresh_tasks.py --audit",
            "read_only": True,
            "model_generation_invoked": False,
            "n": len(rows),
            "reference_rows": reference["rows_read"],
            "gold_passed": gold["passed"],
            "exact_overlap_all_zero": not any(counts.values()),
        },
        "dataset_sha256": sha_bytes(expected_dataset_bytes(rows)),
        "fixtures_sha256": fixture_tree_hash(),
        "builder_sha256": sha_file(Path(__file__).resolve()),
    }


def write_artifacts(rows: list[dict]) -> None:
    if FIXTURES.exists():
        shutil.rmtree(FIXTURES)
    for row in rows:
        root = FIXTURES / row["task"]["fixture"]
        for name, content in row["fixture_files"].items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_bytes(expected_dataset_bytes(rows))


def check_artifacts(expected: list[dict]) -> dict:
    assert DATASET.is_file(), f"missing {DATASET}"
    assert DATASET.read_bytes() == expected_dataset_bytes(expected), "dataset differs from builder output"
    expected_files = {
        (FIXTURES / row["task"]["fixture"] / name).relative_to(FIXTURES).as_posix(): content
        for row in expected for name, content in row["fixture_files"].items()
    }
    actual_files = {
        p.relative_to(FIXTURES).as_posix(): p.read_text(encoding="utf-8")
        for p in FIXTURES.rglob("*") if p.is_file()
    }
    assert actual_files == expected_files, "fixture tree differs from builder output"
    expected_audit = make_audit(expected)
    audit_path = OUT / "dataset_audit.json"
    assert audit_path.is_file(), f"missing {audit_path}"
    expected_audit_bytes = (json.dumps(expected_audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    assert audit_path.read_bytes() == expected_audit_bytes, "dataset_audit differs from builder output"
    return expected_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="read-only reproducibility and gold check")
    group.add_argument("--audit", action="store_true", help="read-only full audit of existing artifacts")
    args = parser.parse_args()
    rows = build()
    if args.check or args.audit:
        audit = check_artifacts(rows)
        mode = "audit" if args.audit else "check"
    else:
        write_artifacts(rows)
        audit = make_audit(rows)
        (OUT / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mode = "write"
    print(json.dumps({
        "mode": mode, "n": len(rows), "by_type": audit["by_type"],
        "reference_passed": audit["reference_audit"]["passed"],
        "exact_overlap": audit["exact_overlap"],
        "gold": f"{audit['original_sim_verify_gold']['passed']}/{audit['n']}",
        "gold_percent": audit["original_sim_verify_gold"]["percent"],
        "builder_check_passed": audit["builder_check"]["passed"],
        "audit_run_passed": audit["audit_run"]["passed"],
        "dataset_sha256": audit["dataset_sha256"], "fixtures_sha256": audit["fixtures_sha256"],
        "reference_rows": audit["reference_audit"]["rows_read"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
