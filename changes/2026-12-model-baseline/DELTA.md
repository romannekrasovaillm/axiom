# Дельта: 2026-12-model-baseline

- Route: Critical (ADR-001…ADR-012: семейство 200–500M, decision-модель, два контура, монорепозиторий)
- Created: 2026-12-10
- Baseline: `d203d97` (переименование slm-components → jev-slm)
- Статус: модель архитектуры (SYS/CMP/INT/NFR/AD/ADR) приведена к монорепозиторию и к решениям ADR-006…ADR-012.
  Кода в поставке пока нет: walking skeleton собирается пакетами харнесса, приёмка — по пост-гейту.
- Решения: `docs/adr/ADR-006-*` … `docs/adr/ADR-012-*`; спайн `ARCHITECTURE-SPINE.md` AD-1…AD-19; правила `CONSTRAINTS.yaml` C-1…C-54.

## Проблема

Модель архитектуры менялась десятком коммитов подряд (системы, интеграции, НФТ, инварианты, решения по стекам
и по внешнему опыту), но не была оформлена как дельта. Гейт приёмки видит правки защищённых файлов модели без
активной дельты и помечает прогоны красными — независимо от качества работы исполнителя.

## ADDED / CHANGED

Файлы модели, входящие в эту дельту:

- `model/AD-10-specialist-not-main-model.md`
- `model/AD-11-mcp-tool-no-side-effects.md`
- `model/AD-12-tool-validated-or-fail.md`
- `model/AD-13-provenance-required.md`
- `model/AD-14-output-is-data.md`
- `model/AD-15-readout-and-calibration.md`
- `model/AD-16-label-position-single-readout.md`
- `model/AD-17-single-build-stack.md`
- `model/AD-18-monorepo-boundaries.md`
- `model/AD-19-external-experience-gate.md`
- `model/ADR-010-dva-kontura-obucheniya.md`
- `model/ADR-011-monorepo-jev-slm.md`
- `model/ADR-012-vneshniy-opyt.md`
- `model/CMP-011-workspace-and-boundaries.md`
- `model/INT-001-gigacode-mcp.md`
- `model/INT-002-model-backend.md`
- `model/INT-003-audit-log.md`
- `model/INT-004-training-data.md`
- `model/INT-005-openai-endpoint.md`
- `model/INT-006-artifacts-mount.md`
- `model/INT-007-platform-rules.md`
- `model/NFR-015-option-order-stability.md`
- `model/NFR-016-retention-after-decision-sft.md`
- `model/NFR-017-cross-stack-parity.md`
- `model/NFR-018-uma-memory-metric.md`
- `model/ADR-013-defolty-baseline.md` — дефолты обучения и чтения по итогам baseline-прогона (ADR-013)
- `model/CMP-001-model-family.md`, `model/CMP-002-tokenizer.md`, `model/CMP-003-training.md`,
  `model/CMP-005-decision-guard-audit.md`, `model/CMP-006-mcp-server.md`, `model/CMP-008-decision-tools.md`,
  `model/CMP-009-artifacts-registry.md` — `code_roots` приведены к реальной раскладке кода (файлы вместо
  каталогов и несуществующих модулей: `slm/model` → `slm/model.py` и т.п.)

## Проверка дельты

- Числа, на которых основаны решения: `evals/decision-training-report.json`, `evals/parity-report.json`,
  `evals/corpus-report.json`, `evals/mcp-smoke-report.json`, `evals/nfr-report.json`.
- Открытые дефекты измерительного контура зафиксированы в `evals/mcp-smoke-report.json#/findings`
  (MCP-1…MCP-3) и `evals/corpus-report.json#/findings` (CORP-1, CORP-2).

## Не входит

- Код пакетов (`packages/**`) — собирается пакетами кодового харнесса, дельта модели его не описывает.
- Данные и веса (`data/**`, `artifacts/**`) — вне git по AD-7.
