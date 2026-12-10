---
id: AD-11
type: ad
title: "MCP-инструмент без побочных эффектов"
status: "Accepted"
unverifiable: "Поведение интеграции проверяется тестами A-2/B-2/B-3 в пакете 2 и отчётами evals/gigacode-*.json; артефактные правила C-24…C-28 страхуют только форму конфигов и контракта."
affects: [CMP-006, ADR-006]
verified_by: [C-26, C-27, C-28]
---

Инструмент read-only, stateless, без сети и записи в репозиторий, ответ ≤ 8 KB, ошибки только через isError с человекочитаемым текстом.
Источник: ARCHITECTURE-SPINE.md AD-11; детали — docs/adr/AD-11-mcp-tool-no-side-effects.md.
