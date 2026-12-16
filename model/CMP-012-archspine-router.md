---
id: CMP-012
type: cmp
title: "Гибрид-роутер (archspine-router)"
status: "proposed"
implements: [AD-20, AD-3, AD-11, AD-12, ADR-021]
affects: [CMP-005, CMP-008]
---

Планируемый code_roots: packages/archspine-router (заявляется в модели после реализации offer-27 — до появления кода не декларируется).

rules (match_type без меток) → policy v2 → model-адаптер (JAX CPU, ленивая загрузка pkl по sha256, readout logprob) → валидация каталогом grammar-mcp → конверт route_request; CLI и HTTP на 127.0.0.1; журнал маршрутизации без текста запроса. Инструмент регистрируется в MCP-сервере (packages/mcp-server) по спеке specs/mcp/route_request.tool.json.
Источник: ARCHITECTURE-SPINE.md, блок AD-20; ADR-021.
