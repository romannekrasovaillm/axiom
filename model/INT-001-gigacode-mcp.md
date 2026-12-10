---
id: INT-001
type: int
title: "GigaCode ↔ arch-specialist (stdio JSON-RPC)"
status: "proposed"
contract: specs/mcp/*.tool.json; integrations/gigacode/settings.mcp.json
affects: [CMP-006, CMP-007, CMP-008, NFR-001, NFR-012]
---

NDJSON JSON-RPC 2.0 по stdio: `initialize`, `tools/list`, `tools/call`. Инструменты адресуются как
`mcp__arch-specialist__<tool>`; сервер объявляет `includeTools`, `timeout` (3000 мс), `trust: false`.
Ошибки — только через `isError` с человекочитаемым текстом; результат ≤ 8 KB.
Отказ: агент продолжает работу без совета; повтор вызова — решение клиента, не более одного.
