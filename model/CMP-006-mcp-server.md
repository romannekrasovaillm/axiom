---
id: CMP-006
type: cmp
title: "MCP-сервер специалиста (stdio)"
status: "active"
code_roots: [packages/mcp-server/src/mcp_server/server.py, packages/mcp-server/src/mcp_server/http_api.py, packages/mcp-server/src/mcp_server/cli.py]
implements: [AD-10, AD-11, ADR-006]
---

stdio JSON-RPC, один инструмент decide_next_step, внутрипроцессная DEC 340M, конверт AD-2, аудит AD-6; сети нет, записи в репозиторий нет.
Источник: ARCHITECTURE-SPINE.md CMP-006; детали — docs/adr/CMP-006-mcp-server.md.
