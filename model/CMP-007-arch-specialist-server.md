---
id: CMP-007
type: cmp
title: "Сервер arch-specialist: 4 инструмента, валидаторы, provenance"
status: "active"
code_roots: [packages/mcp-server/src/mcp_server/server.py, packages/mcp-server/src/mcp_server/tools, packages/mcp-server/src/mcp_server/backends, packages/mcp-server/src/mcp_server/validators]
implements: [AD-12, AD-13, AD-14]
---

stdio MCP-сервер: draft_adr, check_architecture_constraint, classify_change_significance, propose_diagram_fragment; валидаторы в сервере; сеть none в embedded.
Источник: ARCHITECTURE-SPINE.md CMP-007; детали — docs/adr/CMP-007-arch-specialist-server.md.
