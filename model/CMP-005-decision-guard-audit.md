---
id: CMP-005
type: cmp
title: "Guard, конверт, аудит и поверхности"
status: "active"
code_roots: [packages/jev/src/jev/guard.py, packages/jev/src/jev/audit.py, packages/jev/src/jev/envelope.py, packages/mcp-server/src/mcp_server/audit.py, packages/mcp-server/src/mcp_server/provenance.py]
implements: [AD-2, AD-3, AD-4, AD-6]
---

policy pre-check, монотонный post-guard, fail-safe unavailable, append-only журнал с hash-цепочкой, три поверхности одного конверта.
