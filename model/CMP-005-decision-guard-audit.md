---
id: CMP-005
type: cmp
title: "Guard, конверт, аудит и поверхности"
status: "active"
code_roots: [src/slm_components/decision/guard.py, src/slm_components/decision/audit.py, src/slm_components/decision/envelope.py, src/slm_components/api]
implements: [AD-2, AD-3, AD-4, AD-6]
---

policy pre-check, монотонный post-guard, fail-safe unavailable, append-only журнал с hash-цепочкой, три поверхности одного конверта.
