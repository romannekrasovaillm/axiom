---
id: NFR-001
type: nfr
title: "Латентность decision-инструмента MCP"
status: "accepted"
quality: performance
verification: "замер p95/p99 на 1000 вызовах в evals/arch-specialist-report.json; тест V-5"
affects: [CMP-008, INT-001]
---

p95 ≤ 300 мс, p99 ≤ 400 мс при входе ≤ 2k токенов и ≤ 32 кандидатах, батч 1.
