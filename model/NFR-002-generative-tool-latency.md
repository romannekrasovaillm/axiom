---
id: NFR-002
type: nfr
title: "Латентность generative-инструмента MCP"
status: "accepted"
quality: performance
verification: "замер на 200 вызовах draft_adr / propose_diagram_fragment; тест V-5"
affects: [CMP-007, INT-001]
---

p95 ≤ 1500 мс для черновика ADR и фрагмента диаграммы при входе ≤ 4k токенов; вывод ≤ 8 KB.
