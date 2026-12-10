---
id: NFR-003
type: nfr
title: "Латентность решения по HTTP (сценарий A)"
status: "accepted"
quality: performance
verification: "замер p50/p95/p99 в evals/nfr-report.json (NFR-D1/D2 docs/spec/nfr.md)"
affects: [CMP-005, INT-005]
---

p95 ≤ 800 мс, p99 ≤ 1200 мс при |choices| ≤ 8 и входе ≤ 2k токенов.
