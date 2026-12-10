---
id: NFR-006
type: nfr
title: "Валидность контрактов и отсутствие нарушений guard"
status: "accepted"
quality: reliability
verification: "валидация каждого ответа схемой; property-тесты guard в пакете кода"
affects: [CMP-005, CMP-007, INT-003]
---

валидных по схеме ответов ≥ 99,9 % на 10k прогонов; нарушений guard-инвариантов — 0 (жёсткий гейт).
