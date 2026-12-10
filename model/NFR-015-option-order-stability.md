---
id: NFR-015
type: "nfr"
title: "Устойчивость к порядку вариантов (letter-readout)"
status: "accepted"
quality: quality
verification: "тест перестановки опций: accuracy/ECE при перемешанном порядке, отчёт evals/decision-training-report.json"
affects: [CMP-004, CMP-008]
---

Δaccuracy ≤ 2 п.п. и ΔECE ≤ 0,02 при перемешивании опций; иначе для этого decision_type используется order-invariant canonical_choice.
