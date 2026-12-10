---
id: ADR-009
type: adr
title: "Обучение decision-модели с нуля: цель, noul, калибровка, запрет skew"
status: "Accepted"
affects: [AD-16, CMP-004]
verified_by: [C-45, C-46, C-48]
---

PyTorch, точки бюджета 32M/340M, две цели (canonical_choice | label_token_ce), noul >= 15% в train, сплиты по семьям, temperature scaling на calib, test только real/frozen.
Источник: ARCHITECTURE-SPINE.md ADR-009; детали — docs/adr/ADR-009-obuchenie-decision-s-nulya.md.
