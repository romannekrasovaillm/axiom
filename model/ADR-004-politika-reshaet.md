---
id: ADR-004
type: adr
title: "Разделение «модель предлагает — политика решает» и детерминированный конверт"
status: "Accepted"
affects: [CMP-005, AD-3, AD-4, AD-6]
verified_by: [C-7, C-8]
---

Порядок state → pre-check → model → guard → конверт → аудит, fail-safe без разрешающего дефолта.
Источник: ARCHITECTURE-SPINE.md ADR-004; детали и альтернативы — docs/adr/ADR-004-politika-reshaet.md (для ADR).
