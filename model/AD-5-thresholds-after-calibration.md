---
id: AD-5
type: ad
title: "Пороги — только после калибровки на своём корпусе"
status: "Accepted"
affects: [ADR-003, ADR-004]
verified_by: [C-8, C-9]
---

Каждый порог объявляет calibration_report и threshold_source; переобучение модели аннулирует пороги.
Источник: ARCHITECTURE-SPINE.md, блок AD-5.
