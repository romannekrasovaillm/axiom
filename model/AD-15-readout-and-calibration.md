---
id: AD-15
type: ad
title: "Вероятность только из откалиброванного чтения, происхождение видно"
status: "Accepted"
unverifiable: "Поведение проверяется тестами V-7…V-11 в пакете 3; артефактные правила страхуют форму контракта и наличие полей."
affects: [CMP-008, ADR-008]
verified_by: [C-39, C-40, C-41, C-42]
---

Каждый decision-ответ несёт readout, calibration_id, noul_probability, escalate, thresholds_used; детерминированные поля вычисляет код; смешивать readout внутри decision_type запрещено.
Источник: ARCHITECTURE-SPINE.md AD-15; детали — docs/adr/AD-15-readout-and-calibration.md.
