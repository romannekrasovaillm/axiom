---
id: AD-12
type: ad
title: "Инструмент возвращает валидированный артефакт или явный FAIL"
status: "Accepted"
unverifiable: "Поведение проверяется тестами V-1…V-6 и T-1/T-2 в пакете 3; артефактные правила страхуют только форму контрактов."
affects: [CMP-007, ADR-007]
verified_by: [C-31]
---

status=ok только при прохождении всех валидаторов; при провале — invalid + violations, артефакт не отдаётся как пригодный.
Источник: ARCHITECTURE-SPINE.md AD-12; детали — docs/adr/AD-12-tool-validated-or-fail.md.
