---
id: AD-18
type: "ad"
title: "Границы монорепозитория совпадают с границами артефакта"
status: "Accepted"
unverifiable: "Проверяется dependency_direction с первым кодом и раздельными CI-джобами; артефактные правила C-50…C-54 страхуют структуру."
affects: [CMP-011, ADR-011]
verified_by: [C-50, C-52]
---

У корня нет продуктового кода; packages/** не импортирует research/**; вероятность считается только в packages/jev; схемы — только в specs/**.
