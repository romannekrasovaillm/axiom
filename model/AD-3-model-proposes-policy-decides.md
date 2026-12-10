---
id: AD-3
type: ad
title: "Модель предлагает — политика решает; guard монотонен"
status: "Accepted"
unverifiable: "Проверяется тестами пакета walking skeleton: guard-монотонен, «policy deny не пробивается моделью». Артефактного fitness-правила нет — поведение рантайма не видно статическому анализу файлов."
affects: [CMP-004, CMP-005]
verified_by: []
---

policy pre-check до модели, post-guard может только понизить решение до abstain/escalate; повышающего пути нет.
Источник: ARCHITECTURE-SPINE.md, блок AD-3.
