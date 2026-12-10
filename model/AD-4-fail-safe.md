---
id: AD-4
type: ad
title: "Fail-safe: отказ модели не даёт разрешающего дефолта"
status: "Accepted"
unverifiable: "Проверяется тестами пакета: инъекция таймаута/500/битого JSON ⇒ status=unavailable, собственного разрешающего исхода нет. Статического правила на поведение отказа нет."
affects: [CMP-005]
verified_by: []
---

Таймаут, не-2xx, битый ответ ⇒ status=unavailable и эскалация; собственного разрешающего исхода у отказа нет.
Источник: ARCHITECTURE-SPINE.md, блок AD-4.
