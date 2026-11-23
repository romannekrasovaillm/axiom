---
id: AD-14
type: ad
title: "Контракт ролей и OpenAI-моста — один файл, три потребителя"
status: "PROPOSED"
affects: [CMP-006]
verified_by: []
unverifiable: "механический страж «схема ↔ генератор ↔ сервер ↔ приёмка» ставится вместе с приёмкой 3-дневного среза (ADR-074 A5–A7); до этого контракт проверяется тестами пакетов H1/H2, отдельного правила CONSTRAINTS нет"
source: "docs/adr/ADR-074-3-dnevnyy-srez-axiom-arch-poleznost-ranshe.md, docs/adr/ADR-075-vstraivanie-pocket-modeli-v-archspine-cherez.md"
---

- **Binds**: `docs/specs/role-sft-v1.schema.json` ↔ `tools/build_role_sft.py` ↔ `env/pocket_server.py` ↔ `tools/eval_roles.py` ↔ кассета ArchSpine
- **Prevents**: расхождение формата между тремя независимыми исполнителями, при котором «модель не умеет роль» на самом деле означает «контракт разъехался»
- **Rule**: единственный источник формата — схема `axiom/role-sft-v1`; R9 — 4 поля, enum `complete|partial|blocked`; R4 — `finding_id` ∈ машинный отчёт, `quote` строгая подстрока ≥20 символов, `ru_comment` ≤200; R2 — `{name,arguments}` или `null`. Потребители не добавляют полей и не терпят чужой формат молча. Смена формата — `role-sft-v2` + дельта
- **Статус**: [PROPOSED]
