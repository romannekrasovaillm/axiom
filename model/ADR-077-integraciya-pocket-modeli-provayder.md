---
id: ADR-077
type: adr
title: "Интеграция pocket-модели в ArchSpine: провайдер kind=pocket, каскад local-first с механическим гейтом, shadow-фаза и абляции по ролям"
status: "proposed"
affects: [CMP-006, CMP-003]
source: "docs/adr/ADR-077-integraciya-pocket-modeli-v-archspine-provayder.md"
---

Интеграция pocket-модели в ArchSpine идёт каскадом local-first: шаг роли обслуживает pocket, если её
выход проходит механический гейт роли; иначе — эскалация на хост-модель, и в вердикт попадает только
то, что проверила механика (AD-2, AD-15). Провайдер `kind="pocket"` в `LlmRegistry::build`, перенос
`seed`, constrained decoding для R2 — правки чужого продукта, они названы в §5 ADR-070 и здесь
разрешаются к реализации. Пока провайдер не реализован, работает shadow-фаза: вывод модели
записывается кассетой и не участвует в вердикте. Абляции — по ролям, бюджет пре-регистрирован
(ADR-078: `sft_roles` в `stage_set v2`, 24 GB10-часа, сначала R2, затем микс ролей). Expiry: без
начала shadow-фазы до 2027-03-31 решение пересматривается.
