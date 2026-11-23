---
id: ADR-072
type: adr
title: "Полный отказ от аренды GPU: обучение только на GB10, сметы в часах и кВт·ч"
status: "accepted"
affects: [CMP-005, NFR-003]
source: "docs/adr/ADR-072-polnyy-otkaz-ot-arendy-gpu-obuchenie-tolko-na.md"
---

Аренда GPU в проекте запрещена; единственный вычислительный ресурс — GB10 (Spark), одна нагрузка
за раз (AD-7). Сметы считаются в часах GB10 и кВт·ч, `usd_estimate` = 0; сравнительный прогон
против K3 на аренде недостижим — ось победы переопределена ADR-073. Инструменты аренды
(vast_watchdog, rental-preflight) удалены, C-048 снят.
