---
id: INT-002
type: int
title: "arch-specialist ↔ бэкенд модели (embedded | закрытый канал)"
status: "proposed"
contract: docs/spec/arch-specialist-tools.md §4
affects: [CMP-007, CMP-008, NFR-004, NFR-008, NFR-012]
---

`embedded` — модель инстанцируется в процессе сервера, сети нет вовсе (режим по умолчанию).
`remote` — один внутренний хост, mTLS, таймаут ≤ 3 с, бюджеты токенов. Контракт инструментов от режима
не зависит; режим и адрес видны в `provenance.transport_mode`.
Отказ: недоступность бэкенда ⇒ `model_unavailable`, инструмент возвращает совет недоступным.
