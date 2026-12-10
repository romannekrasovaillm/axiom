---
id: INT-006
type: int
title: "Рантайм ↔ реестр артефактов"
status: "proposed"
contract: docs/adr/ADR-005; deploy/arch-specialist.container.yaml
affects: [CMP-009, NFR-011, NFR-012]
---

Веса и манифест монтируются read-only; при старте сверяется `weights_sha256` из манифеста.
Запись в каталог версии запрещена; откат — смена указателя `current.yaml` (≤ 60 с).
Отказ: подмена весов ⇒ отказ старта (`refuse_start`), а не «работа с тем, что есть».
