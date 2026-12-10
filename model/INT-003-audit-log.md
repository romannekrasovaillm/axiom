---
id: INT-003
type: int
title: "arch-specialist ↔ append-only журнал решений"
status: "proposed"
contract: docs/spec/decision-model.md §6
affects: [CMP-005, NFR-006, NFR-012]
---

Локальный JSONL: `seq`, `prev_hash`, `hash = sha256(canonical_json(record))`, `state_digest`, версии
модели/политики/схемы, `reason_code`, `latency_ms`, `response_sha256`. Содержимое входа и персональные
данные не пишутся; исправление — запись-компенсация, а не редактирование.
Отказ: журнал недоступен ⇒ сервер не стартует и не отвечает (аудит не опционален).
