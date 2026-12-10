---
id: NFR-012
type: nfr
title: "Периметр и отсутствие содержимого в журналах"
status: "accepted"
quality: security
verification: "тест попытки соединения из embedded; ревизия аудита; сканирование записей на PII"
affects: [CMP-006, INT-002, INT-003]
---

0 исходящих соединений в `embedded`; в `remote` — ровно один разрешённый хост и mTLS; содержимое входа и PII в журнале отсутствуют.
