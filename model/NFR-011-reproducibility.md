---
id: NFR-011
type: nfr
title: "Воспроизводимость артефактов и откат"
status: "accepted"
quality: reliability
verification: "сравнение uv.lock с графом импортов; проверка манифеста; прогон откат/возврат"
affects: [CMP-009, INT-004, INT-006]
---

100 % зависимостей в локе; манифест полон (weights/config/tokenizer/data sha256, лицензия базы); откат версии ≤ 60 с.
