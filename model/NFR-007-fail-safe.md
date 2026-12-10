---
id: NFR-007
type: nfr
title: "Fail-safe без разрешающего дефолта"
status: "accepted"
quality: security
verification: "инъекция таймаута/500/битого JSON на 100 прогонов; тест B-3"
affects: [CMP-005, INT-002]
---

100 % отказов дают `unavailable`/`isError`; ни одного разрешающего исхода из отказа.
