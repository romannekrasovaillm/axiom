---
id: CMP-010
type: cmp
title: "Пайплайн данных и манифестов"
status: "active"
code_roots: [packages/data/src/data/builder.py, packages/data/src/data/synthetic.py, data/README.md]
implements: [AD-8, AD-16, NFR-013]
---

Сборка decision-примеров по `specs/decision-example.schema.json`: редакция секретов до записи шарда,
дедупликация, проверка однотокенности метки в канонической форме, нормировка soft_target, сплиты по `family_id`,
отчёт `rejected_examples`. Манифест несёт sha256 шардов и происхождение; содержимое в git не попадает.
