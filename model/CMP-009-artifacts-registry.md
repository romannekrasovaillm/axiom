---
id: CMP-009
type: cmp
title: "Реестр артефактов и откат версий"
status: "active"
code_roots: [packages/slm/src/slm/registry.py]
implements: [AD-7, NFR-011]
---

Каталог `artifacts/<model_id>/<version>/` с манифестом (weights/config/tokenizer/data sha256, база и лицензия),
неизменяемый после публикации, и указатель `artifacts/current.yaml` как единственная точка отката.
Старт рантайма сверяет хеш весов с манифестом и при расхождении отказывается стартовать.
