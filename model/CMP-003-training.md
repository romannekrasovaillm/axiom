---
id: CMP-003
type: cmp
title: "Обучение и чекпойнтинг"
status: "active"
code_roots: [packages/slm/src/slm/train.py, configs/train]
implements: [AD-7, AD-8]
---

Цикл обучения целиком управляется конфигом; чекпойнты с keep_last; manifest.json артефакта с config/tokenizer/data sha256.
