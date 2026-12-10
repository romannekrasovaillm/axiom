---
id: CMP-004
type: cmp
title: "Скоринг-ядро решений"
status: "active"
code_roots: [packages/jev/src/jev/scoring.py, packages/jev/src/jev/heads.py]
implements: [AD-2, AD-5]
---

Скоринг choice условной лог-вероятностью через LM-голову (canonical_choice_v1), головы noul и score, калибровка температуры и порогов на calib-сплите.
