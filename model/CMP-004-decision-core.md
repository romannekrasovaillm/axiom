---
id: CMP-004
type: cmp
title: "Скоринг-ядро решений"
status: "active"
code_roots: [src/slm_components/decision/scoring.py, src/slm_components/decision/heads.py]
implements: [AD-2, AD-5]
---

Скоринг choice условной лог-вероятностью через LM-голову (canonical_choice_v1), головы noul и score, калибровка температуры и порогов на calib-сплите.
