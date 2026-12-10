---
id: CMP-001
type: cmp
title: "Сборка моделей семейства по конфигу"
status: "active"
code_roots: [packages/slm/src/slm/model.py, packages/slm/src/slm/config.py]
implements: [AD-1, AD-8, AD-9]
---

Сборка decoder-only по YAML (RMSNorm/RoPE/GQA/SwiGLU/tied, bias=false), аналитический и фактический счёт параметров против expected_params (±2 %).
