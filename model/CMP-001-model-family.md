---
id: CMP-001
type: cmp
title: "Сборка моделей семейства по конфигу"
status: "active"
code_roots: [src/slm_components/model, src/slm_components/config]
implements: [AD-1, AD-8, AD-9]
---

Сборка decoder-only по YAML (RMSNorm/RoPE/GQA/SwiGLU/tied, bias=false), аналитический и фактический счёт параметров против expected_params (±2 %).
