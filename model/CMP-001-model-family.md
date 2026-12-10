---
id: CMP-001
type: cmp
title: "Сборка моделей семейства по конфигу"
status: "active"
code_roots: [[, s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, m, o, d, e, l, ,,  , s, r, c, /, s, l, m, _, c, o, m, p, o, n, e, n, t, s, /, c, o, n, f, i, g, ]]
implements: [AD-1, AD-8, AD-9]
---

Сборка decoder-only по YAML (RMSNorm/RoPE/GQA/SwiGLU/tied, bias=false), аналитический и фактический счёт параметров против expected_params (±2 %).
