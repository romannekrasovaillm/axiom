---
id: CMP-011
type: "cmp"
title: "Workspace и границы пакетов"
status: "active"
code_roots: [packages, research/jev-jax/pyproject.toml, pyproject.toml]
implements: [AD-18, ADR-011]
---

Пять пакетов поставки (slm, jev, mcp-server, data, eval) в одном uv-workspace и исследовательский трек с отдельным lock; границы импортов проверяются fitness и CI.
