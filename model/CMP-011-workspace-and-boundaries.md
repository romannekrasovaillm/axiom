---
id: CMP-011
type: Workspace и границы пакетов
title: "cmp"
status: "active"
code_roots: [packages, research/jev-jax/pyproject.toml, pyproject.toml]
implements: [AD-18, ADR-011]
---

Пять пакетов поставки (slm, jev, mcp-server, data, eval) в одном uv-workspace и исследовательский трек с отдельным lock; границы импортов проверяются fitness и CI.
