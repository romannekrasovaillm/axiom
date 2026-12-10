---
id: ADR-011
type: "adr"
title: "Монорепозиторий Jev+SLM: два build-root, пакеты по возможностям"
status: "Accepted"
affects: [CMP-011, AD-18]
verified_by: [C-50, C-51, C-52]
---

packages/* — PyTorch-контур поставки (один lock); research/jev-jax — JAX-трек с отдельным lock; общие specs/configs/policies/evals/model/docs.
