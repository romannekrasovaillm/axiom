---
id: ADR-012
type: Внешний опыт MiniMax-M4 и Nanbeige4.3-3B: что берём и что отвергаем
title: "adr"
status: "Accepted"
affects: [CMP-003, CMP-004, AD-19]
verified_by: [C-52]
---

Дёшево входят WSD, qk_norm/z_loss-тумблеры, eps, фильтрация данных, температура по семьям, запрет label_smoothing+soft; E1–E5 — абляции; MoE/MSA2/словарь 166k/QAT/API-дистилляция отвергнуты.
