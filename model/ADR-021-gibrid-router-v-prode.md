---
id: ADR-021
type: adr
title: "Гибрид-роутер АрхСпайна в проде: инструмент route_request — правила по умолчанию, модель за флагом, выбор только в закрытом каталоге"
status: "Proposed"
date: 2026-12-16
affects: [AD-20, CMP-012, CMP-008]
verified_by: []
---

Новый decision-инструмент route_request (advisory, без сети и записи): тип совпадения правил без меток (prohibited | explicit | inferred | no_match); политика v2; router.mode = rules по умолчанию, hybrid — после гейта D7 на 3 сидах ckpt1658; readout logprob, threshold_source pending_calibration; артефакт модели по sha256 вне git, пин axiom c4e5cad8.
Источник: docs/adr/ADR-021-gibrid-router-arhspayna-v-prode-instrument-route.md; инвариант — AD-20.
