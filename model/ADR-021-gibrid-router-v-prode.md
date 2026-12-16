---
id: ADR-021
type: adr
title: "Гибрид-роутер АрхСпайна в проде: инструмент route_request — правила по умолчанию, модель за флагом, выбор только в закрытом каталоге"
status: "Proposed"
date: 2026-12-16
affects: [AD-20, CMP-012, CMP-008]
verified_by: []
---

Новый decision-инструмент route_request (advisory, без сети и записи): тип совпадения правил без меток (prohibited | explicit | inferred | no_match); политика v2; router.mode = rules (гейт D7 на 3 сидах ckpt1658 провален по abstain: 0.6667 < 0.80 на 35, abstain_ext 0.3137; hybrid выключен); локальный HTTP-сервис модели 127.0.0.1:8793 и HttpModelClient (transport http, loopback, таймаут, fail-safe); readout logprob по первому токену и имени инструмента; пороги θ/θ_noul из калибровки (ECE noul 0.0522 / confidence 0.0510); артефакт ax199-final-s1337.pkl по sha256 ba6f1114… вне git, пин axiom c4e5cad8.
Источник: docs/adr/ADR-021-gibrid-router-arhspayna-v-prode-instrument-route.md; инвариант — AD-20.
