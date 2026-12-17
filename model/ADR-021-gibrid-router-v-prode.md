---
id: ADR-021
type: adr
title: "Гибрид-роутер АрхСпайна в проде: инструмент route_request — правила по умолчанию, модель за флагом, выбор только в закрытом каталоге"
status: "Accepted"
date: 2026-12-16
affects: [AD-20, CMP-012, CMP-008]
verified_by: []
---

Новый decision-инструмент route_request (advisory, без сети и записи): тип совпадения правил без меток (prohibited | explicit | inferred | no_match); политика v2; трёхсидовый гейт D7 17.12.2026 **пройден** (`training/results/router_gate_3seed.json` passed=1: abstain 0.9238 на 35, abstain_ext 0.8431 на 17, overall hybrid 0.9771, вред 0.667, hard +93.94 п.п.; сиды hard1-s1337/extfix4-s2027/hard1-s31337); `router.mode: hybrid` включён, откат — флаг `router.mode: rules`; локальный HTTP-сервис модели 127.0.0.1:8793 и HttpModelClient (transport http, loopback, таймаут, fail-safe); readout logprob по первому токену и имени инструмента; пороги θ=0.75/θ_noul=0.25 из калибровки `ax199-hard1-s1337-calib-v1-f600bbb5` (ECE noul 0.1046 / confidence 0.0949 — цель NFR-Q2 0.05 не достигнута, открытый разрыв); артефакт `training/runs/ax199-hard1-s1337.pkl` sha256 `f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86` вне git, пин axiom `c4e5cad8`; латентность RTX 4080: правила p95 4.658 мс, модель p50 452.608 / p95 469.661 мс; E2E hybrid подтверждён через `spine mcp call`.
Поправка 6 (17.12.2026): ADR принят владельцем; «ckpt1658» — имя финального рецепта SFT, фактическая база цепочек — чекпойнт `step-00001665` претрейна (шаги 1659–1664 с lr = 0, веса те же, что на шаге 1658; ADR-019); три сида гейта — разные цепочки (hard1-s1337 ← extfix4-s1337; extfix4-s2027 ← extfix-s2027; hard1-s31337 ← extfix7-s31337), роль-оценку гейт не меряет (r4_findings: 16/16, 0/16, 0/16). Открыто: WRITE-запреты правил не содержат «удали/удалить/delete/rm/отключи» — такие формулировки в hybrid уходят в модель и возвращаются с `escalate = true`, но `status = ok`; решение за владельцем.

Источник: docs/adr/ADR-021-gibrid-router-arhspayna-v-prode-instrument-route.md; инвариант — AD-20.
