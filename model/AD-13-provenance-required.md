---
id: AD-13
type: ad
title: "Provenance в каждом ответе инструмента"
status: "Accepted"
affects: [CMP-007, ADR-007]
verified_by: [C-32, C-34]
---

model_version (хеш весов), checkpoint_date, data_mix_id, tokenizer_sha256, decoding, validators_run, deterministic_fields, response_sha256.
Источник: ARCHITECTURE-SPINE.md AD-13; детали — docs/adr/AD-13-provenance-required.md.
