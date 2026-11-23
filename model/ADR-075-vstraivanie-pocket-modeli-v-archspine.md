---
id: ADR-075
type: adr
title: "Встраивание pocket-модели в ArchSpine через OpenAI-совместимый фасад без правок Rust"
status: "proposed"
affects: [CMP-006, INT-001]
source: "docs/adr/ADR-075-vstraivanie-pocket-modeli-v-archspine-cherez.md"
---

Мост `tools[] ↔ <tool_call>` живёт в своём сервере `env/pocket_server.py`; ArchSpine подключается
записью `[models.axiom-pocket]` (generic OpenAI-compat, `src/llm.rs:556-580`) — правки Rust не нужны.
Мост fail-closed: неразобранный вызов → пустой `tool_calls`; `stream=true` и вход >8192 → честные 400.
Shadow — кассетой `SPINE_RECORD_CASSETTE` / `kind="replay"`. Правки `kind="pocket"` и `seed` в Rust
отложены до режима assist (ADR-070 п.5).
