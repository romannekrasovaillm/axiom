---
id: INT-005
type: int
title: "GigaCode ↔ OpenAI-совместимый endpoint (сценарий A)"
status: "proposed"
contract: integrations/gigacode/settings.openai.json; specs/systemone.schema.json
affects: [CMP-005, NFR-003, NFR-006]
---

`/v1/models`, `/v1/chat/completions` со SSE-стримингом, `tool_calls`, `usage`; ошибки — честными кодами,
без «тихой обрезки». Роль: конформный стенд артефакта и путь подключения главной банковской модели (ADR-006).
Отказ: недоступность endpoint ⇒ агент не работает в этом режиме; decision-tools остаются доступны через MCP.
