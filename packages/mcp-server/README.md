# packages/mcp-server

MCP-сервер arch-specialist: профили `arch` (6 инструментов) и `advice` (decide_next_step); валидаторы, provenance, stdio JSON-RPC.

Стек: PyTorch (единый для всего workspace; артефакт собирается одним стеком — AD-17).
Код пакета добавляется пакетом кодовому харнессу (`.arch-handoff/TASK.md`); здесь — границы и контракт пакета.
Импорт из `research/**` запрещён: исследовательский трек в поставку не входит (ADR-011 D4).
