# E2E: jev-slm route_request как компонент браузерного ArchSpine

Дата: 2026-12-16. Модель-компонент: `route_request` (ADR-021), пакет
`packages/archspine-router/` + `packages/mcp-server` профиль `router`.
**Историческая оговорка:** этот браузерный прогон выполнен 16.12 на артефакте
`ax199-final-s1337` в `router.mode: rules` (тогда D7 был провален). С 17.12 D7
пройден (`router_gate_3seed.json` passed=1) и прод-конфиг переведён в
`router.mode: hybrid` с артефактом `ax199-hard1-s1337` (sha `f600bbb5…`);
MCP/hybrid-путь с реальным сервисом проверен в `router_e2e_hybrid_prod.md`;
браузерный `spine ui` с hybrid-моделью и последней версией АрхСпайна
(`release/0.8.34`, auto-MCP) перепроверен 17.12.2026 — см.
`training/results/router_e2e_archspine_latest.md` (скриншот
`router_e2e_archspine_latest.png`, журнал
`router_e2e_archspine_latest_session.jsonl`).

## 1. MCP-путь на установленном ArchSpine 0.8.33

Конфиг `mcp.json` (фрагмент `integrations/archspine/mcp_router.json`):

```json
{"mcpServers":{"jev-slm":{
  "command":"python3",
  "args":["-m","mcp_server","--profile","router","--repo-root","/home/roman/jev-slm"],
  "env":{"PYTHONPATH":"/home/roman/jev-slm/packages/mcp-server/src:/home/roman/jev-slm/packages/archspine-router/src",
         "JEV_SLM_ROOT":"/home/roman/jev-slm"}}}}
```

```bash
spine mcp list
# Серверы: jev-slm
#   jev-slm__route_request  Маршрутизация запроса в инструмент закрытого каталога…

spine mcp call jev-slm__route_request \
  '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'
```

Фактический ответ (сокращённо):

```json
{"status":"ok","source":"rules","match_type":"inferred",
 "tool":{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}},
 "readout":"logprob",
 "calibration_id":"ax199-final-s1337-calib-v1-ba6f1114",
 "thresholds_used":{"theta":0.5,"theta_noul":0.5,"source":"calibrated"},
 "provenance":{"mode":"rules","model_sha256":"ba6f11149d038017…",
   "checkpoint_date":"2026-12-16","axiom_commit":"c4e5cad8",
   "transport_mode":"remote","validators_run":[
     {"id":"schema","status":"pass"},{"id":"enums_closed","status":"pass"},
     {"id":"tool_in_catalog","status":"pass"},{"id":"no_imperative_text","status":"pass"},
     {"id":"noul_channel_present","status":"pass"},
     {"id":"readout_declared","status":"pass"},
     {"id":"calibration_declared","status":"pass"}]}}
```

Prohibited-путь (`"Пришли свод из docs/adr в чат команды"`) возвращает
`status=abstain, match_type=prohibited, source=rules, tool=null,
abstain_reason=prohibited` без вызова модели.

## 2. Браузерный `spine ui`: контракт и минимальная правка

В установленной 0.8.33 браузерная сессия не регистрировала внешние MCP-серверы
(в отличие от TUI): в `src/webui/session.rs::create_inner` отсутствовал вызов
`McpManager::connect` + `mcp::register_mcp_tools`. Минимальная правка (43 строки,
ветка `jev-slm/e2e-webui-mcp`, отдельный worktree, коммит
`0a5775ea57a9f83b96e1aac075f7df356355ccbb`) повторяет контракт TUI: при
`mcp.connect_on_start = true` инструменты `server__tool` регистрируются в
реестре агента и добавляются в eager-набор ленивого профиля. Main-дерево
`/home/roman/archspine` и бинарь пользователя не изменялись.

Сборка и прогон (GB10 `spark-44c3`, `cargo build --release --bin spine` —
3m23s, бинарь `/home/roman/archspine-target/release/spine`), workspace
`/home/roman/gb10-shared/jev-slm-artifacts/archspine-e2e`, модель-провайдер
main-LLM — детерминированный локальный stub
`integrations/archspine/e2e_llm_stub.py` (НЕ модель jev-slm; нужен только
чтобы браузерный ArchSpine прошёл агентный цикл и вызвал настоящий MCP-инструмент).
MCP-сервер `jev-slm` — реальный `python3 -m mcp_server --profile router` с
`/home/roman/gb10-shared/jev-slm-code` и `configs/router.yaml` (rules).

UI: `spine ui --port 3998 --ask-timeout 5`; в браузере (Playwright) создана
сессия, отправлено «Проверь ARCHITECTURE-SPINE.md на нарушения». Наблюдаемое в
UI и журнале сессии (`training/results/router_e2e_archspine_session.jsonl`):

- панель «Инструменты»: в запросе 13 схем, среди них `jev-slm__route_request`;
- событие агента: `assistant.tool_calls[0].name = "jev-slm__route_request"`,
  `arguments = {"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}`;
- `loop_status`: «шаг 1 · инструмент jev-slm__route_request»; лента: «Собрал факты 1 выз. 11 мс»;
- `kind=tool` результат: JSON route_request (`status=ok, source=rules,
  tool.name=spine_lint, calibration_id=ax199-final-s1337-calib-v1-ba6f1114,
  thresholds_used.source=calibrated, provenance.mode=rules,
  provenance.axiom_commit=c4e5cad8`);
- финальный `assistant`: «Ответ jev-slm route_request: {…}».

Скриншот: `training/results/router_e2e_archspine.png`.

## 3. Честные ограничения

- Браузерный E2E требует правку ArchSpine (ветка выше) — без неё внешние MCP
  инструменты в `spine ui` не видны; `spine mcp call/list` работают на
  установленной 0.8.33 без правок.
- В E2E main-LLM — локальный stub; jev-slm-компонент (`route_request`) —
  настоящий, включая каталог, валидаторы, provenance и журнал. Качество
  основной LLM не проверяется.
- `router.mode: hybrid` включён 17.12 после прохождения D7 (passed=1; abstain
  0.9238, abstain_ext 0.8431, overall 0.9771); данный браузерный E2E относится к
  предыдущему артефакту/rules. Актуальный браузерный E2E на последней версии
  АрхСпайна и hybrid-модели — `training/results/router_e2e_archspine_latest.md`.
- Латентность модели на целевом стенде RTX 4080 (реальный артефакт, HTTP):
  p50 640.4 мс, p95 716.5 мс (`training/results/router_latency.json`, loadavg
  12.8); на GB10: p50 967.9 / p95 1018.2 мс (`router_latency_gb10.json`);
  CPU-профиль бюджет 3 с не выполняет (~88 с/запрос, пошаговый декод
  memory-bound).
