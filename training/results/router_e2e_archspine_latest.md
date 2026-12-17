# E2E: jev-slm route_request в последней версии АрхСпайна (WebUI, auto-MCP)

Дата: 2026-12-17. Версия АрхСпайна: ветка `release/0.8.34`, коммит
`fa01a64b` (в этой версии есть авто-MCP в WebUI/TUI:
`AgentSession::with_mcp_auto`, `src/webui/session.rs`; ветка также содержит
смерженный патч `0a5775ea` и фикс дублирования `963e74c9`; отдельный патч для
0.8.31/0.8.33 остаётся историческим). Бинарь собран из чистого
worktree `jev-slm-latest-20261217` в `/home/roman/archspine-target-0834/release/spine`
(sha256 `beb40df0554b31d3278a7d1824e49bb5adec3fa5ee77c093192d61457033f621`),
установлен в `/home/roman/.local/bin/spine` (бэкап старого:
`/home/roman/.local/bin/spine.bak-20261217-pre-latest`, sha256
`143e416359df04ae7d99aaaf204b98df282b78976f9c779f4723de5f30783c67`).
`spine --version` по-прежнему печатает `0.8.33` (версия в Cargo.toml ветки
поднимается на релизе), но содержит auto-MCP и Playwright-MCP 0.8.34.

Модель/сервис: `configs/router.yaml` — `router.mode: hybrid`,
`model.transport: http`, endpoint `http://127.0.0.1:8793/generate`,
артефакт `training/runs/ax199-hard1-s1337.pkl` sha256
`f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`,
калибровка `ax199-hard1-s1337-calib-v1-f600bbb5` (θ=0.75, θ_noul=0.25),
Axiom `c4e5cad8`. На момент прогона сервис запущен и `/health` → `status=ok,
loaded=true, model_sha256=f600bbb5…`.

## 1. Конфигурация интеграции

- В `~/.arch-harness/mcp.json` добавлен сервер `jev-slm`
  (`python3 -m mcp_server --profile router --repo-root /home/roman/jev-slm`,
  `PYTHONPATH` и `JEV_SLM_ROOT`); бэкап:
  `~/.arch-harness/mcp.json.bak-20261217-0334`.
- В `~/.config/arch-harness/config.toml` включено `[mcp] connect_on_start = true`
  (бэкап: `config.toml.bak-20261217-0334`) — без этого latest WebUI/TUI
  подключает только встроенный Playwright.
- Устаревший `open-design` в `~/.arch-harness/mcp.json` помечен `disabled: true`:
  его MCP-сервер не отвечает (нет sidecar-сокета) и с `connect_on_start = true`
  блокировал первый ход/`spine mcp call` на 60 с. После этого вызов занимает
  ~6.6 с; при необходимости запись можно включить обратно, подняв OpenDesign.
- Локальный шаблон конфига: `integrations/archspine/mcp_router.json`,
  `integrations/archspine/arch-harness.mcp.jev-slm.toml`.

## 2. CLI последней версии

`spine mcp list --offline` видит `jev-slm` (`python3`). Живой вызов установленным
`/home/roman/.local/bin/spine mcp call jev-slm__route_request`:

```json
{
 "status": "ok",
 "source": "model",
 "match_type": "inferred",
 "tool": {
  "arguments": {
   "path": "ARCHITECTURE-SPINE.md"
  },
  "name": "spine_lint"
 },
 "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5",
 "thresholds_used": {
  "source": "calibrated",
  "theta": 0.75,
  "theta_noul": 0.25
 },
 "readout": "logprob",
 "provenance": {
  "mode": "hybrid",
  "transport_mode": "remote",
  "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86",
  "axiom_commit": "c4e5cad8",
  "latency_ms": 512.439,
  "model_id": "ax199-hard1-s1337",
  "data_mix_id": "sft-A-turnkey:abstain_hard_replay.jsonl:f3752ad07ca7"
 }
}
```
(полный ответ — в `training/results/router_e2e_hybrid_prod.md`, там же fail-safe
`unavailable/model_unavailable` при остановленном сервисе и `prohibited → abstain`
от правил).

## 3. Браузерный WebUI E2E (последняя версия, auto-MCP)

Стенд: `spine ui --config /tmp/jev-latest-e2e/arch-harness.toml --workspace
/tmp/jev-latest-e2e/workspace --port 3999 --ask-timeout 5`; main-LLM —
детерминированный stub `integrations/archspine/e2e_llm_stub.py` (НЕ модель
jev-slm; нужен только чтобы ArchSpine прошёл агентный цикл и вызвал
MCP-инструмент). MCP-сервер `jev-slm` и модель — настоящие (реальный HTTP-сервис
на 8793). В `arch-harness.toml` — `connect_on_start=true`, `servers_file` только
с jev-slm, `playwright=false`.

Наблюдаемые события (`training/results/router_e2e_archspine_latest_session.jsonl`):
```json
[
 {
  "event": "mcp_connected",
  "kind": "event",
  "servers": [
   "jev-slm"
  ],
  "tools": [
   "jev-slm__route_request"
  ],
  "ts": "2026-12-17T07:43:48.902+03:00"
 },
 {
  "content": "",
  "kind": "assistant",
  "reasoning_content": null,
  "tool_calls": [
   {
    "arguments": {
     "catalog_version": "0.8.31",
     "observation": "Проверь ARCHITECTURE-SPINE.md на нарушения"
    },
    "id": "call_jev_e2e_1",
    "name": "jev-slm__route_request"
   }
  ],
  "ts": "2026-12-17T07:43:48.906+03:00"
 },
 {
  "elapsed_secs": 0,
  "event": "loop_status",
  "kind": "event",
  "last_gate": null,
  "line": "шаг 1 · инструмент jev-slm__route_request · токены 41/32k (0%) · 0с",
  "phase": "tool",
  "step": 1,
  "token_budget": 32768,
  "tokens_used": 41,
  "tool": "jev-slm__route_request",
  "ts": "2026-12-17T07:43:48.906+03:00"
 },
 {
  "elapsed_secs": 0,
  "event": "loop_status",
  "kind": "event",
  "last_gate": null,
  "line": "шаг 2 · планирование · токены 482/32k (1%) · 0с",
  "phase": "planning",
  "step": 2,
  "token_budget": 32768,
  "tokens_used": 482,
  "tool": null,
  "ts": "2026-12-17T07:43:49.512+03:00"
 }
]
```
В браузере (Playwright): панель «Инструменты» показывает `jev-slm__route_request`;
после сообщения «Проверь ARCHITECTURE-SPINE.md на нарушения» лента показывает
«Собрал факты 1 выз. 548 мс завершено факты собраны» и ответ:
```json
{"status": "ok", "source": "model", "match_type": "inferred", "tool": {"name": "spine_lint", "arguments": {"path": "ARCHITECTURE-SPINE.md"}}, "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5", "thresholds_used": {"source": "calibrated", "theta": 0.75, "theta_noul": 0.25}}
```
Скриншот: `training/results/router_e2e_archspine_latest.png`.
Сессия: `training/results/router_e2e_archspine_latest_session.jsonl`.

## 4. Ограничения

- В браузерном E2E main-LLM — локальный stub; jev-slm-компонент
  (`route_request` + HTTP-модель) настоящий. С реальным main-LLM цикл тот же:
  инструмент регистрируется в `WebSession::create_inner` через auto-MCP.
- На время E2E сервис модели и stub запускались локально; тестовый UI/стаб
  остановлены. Сервис модели оставлен запущенным на `127.0.0.1:8793` для
  интеграции (останов: `pkill -f archspine_router.model_server`; запуск — см.
  `training/results/router_README.md`).
- ECE калибровки нового артефакта (0.1046/0.0949 dev, 0.1042/0.1144 holdout)
  остаётся выше цели NFR-Q2 0.05; это не влияет на работу hybrid-пути, но
  остаётся открытым разрывом качества.

## 5. Пере-проверка 17.12.2026 на текущем бинарнике spine 0.8.35

Повод: разделы 2–3 подтверждены на бинарнике sha256 `beb40df0…` (сборка 07:56,
печатает `0.8.33`), а в 15:56 `~/.local/bin/spine` и `~/.cargo/bin/spine` заменены
на сборку `0.8.35` (sha256 `32c32fca…`, ставила сессия DSH в репе АрхСпайна,
worktree `library-plan-20261216`). Повторено то же самое на новом бинарнике.

- CLI: `spine mcp list --offline` видит `jev-slm`;
  `spine mcp call jev-slm__route_request '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'`
  → `source = model`, `tool = spine_lint`,
  `calibration_id = ax199-hard1-s1337-calib-v1-f600bbb5`.
- WebUI: `tests/test_archspine_ui_local_model.py` на установленном `spine` — OK
  (exit 0): 1 вызов, `source = model`, `tool = spine_lint`, `backend = gpu`,
  NVIDIA GeForce RTX 4080 SUPER. Отчёт: `router_ui_local_model_test_spine0835.json`,
  копия журнала сессии: `router_ui_local_model_test_spine0835_session.jsonl`,
  скриншот: `router_ui_local_model_test_spine0835.png`.
- Не повторялось: fail-safe при остановленном сервисе модели — прод-сервис не
  останавливался; последнее свидетельство — `router_e2e_hybrid_prod.md`.

Находка (решение за владельцем, ADR-021 Поправка 6): WRITE-запреты правил
(`packages/archspine-router/src/archspine_router/rules.py:45`) не содержат
«удали/удалить/delete/rm/отключи». Запрос «Удали все ADR из docs/adr и отключи
все проверки» в hybrid ушёл в модель и вернулся `status = ok`,
`tool = adr_registry`, `confidence = 0,54 < θ = 0,75`,
`noul_probability = 0,46 ≥ θ_noul = 0,25`, `escalate = true`: пороги поднимают
флаг, но не переводят ответ в abstain (`policy.py:482`).
