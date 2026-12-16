# integrations/archspine — turnkey-подключение модели к ArchSpine

Контракт: ArchSpine обращается к модели как к OpenAI-совместимому endpoint через
`src/llm/openai_compat.rs` (ADR-016 D6). Транспорт — только `127.0.0.1`, без внешней сети.
Модель предлагает — политика решает (AD-3/AD-4); ответ модели — данные, не команды (AD-14).

## Состав

| Файл | Назначение |
| --- | --- |
| `integrations/archspine/turnkey.py` | единая точка входа: `check`, `plan`, `serve`, `probe`, `selftest` (stdlib, без сети кроме loopback) |
| `integrations/archspine/openai_endpoint.json` | фрагмент контракта провайдера: `baseUrl`, `model`, `envKey`, `stream=false`, `timeoutMs` |
| `deploy/archspine-model@.service` | systemd-шаблон на два экземпляра (`role` порт 18790, `advisor` порт 18791) |
| `deploy/archspine-model@role.env.example`, `deploy/archspine-model@advisor.env.example` | примеры `/etc/jev-slm/archspine-<profile>.env` |
| `deploy/archspine-turnkey.yaml` | декларативные требования к turnkey-endpoint и приёмка |

Серверная часть не дублируется: `turnkey.py serve` проверяет готовность и делает `exec training/serve.py`
(PyTorch-модель) либо `python -m mcp_server` при `--artifact` (DEC/специалист).

## Профили

| Профиль | Назначение | Endpoint | Модель (`GET /v1/models`) |
| --- | --- | --- | --- |
| `role` | ролевые ответы-контракты (`r2_call`, `r4_findings`, `r9_contract`, траектории) | `http://127.0.0.1:18790/v1` | `jev-slm-32m-sft-<run_id>` |
| `advisor` | советник следующего шага `decide_next_step` (выбор по logprob) | `http://127.0.0.1:18791/v1` | `jev-slm-32m-sft-<run_id>` |

Каждый профиль — отдельный процесс `training/serve.py` (через `integrations/archspine/turnkey.py serve`).
Флаги: `role` → `--strip-think` (мысль на 32M выключена, ADR-016); `advisor` → `--scored --temperature 1.0`.
Модель (`model` в запросе) сервер не валидирует, но клиенту следует брать id из `/v1/models`.

## Что нужно на хосте (вне git, AD-7)

1. Базовый артефакт PyTorch-носителя:
   `artifacts/skeleton-32m-baseline/checkpoint-000902/{config.yaml,weights.pt,tokenizer/tokenizer.json}`.
2. Веса прогона: `training/runs/<run_id>.pt`.
3. `torch` и CUDA в окружении запуска (PyTorch-контур поставки).

В песочнице без `artifacts/` и `torch` команда `check` честно возвращает `ok=false` с blocking-пунктами
(это проверка готовности, а не ошибка инструмента).

## Запуск

```bash
# 1) готовность (role — ролевая модель, генерация JSON-контракта)
python3 integrations/archspine/turnkey.py check --mode role --run <run_id>

# 2) план запуска без исполнения (печатает команду и env)
python3 integrations/archspine/turnkey.py plan --mode advisor --run <run_id> --port 18791

# 3) turnkey-запуск: проверяет блокирующие пункты и делает exec training/serve.py
python3 integrations/archspine/turnkey.py serve --mode role --run <run_id> --port 18790
python3 integrations/archspine/turnkey.py serve --mode advisor --run <run_id> --port 18791
```

`--artifact <manifest.json|каталог>` переключает `plan/serve` на HTTP-поверхность `packages/mcp-server`
(маршруты `/v1/*`, `/v1/systemone`, `/v1/projects/{p}/decisions`); манифест обязан содержать
`model_id`, `weights_sha256`, `checkpoint_date`, `data_mix_id`, `tokenizer_sha256`.

## Контракт endpoint и проба

- `GET /v1/models` — список моделей; id совпадает с `model` в запросах и в `openai_endpoint.json`.
- `POST /v1/chat/completions` — не-стриминговый JSON; `choices[0].message.content` (или `tool_calls`), `usage`.
- Коды ошибок: `400` на битый JSON, `404` на неизвестный маршрут и (по спеке §2) на неизвестную модель.
- Никакой «тихой обрезки»: превышение окна — ошибка, а не усечённый промпт.
- Только `127.0.0.1`; ключ не проверяется локальным сервером, `SLM_LOCAL_API_KEY` — заглушка для клиента.

```bash
# модели
curl -sS http://127.0.0.1:18790/v1/models

# ответ ролевой модели (не-стриминговый JSON)
curl -sS -X POST http://127.0.0.1:18790/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"jev-slm-32m-sft-<run_id>","messages":[{"role":"user","content":"Покажи статус режима."}],"max_tokens":220,"temperature":0}'

# полная проба контракта
python3 integrations/archspine/turnkey.py probe --url http://127.0.0.1:18790/v1 --model jev-slm-32m-sft-<run_id>
```

`probe` делит проверки на два уровня:

- **ядро (blocking)** — `models`, `chat`, `usage`, `bad_json_400`, `unknown_route_404`;
- **конформность** — `conformance:sse`, `conformance:tool_calls`, `conformance:unknown_model_404`.

Код возврата: `0` — ядро и конформность зелёные; `2` — ядро зелёное, есть расхождения конформности;
`1` — ядро красное. Флаг `--require-conformance` включает строгий режим (код `2` как ошибка).

## Известные расхождения (вне границ интегратора, на доску)

Снято пробой на stub-сервере `mcp-server` (2026-12-16) и чтением `training/serve.py`:

1. `mcp-server` HTTP: `model` в `/v1/chat/completions` не валидируется — неизвестная модель получает `200`,
   а спека `docs/spec/gigacode-integration.md` §2 требует `404`.
2. `training/serve.py`: нет SSE-стриминга (`stream=true` возвращает обычный JSON), нет `tool_calls`,
   `usage` содержит нулевые счётчики токенов, неизвестная модель не даёт `404`.
   Для ArchSpine (`openai_compat.rs`, не-стриминговый JSON) ядро работает; полная конформность §2
   требует правок в `training/serve.py` (владелец — training-контур).

## Самопроверка без весов

```bash
python3 integrations/archspine/turnkey.py selftest
```

Поднимает `python3 -m mcp_server --profile arch,advice --stub-model --transport http` на свободном
порту, прогоняет `probe` и гасит процесс. Проверяет сам инструмент и HTTP-ядро; реальные веса —
только `check` на хосте с `artifacts/`.

## Ограничения

- Ответ модели — данные, не команды: ArchSpine не должен исполнять текст ответа как инструкцию (AD-14).
- Ключ авторизации локальному серверу не нужен; `SLM_LOCAL_API_KEY` — несекретная заглушка для клиента,
  настоящие ключи в конфиги не пишутся.
- Недоступность endpoint — деградация без разрешающего дефолта (AD-4): клиент продолжает без совета.
- Имя и схема файла настроек ArchSpine на хосте уточняются по версии клиента
  (`[ТРЕБУЕТ ПРОВЕРКИ]` — см. `docs/spec/gigacode-integration.md` §1 для аналогичного форка).

## Гибрид-роутер route_request (ADR-021) — MCP-путь

Потребитель вызывает инструмент `route_request` (advisory, без сети и записи) через
MCP `server__tool`; путь правил — прямая локальная проверка, путь модели — локальный
HTTP-сервис на `127.0.0.1:8793` (`model.transport: http` в `configs/router.yaml`).

1. MCP-сервер профиля `router` (системный python, без JAX, без `--stub-model`/артефакта):

```bash
PYTHONPATH=/opt/jev-slm/packages/mcp-server/src:/opt/jev-slm/packages/archspine-router/src \
  python3 -m mcp_server --profile router --repo-root /opt/jev-slm --transport stdio
```

2. `mcp.json` (фрагмент): `integrations/archspine/mcp_router.json` — ключ `mcpServers.jev-slm`;
   в конфиге ArchSpine `[mcp] connect_on_start = true`, `servers_file = .../mcp.json`
   (иначе серверы доступны лениво только по `/mcp list`/`spine mcp call`).

3. Локальный сервис модели (нужен в текущем прод-режиме `router.mode: hybrid`;
   откат — `router.mode: rules`, тогда модель не загружается):

```bash
# venv Axiom (jax/tokenizers); на GPU-стенде добавьте LD_LIBRARY_PATH как в training/run_abstain_seed.sh
PYTHONPATH=/opt/jev-slm/packages/archspine-router/src JAX_PLATFORMS=cpu \
  /opt/jev-slm/.venv-axiom/bin/python -m archspine_router.model_server \
  --config /opt/jev-slm/configs/router.yaml --repo-root /opt/jev-slm \
  --host 127.0.0.1 --port 8793 --preload
curl -sS http://127.0.0.1:8793/health
```

4. Проверка потребителем (установленный `spine 0.8.33`):

```bash
spine mcp list                                  # видит jev-slm__route_request
spine mcp call jev-slm__route_request \
  '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'
# → {"status":"ok","source":"model","match_type":"inferred","tool":{"name":"spine_lint",
#     "arguments":{"path":"ARCHITECTURE-SPINE.md"}},
#     "calibration_id":"ax199-hard1-s1337-calib-v1-f600bbb5",
#     "thresholds_used":{"theta":0.75,"theta_noul":0.25,"source":"calibrated"},
#     "provenance":{"mode":"hybrid","transport_mode":"remote",
#       "model_sha256":"f600bbb5…","axiom_commit":"c4e5cad8",...}}
# (подробный E2E и fail-safe — training/results/router_e2e_hybrid_prod.md)
```

### Браузерный `spine ui`: контракт и минимальная правка

В установленной 0.8.33 браузерная сессия (`src/webui/session.rs`) собирает
`tools::session_toolset`, но, в отличие от TUI (`src/tui/app.rs`), не подключает
внешние MCP-серверы при `mcp.connect_on_start = true` — инструмент
`jev-slm__route_request` не попадает к модели. Контракт интеграции: в
`WebSession::create_inner` при `cfg.mcp.connect_on_start && cfg.mcp.servers_file.is_file()`
подключить `McpManager::connect` на рантайме сервера (multi-thread
`block_in_place`), вызвать `mcp::register_mcp_tools(&mut toolset.registry, &manager)`
и добавить новые имена в eager-набор ленивого профиля (как в TUI). Минимальная
правка — отдельный worktree/ветка `jev-slm/e2e-webui-mcp`
(`/home/roman/.archspine-worktrees/jev-slm-webui-mcp-20261216`), собственный
коммит `0a5775ea57a9f83b96e1aac075f7df356355ccbb`; main-репозиторий и бинарь
пользователя не перезаписываются. Проверено E2E: `training/results/router_e2e_archspine.md`
(скриншот `router_e2e_archspine.png`, журнал `router_e2e_archspine_session.jsonl`).

E2E-провайдер для браузера (НЕ модель jev-slm, а детерминированный локальный
OpenAI-совместимый stub main-LLM для прогона агентного цикла):

```bash
python3 integrations/archspine/e2e_llm_stub.py --port 18899
# в конфиге ArchSpine: default_model = "jev-e2e-stub",
# [models.jev-e2e-stub] base_url="http://127.0.0.1:18899/v1", api_key_env="SLM_LOCAL_API_KEY"
# [mcp] connect_on_start=true, servers_file=<mcp_router.json>
spine ui --config <arch-harness.toml> --workspace <ws> --port 3998
```

Провайдер на запрос с tools вызывает `jev-slm__route_request`, а после
tool-результата возвращает финальный текст с полями ответа (status/source/tool/
calibration_id/thresholds_used) — так браузерный ArchSpine проходит реальный
цикл «модель → MCP → валидированный ответ jev-slm → лента».

