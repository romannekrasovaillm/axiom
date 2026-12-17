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

## Гибрид-роутер route_request (ADR-021) — MCP-путь и последняя версия АрхСпайна

Потребитель вызывает инструмент `route_request` (advisory, без сети и записи) через
MCP `server__tool`; путь правил — прямая локальная проверка, путь модели — локальный
HTTP-сервис на `127.0.0.1:8793` (`model.transport: http`, `router.mode: hybrid` в
`configs/router.yaml`, gate D7 `passed=1`). В **последней версии** АрхСпайна
(`release/0.8.34`, коммит `fa01a64b`) уже есть авто-MCP в WebUI/TUI
(`AgentSession::with_mcp_auto` + `WebSession::create_inner`), поэтому патч
`0a5775ea` (ветка `jev-slm/e2e-webui-mcp` для 0.8.31/0.8.33) больше не нужен;
он остаётся только историческим для старых 0.8.33/0.8.31.

Интеграция на этом хосте (уже выполнена, бэкапы конфигов рядом):
- `~/.arch-harness/mcp.json`: добавлен `mcpServers.jev-slm`
  (`python3 -m mcp_server --profile router --repo-root /home/roman/jev-slm`,
  `PYTHONPATH` на `packages/mcp-server/src` и `packages/archspine-router/src`,
  `JEV_SLM_ROOT`); фрагмент — `integrations/archspine/mcp_router.json` (локальные пути).
  Устаревший `open-design` помечен `"disabled": true`, иначе его молчащий сервер
  блокирует первый ход на 60 с.
- `~/.config/arch-harness/config.toml`: `[mcp] connect_on_start = true`,
  `servers_file = "~/.arch-harness/mcp.json"` (бэкап
  `config.toml.bak-20261217-0334`; образец — `integrations/archspine/arch-harness.mcp.jev-slm.toml`).
- `/home/roman/.local/bin/spine`: установлен бинарь из чистого worktree
  `jev-slm-latest-20261217` (release/0.8.34 `fa01a64b`), sha256
  `beb40df0554b31d3278a7d1824e49bb5adec3fa5ee77c093192d61457033f621`;
  старый бинарь сохранён в `spine.bak-20261217-pre-latest`.
- `/home/roman/.cargo/bin/spine` (второй `spine` в PATH) обновлён тем же
  бинарём 17.12.2026: sha256 совпадает (`beb40df0…`), бэкап старого
  (`143e4163…`) — `spine.bak-20261217-pre-latest`. `which -a spine` показывает
  только эти два файла; других `spine`/`arch-harness` в PATH нет.
  `spine --version` в release/0.8.34 по-прежнему печатает `0.8.33` (Cargo.toml
  не поднят на ветке), но содержит auto-MCP.

1. MCP-сервер профиля `router` (системный python, без JAX, без `--stub-model`/артефакта):

```bash
PYTHONPATH=/home/roman/jev-slm/packages/mcp-server/src:/home/roman/jev-slm/packages/archspine-router/src \
  python3 -m mcp_server --profile router --repo-root /home/roman/jev-slm --transport stdio
```
(в `mcp.json` это уже настроено; для деплоя в `/opt/jev-slm` замените пути).

2. Локальный сервис модели (нужен в текущем прод-режиме `router.mode: hybrid`;
   откат — `router.mode: rules`, тогда модель не загружается):

```bash
# venv Axiom (jax/tokenizers), GPU-библиотеки из miniconda; loopback 127.0.0.1:8793
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=$(for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && printf ':%s' "$d"; done)
LD_LIBRARY_PATH="${LDLP#:}" XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH=packages/archspine-router/src \
  /home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root /home/roman/jev-slm \
  --host 127.0.0.1 --port 8793 --preload
curl -sS http://127.0.0.1:8793/health
```
На момент сдачи сервис запущен на 8793 (health `status=ok`, sha `f600bbb5…`);
останов — `pkill -f archspine_router.model_server`.

3. Проверка потребителем (установленный latest `spine`):

```bash
spine mcp list --offline                        # видит jev-slm
spine mcp call jev-slm__route_request \
  '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'
# → {"status":"ok","source":"model","match_type":"inferred","tool":{"name":"spine_lint",
#     "arguments":{"path":"ARCHITECTURE-SPINE.md"}},
#     "calibration_id":"ax199-hard1-s1337-calib-v1-f600bbb5",
#     "thresholds_used":{"theta":0.75,"theta_noul":0.25,"source":"calibrated"},
#     "provenance":{"mode":"hybrid","transport_mode":"remote",
#       "model_sha256":"f600bbb5…","axiom_commit":"c4e5cad8",...}}
# (fail-safe при остановленном сервисе и prohibited → abstain — training/results/router_e2e_hybrid_prod.md)
```

4. Браузерный `spine ui` (последняя версия): при `connect_on_start = true`
   `AgentSession::with_mcp_auto` на первом ходе поднимает `McpManager` и
   регистрирует `jev-slm__route_request` в реестре; `prohibited`-запросы
   обслуживаются правилами без модели. Проверено E2E 17.12.2026 на
   `release/0.8.34` (`fa01a64b`): `training/results/router_e2e_archspine_latest.md`
   (скриншот `router_e2e_archspine_latest.png`, журнал
   `router_e2e_archspine_latest_session.jsonl`); в сессии
   `mcp_connected` с `tools:["jev-slm__route_request"]`, UI показывает
   «Собрал факты 1 выз. 548 мс», ответ — `source=model, tool=spine_lint,
   calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`,
   `thresholds_used={0.75,0.25,calibrated}`. Старый E2E 0.8.31/0.8.33 с
   патчем `0a5775ea` — `training/results/router_e2e_archspine.md` (исторический).

E2E-провайдер для браузера (НЕ модель jev-slm, а детерминированный локальный
OpenAI-совместимый stub main-LLM для прогона агентного цикла):
```bash
python3 integrations/archspine/e2e_llm_stub.py --port 18899
# в конфиге ArchSpine: default_model = "jev-e2e-stub",
# [models.jev-e2e-stub] base_url="http://127.0.0.1:18899/v1", api_key_env="SLM_LOCAL_API_KEY"
# [mcp] connect_on_start=true, playwright=false (или true), servers_file=<mcp.json с jev-slm>
spine ui --config <arch-harness.toml> --workspace <ws> --port 3998 --ask-timeout 5
```
Провайдер на запрос с tools вызывает `jev-slm__route_request`, а после
tool-результата возвращает финальный текст с полями ответа (status/source/tool/
calibration_id/thresholds_used).

5. Автотест UI + железо инференса (Playwright, установленный `spine`):

```bash
pytest tests/test_archspine_ui_local_model.py -q -s
# или с сохранением evidence:
JEV_E2E_REPORT=training/results/router_ui_local_model_test.json \
JEV_E2E_SCREENSHOT=training/results/router_ui_local_model_test.png \
  python3 tests/test_archspine_ui_local_model.py
```

Тест пишет в браузере «Проверь ARCHITECTURE-SPINE.md на нарушения», проверяет
`mcp_connected` с `tools:["jev-slm__route_request"]`, ровно 1 вызов инструмента
и результат `source=model, tool=spine_lint, calibration_id=
ax199-hard1-s1337-calib-v1-f600bbb5, thresholds_used={0.75,0.25,calibrated}`,
`provenance.transport_mode=remote`; сверяет sha256/axiom_commit с `/health`
сервиса модели и печатает фактическое железо. Прогон 17.12.2026:
`backend=gpu device=NVIDIA GeForce RTX 4080 SUPER host=roman-B550-GAMING-X-V2
cpu=12 jax=0.11.2 vram=16376 MiB driver=560.35.03`
(`training/results/router_ui_local_model_test.md`, `.json`,
`_session.jsonl`, `.png`). `/health` теперь отдаёт поле `hardware`
(фактический JAX backend/device + хост/CPU/платформа + nvidia-smi); после
обновления кода сервис модели нужно перезапустить, иначе поля `hardware` нет.
По умолчанию тест требует `backend=gpu` (прод-профиль AS-4); для CPU-разработки
— `JEV_ALLOW_CPU=1`.

Ограничения: main-LLM в браузерном E2E — stub (jev-slm-компонент настоящий);
`spine --version` в ветке 0.8.34 ещё печатает `0.8.33` (версия Cargo.Toml
поднимается на релизе); ECE калибровки нового артефакта остаётся >0.05
(NFR-Q2, см. `docs/spec/nfr.md`).
