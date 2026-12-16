# Дельта-спека: интеграция моделей в GigaCode (форк QwenCode)

- Решения: `ADR-006` (выбор сценария), `ADR-003` (скоринг-ядро), `ADR-004` (конверт и аудит).
- Инварианты: AD-2 (единый конверт), AD-3/AD-4 (совет ≠ решение, fail-safe), AD-6 (аудит), AD-10/AD-11.
- Область v1: сценарий **B** (MCP-специалист) как путь внедрения; сценарий **A** (OpenAI-совместимый endpoint) как конформный стенд и путь главной модели.
- Порядок: тесты локально (RTX 4080 SUPER, x86_64) → перенос на 2× DGX Spark (ARM64) → банковский контур.

## 1. Факты форка, задающие контракт

| Факт | Где | Следствие для нас |
| --- | --- | --- |
| `AuthType` включает `openai` | `packages/sdk-typescript/src/types/protocol.ts:239-244` | OpenAI-совместимый провайдер — штатный путь (A) |
| Провайдеры: `modelProviders.openai: [{id,name,baseUrl,envKey}]`, креды в `auth` | `packages/cli/src/config/settingsSchema.ts:193,1206`; `packages/core/src/models/modelRegistry.test.ts:31-39` | конфиг A — три поля и env-ключ |
| Агентный цикл разбирает SSE-дельты и `tool_calls` | `packages/core/src/core/openaiContentGenerator/streamingToolCallParser.ts`, `converter.ts` | endpoint обязан отдавать стриминг и function-calling |
| `mcpServers` в настройках; `MCPServerConfig{command,args,env,cwd,url,httpUrl,timeout,trust,includeTools,excludeTools}` | `settingsSchema.ts:181`; `packages/core/src/config/config.ts:243-278` | MCP-сервер поднимается как stdio-процесс, инструменты можно фильтровать, таймаут задаётся в мс |
| Инструмент MCP попадает в общий путь function-calling, ошибки через `isError`, вывод обрезается | `packages/core/src/tools/mcp-tool.ts` | результат инструмента должен быть коротким и самодостаточным для главной модели |
| Приоритет правил подтверждения: `blockedTools` → `autoApprovedTools` → запрос | `settingsSchema.ts:884-908` | сервер стартует с `trust: false`, автоматизация — отдельным решением |

## 2. Сценарий A — модель как OpenAI-совместимый endpoint

**Что это:** наш артефакт поднимается сервингом (ADR-005: vLLM для CMP, torch-рантайм для DEC) и подключается к GigaCode провайдером `openai` (см. `integrations/gigacode/settings.openai.json`).

**Роль в решении (ADR-006):** конформный стенд, а не способ сделать из 340M программиста.

**Требования к endpoint, доказываемые на A-тестах:**

1. `GET /v1/models` — модель объявлена с корректным `id` (совпадает с `modelProviders[].id`).
2. `POST /v1/chat/completions` — SSE-стриминг (`data: {...}` чанки, `[DONE]`), `usage` в финальном чанке.
3. `tool_calls` в ответе: имя инструмента и аргументы — валидный JSON; параллельные вызовы не поддерживаются и это явно видно (один вызов на чанк).
4. Коды ошибок: `400` при невалидном запросе, `404` при неизвестной модели, `413/400` при превышении контекста, `503` при недоступности рантайма — без «пустого успеха».
5. Отсутствие «тихой обрезки»: при превышении `max_seq_len` сервер отвечает ошибкой, а не молча усечённым промптом.

**Что сценарий A доказывает и чего не доказывает:** доказывает протокольную совместимость артефакта и готовность рантайма к банковскому контуру; не доказывает пригодность 200–500M в роли главной модели агента (см. A-2 ниже).

**Измеряемое ограничение (A-2):** объём запроса агента (системный промпт + декларации инструментов + история) в токенах против `max_seq_len 4096` конфига `dec-340m`. Результат фиксируется числом в отчёте, а не мнением: если объём запроса устойчиво больше окна, сценарий A для 200–500M в роли главной модели закрыт (что и зафиксировано в ADR-006).

## 3. Сценарий B — узкий специалист как MCP-сервер

**Что это:** `python -m mcp_server.mcp_server` — stdio-процесс, который объявляет ровно один инструмент `decide_next_step` (`specs/mcp/decide_next_step.tool.json`) и отвечает конвертом решения (AD-2).

**Жёсткие свойства сервера (AD-11):**

- нет сетевых вызовов, нет записи в репозиторий, нет состояния между вызовами (кроме append-only журнала аудита);
- модель 340M инстанцируется внутри процесса: отдельный inference-endpoint для сценария B **не нужен** (0,68 GB fp16, работает и на CPU-пути);
- ответ детерминирован при одинаковом входе и версиях; `mode` по умолчанию `shadow` (совет без последствий);
- ошибка всегда через `isError: true` с человекочитаемым текстом, пригодным главной модели: без стектрейсов, без внутренних путей;
- вывод ≤ 8 KB: главная модель получает конверт + одну строку совета, а не рассуждение.

**Семантика (AD-10, AD-3):** сервер — советник. Он не исполняет действий, не перехватывает вызовы, не может запретить. Обязательность вызова обеспечивается политикой агента, а не сервером. Enforcement, если понадобится, реализуется in-process (вариант C в ADR-006), не через MCP.

**Вход инструмента:** `query` (запрос человека, ≤ 2000 символов), `session` (пути, последний инструмент, класс последней ошибки, индекс шага), `catalog_version`. Из запроса детерминированно собирается `pack_query` до 128 токенов (приём D1: `experiments/1207-decision-model/DESIGN.md`), остальное не уходит в модель — это и есть минимизация state (AD-6).

**Выход:** конверт (`decision` ∈ 12 классов D1, `probabilities`, `confidence`, `margin`, `abstain`, `reason_code`, версии, `audit_seq`) + `advice_text` — одна строка на русском, собранная **шаблоном** по `reason_code` (текст модели в совет не попадает, AD-6).

## 3.1 Контрактные обязательства интеграции (A и B)

**Классы ошибок и реакция.** Ошибка всегда машинно-различима и не маскируется «пустым успехом»:

| Класс | Код | `isError` / HTTP | Повтор | Что делает агент |
| --- | --- | --- | --- | --- |
| Невалидный вход (пустой/слишком длинный `query`, лишнее поле) | `invalid_input` | `isError=true` / 400 | **не повторять** | исправляет аргументы или работает без совета |
| Модель не загружена / артефакт отсутствует | `model_unavailable` | `isError=true` / 503 | повтор бессмысленен | продолжает без совета (деградация, AD-4) |
| Таймаут инструмента (> `timeout` 3000 мс) | `timeout` | `isError=true` | один повтор допустим | продолжает без совета |
| Внутренняя ошибка | `internal` | `isError=true` / 500 | один повтор допустим | продолжает без совета; инцидент в журнал |
| Превышение контекста модели (A) | `context_overflow` | 400/413 | **не повторять** | сообщает человеку, не обрезает молча |

Стектрейсы, внутренние пути и содержимое входа в текст ошибки не попадают: главная модель должна получить одну понятную фразу. Сервер **сам повторов не делает** (иначе таймаут превращается в латентностный хвост); повторы — решение клиента, не более одного.

**Идемпотентность и порядок.** Инструмент объявлен `idempotentHint: true` и `stateless`. Ключ дедупликации — `sha256(query + session.digest + catalog_version)`; окно дедупликации 60 с, при попадании возвращается тот же `decision_id` и тот же конверт, второй аудитовой записи не появляется. Порядок вызовов не гарантируется и не требуется: вызовы независимы, состояние между ними не переносится. Монотонен только журнал аудита (`seq` строго возрастает, хеш-цепочка).

**Версионирование.** В каждом ответе — `model_version` (контентный хеш артефакта), `policy_version`, `schema_version`, `tool_version`, `catalog_version`. Совместимость: аддитивные поля — минорная версия; изменение каталога классов, семантики `abstain` или набора обязательных полей — **мажор** и **новое имя инструмента** (`decide_next_step_v2`), чтобы старый клиент не сломался молча. Поддерживаются N и N−1 мажорные версии; снятие версии — отдельным решением с датой. Конфиг A: смена модели в `modelProviders[].id` — новая версия артефакта, а не «переключение на лету».

**Таймауты и лимиты.** MCP: `MCPServerConfig.timeout = 3000` мс; внутренний бюджет — 2500 мс на инференс + 200 мс на аудит, остаток — резерв на JSON-RPC. Целевая латентность совета: p95 ≤ 150 мс, p99 ≤ 400 мс, вывод ≤ 8 KB, не более 16 вопросов и 32 кандидатов на вызов (ADR-003). A: TTFT и полная латентность измеряются в A-0/A-1; для endpoint обязателен собственный таймаут чтения на стороне клиента.

**Безопасность.** MCP — локальный stdio-канал: сети нет, авторизация — на уровне ОС (процесс запущен пользователем агента), `trust: false` по умолчанию (подтверждение вызова человеком). В модель не уходят содержимое файлов, транскрипты и персональные данные: только `pack_query` и структурные признаки (AD-6). Аудит хранит `state_digest` вместо содержимого. Endpoint A в локальном контуре слушает только `127.0.0.1`; при выносе на отдельный узел — только внутренний хост, TLS (+mTLS на банковском периметре), ключ из окружения, без секретов в конфигах.

**SLA и деградация.** Внешнего SLA у локального советника нет; целевое — ≥ 99 % успешных ответов на вызовах, при этом недоступность совета **не блокирует** работу агента (advisory, AD-4/AD-10). Дрейф частоты вызовов и согласия с советом контролируется на A5.

## 4. Матрица тестов на текущей машине

Стенд: `/home/roman/qwen-code` (форк), Node 22 (`~/.nvm/.../bin/qwen`), RTX 4080 SUPER. Артефакт: `dec-340m` (или `skeleton-32m` до готовности весов).

| ID | Что проверяем | Как | Метрики в отчёте |
| --- | --- | --- | --- |
| **A-0** | сервинг и конформность | поднять endpoint на `127.0.0.1:8088`, `curl /v1/models`, `/v1/chat/completions` со стримингом и `tools` | `models_ok`, `sse_ok`, `tool_calls_ok`, `usage_ok` |
| **A-1** | агент на нашем endpoint | настройки `settings.openai.json`, 5 сценариев (прочитать файл, найти символ, поправить строку, запустить тест, объяснить) | `requests_ok_pct`, `agent_loop_completed`, `error_codes_seen[]` |
| **A-2** | объём запроса против окна | лог сервера: число токенов `system+tools+history` на первом запросе | `prompt_tokens_p50/p95`, `window_fit: true/false` |
| **A-3** | поведение при переполнении | намеренно длинная сессия | `overflow_behavior` (ошибка/обрезка), `silent_truncation: false` |
| **B-1** | MCP-контракт | `settings.mcp.json`, `initialize`, `tools/list`, 20 вызовов `tools/call` | `tools_listed=1`, `schema_valid=100%`, `latency_p95_ms` |
| **B-2** | влияние на сессию | 30 задач с инструментом и без (главная модель — внешняя/банковская) | `tool_invocation_rate`, `advice_followed_rate`, `task_success_delta_pct` |
| **B-3** | деградация | сервер убит / таймаут 3000 мс / битый ответ | `agent_survived=100%`, `isError_path_ok` |
| **B-4** | аудит и приватность | 1000 вызовов, проверка hash-цепочки и отсутствия содержимого | `audit_chain_ok`, `pii_found=0` |
| **X-1** | переносимость | сборка и те же тесты на ARM64/DGX Spark | см. §5 |

Отчёты: `evals/gigacode-a-report.json`, `evals/gigacode-b-report.json` (поля — по матрице; отчёт без поля = пробел, а не PASS).

## 5. Перенос на 2× DGX Spark

**Топология v1 (после переноса):**

| Узел | Роль | Почему так |
| --- | --- | --- |
| Spark-1 | инференс: OpenAI-совместимый endpoint (CMP/DEC), audit-том | GPU и память под батчи и KV; единственная точка, где нужен GPU-стек |
| Spark-2 | агент: GigaCode + MCP-сервер (stdio, внутрипроцессная 340M) + репозитории | MCP поднимается как дочерний процесс агента, значит живёт там же, где агент; 340M не требует GPU |

**Альтернатива на первый день:** оба компонента на одном узле (MCP локально, endpoint на `127.0.0.1`) — контракты те же, меняется только адрес.

**Что обязательно проверить до переноса (ни одно число не считается известным заранее — `[ТРЕБУЕТ ПРОВЕРКИ]`):**

1. Наличие ARM64-колёс `torch`, `vllm`, `tokenizers` под версию стека из `uv.lock` (ADR-005) — иначе сборка из исходников или смена рантайма.
2. Поддержка вычислительной возможности GB10 в выбранных сборках; путь CPU-инференса для 340M как страховка (он обязан работать без GPU).
3. Унифицированная память: как ограничивать потребление рантаймом, как считать «VRAM» в отчётах NFR (метрика меняет имя — фиксируется в отчёте, а не подменяется).
4. Сеть между узлами и поведение при её потере: MCP-сервер обязан работать при недоступном endpoint (в B endpoint не нужен вовсе); при недоступности — `isError`, а не зависание.
5. Отсутствие внешних сетевых вызовов в контуре (AD-11 + периметр): сервер специалиста не имеет права обращаться наружу.

**Критерий готовности переноса:** тесты A-0, B-1, B-3, B-4 проходят на ARM64 без изменения контрактов и конфигов; A-1/A-2 — с теми же числами по совместимости (числа латентности переснимаются и фиксируются отдельно).

## 6. Критерии приёмки интеграции

1. **Сценарий A:** `models_ok=sse_ok=tool_calls_ok=true`; ни одного «пустого успеха» при ошибках; `silent_truncation=false`; `prompt_tokens` измерен и зафиксирован.
2. **Сценарий B:** `tools_listed=1`, `schema_valid=100%`, `latency_p95_ms ≤ 150`, `agent_survived=100%`, `audit_chain_ok=true`, `pii_found=0`.
3. **Влияние:** `tool_invocation_rate ≥ 0,5` и `task_success_delta_pct ≥ 0` (иначе — вариант C, in-process).
4. **Совет ≠ решение:** совет не исполняется сервером; в конверте `decision_path` и `mode` заполнены; ни один ответ сервера не содержит инструкций к исполнению.
5. **Аудит:** каждая выдача имеет `audit_seq` и версии модели/политики/схемы; повтор с тем же входом даёт тот же `decision_id` при неизменных версиях.

## 7. Открытые вопросы

| # | Вопрос | Владелец | Закрывается |
| --- | --- | --- | --- |
| 1 | Поддерживает ли форк выбор отдельной модели для вспомогательных задач (роль для CMP в сценарии A) | архитектор | A-0 |
| 2 | Какая главная модель используется в B-2 (внешняя или локальная банковская) | владелец контура | до B-2 |
| 3 | Нужен ли enforcement в v1 (переход к варианту C) | владелец продукта | после B-2 |
| 4 | Топология 2× DGX Spark: один узел или два под инференс (TP) | архитектор + эксплуатация | до переноса |

## 8. Трассировка и порядок пакетов

`ADR-006` → AD-10, AD-11 → `specs/mcp/decide_next_step.tool.json`, `integrations/gigacode/*`. Конфиги — декларативные артефакты (правятся архитектором); сервер, эмулятор клиента и тесты — только пакетом кодовому харнессу.

Порядок пакетов (важно: `.arch-handoff` один на репозиторий):

1. **Пакет 1** — walking skeleton (уже собран, `.arch-handoff/TASK.md`): модель, токенизатор, обучение, скоринг, guard, аудит, три поверхности.
2. **Пакет 2** — после приёмки пакета 1: MCP-сервер `decide_next_step`, эмулятор клиента (JSON-RPC по stdio), тесты B-1…B-4, отчёты. Собирается перезаписью `.arch-handoff` с новым baseline-коммитом.

## Проблема

Спека фиксирует интеграцию моделей репозитория (CMP 200–500M и DEC 340M) в GigaCode — форк QwenCode (`ADR-006`): проверенные факты форка (`AuthType` с `openai`, `mcpServers`, SSE/`tool_calls`, `trust`/`timeout`/`includeTools`), два сценария (A — OpenAI-совместимый endpoint как конформный стенд и путь главной модели; B — узкий MCP-специалист `decide_next_step` как целевой путь v1), контрактные обязательства (классы ошибок без «пустого успеха», идемпотентность, версионирование, таймауты, вывод ≤ 8 KB, локальный stdio без сети, security), матрицу тестов A-0…B-4/X-1, перенос на 2× DGX Spark (ARM64) и критерии приёмки (`tool_invocation_rate ≥ 0,5`, `task_success_delta_pct ≥ 0`, `audit_chain_ok`, `pii_found=0`). Без неё интеграцию легко построить на неверной роли (пытаться сделать 200–500M главной моделью агента при `max_seq_len 4096`), потерять контракт ошибок и идемпотентности, не измерить влияние на сессию и переносимость — или принять совет сервера за исполняемое решение.

## Критерии приёмки

1. **Декларативные артефакты интеграции.** `integrations/gigacode/settings.openai.json` помечен как конформный стенд (`openai_stand_marked_as_conformance`, C-24); `integrations/gigacode/settings.mcp.json` не настраивает `modelProviders` (`mcp_config_does_not_configure_model_providers`, C-25); наличие спеки и раздела переносимости — `gigacode_integration_spec_present` (C-29), `portability_section_present` (C-30).
2. **Контракт `decide_next_step`.** `specs/mcp/decide_next_step.tool.json` проходит fitness `mcp_tool_declares_input_schema` (C-26), `mcp_tool_is_advisory` (C-27), `mcp_tool_has_no_network` (C-28), `mcp_tools_declare_validators` (C-31), `mcp_tools_reference_provenance` (C-32), `mcp_tools_validate_imperative_text` (C-33), `mcp_tools_declare_family` (C-39), `decision_tools_have_noul_channel` (C-40), `decision_tools_declare_readout` (C-41), `decision_tools_declare_calibration` (C-42); тест `tests/mcp_server/test_tools_contract.py::test_every_tool_returns_valid_artifact_with_provenance`; правило «совет ≠ решение» — `tests/mcp_server/test_validators.py::test_decision_from_probability_rejects_text_decision`.
3. **MCP-протокол и профили.** Тесты `tests/mcp_server/test_jsonrpc_stdio.py::test_arch_profile_protocol`, `test_advice_profile_only_decide_next_step`, `test_fail_fast_without_model_or_stub`, `test_artifact_mode_starts_when_manifest_present`, `test_missing_artifact_fails_fast`; дымовой прогон всех tools и маршрутов — `tests/mcp_server/test_smoke.py::test_smoke_all_tools_and_routes`, отчёт `evals/mcp-smoke-report.json` (15 проверок).
4. **Сценарий A: OpenAI-совместимая поверхность.** Тесты `tests/mcp_server/test_http_surface.py::test_get_models`, `test_chat_completion_json_with_tool_calls`, `test_chat_completion_sse_with_tool_calls`, `test_systemone_answers`, `test_systemone_invalid_body`, `test_decision_create_get_idempotency_etag`, `test_decision_requires_idempotency_key`, `test_decision_unknown_id_is_404`, `FailSafeHttpTest::test_decisions_status_unavailable`, `test_systemone_unavailable`, `test_chat_completion_503_unavailable`; `tests/mcp_server/test_smoke.py::test_smoke_all_tools_and_routes`.
5. **Ошибки, fail-safe и аудит.** `tests/mcp_server/test_audit_chain.py::test_hash_chain_on_1000_records`, `test_tampered_payload_is_detected`, `test_server_responses_advance_audit_sequence`; `packages/jev/tests/test_guard_service.py::test_fail_safe_unavailable_has_no_permissive_outcome`, `test_idempotency_key_returns_same_decision_and_single_audit`, `test_audit_is_append_only_and_has_hash_chain`, `test_audit_does_not_contain_pii_or_content`; отчёт `evals/decision-quality.json#/failsafe_pass` (true) и `#/guard_violations` (0).
6. **Контракт ошибок и лимиты (A и B).** Коды `invalid_input`/`model_unavailable`/`timeout`/`internal`/`context_overflow` и `isError`/HTTP-статусы закреплены в `specs/mcp/decide_next_step.tool.json` и проверяются HTTP-тестами выше; лимит вывода ≤ 8 KB задекларирован в `deploy/arch-specialist.container.yaml` (`limits.max_output_bytes: 8192`); отдельный тест лимита размера вывода — проверка отсутствует, владелец архитектор.
7. **Матрица A-0…A-3 и отчёт `evals/gigacode-a-report.json`.** Файл отчёта в репозитории отсутствует — проверка отсутствует, владелец архитектор (ожидаемые поля: `models_ok`, `sse_ok`, `tool_calls_ok`, `usage_ok`, `requests_ok_pct`, `agent_loop_completed`, `prompt_tokens_p50/p95`, `window_fit`, `silent_truncation: false`).
8. **Матрица B-1…B-4 и отчёт `evals/gigacode-b-report.json`.** Файл отчёта в репозитории отсутствует — проверка отсутствует, владелец архитектор/владелец продукта (ожидаемые поля и пороги: `tools_listed=1`, `schema_valid=100%`, `latency_p95_ms ≤ 150`, `tool_invocation_rate ≥ 0,5`, `task_success_delta_pct ≥ 0`, `agent_survived=100%`, `audit_chain_ok=true`, `pii_found=0`).
9. **Переносимость X-1 / 2× DGX Spark.** Отдельного отчёта и теста ARM64 в репозитории нет, `evals/nfr-report.json` содержит только локальный `cuda:0` — проверка отсутствует, владелец эксплуатация/архитектор (критерий готовности: A-0, B-1, B-3, B-4 проходят на ARM64 без изменения контрактов и конфигов).
10. **Совет не исполняется сервером.** `semantics: advisory` (`mcp_tool_is_advisory`, C-27), `trust: false` в `settings.mcp.json`, `includeTools`/таймаут заданы; поведенческий тест «сервер не исполняет действий» — проверка отсутствует, владелец архитектор.
11. **Совместимость версий и идемпотентность.** Версии в каждом ответе (`model_version`, `policy_version`, `schema_version`, `tool_version`, `catalog_version`) проверяются `tests/mcp_server/test_tools_contract.py::test_every_tool_returns_valid_artifact_with_provenance`; idempotency — `tests/mcp_server/test_http_surface.py::test_decision_create_get_idempotency_etag`, `packages/jev/tests/test_guard_service.py::test_idempotency_key_returns_same_decision_and_single_audit`; проверка мажорного перехода `decide_next_step_v2` — проверка отсутствует, владелец архитектор.

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| Сценарий A пытаются использовать как «200–500M — главная модель агента» | системный промпт + инструменты + история не влезают в `max_seq_len 4096`, агентный цикл проваливается как «модель плохая» | A-2: замер `prompt_tokens_p50/p95` и `window_fit` в `evals/gigacode-a-report.json` (файл отсутствует — проверка отсутствует); контекст зафиксирован в ADR-006 | архитектор |
| Инструмент `decide_next_step` не вызывается или совет игнорируется | нет измеряемой пользы, интеграция B не оправдана | B-2: `tool_invocation_rate`, `advice_followed_rate`, `task_success_delta_pct` в `evals/gigacode-b-report.json` (файл отсутствует — проверка отсутствует); ADR-006 AS-1/AS-2 | владелец продукта |
| Сервер недоступен/таймаут, а агент зависит от совета | зависание или сбой агентного цикла вместо безопасной деградации | тесты `tests/mcp_server/test_jsonrpc_stdio.py::test_fail_fast_without_model_or_stub`, `test_missing_artifact_fails_fast`, `tests/mcp_server/test_http_surface.py::FailSafeHttpTest::test_decisions_status_unavailable`, `test_systemone_unavailable`, `test_chat_completion_503_unavailable`; отчёт `evals/decision-quality.json#/failsafe_pass`; B-3 отчёт отсутствует | архитектор |
| Утечка содержимого/персональных данных в модель или аудит | нарушение периметра данных банка | тесты `packages/jev/tests/test_guard_service.py::test_audit_does_not_contain_pii_or_content`, `test_audit_rejects_content_fields`; `tests/mcp_server/test_audit_chain.py`; B-4 `pii_found=0` в `evals/gigacode-b-report.json` (файл отсутствует) | ИБ |
| Дрейф форка/контракта при обновлении upstream QwenCode | факты `settingsSchema.ts`/`config.ts`/`mcp-tool.ts`/`openaiContentGenerator` устаревают, интеграция ломается молча | сверка фактов форка и прогон A-0/B-1 по `evals/gigacode-a-report.json` и `evals/gigacode-b-report.json` (отчёты отсутствуют — проверка отсутствует); контрактные тесты `tests/mcp_server/test_http_surface.py`, `test_jsonrpc_stdio.py` покрывают только наш сервер | архитектор |
| Перенос на 2× DGX Spark: ARM64, UMA-память, сеть между узлами | нет колёс/сборка не стартует, `peak_vram_gb` измеряется неверно, потеря связи вешает MCP | чек-лист §5 и X-1 (отчёт отсутствует — проверка отсутствует); `evals/nfr-report.json` содержит только `device: cuda:0`; NFR-017/018 в `docs/spec/nfr.md` | эксплуатация |
