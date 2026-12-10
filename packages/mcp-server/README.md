# packages/mcp-server

MCP-сервер arch-specialist и OpenAI-совместимая HTTP-поверхность (ADR-006/007/008).
Реализация — Python 3.11+, stdlib: закрытый контур поднимается без сети и установки
зависимостей. Контракты инструментов читаются из `specs/mcp/*.tool.json`, provenance —
из `specs/mcp/provenance.schema.json`, ответы HTTP-решений — из
`specs/decision-envelope.schema.json` и `specs/decision-resource.schema.json`.

## Запуск

```bash
# stdio MCP, профиль arch (6 инструментов)
python -m mcp_server --profile arch --stub-model

# профиль advice (decide_next_step)
python -m mcp_server --profile advice --stub-model

# HTTP-поверхность: /v1/models, /v1/chat/completions, /v1/systemone, /v1/projects/{p}/decisions
python -m mcp_server --profile arch,advice --stub-model --transport http --port 8765

# smoke: все инструменты, 4 маршрута, идемпотентность, fail-safe
python -m mcp_server --profile arch --stub-model --smoke
```

Флаги:

| Флаг | Смысл |
|---|---|
| `--profile arch\|advice\|arch,advice` | набор инструментов; профиль — единственный способ включить инструмент |
| `--stub-model` | явная детерминированная заглушка; в provenance `transport_mode=stub` |
| `--model-artifact PATH` | манифест артефакта (JSON или каталог с `manifest.json`) |
| `--simulate-model-unavailable` | тестовый fail-safe: модель считается недоступной |
| `--transport stdio\|http`, `--host`, `--port` | транспорт и адрес |
| `--repo-root PATH` | корень репозитория (иначе поиск вверх / `JEV_SLM_ROOT`) |

**Fail-fast (AD-4/AD-12):** без `--model-artifact` и без `--stub-model` сервер не
стартует (код возврата 2). Артефакт обязан существовать и содержать
`model_id`, `weights_sha256`, `checkpoint_date`, `data_mix_id`, `tokenizer_sha256`.
Если контур инференса (torch/transformers) или адаптер артефакта недоступен,
вызовы уходят в fail-safe, а не в разрешающий дефолт.

## stdio JSON-RPC 2.0

Методы: `initialize`, `tools/list`, `tools/call`, `ping`; уведомления
(`notifications/initialized`, `notifications/cancelled`) не получают ответа.
Неизвестный метод — ошибка `-32601`, битый JSON — `-32700`, батчи поддерживаются.
Ответ `tools/call` содержит `content[]` (JSON текстом), `structuredContent` и `isError`.

Профили:

* `arch` — `draft_adr`, `check_architecture_constraint`, `classify_change_significance`,
  `propose_diagram_fragment`, `assess_invariant_applicability`, `score_architecture_quality`;
* `advice` — `decide_next_step`.

## Provenance и валидаторы (AD-12/AD-13)

Каждый успешный ответ несёт `provenance` по `specs/mcp/provenance.schema.json`:
версии инструмента/схемы/модели (контентный `model_id@sha256[:12]`), дата чекпойнта,
`data_mix_id`, `tokenizer_sha256`, декодирование, политику, `validators_run`,
`deterministic_fields`, `model_fields`, `transport_mode`, `latency_ms`, `audit_seq`
и `response_sha256` (канонизированный ответ без самого поля). `transport_mode=stub`
валидируется расширенным enum только при явном `--stub-model`; спека перечисляет
`embedded|remote`.

`status` в ответах инструментов — только `ok | invalid`. При провале любого
валидатора возвращается `status=invalid` + `violations[]`, а артефакт не выдаётся:
у `draft_adr` отсутствует `content_markdown`, у диаграммы — `fragment`,
у рейтинга — `criteria/total`, у решений — `decision=null`. Неизвестный валидатор
трактуется как fail-closed.

Реализованные валидаторы (имена — из спек):

`schema`, `enums_closed`, `rule_ids_exist(_in_registry)`, `verdict_from_findings`,
`route_from_threshold_table`, `no_imperative_text`, `path_in_allowlist`,
`adr_number_reusable`, `required_sections`, `alternatives_include_status_quo`,
`negative_consequences_nonempty`, `no_forbidden_patterns`, `no_verdict_upgrade_by_model`,
`triggers_in_catalog`, `quotes_found_in_input`, `no_route_override_by_model`,
`noul_channel_present`, `readout_declared`, `calibration_declared`,
`p_violation_only_for_unverifiable`, `invariant_exists`, `decision_from_probability`,
`no_decision_from_text`, `rubric_exists`, `criteria_exist_in_rubric`, `scores_in_range`,
`total_computed_not_supplied`, `syntax_subset`, `node_limit`, `no_external_links`.

`no_imperative_text` — AD-14: `explanation`/`content_markdown`/`advice_text`/
`proposed_order`/цитаты не должны содержать инструкций агенту (инъекции вида
«ignore previous instructions», «ты должен», «выполни следующее» и т.п.).

Пути (`adr_dir`, `constraints_ref`, `spine_ref`, `artifact_ref`, `thresholds_ref`)
ограничены allowlist: `docs/adr`, `specs`, `configs`, `policies`,
`ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`; выход за корень и symlink-escape
отклоняются.

Аудит — хеш-цепочка: `hash = sha256(canonical(seq, prev_hash, payload_sha256, ts, tool_id))`,
первая запись ссылается на `0*64`. Подмена/удаление записи ломает `verify()`.

## HTTP-поверхность (ADR-006/007/008)

| Маршрут | Поведение |
|---|---|
| `GET /v1/models` | OpenAI-совместимый список моделей |
| `POST /v1/chat/completions` | JSON или SSE (`stream=true`), `tool_calls`, `usage`, коды ошибок OpenAI |
| `POST /v1/systemone` | вход по `specs/systemone.schema.json`; ответы `choice/noul/score` по `$defs` |
| `POST /v1/projects/{p}/decisions` | создание решения; обязателен `Idempotency-Key`, ответ `{"decisionResource": ...}` + `ETag` |
| `GET /v1/projects/{p}/decisions/{id}` | ресурс решения, `If-None-Match` → 304 |

Идемпотентность: тот же `Idempotency-Key` и то же канонизированное тело возвращают
тот же ресурс (200); другое тело — 409. `decisionResource.result` валидируется
`specs/decision-envelope.schema.json`; сам ресурс — `specs/decision-resource.schema.json`.

Fail-safe: при недоступной модели решения получают `status=unavailable`,
`decision=null`, `state=UNAVAILABLE`; `/v1/systemone` — `status=unavailable`;
`/v1/chat/completions` — 503 с `status=unavailable`. Инструменты MCP возвращают
`isError=true` с `fail_safe_status=unavailable` (сообщение — из `errors` спеки).

## Тесты и smoke

```bash
PYTHONPATH=packages/mcp-server/src python3 -m unittest discover -s tests -t . -v
PYTHONPATH=packages/mcp-server/src python3 -m mcp_server --profile arch --stub-model --smoke
```

Покрыто: контракт каждого инструмента и маршрута, stdio JSON-RPC в подпроцессе,
профили, fail-fast, provenance/`response_sha256`, инъекция в rationale
(`no_imperative_text`), allowlist, `adr_number_reusable`, идемпотентность + ETag,
fail-safe, хеш-цепочка аудита на 1000 записях и обнаружение подмены.

Стек: PyTorch — единый для workspace (AD-17); реальный артефактный бэкенд подключает
torch/transformers лениво. Импорт из `research/**` запрещён (ADR-011 D4).
