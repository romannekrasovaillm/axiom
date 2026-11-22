# ЛИНЗА 5/8 — архитектура встраивания pocket-модели в ArchSpine

Дата: 2026-11-22 · generated_fact (факты с адресом) + `[inferred]` (оценки) · JSON-двойник: `integration.yaml`
Модель: `/home/roman/axiom` (`net/`+`env/`, §13-протокол агента) · Харнесс: **`/home/roman/archspine`** v0.8.8, HEAD 22.11
⚠ Задание называло `~/spine-bank` — это снапшот от 18.10 (другие номера строк); все адреса ниже сверены с archspine.

## 0. Решение в трёх строках
1. Pocket подключается **как провайдер `LlmProvider`** (`[models.pocket]`, `kind="pocket"`), а не как правка агента: единственная воронка `agent.rs:1996 build_request` провайдер-агностична.
2. Между ними обязателен **bridge**: харнесс шлёт нативные `tools[]` (`openai_compat.rs:374-382`), pocket обучен плоскому `<tool_call>{"name","args"}</tool_call>` (`rollout_harness.py:71-79`). Перевод — в провайдере, `agent.rs` не трогается.
3. **Fail-closed по построению**: невалидный ответ = fallback-модель или HUMAN/blocked, никогда не текст-догадка; вердикты остаются механике (`tool.rs:947+`, ADR-100).

## 1. Точки встраивания (что именно меняется)
| # | Слой | Что | Сдача |
|---|---|---|---|
| **IP-S** | serving (axiom) | новый `tools/pocket_serve.py`: `/v1/chat/completions` → `render_messages` → `JaxLMAdapter.generate` → `net.infer.generate_fast` (ban_fn=no-repeat-4) | **новый файл** (`env/jaxlm_adapter.py:92-108,819-828,553-577`; `net/infer.py:422-437`) |
| **IP-1** | провайдер | `src/llm/pocket.rs`, `kind="pocket"`: рендер `ToolSpec` в промпт + парсинг `<tool_call>` + валидация аргументов | новый файл (`llm.rs:558-575`; прецеденты `harness_cli.rs:1-26`, `replay.rs:1-16`) |
| **IP-2** | агентный цикл | `agent.rs:1996` (воронка), `:2085` complete, `:2144` stream | **0 строк правок** |
| **IP-3** | текстовые роли | `cron.rs:232`, `distill.rs:120`, `eval.rs:578`, `bench.rs:336`, `rubric/judge.rs:41` | конфиг (`cli/rubric.rs:1171` уже умеет `--model`) |
| **IP-4** | рой | `.arch/swarm/profiles.yaml`: `adapter="spine"`, `model="pocket"`, `role=implementation`, `fallback_models=[deepseek]` | конфиг (`swarm/profile.rs:33-77,327-343`; квота `llm/quota.rs:1-20`, ADR-180/181) |
| **IP-5** | CLI | `arch-be run --model pocket` + `default_model` как рубильник | конфиг (`cli/agent.rs:50`) |
| NOT | механика | fitness/gate, mode_chain, recover, model_query, trust | **не встраиваем** — вердикт механический |

Факт про «нулевые правки» IP-2: агент не знает, кто провайдер, — `build_request` собирает `ChatRequest{messages,tools,temperature,max_tokens,thinking,session_id}` (`llm.rs:237-253`) и отдаёт его трейту.

## 2. Контракт (`pocket/chat/v1`)
**Запрос:** `temperature=0.0` (greedy, `net/infer.py:9-11`), **`seed`** = `sha256(role|prompt_sha256|model_rev)[0..8]` (детерминированная функция, НЕ время), `max_tokens` из конфига, `top_p=1.0`, `stream=false`, `tools[]` **не отправляются** (схемы рендерятся в system), `no_repeat_ngram=4`.
**System-промпт** (стабильный префикс первым — кэш/реплей): роль и границы → формат хода → `## Инструменты` (name \| description \| parameters, ключи отсортированы, порядок = порядок `req.tools`) → критерий приёмки → `<|assistant|>` (`render_messages`).
**Ответ:** стандартные `choices[].message.content/finish_reason/usage` + расширения: `system_fingerprint="pocket-<ckpt12>"` (= `ServingRevision.system_fingerprint`, `autonomy/types.rs:142-155`) и блок `spine`: `{policy_version, checkpoint_sha256, tokenizer_sha256, decode, seed, token_ids_sha256}`. Пин checkpoint = sha256 канонического JSON конфига (`axiom/env/net_executor.py:104-106`).
**Ошибки:** `503 pocket_unavailable` → fallback, `422 pocket_context_overflow` → `ContextOverflow` (`retry.rs:32-34`), `500` → `invalid`.
**Валидация — на клиенте** (`pocket.rs`): в API нет `response_format` (`openai_compat.rs:374-382`), поэтому схема роли (`assets/schemas/pocket/<role>.json`) проверяется харнессом.

## 3. Fail-closed
| Класс | Реакция | Повтор |
|---|---|---|
| `valid` | принимается, provenance `generated_fact`/`auditor_draft` | — |
| `invalid_json`, `schema_violation`, `unknown_tool_name`, `invalid_args` | ответ **отбрасывается целиком**; ни аргументы, ни текст не идут дальше | нет (тот же seed → тот же мусор) |
| `truncated_length`, `empty`, `overlong` | отбрасывается; для `overlong` — 422/`ContextOverflow` | нет (нужен `pocket_compact`, G-3) |
| `timeout`, `unavailable` | отбрасывается; исход **неизвестен** — трактуется как «ответа не было» | да, с тем же seed (идемпотентно) |
| `503/422` транспорта | fallback-модель роли | по матрице `retry.rs` (5xx — да, 4xx — нет) |
| 3 invalid подряд | circuit breaker → fallback до конца сессии | — |
- **Два исхода вместо догадки:** (а) одна попытка на `fallback`-модели роли (событие `pocket_fallback`), (б) `propose_options(critical)`/review_inbox → HUMAN/blocked. Pocket-текст **никогда** не становится вердиктом, фактом приёмки или дефолтом.
- **Аргументы инструмента — до dispatch.** Сейчас `parse_arguments` превращает битый JSON в `Value::String` (`openai_compat.rs:1551-1556`); для pocket это запрещено — обязательна проверка по `ToolSpec.parameters`, иначе мусор доедет до инструмента. Сам dispatch уже fail-closed: неизвестный инструмент → `ToolOutput::err`, политика `Deny` → err (`tool.rs:947+`).
- **Не ретраить invalid:** новый `ErrorKind::InvalidModelOutput` с политикой `None` в матрице `retry.rs:24-45` (429/5xx/Network — ретраятся, 4xx/Auth/CircuitOpen — нет). Иначе петля «тот же seed → тот же мусор».
- **Circuit breaker:** 3 invalid подряд по роли → роль в fallback до конца сессии (`pocket_circuit_open`).
- **Границы происхождения:** выход pocket = `generated_fact`/`auditor_draft`; приёмка — механика или человек. Судейская независимость: `[judge.families] "pocket"="pocket"` + `require_distinct_family=true`, иначе pocket судит pocket (`config.example.toml:413-423`).
- **Контекст:** `generate_fast` держит `max_len=8192` (`net/infer.py:432`), агентский бюджет — `context_budget_tokens=6000000` (`config.example.toml:277`) → при `prompt_tokens>limit` отказ 422, а не «усечём на глаз».

## 4. Кэш и детерминизм
Предусловия: greedy + явный seed + no-repeat-4gram (`env/jaxlm_adapter.py:23-26`; greedy давал 54% петель, с баном 0.0% — `env/eval_prompts.py:1-10`) + один путь декода `generate_fast` с non-FP8 pin (ADR-061) + фиксированный токенизатор.
**Дырка, которую надо закрыть:** харнесс **не отправляет seed** — в `ChatCompletionsBody` его нет (`openai_compat.rs:374-382`), в `SamplingRevision` тоже (`autonomy/types.rs:161-171`); `seed` в `openai_compat.rs:404` — это время для джиттера ретраев. Без правки «тот же промпт → тот же результат» не гарантируется.
**Ключ кэша** (по образцу `judge_cache.rs:1-12`): `sha256(protocol_version | policy_version+checkpoint_sha256 | prompt_bytes | decode{temp,seed,top_p,no_repeat} | schema_version)`. Любой компонент изменился → промах. **Невалидные ответы тоже кэшируются** (иначе метрики ролей невоспроизводимы). Provenance видна (`cache.{key,at,hits}`), кэш не подменяет происхождение. Регрессия — кассета `kind="replay"` (`replay.rs:1-16`, `SPINE_RECORD_CASSETTE`).
Инвариант: 2 прогона (prompt, seed, model_rev) → байт-идентичный ответ.

## 5. Телеметрия (чтобы считать метрики ролей)
Новое событие журнала `llm_turn` (append-only JSONL, `agent/journal.rs`) с полями: `role, call_site, model, policy_version, system_fingerprint, prompt_sha256, prompt_tokens, response_sha256, response_tokens, validity, parse_class, seed, cache_hit, latency_ms, fallback_used, tool_calls_n, args_schema_ok, finish_reason`.
Сейчас пишется только `assistant{content,tool_calls,reasoning}` + `usage{model,tokens}` (`agent.rs:866-877, 2174-2190`) — промпта и **вердикта валидности** в журнале нет; `metrics.rs:1-25` считает из `sessions/*.jsonl`.
Тексты промптов: `[models.pocket].log_prompts = hash|full|off`, дефолт `hash` (секреты в промптах есть, редактор уже стоит).
Метрики по роли: `first_pass_valid_rate`, распределение классов invalid, `fallback_rate`, `tokens_per_valid_outcome`, p50/p99 latency, `circuit_opens`, `cost_saved_vs_cloud`. Источник истины — журнал, не самоотчёт модели.

## 6. Rollout
| Стадия | Что делает | Критерий перехода | Откат |
|---|---|---|---|
| **S0 shadow** | вызов только в приборе (`bench`/eval), ответы в кассету, прод не читает | valid ≥0.95 на ≥300 промптах; структурное совпадение tool_calls ≥0.90; 0 битых JSON до инструмента; p99 ≤180 с (`network_retry_budget_secs`); воспроизводимость 100% | нечего откатывать |
| **S1 assist** | черновик `auditor_draft`, выбирает гейт/человек; сравнение с облаком | accept-without-edit ≥0.80 на 100 задачах роли; invalid ≤0.02; breaker не открывался 10 сессий; 0 error-находок гейта, атрибируемых pocket | конфиг: роль → облако |
| **S2 автономно (текст)** | cron-дайджест, distill, gap-вопросы, имена правил | 2 недели без инцидентов; стоимость на проверенный исход ниже облака; схемы проверяются механически | `enabled=false` / `default_model` |
| **S3 автономно (инструменты)** | агентный цикл в worktree-песочнице (ADR-176) | fallback настроен и проверен; breaker+кассеты включены; приёмка только механикой (`gate accept`) | kill-switch + `git reset` по baseline MANIFEST |
Понижение — по факту: любая error-находка гейта, атрибируемая pocket, ИЛИ 3 invalid подряд. Пороговые числа — предложение `[inferred]`, фиксируются после замера S0.

## 7. Эксплуатационный контракт (владелец, идемпотентность, версии, SLA, защита)
**Владелец контракта `pocket/chat/v1` — модуль `src/llm/pocket.rs`** (харнесс): он определяет поля, классы ошибок и вердикты; `tools/pocket_serve.py` их только реализует (прецедент объявления владельца — `harness_cli.rs:3-4`). Схемы ролей — `assets/schemas/pocket/<role>.json`, владелец тот же.
**Идемпотентность.** Ключ идемпотентности = ключ кэша (§4): повтор с тем же `(prompt, decode, model_rev)` не создаёт новую запись и **не меняет вердикт** — включая закэшированный невалидный ответ. Окно дедупликации — жизнь записи кэша (потолок `MAX_ENTRIES=200`, вытеснение по времени, как `judge_cache.rs`); за окном повтор законен и всё равно детерминирован seed'ом, а не кэшем.
**Порядок и доставка.** Ответ несёт `response_id`; tool-call'ы — детерминированные id `pocket-<turn>-<n>`. Формат §13 = **ровно один** `<tool_call>` на ход (`rollout_harness.py:71-79`) ⇒ контракт tool-пар (ADR-084, `sanitize_tool_pairs`) не может быть нарушен по построению; санитайзер остаётся страховкой, а не ремонтом. Доставка — at-most-once: ответ либо целиком, либо ошибка (`stream:false`), частичного ответа нет.
**Неизвестный исход.** Таймаут/обрыв **после** отправки = `unavailable` (не `invalid`): fallback, повтор допустим только с тем же seed (тогда идемпотентно).
**Версионирование.** `protocol_version` входит в ключ кэша и в тело; ломающее изменение → `pocket/chat/v2`, v1 живёт до S3 + 2 стадии. `schema_version` роли и `PROMPT_VERSION` (аналог `judge_cache.rs:42`, `MAX_ENTRIES` там же `:37`) инкрементятся при правке шаблона/схемы ⇒ промах кэша, а не старый вердикт; кассеты прошлых версий в strict-режиме не воспроизводятся. Несовпадение версий сервер↔харнесс — warning в `llm_turn` и проверка в `doctor`.
**Таймауты/SLA.** connect 1 с, read по p99.9 на роль (narrate 30 с, execute 120 с), ретраи в одном слое — тот же принцип, что в axiom (`openai_adapter.py:23-26`). Доступность локального сервера — цель ≥0.99 к S3; деградация = fallback, не очередь (пул квоты ADR-180 к pocket не применяется: она не тратит внешнюю квоту).
**Защита данных.** bind строго `127.0.0.1` (или unix-socket), `api_key` из env, пустой ключ допустим только на loopback; прокси-переменные не наследуются (`trust_env=False`-эквивалент, как `clients/openai_http.py:10-11`). Главный выигрыш роли: **промпт не покидает машину** — банковский код и модель архитектуры не уходят вендору; журнал по умолчанию хранит хеши, не тексты.

## 8. Допущения и пробелы
- A-1 `[inferred]` pocket слаб (skeleton-масштаб, SFT на формат `<tool_call>` не подтверждён) → роли судьи и вердикта не отдаются ни на одной стадии.
- A-2 serving живёт **вне** `env/`: reward-контур C-039 запрещает импорт HTTP/LLM внутрь (`axiom/CONSTRAINTS.yaml:517-525`).
- G-1 кто держит процесс `pocket_serve` (systemd user unit? `ops/`?) и порт — владельцу эксплуатации.
- G-2 правка контракта провайдера ради `seed` (`ChatRequest.seed` + `SamplingRevision.seed`) — это ADR, не «мелкая правка».
- G-3 правило `pocket_compact` при 8192: последние K ходов + system **или** отказ с `ContextOverflow` — от выбора зависит, каким ролям pocket доступен вообще.
- G-4 есть ли у чекпойнта SFT на формат `<tool_call>` (без него S3 недостижим).

**Подписи (одним списком, необратимого не сделано):** ни одного необратимого действия в линзе нет; созданы только `5-integration.md` и `integration.yaml` в `.scratch/archspine-roles/`.
