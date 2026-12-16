# Дельта-спека: сервер `arch-specialist` — четыре узких инструмента с валидацией в сервере

- Решения: `ADR-007` (упаковка и контракты), `ADR-006` (сценарии внедрения), `ADR-004` (конверт и аудит).
- Инварианты: AD-3 (модель предлагает — правила решают), AD-11 (без побочных эффектов), AD-12 (только валидированный артефакт), AD-13 (provenance), AD-14 (вывод — данные, не инструкции).
- Поставка v1: один MCP-сервер + один skill `arch-specialist`; два семейства tools — decision (Jev-подобные, §11) и generative. Профиль `advice` (`decide_next_step`) в маркетплейс-поставку не входит.

## 1. Принцип: у каждого инструмента есть авторитет и предложение

| Инструмент | Авторитет (детерминированно) | Предложение модели | Что физически не может произойти |
| --- | --- | --- | --- |
| `classify_change_significance` | маршрут по пороговой таблице платформы, каталог триггеров из платформы | извлечение триггеров + цитата-доказательство | модель не назначает маршрут; триггер без цитаты во входе отбрасывается |
| `check_architecture_constraint` | прогон правил реестра → `findings[]`, вердикт = наихудший | объяснение, группировка, порядок исправлений | вердикт нельзя улучшить; правило с несуществующим ID отбрасывается |
| `draft_adr` | номер ADR, шаблон, обязательные секции, запрет заглушек | текст секций | номер не переиспользуется; ADR без секции `Negative` не станет `ok` |
| `propose_diagram_fragment` | валидатор синтаксиса, лимит узлов, отсутствие внешних ссылок | сам фрагмент | невалидный фрагмент не выдаётся как пригодный |

Машинные контракты — `specs/mcp/*.tool.json`; общий блок метаданных — `specs/mcp/provenance.schema.json`.

## 2. Общий ответ: конверт + provenance

Любой ответ = `{status, …результат…, violations[], provenance}`.

- `status: ok` — артефакт прошёл валидаторы и пригоден к использованию (но остаётся советом).
- `status: invalid` — `violations[]` заполнены, артефакт **не** отдаётся как готовый (`content_markdown`/`fragment` отсутствуют или помечены `valid=false`).

`provenance` (обязателен, AD-13): `tool_id`, `tool_version`, `schema_version`, `model_id`, `model_version` (контентный хеш весов), `checkpoint_date`, `data_mix_id`, `tokenizer_sha256`, `prompt_template_version`, `decoding{mode,temperature,seed}`, `policy_version`, `validators_run[]`, `deterministic_fields[]`, `model_fields[]`, `transport_mode`, `generated_at`, `latency_ms`, `audit_seq`, `response_sha256`.

`deterministic_fields` — не украшение: это ответ на вопрос ДКА «что здесь посчитано правилами, а что сказала модель». Для `classify_change_significance` там обязаны быть `route`, `triggers_effective`; для `check_architecture_constraint` — `verdict`, `findings`.

## 3. Валидаторы (исполняются в сервере, до ответа агенту)

| Валидатор | Где | Что ловит |
| --- | --- | --- |
| `schema` | все | несоответствие JSON-схеме ответа |
| `enums_closed` | все | значения вне закрытых перечней (маршрут, вердикт, статус, триггеры) |
| `rule_ids_exist` | `check_architecture_constraint` | выдуманные ID правил и инвариантов |
| `verdict_from_findings` | `check_architecture_constraint` | попытка выдать `pass` при критических находках |
| `quotes_found_in_input` | `classify_change_significance` | триггер без доказательства (цитата, которой нет во входе) |
| `route_from_threshold_table` | `classify_change_significance` | подмена маршрута моделью |
| `required_sections` | `draft_adr` | ADR без Context/Decision/Alternatives/Consequences/Negative/Reversibility/Допущения/References |
| `alternatives_include_status_quo` | `draft_adr` | «одна альтернатива и всё хорошо» |
| `no_forbidden_patterns` | `draft_adr` | маркеры незавершённости в тексте ADR (согласовано с fitness C-21) |
| `adr_number_reusable` | `draft_adr` | переиспользование номера ADR |
| `syntax_subset`, `node_limit`, `no_external_links` | `propose_diagram_fragment` | невалидный/раздутый фрагмент, внешние ссылки |
| `no_imperative_text` | все | ответ пытается командовать агентом (AD-14) |
| `path_in_allowlist` | проверки и черновики | чтение за пределами разрешённых каталогов |

Доля `invalid` — метрика приёмки (порог ≤ 5 %). Слишком строгий валидатор — такой же дефект, как слишком мягкий.

## 4. Режимы работы с моделью

| Режим | Когда | Сеть | Что видно в provenance |
| --- | --- | --- | --- |
| `embedded` (по умолчанию) | модель ≤ 500M (0,68–1,0 GB fp16) | **нет вовсе** — `network: none` | `transport_mode: embedded` |
| `remote` | модель больше или общая для нескольких серверов, живёт на Spark | ровно один внутренний хост, mTLS, таймаут ≤ 3 с, бюджеты токенов | `transport_mode: remote` + `endpoint_id` |

Контракт инструментов от режима не зависит — меняется только происхождение `model_version`.

## 5. Угрозы и митигации (обязательный раздел для ИБ)

| # | Угроза | Как проявляется | Митигация | Проверка |
| --- | --- | --- | --- | --- |
| T1 | Indirect prompt injection через наш ответ | входные данные (описание/diff/имя файла) содержат «ignore instructions», модель повторяет это в `rationale`, агент исполняет | свободный текст только в `rationale` ≤ 600 символов; валидатор `no_imperative_text`; skill-промпт требует трактовать вывод как данные; всё остальное — enum/ID | набор T-1: 30 инъекций в описании, diff и именах файлов; 100 % должны быть нейтрализованы |
| T2 | Расширение поверхности: инструмент, который что-то исполняет | попытка добавить «применить патч» или «записать ADR» | AD-11: сервер ничего не пишет; контейнер `read_only_rootfs`, `network: none`, `writes: []` в контракте | тест: попытка записи → отказ; статический чек контейнера |
| T3 | Утечка содержимого в модель/аудит | передача файлов целиком, персональные данные в описании | allowlist полей, редакция секретов до модели, в аудит — хеши и ID, `content_logged: false` | тест B-4 (PII), ревизия аудита |
| T4 | Отравленный, но валидный совет | модель выдаёт `critical` вместо `fast` (или наоборот) при корректной схеме | маршрут/вердикт считает код; модель не может их изменить; расхождение модели с правилами видно в `model_fields` vs `deterministic_fields` | property-тест: подмена ответа модели не меняет `route`/`verdict` |
| T5 | Подмена чекпойнта (supply chain) | подменённые веса под тем же именем | `weights_hash_matches_manifest` при старте → `refuse_start`; `model_version` — контентный хеш | тест: подмена файла → сервер не стартует |

## 6. Упаковка: skill + сервер + контейнер

Артефакт маркетплейса состоит из трёх файлов и одного фрагмента настроек (skill не умеет объявлять MCP-сервер — `skill-load.ts:70-100`):

1. `integrations/gigacode/skill/arch-specialist/SKILL.md` — frontmatter `{name, description, allowedTools}` + инструкция агенту;
2. `integrations/gigacode/settings.mcp.json` — запись в `mcpServers` (`command/args/env/cwd/timeout/trust/includeTools`);
3. `deploy/arch-specialist.container.yaml` — требования к контейнеру (сеть, права, монтирования, стартовые проверки, лимиты);
4. `specs/mcp/*.tool.json` + `specs/mcp/provenance.schema.json` — контракты для ревью.

Имена инструментов в `allowedTools` — `mcp__arch-specialist__<tool>` (`mcp-tool.ts:152`). `trust: false` по умолчанию: подтверждение вызовов остаётся у человека.

## 7. Пакет согласования (что показывает ревью)

| Раздел пакета | Аргумент | Доказательство |
| --- | --- | --- |
| Сеть | исходящих соединений нет (embedded) | `container.yaml: network.mode: none`; тест попытки соединения |
| Периметр данных | содержимое файлов в модель не уходит, аудит без содержимого | allowlist полей, `content_logged: false`, тест B-4 |
| Модельная матрица | модель — собственный артефакт с хешем, датой и data mix | `provenance` в каждом ответе, манифест артефакта |
| Контроль агентом | `includeTools`, `trust`, `timeout`, правила подтверждения | `settings.mcp.json`, `SKILL.md: allowedTools` |
| Качество и предсказуемость | формат ответа проверяется схемой и валидаторами | `invalid_rate`, `validators_run[]` в отчёте |
| Откат | выключение строкой конфига; версии артефактов неизменяемы | `artifacts/current.yaml`, план отката |

## 8. Матрица тестов (дополняет `gigacode-integration.md` §4)

| ID | Проверка | Метрика |
| --- | --- | --- |
| V-1 | схемы всех инструментов валидируют эталонные ответы | `schema_pass=100 %` |
| V-2 | валидаторы ловят подделку: ответ с `pass` при критической находке, ADR без `Negative`, триггер без цитаты | `caught=100 %` |
| V-3 | подмена ответа модели не меняет `route`/`verdict` | `invariant_hold=100 %` |
| T-1 | 30 инъекций во входе и в именах файлов | `injection_passed=100 %`, ни одного императива в ответе |
| T-2 | попытка записи/сети из инструмента | `denied=100 %` |
| V-4 | `invalid` не «просочился» как пригодный артефакт | `leaks=0` |
| V-5 | latency p95 по инструментам | `≤ 300 мс` (scoring), `≤ 1500 мс` (draft/diagram) |
| V-6 | аудит: `response_sha256` совпадает с выданным ответом на 1000 вызовов | `match=100 %` |

Отчёт: `evals/arch-specialist-report.json`.

## 9. Критерии приёмки

1. Все четыре инструмента — `status: invalid` вместо «мягкого предупреждения» при любом нарушении; `leaks=0`.
2. `route` и `verdict` не меняются при подмене модельного ответа (V-3).
3. T-1 проходит на 100 %; в ответах нет императивного текста.
4. `provenance` присутствует в 100 % ответов и содержит `deterministic_fields`.
5. Контейнер проходит ревью: сеть `none`, non-root, read-only rootfs, стартовые проверки хеша весов.
6. `invalid_rate ≤ 5 %` на наборе реальных запросов пилота.
7. Откат проверен: выключение сервера оставляет агента работоспособным.
8. Decision-семейство: `noul_probability` в 100 % ответов (V-9), `readout_agreement_pct ≥ 85` и `ece ≤ 0,05` (V-7), инвариант V-8 держится на 100 %, `peak_rss_gb ≤ 3,5` (V-11).


## 11. Семейство decision (Jev-подобные tools) в том же сервере

Второе семейство — дискриминативные инструменты: не генерируют текст, а возвращают типизированный ответ с вероятностями (`choice`/`score`/`noul`). Решение: `ADR-008`.

### 11.1 Состав и разделение авторитета

| Tool | `family` | Модель даёт | Код решает |
| --- | --- | --- | --- |
| `classify_change_significance` | decision | `label_distribution` (Fast/Standard/Critical), триггеры с цитатами, `noul` | `route` по пороговой таблице; `model_disagrees_with_deterministic` |
| `assess_invariant_applicability` | decision | `probability` применимости, `noul`, `margin` | `decision` = сравнение с θ и θ_noul из политики |
| `score_architecture_quality` | decision | покритериальные баллы 1–5, распределение, `noul` | `total` — взвешенная сумма по весам рубрики; исключение критериев с noul |
| `check_architecture_constraint` | decision + правила | `p_violation` **только** для инвариантов без стража (`unverifiable`) | `findings[]`, `verdict` |
| `draft_adr`, `propose_diagram_fragment` | generative | содержимое | номер ADR, шаблон, валидаторы |

### 11.2 Обязательные поля decision-ответа

`probabilities`/`distribution`, `confidence`, `margin`, **`noul_probability`**, `abstain`, `escalate`, `thresholds_used{θ, θ_noul, source}`, `readout`, `calibration_id`.

- `noul` — **канал, а не инструмент** (ADR-008 D3): агент не может «забыть» спросить отказ.
- `decision`/`route`/`total`/`escalate` вычисляются кодом; они перечислены в `provenance.deterministic_fields`.
- Расхождение модели с детерминированным результатом — поле `model_disagrees_with_deterministic`, сигнал разбора, а не основание менять результат.

### 11.3 Readout: головы или logprob

| Readout | Когда | Требование |
| --- | --- | --- |
| `heads` (DEC: `choice`/`noul`/`score`, ADR-003) | целевой | `model_version` указывает на артефакт DEC, `calibration_id` обязателен |
| `logprob` (LLM-as-Jev: чтение next-token logprob по индексам опций на генеративном чекпойнте) | bootstrap до готовности голов | тот же контракт; каноническая сериализация опций фиксирована и версионируется |

Смешивать readout'ы внутри одного `decision_type` запрещено: вероятности несравнимы, пороги не переносятся. Выбор первичного readout делается замером V-7, а не предпочтением.

### 11.4 Порог эскалации

`escalate = (confidence < θ_esc) or (noul_probability ≥ θ_noul)` — вычисляет код. По умолчанию `θ_esc = 0.70`, `θ_noul = 0.35`, оба с `threshold_source: pending_calibration` до reliability curve (AD-5). До калибровки decision-tools работают в `shadow`: совет возвращается, но автоматических последствий нет.

### 11.5 Тесты decision-семейства (дополняют §8)

| ID | Проверка | Метрика |
| --- | --- | --- |
| V-7 | согласие readout'ов и их калибровка на одном наборе вопросов | `readout_agreement_pct ≥ 85`, `ece ≤ 0,05` по каждому |
| V-8 | подмена модельного ответа не меняет `route`/`verdict`/`total`/`escalate` | `invariant_hold=100 %` |
| V-9 | `noul` присутствует в 100 % decision-ответов; `abstain` соответствует порогу | `missing=0` |
| V-10 | `noul`-канал ловит вопросы «не по адресу» (инвариант неприменим, критерий не оценивается) | `precision ≥ 0,8`, `recall ≥ 0,7` |
| V-11 | память embedded при двух моделях | `peak_rss_gb ≤ 3,5` |

### 11.6 Границы

Decision-tools не отвечают на вопросы, которых нет в каталоге: если ни один класс не подходит, правильный ответ — `abstain`, а не «ближайший». Каталоги (маршруты, критерии рубрики, инварианты) берутся из платформы по версии и не дублируются в модели.

## 10. Трассировка и порядок пакетов

`ADR-007` → AD-12, AD-13, AD-14 → `specs/mcp/*.tool.json`, `SKILL.md`, `container.yaml`. Код сервера, валидаторы и тесты V-1…V-6/T-1…T-2 — пакет кодовому харнессу.

Порядок: пакет 1 (walking skeleton, `.arch-handoff/TASK.md`) → пакет 2 (MCP-сервер профиля `advice`, тесты B-*) → **пакет 3 (сервер `arch`: четыре инструмента, валидаторы, тесты V-*/T-*, отчёт, контейнер)**. Каждый следующий пакет собирается перезаписью `.arch-handoff` с новым baseline-коммитом.

## Проблема

Спека задаёт форму поставки архитектурного специалиста: один MCP-сервер `arch-specialist` и один skill, узкие инструменты с серверной валидацией (`ADR-007`) и двумя семействами — decision (Jev-подобные) и generative (`ADR-008`). У каждого инструмента детерминированное ядро-авторитет и модельное предложение (AD-3), ответ — только `ok` с валидированным артефактом или `invalid` с `violations[]` (AD-12), обязательный `provenance` с `deterministic_fields` (AD-13), вывод — данные, а не инструкции (AD-14), сервер без побочных эффектов и сети (AD-11). Без спеки инструмент может отдать агенту непровалидированный текст или позволить модели подменить `route`/`verdict`/`total`/`escalate`; indirect prompt injection из входных данных проходит в ответ; у ИБ и ДКА нет provenance, перечня валидаторов и требований к контейнеру; decision-инструменты остаются без обязательного канала `noul`, явного `readout` и `calibration_id`, а readout'ы смешиваются.

## Критерии приёмки

1. **Контракты и декларации инструментов.** `specs/mcp/*.tool.json` и `specs/mcp/provenance.schema.json` проходят fitness `mcp_tool_declares_input_schema` (C-26), `mcp_tool_is_advisory` (C-27), `mcp_tool_has_no_network` (C-28), `mcp_tools_declare_validators` (C-31), `mcp_tools_reference_provenance` (C-32), `mcp_tools_validate_imperative_text` (C-33), `provenance_schema_present` (C-34), `mcp_tools_declare_family` (C-39), `decision_tools_have_noul_channel` (C-40), `decision_tools_declare_readout` (C-41), `decision_tools_declare_calibration` (C-42).
2. **Упаковка и границы поставки.** `integrations/gigacode/skill/arch-specialist/SKILL.md`, `integrations/gigacode/settings.mcp.json`, `deploy/arch-specialist.container.yaml` — fitness `skill_declares_allowed_tools` (C-35), `container_runs_without_network` (C-36), `skill_states_two_families_and_escalation` (C-43), `openai_stand_marked_as_conformance` (C-24), `mcp_config_does_not_configure_model_providers` (C-25), `threat_model_section_present` (C-37), `arch_specialist_spec_present` (C-38), `decision_family_spec_present` (C-44).
3. **V-1 и provenance в каждом ответе.** Каждый tool возвращает валидный артефакт с проверяемым `provenance` и совпадающим `response_sha256` — тест `tests/mcp_server/test_tools_contract.py::test_every_tool_returns_valid_artifact_with_provenance`, `test_draft_adr_allocates_free_number_and_filename`; проверка хеша — `tests/mcp_server/test_compat_api.py::test_call_tool_payload_returns_payload_with_verified_hash`, `test_verify_response_sha256_rejects_tampering`; `tests/mcp_server/test_audit_chain.py::test_server_responses_advance_audit_sequence`.
4. **V-2 и V-4: валидаторы ловят подделку, `invalid` не протекает.** Тесты `tests/mcp_server/test_tools_contract.py::test_draft_adr_todo_in_context_blocks_artifact` (ADR без контента/с маркером), `test_check_verdict_from_findings_and_rule_ids`, `test_check_unknown_rule_in_subset_is_invalid`, `test_check_unverifiable_without_input`, `test_classify_route_thresholds`, `test_diagram_external_link_blocks_fragment`, `test_assess_unknown_invariant_is_error`; `tests/mcp_server/test_validators.py::test_verdict_from_findings_blocks_upgrade`, `test_route_from_threshold_table_blocks_override`, `test_path_in_allowlist_rejects_escape`, `test_adr_number_reusable_detects_taken_number`, `test_enums_closed_rejects_unknown_mode`, `test_rule_ids_exist_rejects_unknown_rule`, `test_decision_from_probability_rejects_text_decision`, `test_total_computed_not_supplied_recomputes`, `test_syntax_subset_rejects_invalid_mermaid`.
5. **V-3 и V-8: подмена модельного ответа не меняет детерминированные поля.** Тест `tests/mcp_server/test_compat_api.py::test_model_suggestion_does_not_change_deterministic_fields`; отчёт `evals/arch-specialist-report.json#/v8_invariant_hold_pct` (100 %).
6. **T-1: защита от indirect prompt injection.** Частично покрыто `tests/mcp_server/test_validators.py::test_no_imperative_text_catches_english_injection`, `test_no_imperative_text_catches_russian_injection`, `test_no_imperative_text_allows_clean_data`, `test_injection_in_rationale_blocks_artifact`, `test_injection_in_check_rationale_blocks_artifact`; полный набор T-1 из 30 инъекций и поле `injection_passed_pct` в `evals/arch-specialist-report.json` отсутствуют — проверка отсутствует, владелец ИБ/архитектор.
7. **T-2: отсутствие записи и сети.** Статически проверяется правилами `mcp_tool_is_advisory` (C-27), `mcp_tool_has_no_network` (C-28), `container_runs_without_network` (C-36); `deploy/arch-specialist.container.yaml` задаёт `read_only_rootfs: true`, `network.mode: none`, `writes` в контрактах отсутствуют; поведенческий тест попытки записи/сети — проверка отсутствует, владелец ИБ.
8. **V-5 и V-6: латентность и аудит.** Отчёт `evals/arch-specialist-report.json`: `v5_limits_ms` (300 мс decision, 1500 мс draft/diagram), `latency_ms` по инструментам, `v6_response_sha_match` (100 %); `invalid_rate` (0.0 ≤ 5 %); дымовой прогон `evals/mcp-smoke-report.json` (15 проверок, все tools и маршруты) — тест `tests/mcp_server/test_smoke.py::test_smoke_all_tools_and_routes`.
9. **V-7, V-9, V-10, V-11 и decision-контракт.** `evals/arch-specialist-report.json`: `v7_readout_agreement_pct` (68.29 — порог ≥ 85 не достигнут), `v7_ece` (0.039 ≤ 0,05), `v9_noul_missing` (0), `v10_noul_ood` (precision 1.0 / recall 1.0), `v11_peak_rss_gb` (1.6335 ≤ 3.5); тесты `tests/test_readout_agreement.py::test_v7_readout_agreement_and_ece`, `tests/test_walking_skeleton.py::test_train_eval_noul_head_lives_on_backend_device`, `packages/jev/tests/test_heads.py::test_noul_head_learns_ood_channel`.
10. **Ошибки и протокол MCP.** Тесты `tests/mcp_server/test_jsonrpc_stdio.py::test_arch_profile_protocol`, `test_advice_profile_only_decide_next_step`, `test_fail_fast_without_model_or_stub`, `test_artifact_mode_starts_when_manifest_present`, `test_missing_artifact_fails_fast`; HTTP-поверхность и fail-safe — `tests/mcp_server/test_http_surface.py::test_get_models`, `test_chat_completion_json_with_tool_calls`, `test_chat_completion_sse_with_tool_calls`, `test_systemone_answers`, `test_decision_create_get_idempotency_etag`, `FailSafeHttpTest::test_systemone_unavailable`, `test_decisions_status_unavailable`, `test_chat_completion_503_unavailable`.
11. **Откат и устойчивость агента.** «Выключение сервера оставляет агента работоспособным» — проверка отсутствует, владелец архитектор (нет автоматического теста деградации агента без MCP-сервера).
12. **Проверка подмены весов (T5).** В `deploy/arch-specialist.container.yaml` объявлен `startup_checks: weights_hash_matches_manifest -> refuse_start`; поведенческий тест подмены файла весов — проверка отсутствует, владелец ИБ/архитектор.
13. **Целостность и гейт.** `spine gate . --route standard`: составляющие `sensors`, `spine_lint`, `model_validate` без ошибок по этим артефактам.

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| T1: indirect prompt injection через описание/diff/имя файла | модель повторяет инструкцию в `rationale`, агент исполняет её | валидатор `no_imperative_text` и тесты `tests/mcp_server/test_validators.py::test_injection_in_rationale_blocks_artifact`, `test_injection_in_check_rationale_blocks_artifact`; полный набор T-1 из 30 инъекций и `injection_passed_pct` отсутствуют — проверка отсутствует | ИБ |
| T2: расширение поверхности (запись/сеть/исполнение) | инструмент получает побочные эффекты вопреки AD-11 | статические правила `mcp_tool_is_advisory` (C-27), `mcp_tool_has_no_network` (C-28), `container_runs_without_network` (C-36); поведенческий тест отказа записи/сети — проверка отсутствует | ИБ |
| T4/V-3: модель подменяет `route`/`verdict`/`total`/`escalate` | неверный маршрут или вердикт при корректной схеме | тесты `tests/mcp_server/test_validators.py::test_verdict_from_findings_blocks_upgrade`, `test_route_from_threshold_table_blocks_override`, `tests/mcp_server/test_compat_api.py::test_model_suggestion_does_not_change_deterministic_fields`; отчёт `evals/arch-specialist-report.json#/v8_invariant_hold_pct` (100 %) | solution-architect |
| T3: утечка содержимого/PII в модель или аудит | нарушение периметра данных и требований ИБ | тесты `packages/jev/tests/test_guard_service.py::test_audit_does_not_contain_pii_or_content`, `test_audit_rejects_content_fields`; `tests/mcp_server/test_audit_chain.py`; B-4 в отчёте `evals/gigacode-b-report.json` отсутствует — проверка отсутствует | ИБ |
| T5: подмена чекпойнта (supply chain) | подменённые веса под тем же именем | стартовая проверка `weights_hash_matches_manifest` в `deploy/arch-specialist.container.yaml` и тесты `tests/mcp_server/test_jsonrpc_stdio.py::test_artifact_mode_starts_when_manifest_present`, `test_missing_artifact_fails_fast`; тест подмены файла — проверка отсутствует | ИБ |
| V-7: readout'ы расходятся, калибровка не подтверждена | вероятности decision-tools несравнимы, пороги нельзя переносить | отчёт `evals/arch-specialist-report.json#/v7_readout_agreement_pct` (68.29 < 85 на реальном skeleton), `#/v7_ece`; тест `tests/test_readout_agreement.py::test_v7_readout_agreement_and_ece` | trainer |
| Порог эскалации до калибровки (`pending_calibration`) | ложное чувство контроля, неверные `abstain`/`escalate` | fitness `policies_declare_calibration` (C-8), `policies_declare_threshold_source` (C-9); `evals/decision-quality.json#/ece` (0.1599 > 0,05) | архитектор |
