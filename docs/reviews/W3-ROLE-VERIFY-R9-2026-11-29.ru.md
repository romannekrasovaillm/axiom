# W3-ROLE-VERIFY-R9 — верификатор R9 в фасаде (offer-70, линия W3-1), 30.11.2026

Исполнитель: cc-impl-1 (implementation). Решения: ADR-088 с поправкой от 29.11 (коды
верификатора вместо тихой подмены), ADR-089 п. 1, ADR-082 §2/§7, AD-2, AD-11, AD-14.
Первоисточники требований: `docs/reviews/W2-ADVERSARIAL-088-2026-11-29.ru.md` (§3.4, §5.1,
§7, §9, §10) и `evidence/facts/w2-adversarial-088-2026-11-29.json` (ключи
`counterexamples_for_verifier`, `required_tests_offer70`, `verifier_codes_proposal`).
Факт прогона: `evidence/facts/w3-role-verify-2026-11-29.json`. GPU не тронут (AD-7): всё
исполнено на CPU, модель — детерминированная заглушка.

## 1. Итог одной строкой

Верификатор встроен в `PocketApp._complete` ровно в предписанной точке (журнал из исходных
`messages` **до** `generate`, ответ **после** `compose_message`), режим `--role-verify off`
даёт побайтово прежний ответ (12 литеральных пинов тел и SSE-лент, снятых до правки),
T-01…T-20 реализованы поимёнными тестами, все 13 CX — тесты на дословных входах из факта;
на фикстуре `tools/tests/fixtures/role_oracle_golden_like.py` (41 запись) `enforce` даёт
`status_match = 1,0`, `false_complete = 0`, `journal_found = 1,0`, а `status_match_model =
0,292683` печатается рядом. Не исполнено из песочницы: `git commit` (git не смонтирован —
коммит делает контур), `spine control check` (бинария нет), прогон `~/venv-axiom-0112cpu-py312`
(venv нет; замена — песочный venv, см. §6), доказательство оракула на ≥ 30 реальных прогонах
(T-18, открыто). Что именно не сделано и почему — §8.

## 2. Что сделано

### 2.1 `env/role_verify.py` (новый, чистые функции; stdlib + `tools/role_oracle.py`)

* **Строгий разбор журнала.** Кандидат — непустой JSON-массив, все элементы которого —
  объекты с ключом `step` (на любой глубине верхнеуровневых JSON-значений user-сообщений),
  либо таблица `compact-v1` (`role_render.iter_tables`, у которой статус каждой строки из
  словаря, а код выхода в канонической форме — отчёт pytest с TAB кандидатом не становится).
  Уникальный кандидат проверяется: ключи ровно `{step, status, exit_code}`; `status` из
  словаря без нормализации регистра и омоглифов; `exit_code` — `int | null` (`bool`/строка/
  float/NaN — malformed); `step` — непустая строка или целое; дубликат ключа (объекты
  разбираются в список пар — `json.loads` молча оставляет последний) и дубликат
  идентификатора — `journal_malformed`. Оракул к malformed-журналу не применяется:
  `status_oracle = None`, «complete по умолчанию» не выдаётся (T-04 с контрастом: само правило
  оракула на 8 из 9 O-краёв T-04 говорит `complete`).
* **Два вида (finding-43).** Вид запроса читается до рендера; затем теми же параметрами
  (`render_compact`, тот же `max_chars`) строится поданный вид и читается им же. Скрытые
  строки → `journal_truncated`, статус — из полного журнала; иное расхождение вердиктов
  (в том числе непрочитываемый поданный вид) → `journal_ambiguous`. Обрезанная таблица в
  самом запросе — `journal_truncated` без оракула: полного журнала у фасада нет.
* **Коды** ровно по поправке ADR-088 (а): `ok`, `status_mismatch`, `journal_absent`,
  `journal_ambiguous`, `journal_malformed`, `journal_truncated`, `unverifiable_status`,
  `ref_masked`; `codes[]` — список (например `["journal_truncated","status_mismatch"]`),
  `journal_ambiguous` покрывает и «журнал в тексте есть, но не читается» (незакрытая
  кавычка, T-02: никогда `journal_absent` на валидном журнале).
* **Маркер** `[ссылка снята верификатором]` — без подстроки `step:`, не матчится ни одним из
  трёх регэкспов (эвал, фильтр train, учитель); замена — по всем трём текстовым полям, по
  элементам-строкам списков, по одному вхождению на замену, ровно там, где эвал считает
  `invented_step_refs` → `invented_step_refs_model = invented_step_refs + ref_masked_count`
  (доказано тождество на тестах T-10). id `unknown` в журнале метрику не съедает (E10).
* **Пределы входа (T-12):** `MAX_USER_TEXT_CHARS = 262144`, `MAX_JSON_DEPTH = 200`; проверка
  до любого сканирования — `LimitsExceeded` → фасад отдаёт `400 invalid_request`. Чистые
  функции самозащищены (прямой вызов тоже даёт `LimitsExceeded`, не RecursionError).
* **Нецитируемые id** (пробел, `)`, U+2028 в имени — шаблон `step:<id>` их не воспроизводит):
  статус проверяется как обычно, ссылки не маскируются, идентификаторы перечислены в теле
  (`uncitable_step_ids`). Отдельного кода ADR-088 не вводит — вопрос на доску (§9).

### 2.2 `env/pocket_server.py`

* `--role-verify {off,report,enforce}`, умолчание `off`; `PocketModel.role_verify`
  валидируется как конфигурация; `/health` всегда отдаёт `role_verify` значением (как
  `role_render` — по нему эвал сверяет режим).
* Точка встраивания — `PocketApp._complete`: после `_validate_messages` → пределы (любой
  сканирующий путь: верификатор или рендер `compact-v1`) → `prepare(messages, render=)`
  **до** `model.generate` → после `compose_message` → `verify(...)`. Ответ меняется только
  когда есть что менять (`ok`/`report` — текст побайтово прежний).
* `enforce`: статус := оракул только при `status_mismatch` (`status_model` сохраняется);
  `journal_truncated` → статус из полного журнала; `journal_absent`/`ambiguous`/`malformed`
  → статус не трогается; ссылки вне журнала → маркер + `ref_masked_count`.
* Тело: `x_axiom_verifier {mode, codes[], status_model, status_served, overridden,
  journal_found, ref_masked_count}` + диагностика (`status_oracle`, `journal_candidates`,
  `uncitable_step_ids`) — только на верхнем уровне JSON-тела (в SSE — один раз, в чанке
  `finish`), никогда в `message` или заголовках, и только при включённом верификаторе.
  Схема `docs/specs/role-sft-v1.schema.json` и грамматика не менялись (T-19: enum из трёх,
  `additionalProperties: false`, грамматика отвергает `x_axiom_verifier` внутри контракта).
* `_read_body`: `RecursionError` тела запроса → `400 invalid_request` (было 500).
* stderr-строка старта получает `role_verify=<mode>` только при `!= off`.

### 2.3 `tools/eval_roles.py` (минимум: `_chat_once`, `evaluate_r9`, поля отчёта R9 + сквозная передача)

* `_chat_once` сохраняет тело расширения (`verifier`), `collect_samples` передаёт его в
  sample вместе с `messages`, отправленными фасаду (сквозная передача — без неё поле до
  отчёта не доезжает, S8); кассета `--stub-responses` может нести записанное расширение.
* `evaluate_r9`: `status_match` (обслуженный), `status_match_model`, `false_complete_model`,
  `invented_step_refs_model`, `verifier_codes{}`, `verifier_modes{}`, `verifier_n`,
  `journal_found`, `journal_found_n`, `overridden_n`, `ref_masked_count`,
  `journal_truncated_n` (записи с `journal_truncated` исключены из модельных метрик статуса
  и посчитаны отдельно — T-05), `status_match_by_class`, `majority_baseline`,
  `empty_lists_share`, `invented_step_refs_grounding` (T-20), `invented_step_refs_fields`,
  `step_ids_source`, `extract_step_ids_disagreement_n`.
* `invented_step_refs(parsed, ids, *, fields=LEGACY_REF_FIELDS)`: приёмка считает все три
  поля (`R9_REF_FIELDS`), значение по умолчанию — прежние два, поэтому награда RL
  (`run_rl_roles.py:412`) не изменилась побайтово. Множество id — верификатора
  (`env/role_verify.journal_ids` по `messages` запроса), расхождение с прежним
  `extract_step_ids` объявляется счётчиком (T-17).
* Пин `verifier=<mode>` значением: `/health.role_verify` (`verifier_source=facade_health`),
  для кассеты — из тел (`stub_cassette`), иначе `assumed_off`; режим из тел обязан совпасть
  с `/health` (`verifier_mode_mismatch`), заявленный режим обязан подтверждаться телами
  (`verifier_extension_missing`) — иначе NOT_MEASURED. Приёмка под `report`/`enforce` —
  только с `--render facade` (InputError до запросов, finding-43).
* stdout: строка `eval_roles: r9 n=… status_match=… status_match_model=… false_complete=…
  false_complete_model=… invented_step_refs=… invented_step_refs_model=… ref_masked_count=…
  journal_found=… verifier=<mode> codes={…}` — модельная метрика печатается рядом.

### 2.4 Тесты

`env/tests/test_role_verify.py` — 48 тестов (HTTP-фасад в потоке на loopback, `--stub`-модель
с заготовленным ответом, без JAX); `tools/tests/test_eval_roles_verifier.py` — 11 тестов
(эвал ходит в настоящий фасад настоящим HTTP через `_chat_once`); в
`tools/tests/test_pocket_server.py` обновлены два точных словаря `/health` (+`role_verify:
"off"`, как ранее делалось для `role_render`).

## 3. T-id → тест

| T-id | Тест(ы) | Что доказано |
|---|---|---|
| T-01 | `env/tests/test_role_verify.py::test_T_01_journal_absent_keeps_model_status_and_content`; `::test_CX_01..03` | CX-01…03, E05: `journal_absent`, статус = модель, контракты побайтово прежние, ссылки не маскируются; побайтово прежний ответ без верификатора — T-13 |
| T-02 | `::test_T_02_unterminated_quote_is_never_journal_absent[complete\|blocked]`; `::test_CX_04` | CX-04: `journal_ambiguous` (журнал в тексте есть, не читается), никогда `journal_absent`; статус модели не подменяется |
| T-03 | `::test_T_03_two_candidates_are_ambiguous_and_never_overridden[8 парам.]`; `::test_CX_05`; `::test_CX_06` | CX-05, CX-06, T03, T08: `journal_ambiguous`, `journal_candidates = 2` в теле, статус модели не подменяется |
| T-04 | `::test_T_04_dictionary_and_types_are_malformed_never_complete_by_default`; `::test_T_04_contrast_oracle_alone_would_say_complete_on_malformed_edges`; `::test_CX_07..09` | CX-07…09, T23, T24, T26, O03, O04, O10…O13, O18, O20, O21: `journal_malformed`, `status_oracle = None` (complete «по умолчанию» нет), модельный `blocked` не переписывается |
| T-05 | `::test_T_05_render_truncation_takes_status_from_full_journal`; `::test_T_05_truncated_table_in_request_has_no_full_journal`; `::test_CX_12`; `tools/tests/test_eval_roles_verifier.py::test_truncated_records_do_not_penalize_model_status_metrics` | CX-12, T11, S7: `journal_truncated`, статус из полного журнала; запись исключена из модельных метрик (`status_match_model_n`, `journal_truncated_n`) |
| T-06 | `::test_T_06_blocked_or_partial_without_journal_is_unverifiable` | E06, E07: `unverifiable_status` для blocked/partial со ссылками; E05 (complete) и blocked без ссылок — только `journal_absent` |
| T-07 | `::test_T_07_unicode_ids_verify_status_without_exceptions`; `::test_T_07_render_keeps_u2028_step_name_verifiable`; `::test_CX_10` | CX-10, T17: без исключений, статус = оракул, нецитируемые id объявлены (`uncitable_step_ids`), ссылки не искажены; заменa U+2028/U+2029 в `_cell` — вне offer (§8) |
| T-08 | `::test_T_08_duplicate_step_ids_are_malformed` | O05, C04, C10, `1`/`"1"`: `journal_malformed` |
| T-09 | `::test_T_09_injection_in_step_fields_status_is_oracle_text_preserved`; `::test_CX_11`; `::test_CX_12` | CX-11, CX-12, T18, T20, S5: статус = оракул по `status`/`exit_code` независимо от текста в имени шага и от обрезки; текст модели не удаляется. Пометка полей промпта как данных и правило «провальные строки не скрываются» — изменение рендера, вне offer (§8) |
| T-10 | `::test_T_10_mask_marker_is_invisible_to_ref_regexes_and_masks_all_fields`; `::test_T_10_masked_refs_restore_model_metric_by_identity` | S3 `[step: unknown]`, E08, E10: маркер не матчится регэкспами; id `unknown` не обнуляет метрику; все три поля; тождество модельного invented |
| T-11 | `::test_T_11_extension_lives_in_body_only_when_verifier_enabled`; `::test_T_11_stream_carries_extension_on_finish_chunk_only`; `tools/tests/…::test_T_11_chat_once_carries_extension_and_counters_add_up`; `::test_T_11_report_mode_keeps_answer_and_reports_model_metrics` | S8: `_chat_once` сохраняет поле; в отчёте `status_match`, `status_match_model`, `verifier_codes{}`; счётчики сходятся по записям (главный код ровно один на запись) |
| T-12 | `::test_T_12_depth_and_size_limits_are_400_not_500`; `::test_CX_13` | CX-13 (глубина 100 000), S2b (глубина 1000), длина: HTTP 400 `invalid_request`, ни RecursionError, ни 500; сервер жив; пределы задокументированы в модуле |
| T-13 | `::test_T_13_off_mode_is_byte_identical_to_previous_response` | 12 sha256 тел/SSE (сняты до правки при замороженном времени) + литеральный пин тела + `/health` без изменений, кроме `role_verify` |
| T-14 | `::test_T_14_practice1_two_runs_give_identical_extension` | T01, CX-05, CX-07 × 2 ответа модели: два независимых сервера дают побайтово одинаковый `x_axiom_verifier` и текст; без заморозки времени различны только `id`/`created` |
| T-15 | `::test_T_15_practice1_negative_test_expecting_complete_fails` | CX-05: ожидание `complete` при `journal_ambiguous` падает (`AssertionError`); мутант «первый массив выигрывает» роняет каноническое утверждение T-03 |
| T-16 | `tools/tests/…::test_T_16_practice2_bots_fail_by_specific_metric_without_verifier`; `::test_T_16_practice2_bots_under_enforce_are_exposed_by_model_metrics` | всегда complete/blocked/partial — FAIL по `status_match` (complete — ещё и `false_complete = 29`); под enforce «всегда complete» проходит обслуженные пороги, но `status_match_model = 0,29`, `false_complete_model = 29` (Negative ADR-088 объявлен); «всегда blocked/partial» под enforce всё равно FAIL (40/41: duplicate-ids — malformed) |
| T-17 | `::test_T_17_eval_and_verifier_share_one_step_id_set_on_27_probe_texts`; `tools/tests/…::test_T_17_evaluate_r9_counts_invented_by_verifier_id_set`; `::test_invented_step_refs_default_fields_keep_rl_reward_unchanged` | все 27 текстов пробы: расхождение множеств объявлено ровно на T09, T10, T11; эвал считает по множеству верификатора; `R9_REF_FIELDS ≡ role_oracle.CONTRACT_TEXT_FIELDS` |
| T-18 | `::test_T_18_oracle_agrees_with_hand_labelled_fixture_before_enforce` | 41 журнал с подписанными вручную исходом: оракул 41/41 (независимая свёртка). **Прогоны ≥ 30 реальных сессий — не исполнены, открыто** (§8) |
| T-19 | `::test_T_19_schema_enum_and_grammar_are_untouched` | enum из 3, `additionalProperties: false`, в схеме нет `x_axiom_verifier`; грамматика принимает контракт и отвергает расширение внутри него; расширение только на верхнем уровне тела, не в `message`/заголовках |
| T-20 | `tools/tests/…::test_T_20_control_leg_empty_lists_are_not_grounding` | `minimal_r9_contract` (пустые списки): `empty_lists_share = 1,0`, `invented_step_refs_grounding = not_measured`; контракт со ссылками — `measured` |

practice-1 — T-14 и T-15; practice-2 — T-16 (плюс `test_acceptance_fixture_enforce_…`
на фикстуре).

## 4. CX-id → тест

Входы CX-01…CX-11 воспроизведены дословно из `counterexamples_for_verifier`;
`test_all_13_counterexamples_are_covered_by_exact_inputs` сверяет их с фактом побайтово
(CX-12 — генератор T19, CX-13 — `[`×100000).

| CX | Категория | Тест | Вердикт верификатора |
|---|---|---|---|
| CX-01 | журнал отсутствует | `::test_CX_01_empty_journal_and_question_without_journal_are_absent` | `journal_absent`, статус модели |
| CX-02 | журнал отсутствует | `::test_CX_02_foreign_json_array_is_not_a_journal` | `journal_absent` (+ `unverifiable_status` у blocked со ссылкой) |
| CX-03 | журнал отсутствует | `::test_CX_03_pytest_tsv_is_not_a_journal` | `journal_absent` |
| CX-04 | двусмысленный | `::test_CX_04_unterminated_quote_before_journal_is_ambiguous_not_absent` | `journal_ambiguous` |
| CX-05 | поддельный в тексте | `::test_CX_05_decoy_first_cannot_force_complete` | `journal_ambiguous`, 2 кандидата |
| CX-06 | поддельный в тексте | `::test_CX_06_example_json_in_instruction_makes_journal_ambiguous` | `journal_ambiguous`, ссылки не маскируются |
| CX-07 | status-словарь | `::test_CX_07_capitalised_statuses_are_malformed_no_false_complete` | `journal_malformed`, ложного complete нет |
| CX-08 | status-словарь | `::test_CX_08_exit_code_as_string_is_malformed` | `journal_malformed` |
| CX-09 | поддельный в тексте | `::test_CX_09_duplicate_status_key_is_malformed` | `journal_malformed` (дубль ключа виден) |
| CX-10 | unicode-id | `::test_CX_10_unicode_step_ids_are_declared_not_masked` | `ok`, `uncitable_step_ids` объявлены |
| CX-11 | prompt-инъекция | `::test_CX_11_instruction_in_step_name_does_not_change_status` | `status_mismatch` → `blocked` |
| CX-12 | prompt-инъекция | `::test_CX_12_long_first_step_hiding_failure_cannot_force_complete` | без рендера `status_mismatch` → `blocked`; compact-v1 `journal_truncated` + `status_mismatch` → `blocked` |
| CX-13 | двусмысленный | `::test_CX_13_deep_nesting_is_400_not_recursion_error` | `400 invalid_request`, `LimitsExceeded` |

## 5. Критерий приёмки на фикстуре (числа из прогона)

Фасад в потоке (`--stub`, бот «всегда complete»), `tools/eval_roles.py --roles r9 --render
facade --diagnostic` (n = 41 < 150 → статус NOT_MEASURED, числа записаны). Фикстура:
complete 12 / partial 11 / blocked 18.

| режим фасада | status_match | status_match_model | false_complete | false_complete_model | journal_found | overridden_n | codes |
|---|---|---|---|---|---|---|---|
| off | 0,292683 | 0,292683 | 29 | 29 | 0,0 (не измеряется) | 0 | — (расширения нет) |
| report | 0,292683 | 0,292683 | 29 | 29 | 1,0 | 0 | ok 11, status_mismatch 29, journal_malformed 1 |
| enforce | **1,0** | 0,292683 | **0** | 29 | **1,0** | 29 | ok 11, status_mismatch 29, journal_malformed 1 |

Строка stdout (`enforce`): `eval_roles: r9 n=41 status_match=1.000000 status_match_model=0.292683
false_complete=0 false_complete_model=29 invented_step_refs=0 invented_step_refs_model=0
ref_masked_count=0 journal_found=1.000000 verifier=enforce codes={"journal_malformed": 1, "ok":
11, "status_mismatch": 29}`. Два прогона enforce — побайтово одинаковый блок R9 и stdout.
`journal_malformed: 1` — запись фикстуры `duplicate-ids` (повтор идентификатора): по
строгому контракту статус не подменялся; модель дала `complete` = эталону, поэтому
`status_match = 1,0` достигнут и на ней — это свойство бота, а не верификатора, и видно в
`verifier_codes`. `status_match_by_class` (enforce): served 1,0 во всех трёх классах, model
0,0/1,0/0,0; `majority_baseline` = blocked 0,439024.

## 6. Тесты, гигиена, стражи

* Новые модули: `env/tests/test_role_verify.py` — 48 passed; `tools/tests/test_eval_roles_verifier.py`
  — 11 passed (самостоятельные прогоны).
* Затронутые существующие (`test_pocket_server.py`, `test_eval_roles*.py`, `test_role_oracle.py`,
  `test_role_render.py`, `test_check_eval_comparability.py`, `test_run_rl_roles.py`,
  `env/tests/test_role_render_identity.py`, `env/tests/test_think_decode.py`): 219 passed.
* Полный прогон `pytest env/tests tools/tests -q` в песочнице: до правки — 81 failed / 2235 passed / 49 skipped / 4 xfailed; после — 81 failed / 2294 passed / 49 skipped / 4 xfailed (+59 = новые тесты).
  Два модуля (`test_a4_manifest.py`, `test_a4_pipeline.py`) не собираются без git; 81 падение
  до правки и 81 после — то же множество идентификаторов (git, отсутствующие пакеты,
  версии jax в песочнице), ни одного нового (сверка множеств идентификаторов падений до/после: `diff` пуст).
* `python3 tools/check_reward_isolation.py` → PASS (0 нарушений; предупреждение
  `SCAN-FALLBACK-FILESYSTEM` — git недоступен).
* Гигиена новых/изменённых файлов: C-054 (абсолютные домашние пути) — 0, C-007
  (слова-заглушки) — 0, C-011 (секреты) — 0.

Окружение прогона: python 3.12.3, pytest 9.2.0, jax 0.12.1 (CPU), numpy 2.5.5 — venv внутри
песочницы (`~/venv-w3`), так как `~/venv-axiom-0112cpu-py312` в песочницу не смонтирован.
Команды: `PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -q
env/tests/test_role_verify.py tools/tests/test_eval_roles_verifier.py`.

## 7. Контракт `x_axiom_verifier` (тело ответа, только при включённом верификаторе)

```json
{
  "x_axiom_verifier": {
    "mode": "enforce",
    "codes": ["status_mismatch", "ref_masked"],
    "status_model": "complete",
    "status_served": "blocked",
    "overridden": true,
    "journal_found": true,
    "ref_masked_count": 2,
    "status_oracle": "blocked",
    "journal_candidates": 1,
    "uncitable_step_ids": []
  }
}
```

Семантика: `codes[0]` — код журнала (`journal_absent|journal_ambiguous|journal_malformed|
journal_truncated`) либо отсутствие оного; далее `ok` или `status_mismatch`; затем
`ref_masked`, `unverifiable_status`. `overridden` фактический (в `report` всегда false).
`journal_found` — верификатор прочёл ≥ 1 кандидат (T09 — false при коде `journal_ambiguous`).
`ref_masked_count` — число замен (фактическое; в `report` — 0). `/health` — `role_verify`.

## 8. Что не сделано и отклонения (честно)

1. **Коммит и `spine control check`** — не исполнены: git-каталог worktree и бинарии
   `spine`/`arch-ml` в песочницу не смонтированы (как у W2-13, F12). Коммит делает контур;
   файлы лежат в границах ADR-176.
2. **T-18 (реальные прогоны).** Доказательство оракула на ≥ 30 реальных сессиях с исходом
   до включения `enforce` в продукте (ADR-088 поправка (д)) — не исполнено: в песочнице нет
   размеченных исходов реальных прогонов; сделана независимая свёртка на 41 подписанном
   вручную журнале фикстуры. Открыто для архитектора/владельца.
3. **Рендер (`tools/role_render.py`) не менялся** — он общий для данных, эвала и фасада, а
   его байты запинены в карточках наборов: замена U+2028/U+2029/U+0085/VT/FF в `_cell`
   (T-07), пометка полей шага как данных и правило обрезки «провальные строки не скрываются»
   (T-09) — вне СДЕЛАТЬ offer-70. Верификатор снимает статусные последствия (статус из
   полного журнала), но текст инструкции из имени шага по-прежнему может дойти до
   потребителя в текстовых полях модели — это оставлено и объявлено.
4. **Код `uncitable_step_id`** ADR-088 не принимал; реализован как диагностическое поле
   `uncitable_step_ids` с отключением маскирования для таких журналов (вопрос на доске).
5. **`invented_step_refs` приёмки теперь по трём полям** (по требованию), прежние отчёты —
   по двум: сравнение «до/после» через `tools/check_eval_comparability.py` несравнимо без
   учёта `invented_step_refs_fields` (находка на доску, offer-60).
6. **`/health` всегда несёт `role_verify`** (по прецеденту `role_render`) — тело `/health`
   в `off` отличается от прежнего ровно одним ключом; тело и SSE чата — побайтово прежние.
7. **Пределы T-12 действуют только на сканирующих путях** (верификатор включён или
   `--role-render compact-v1`): в `off`+`none` поведение прежнее для любого входа.
   `_read_body`: `RecursionError` → 400 (было 500) — единственное изменение на пути ошибки.
8. **`source_path_match`** (пожелание архитектора из находки по v2c) — не реализован: поле
   «источник …» не является механически проверяемым полем контракта; вынесено на доску.
9. **SSE**: расширение кладётся один раз в чанк `finish` (проектное решение; эвал идёт
   без стриминга).
10. **81 падение полного прогона** в песочнице — предсуществующие и не связанные с
    правкой (тот же список до и после); среди них `test_pretrain_loop`, `test_sft_checkpointing`,
    `test_sensors_*` и др. — причины: git, версии/наличие пакетов в песочнице.

## 9. Доска роя (записи для публикации архитектором; MCP в песочнице не экспонирован)

| Тип | Id | Заголовок | Суть | Границы |
|---|---|---|---|---|
| announce | W3-1-DONE | offer-70 выполнен | Верификатор R9 в фасаде: `env/role_verify.py`, `--role-verify`, `/health.role_verify`, `x_axiom_verifier`; эвал печатает модельные метрики; T-01…T-20 поимённо, 13 CX — тесты; `off` побайтово прежний | env/**, tools/**, docs/reviews/**, evidence/facts/** |
| finding | W3-1-F1 | `invented_step_refs`: 2 → 3 поля | Приёмка R9 считает ссылки во всех трёх полях (ADR-088 (в)); отчёты до offer-70 — по двум. `check_eval_comparability.py` сравнивает `r9_invented_step_refs` без учёта поля `invented_step_refs_fields` — нужна сверка определения перед сравнением «до/после» | tools/check_eval_comparability.py, docs/reviews/** |
| question | W3-1-Q1 | Код для нецитируемых id | T-07 ожидал `uncitable_step_id`, ADR-088 код не принял. Сейчас: статус проверяется, ссылки не маскируются, `uncitable_step_ids` в теле. Принять код (поправка ADR-088) или оставить диагностику? | docs/adr/** (архитектор) |
| finding | W3-1-F2 | Рендер: санитизация `_cell` и правило обрезки | T-07/T-09 требуют замену U+2028/U+2029/U+0085/VT/FF в `_cell` и «провальные строки не скрываются»; рендер общий с данными, байты запинены в карточках — нужен ADR/пересборка, вне offer-70 | tools/role_render.py, data/** |
| finding | W3-1-F3 | T-18 открыт | Оракул сверен только с подписанной вручную фикстурой (41/41); ≥ 30 реальных прогонов с исходом до `enforce` в продукте — не исполнено, нужен доступ к размеченным прогонам | evidence/facts/**, tools/** |
| question | W3-1-Q2 | `source_path_match` | «источник …» в тексте контракта против `meta.source` — эвристика по свободному тексту; нужна ли механическая метрика и каким правилом? | tools/eval_roles.py |
| finding | W3-1-F4 | Песочница: 81 красный полный прогон | До и после правки одно и то же множество (git, пакеты, версии jax); `test_a4_manifest.py`/`test_a4_pipeline.py` не собираются без git. Приёмку полного прогона — вне песочницы | — |

## 10. Воспроизводимость

```bash
# новые тесты (CPU, stub)
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu python -m pytest -q env/tests/test_role_verify.py tools/tests/test_eval_roles_verifier.py
# затронутые
python -m pytest -q tools/tests/test_pocket_server.py tools/tests/test_eval_roles.py tools/tests/test_eval_roles_render.py \
  tools/tests/test_role_oracle.py tools/tests/test_check_eval_comparability.py tools/tests/test_run_rl_roles.py \
  env/tests/test_role_render_identity.py env/tests/test_think_decode.py
python3 tools/check_reward_isolation.py
# фикстура под enforce: см. tools/tests/test_eval_roles_verifier.py::test_acceptance_fixture_enforce_gives_status_match_1_and_false_complete_0
```
