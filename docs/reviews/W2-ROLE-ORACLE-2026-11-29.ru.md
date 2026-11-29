# W2-11 — единый оракул R9: `tools/role_oracle.py`, одна реализация для сборщика, верификатора фасада и эксперимента B (29.11.2026)

- **Линия:** W2-11 (offer-67), база `35c8b926` (ветка `feat/pocket-3day`), экземпляр `cc-impl-2`.
- **Основание:** ADR-088 (решение A «оракул в контуре», п. 1 Decision), ADR-082 (контракт выхода R9,
  статусы `complete|partial|blocked`, §6 пороги), ADR-086 (контрольная нога — оракульный минимальный
  контракт), AD-2 (вердикт механический), AD-11 (пины значениями), AD-12 (golden не в train).
- **Постановка владельца 29.11:** «A и B параллельно».
- **Факт (проверен по коду до правки):** правило оракула жило в сборщике данных —
  `tools/build_role_sft.py:787` `oracle_status(journal)`, им построен `meta.expected.status`
  golden; разбор журнала из user-сообщения — `role_render._find_journal` (приватный);
  эвал брал статус из golden (`eval_roles.evaluate_r9`), фасад не сверял ничего. Для
  верификатора фасада (offer-70) и эксперимента B (offer-68) нужна одна реализация.

## 1. Что изменено

| Файл | Изменение |
|---|---|
| `tools/role_oracle.py` | **новый**, stdlib-only: `oracle_status` (тело перенесено из сборщика), `parse_journal` / `parse_journal_text` / `locate_journal` / `locate_journal_text`, `journal_step_ids`, `validate_step_refs`, `verify_contract`, `verify_messages`, CLI `verify-golden` |
| `tools/role_render.py` | `find_journal` — публичное имя извлекателя JSON-журнала (`_find_journal` остался псевдонимом: им пользуются `teacher_think.py:499`, `build_role_data_v2.py:290`); обратный рендеру разбор таблицы `compact-v1`: `parse_table_row`, `iter_tables`, `find_table`, `_uncell`; строка обрезки `TRUNCATION_LINE_RE` сшита из `TRUNCATION_TEMPLATE`. Поведение прежних функций (`render_compact`, `render_user_text`, `is_truncated`, `journal_rows`) не менялось |
| `tools/build_role_sft.py` | `import role_oracle` (`:96`); вместо `def oracle_status` — псевдоним `oracle_status = role_oracle.oracle_status` (`:792`). Остальное не тронуто, тесты сборщика — без изменений |
| `tools/tests/test_role_oracle.py` | **новый**: 30 тестов (а/б/в/г из постановки + единство реализации + fail-closed + stdlib-only + CLI) |
| `tools/tests/fixtures/role_oracle_golden_like.py` | **новый**: детерминированная фикстура 42 golden-подобных журналов с подписанными вручную статусами |
| `evidence/facts/w2-role-oracle-fixtures-2026-11-29.json` | прогон CLI на фикстурах в песочнице (метка `subject: fixtures`; **не** golden) |
| `docs/reviews/W2-ROLE-ORACLE-2026-11-29.{ru.md,board.jsonl,result.json}` | этот отчёт, записи доски, JSON-контракт |

`env/**`, `tools/eval_roles.py`, `tools/run_rl_roles.py`, `env/pocket_server.py` не тронуты. GPU не
использовался (AD-7). Пороги ролей не менялись (AD-12).

## 2. Контракт `tools/role_oracle.py`

| Функция | Смысл |
|---|---|
| `oracle_status(journal) -> str` | правило H1 §2, тело побайтно как у сборщика: `blocked` — есть `failed`/`absent` или `exit_code != 0`; `partial` — есть `skipped` без провала; иначе `complete`. Пустой журнал → `complete`; статус вне словаря нейтрален; `bool` в `exit_code` считается целым |
| `parse_journal(messages) -> list[dict] \| None` | полностью показанный журнал из user-ходов: JSON-массив — `role_render.find_journal` (тот же извлекатель, что у рендера), таблица `compact-v1` — `role_render.iter_tables` + смысловая проверка (статус из словаря журнала, id — токен построителя). `None` — журнала нет **или таблица обрезана** |
| `locate_journal(messages) -> JournalHit \| None` | то же + обстоятельства: `source` (`json` / `compact-v1`), `truncated`, `hidden_steps`, `message_index`, показанные `steps` |
| `validate_step_refs(text, journal) -> {valid, invalid}` | ссылки `step:<id>` функцией **`eval_roles.step_references`** (тот же объект функции и то же регулярное выражение `eval_roles._STEP_REF_RE`, `:1036-1041`); id без повторов, в порядке появления; `None`-журнал — проверять не с чем, оба списка пусты; пустой журнал — каждая ссылка `invalid` (так считает эвал) |
| `verify_contract(parsed_contract, journal) -> dict` | `status_model`, `status_oracle` (`None` только без журнала), `overridden = оракул известен и расходится`, `invalid_refs: {поле: [id…]}` (только поля с недействительными ссылками), `status_effective` (оракул; иначе статус модели, если он из enum; иначе `None`) |
| `verify_messages(parsed_contract, messages) -> dict` | одна точка входа для верификатора фасада: `verdict ∈ no_journal, journal_truncated, invalid_refs, overridden, agreed` + поля `verify_contract` + `journal{…}` + справочный `shown_status` |

`invalid_refs` читается по всем трём текстовым полям контракта — `assumptions`,
`open_questions`, `conflicts_with_prior_decisions` (в golden ссылки есть и в `conflicts…`:
`build_role_sft._r9_expected`). Эвал сегодня проверяет только первые два поля — находка F2.

### Отказ вместо догадки (fail-closed)

- журнала в user-ходах нет → `parse_journal` = `None`, `verify_messages` = `no_journal`, оракул не применяется;
- таблица `compact-v1` обрезана (`… (+N шагов не показано)`) → показаны не все шаги, статус по ним не
  выводится: `parse_journal` = `None`, `verify_messages` = `journal_truncated` (`status_oracle = None`,
  `overridden = False`); `shown_status` — только справочно. Контрпример в тестах: решающий провал —
  последний шаг, обрезка его скрывает, статус по показанным строкам — `complete` вместо `blocked`;
- таблица склеена с текстом инструкции (нет перевода строки перед первой строкой) → не журнал:
  иначе «хвост инструкции» попал бы в идентификатор шага;
- строка инструкции с двумя TAB структурно похожа на строку таблицы → смысловая проверка отклоняет
  такой «журнал», поиск продолжается до настоящей таблицы.

### Обратный разбор таблицы — почему в `role_render.py`

`role_render` — единственный рендерер контура (`ROLE-INPUT-COMPACT.delta` §4, §7). Обратное
преобразование живёт рядом с ним, иначе появился бы второй знаток формата. Разбор структурный:
строки ровно с тремя ячейками через TAB (так их печатает `_cell`), необязательно закрытые строкой
обрезки; `exit_code` проходит обратное к `_cell` преобразование (`null` → `None`, каноническое целое →
`int`, `True`/`False` → `bool`, прочее — строка), `step`/`status` возвращаются как напечатано.
Тождество: для каждой записи фикстуры `parse_journal(render_compact(m)) == parse_journal(m)`.

## 3. Единая реализация: кто что импортирует

```
build_role_sft.oracle_status ── псевдоним ──▶ role_oracle.oracle_status   (тот же объект функции)
check_dataset_adversarial.roles.oracle_status ─┘  (через build_role_sft)
teacher_think.build_role_sft.oracle_status ──────┘
role_oracle.step_references / STEP_REF_RE ── те же объекты ──▶ eval_roles (:1036-1041)
role_oracle ──▶ role_render.find_journal / iter_tables   (единственный извлекатель журнала)
```

Тест `test_single_implementation_aliases_are_the_same_objects` проверяет идентичность объектов и
отсутствие `def oracle_status` в `build_role_sft.py`. Словари `R9_STATUSES` / `JOURNAL_STATUSES` в
`role_oracle` продублированы намеренно (сборщик правился минимально), их равенство словарям сборщика
сторожится тестом.

Что в дереве **осталось** дублями (вне рамки W2-11, кандидаты на перевод при вливании — находка F5):
`teacher_think.journal_steps` (`:491`, собственная ветка таблицы), `check_dataset_adversarial.parse_shown_journal`
(`:142`) и `parse_prompt_journal` (`:607`), `build_role_data_v2.visible_steps` (`:288`) и `step_refs` со
своим `STEP_REF_RE` (`:89`, `:302`), `eval_roles.extract_step_ids` (`:1022`), константы
`JOURNAL_STATUSES`/`R9_STATUSES` в `build_role_data_v2.py:86,97` и `build_role_think_sft.py:91`.

## 4. Тесты

`tools/tests/test_role_oracle.py` — 30 тестов, все зелёные:

- **(а)** `test_fixture_corpus_is_golden_like_and_covers_rule_branches`,
  `test_oracle_status_matches_hand_labels_on_every_fixture_journal`,
  `test_oracle_status_reproduces_expected_status_of_golden_like_records`,
  `test_builder_expected_agrees_with_hand_labels`: 42 журнала (41 запись + пустой), статусы
  `blocked` 18 / `partial` 11 / `complete` 13, `exit_code: null` у исполненных и пропущенных шагов,
  незавершённые шаги (код выхода не записан, пропущен, объявлен-но-отсутствует), провал в
  начале/середине/конце, провал с `exit_code = 0`, ненулевой код при `executed`, hard-negative,
  пустой журнал. **Воспроизведение = 100 %** (41/41 записей, 42/42 журналов); каждая запись проходит
  `build_role_sft.validate_record`; статусы подписаны вручную, не вычислены функцией под тестом;
- **(б)** `test_parse_journal_same_journal_for_json_array_and_compact_table` и ещё 6 тестов разбора:
  JSON ≡ таблица, восстановление типов `exit_code`, `None` без журнала, отказ на склейке/чужих
  строках, отказ на обрезке (в т. ч. когда не показано ни одной строки), `source`/`message_index`;
- **(в)** `test_validate_step_refs_valid_invalid_and_empty`,
  `test_validate_step_refs_follows_eval_rules`,
  `test_validate_step_refs_agrees_with_eval_invented_step_refs`;
- **(г)** `test_verify_contract_agreement_is_not_overridden`,
  `test_verify_contract_divergence_is_overridden_by_the_rule`,
  `test_verify_contract_handles_invalid_or_missing_model_status`,
  `test_verify_contract_reports_invalid_refs_per_field`, `test_verify_messages_verdicts`,
  `test_golden_like_contracts_verify_clean_in_both_layouts`;
- гарантии: единство реализации, побайтовая семантика правила, импорт только stdlib (подмодуль
  subprocess с запрещёнными `connect`/`create_connection`: `jax`/`numpy` не появляются), обратимость
  рендера таблицы;
- CLI: `test_cli_verify_golden_passes_on_fixtures_and_is_deterministic` (два прогона —
  побайтно одинаковый отчёт), `test_cli_detects_tampered_expected_status` (негативный тест),
  `test_cli_input_errors_and_count_or_expected_problems`,
  `test_cli_reports_truncated_table_without_counting_it_as_a_match` (контрпример AS-3),
  `test_oracle_reproduction_metric_rejects_degenerate_oracles` (практика 2: «всегда complete»,
  «статус последнего шага», «только коды выхода», «только статусы» — каждый не достигает 100 %).

### Прогоны

В песочнице нет pytest (и сети, чтобы его поставить). Целевые модули исполнены stdlib-раннером
(вне репозитория): импорт модуля, вызов каждой `test_*`-функции, изоляция `monkeypatch`/`tmp_path`
на тест. Все перечисленные модули не используют API pytest, кроме отмеченных.

| Набор | Результат |
|---|---|
| `tools/tests/test_role_oracle.py` | `30 passed, 0 failed` |
| `test_build_role_sft.py` + `test_role_render.py` + `test_eval_roles.py` + `test_eval_roles_render.py` + `test_eval_roles_identity.py` + `test_eval_roles_think.py` + `test_role_oracle.py` (один процесс) | `125 passed, 0 failed` (24 + 8 + 41 + 10 + 5 + 7 + 30) |
| потребители `oracle_status` / `_find_journal`: `test_teacher_think.py` 17, `test_build_role_think_sft.py` 9, `test_build_role_data_v2.py` 5, `test_collect_role_datasets.py` 14, `test_gen_rollouts_think.py` 4 | `49 passed, 0 failed` |
| смежные: `test_check_eval_comparability.py` 15, `test_check_stage_journal.py` 17 (+1 skipped) | `32 passed, 0 failed, 1 skipped` |

Итого зелёных под раннером (без повторов): **206 passed, 0 failed, 1 skipped**. Регресс-тесты сборщика (`test_build_role_sft.py`,
24) зелёные без изменений.

Честные красные раннера — **не** вердикты (модули не импортируют изменённый код, кроме
аддитивного `role_render` через `eval_roles`; падают на неподдержённых заглушкой возможностях pytest):

- `test_run_rl_roles.py` — 9 из 59 (фикстура `excinfo`, yield-фикстура `reload_facade`);
  `test_run_rl_roles_think.py` — 1 из 7 (`excinfo`); `test_run_rl_roles_optimizer.py` — 1 из 23
  (12 passed, 10 skipped); `test_gen_rollouts.py` — 1 из 23;
- `env/tests/test_role_render_identity.py` — 4 passed, 1 failed (`No module named 'jax'`:
  `env/tests/conftest.py` раннером не загружается), 2 skipped.

Эти модули обязан закрыть настоящий pytest — команда в §8.

## 5. Команда для архитектора: воспроизведение оракула на полном golden

На стенде, в корне дерева с влитой W2-11 (CPU, stdlib, без GPU; читает только два файла golden,
ничего в `~/gb10-shared` не пишет):

```bash
~/venv-axiom-0112cpu-py312/bin/python tools/role_oracle.py verify-golden \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden-compact-v1.jsonl \
  --expect-records 314 \
  --out evidence/facts/w2-role-oracle-golden-2026-11-29.json
```

(`python3` вместо интерпретатора venv даёт тот же результат — зависимостей нет.) Рядом зафиксировать
`git rev-parse HEAD`: отчёт несёт sha256 четырёх файлов кода, но не git-ревизию.

Что печатает и что должно получиться:

- `oracle_reproduction=PASS: N/N` — для каждой записи журнал читается из user-сообщения (JSON или
  таблица `compact-v1`), статус считается правилом и сравнивается с `meta.expected.status`.
  Ожидание по постановке: **314 записи в каждом файле**, 628/628, `oracle_reproduction: PASS`, код 0;
- `sha256` обоих файлов — сверить с кампанией: `golden.jsonl` начинается с `abc3675d`,
  `golden-compact-v1.jsonl` — с `633e48ad` (`docs/reviews/W2-RECOUNT-2026-11-29.ru.md:165-166`,
  `R9-CAMPAIGN-2026-11-29.ru.md` §6). Иной префикс — другая версия golden, число к ней не относится;
- `golden_contract{overridden: 0, invalid_refs: 0}` — эталонные контракты golden не перебиваются
  оракулом и не содержат ссылок на отсутствующие шаги;
- `compact_truncation=…` — отдельное утверждение (ADR-082 AS-3): у обрезанных таблиц `compact-v1`
  сверен только статус по показанным строкам. `PASS` — обрезка не меняет статус; `FAIL` — обрезка
  скрывает решающий шаг (список `status_drift_ids` в отчёте); `NOT_APPLICABLE` — обрезанных записей
  нет. Вердикт воспроизведения (и код возврата) от этого блока не зависит.

Любое расхождение → код 1 и список `mismatch_examples` (`id`, `expected`, `oracle`, `journal_source`);
нет файла / битая строка / запись без `meta.expected` → код 2 или 1 с `parse_errors` /
`expected_status_missing`. Если фактическое число записей в файле ≠ 314, `records_ok: false` покажет
фактическое — перезапустить с фактическим `--expect-records` (или без флага) и записать причину.

Артефакт `evidence/facts/w2-role-oracle-golden-2026-11-29.json` пишет та же команда (`--out`); в
песочнице он **не** создавался — golden здесь не виден.

## 6. Прогон на фикстурах в песочнице

```bash
python3 tools/tests/fixtures/role_oracle_golden_like.py --out-dir <tmp>
python3 tools/role_oracle.py verify-golden \
  --golden <tmp>/golden-like.jsonl --golden <tmp>/golden-like-compact-v1.jsonl \
  --expect-records 41 --subject fixtures \
  --out evidence/facts/w2-role-oracle-fixtures-2026-11-29.json
```

Результат (`evidence/facts/w2-role-oracle-fixtures-2026-11-29.json`, `subject: fixtures`):
`oracle_reproduction=PASS: 82/82` (41 JSON + 41 compact-v1), `golden_contract` — 0 перебитых,
0 недействительных ссылок, 147 настоящих; sha256 фикстур `554f63e3…` (json) и `11133ded…`
(compact-v1); два прогона — побайтно одинаковый отчёт (sha256 `554039709d23a648c9c890c319294b8a1904a41c61eb57dc7425e648862bea49`).
Пины кода в отчёте: `tools/role_oracle.py` `d67549e7f925…`, `tools/role_render.py` `61a4e04faa42…`,
`tools/eval_roles.py` `269ef4166968…` (не менялся), `tools/build_role_sft.py` `d528395a61d1…`.
Это проверка инструмента, **не** число golden.

## 7. Находки (Board-записи — `W2-ROLE-ORACLE-2026-11-29.board.jsonl`)

| id | Суть | Где |
|---|---|---|
| F1 | Board MCP в песочнице не экспонирован; текста ADR-088 в дереве нет (`docs/adr` до ADR-087, ссылка только в постановке) — реализация по формулировке постановки W2-11; при вливании сверить с п. 1 Decision | `docs/adr/` |
| F2 | `eval_roles.invented_step_refs` проверяет только `assumptions` и `open_questions`; ссылка в `conflicts_with_prior_decisions` не считается выдуманной (проверено: ссылка только в `conflicts…` → 0). Порог `invented_step_refs = 0` при этом — критерий FAIL роли; `role_oracle` проверяет все три поля | `tools/eval_roles.py:1044-1047` |
| F3 | Два расходящихся разбора `step:<id>`: `eval_roles.step_references` отбрасывает только `.,;:` → `step:train?` даёт id `train?` (ложная «выдуманная»), но принимает `step: train`; `build_role_data_v2.step_refs` — наоборот (`train`, но пробел после двоеточия — не ссылка). W2-11 переиспользует эваловскую функцию как есть — верификатор фасада наследует её поведение | `tools/eval_roles.py:1036-1041`, `tools/build_role_data_v2.py:89,302-309` |
| F4 | Оракул считает статус вне словаря нейтральным: незавершённый шаг (`running`, `pending`) даёт `complete`. Golden не затронут (словарь из четырёх статусов), но для фасада это риск ложного `complete`; в табличной форме такие строки журналом не признаются, в JSON — признаются как раньше. Решение — за ADR-088 | `tools/role_oracle.py` `oracle_status` |
| F5 | Дубли разбора журнала/ссылок/словарей (список в §3) — перевести на `role_oracle` при вливании, по одному на файл | §3 |
| F6 | Обрезка `compact-v1` может скрыть решающий шаг (ADR-082 AS-3): CLI считает `truncated` и `status_drift`; на golden-compact-v1 число покажет прогон §5 | §5, `compact_truncation` |
| F7 | Песочница: нет pytest, git, `spine`, `~/gb10-shared`, Board MCP; `.arch-handoff/` read-only → `result.json` продублирован в `docs/reviews/` | §8 |

Практики: **W2-ORACLE-P1** — в песочнице без pytest pytest-стылевые модули без API pytest
исполняются stdlib-раннером; обязательна изоляция `monkeypatch` на тест (без отката `test_eval_roles.py`
оставляет подменённым `eval_roles._chat_once` и 11 тестов соседних модулей краснеют). Применены
practice-1 (детерминизм двух прогонов CLI, негативный тест подмены эталона, тесты в рабочем дереве) и
practice-2 (контрпримеры к метрике воспроизведения).

## 8. Ограничения среды и честные красные

- **pytest** в песочнице отсутствует (`python3 -m pytest` → `No module named pytest`), сети нет.
  Все числа §4 получены stdlib-раннером. Настоящий прогон на стенде:
  ```bash
  ~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests/test_role_oracle.py \
    tools/tests/test_build_role_sft.py tools/tests/test_role_render.py \
    tools/tests/test_eval_roles.py tools/tests/test_eval_roles_render.py \
    tools/tests/test_eval_roles_identity.py tools/tests/test_eval_roles_think.py \
    tools/tests/test_teacher_think.py tools/tests/test_build_role_think_sft.py \
    tools/tests/test_build_role_data_v2.py tools/tests/test_collect_role_datasets.py \
    tools/tests/test_run_rl_roles.py tools/tests/test_run_rl_roles_think.py \
    tools/tests/test_run_rl_roles_optimizer.py tools/tests/test_gen_rollouts.py -q
  ```
- **git** недоступен (`.git` указывает на `~/axiom/.git/worktrees/…`, корень смонтирован read-only) —
  коммит из песочницы невозможен, изменения лежат в рабочих файлах worktree; сообщение коммита — §10.
- `spine control check … --base 35c8b926…` запустить нечем (`spine` не установлен). Самопроверка гигиены
  новых артефактов: без слов-заглушек C-007, без домашних абсолютов C-054, без секрето-подобного C-011;
  под `evidence/runs/` ничего не писалось (C-066/C-071), `evidence/**/eval-roles-*.json` не создавался (C-072).
- `python3 tools/check_reward_isolation.py` в песочнице идёт по fallback-скану файловой системы (нет git):
  **PASS, 0 нарушений, код 0**, замечание `SCAN-FALLBACK-FILESYSTEM`. Корни пути награды (`env/reward.py`,
  `verifier.py`, `run.py`) не импортируют `build_role_sft`/`role_oracle`, новое ребро
  `build_role_sft → role_oracle → eval_roles` в контур награды не попадает.

## 9. Что НЕ доказано

- Воспроизведение оракула на **настоящем** golden (314 × 2) — только на стенде, §5.
- Поведение `verify_messages` в живом фасаде (offer-70): какой вердикт считать отказом, что выдавать
  при `journal_truncated` — решение реализации фасада; здесь только механика.
- Соответствие тексту ADR-088 — текста в дереве нет (F1).
- `golden-compact-v1.jsonl` получен вне репозитория (инструмента-производителя в `tools/` нет);
  если рендер там делала не `role_render.render_compact` (другой потолок, другой маркер обрезки),
  записи попадут в `journal.not_found` — это будет видно в отчёте §5.

## 10. Коммит

Из песочницы невозможен (§8). Текст для коммита в ветке ячейки:

```
W2-11 (offer-67): единый оракул R9 — tools/role_oracle.py, обратный разбор compact-v1 в role_render

- oracle_status перенесён из build_role_sft (псевдоним — тот же объект функции)
- parse_journal/locate_journal: JSON через role_render.find_journal, таблица через
  role_render.iter_tables; обрезанная таблица — отказ, а не статус по части шагов
- validate_step_refs/verify_contract/verify_messages: функция и regex eval_roles (те же объекты)
- CLI verify-golden: воспроизведение оракула на golden, пины кода sha256, детерминизм
- тесты tools/tests/test_role_oracle.py (30), фикстуры fixtures/role_oracle_golden_like.py (42 журнала)
- отчёт docs/reviews/W2-ROLE-ORACLE-2026-11-29.ru.md, записи доски, evidence/facts фикстурного прогона
```

При вливании: (1) прогон §5 на стенде и артефакт `evidence/facts/w2-role-oracle-golden-2026-11-29.json`;
(2) pytest по §8; (3) решение по F2–F4 (правки в `eval_roles` — зона offer-64); (4) перевод дублей F5.
