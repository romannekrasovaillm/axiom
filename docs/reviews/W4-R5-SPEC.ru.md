# W4-2 — спека H16 и черновик ADR роли R5: отчёт исполнителя

- Дата: 2026-12-01 · Исполнитель: Hermes Agent (glm-5.4), профиль роя `r5-spec` (implementation), запуск `hr-20261201-070652-01-1183636-0`, claim `offer-2` (живая доска; `offer-5` — дубль, освобождён харнессом)
- Границы записи (ADR-176): `docs/specs/**`, `docs/reviews/**`, `tools/tests/**` — все новые файлы внутри
- Источник задачи: `.arch-handoff/TASK.md`; миссия `.arch/swarm/MISSION-2026-12-01-r5.md` §2 (запись), §3 (пороги), §4 (W4-2)
- Статус отчёта: `complete` по линии W4-2. Общий PASS волны **не заявляется**: линии W4-1/W4-3/W4-4 — чужие, оракул `tools/r5_oracle.py` в этом worktree отсутствует
- GPU, модель, сеть: не использовались (AD-7). Git: коммит из песочницы — см. §5

## 0. Вердикт коротко

Спека H16 повторяет структуру H15 (§1–§7 + §8), несёт пороги миссии §3 и блок API оракула **дословно** (проверяется тестом по
канонической копии и по файлу миссии), называет источники, оракул, сплит и остановки. Черновик схемы `axiom/role-sft-v2-r5` валиден
по метасхеме Draft 2020-12 и проверяется **собственной проверкой без внешних зависимостей**: 30 мутантов примера записи отвергаются
мини-валидатором, эталонный `jsonschema` (если установлен) соглашается с ним на всех 31 случае. Черновик ADR (`Proposed`, в
`docs/reviews/`, не в `docs/adr/`) содержит Alternatives / Negative / Reversibility. Найдены три пробела семантики миссии §1 —
оформлены как предложения спеки и вопросы на Board, пороги не тронуты.

## 1. Артефакты

| Файл | Что это | sha256 |
|---|---|---|
| `docs/specs/HANDOFF-H16-R5-ROLE-DATA.ru.md` | спека: предмет, улучшения, источники, границы, контракт (оракул §5.1 / запись §5.2 / пороги §5.3 / остановки §5.4), запреты, откат, открытые вопросы | `sha256:d11b145e745b4c5abe58fcac36e9fc5e1155e600e6b954e7db0d97bb9bad448d` |
| `docs/specs/role-sft-v2-r5.schema.json` | черновик контракта записи (`$id axiom/role-sft-v2-r5`, `additionalProperties: false`, `$defs` r5_id / r5_fact_value / r5_fact / r5_expected) | `sha256:6054a348544c75ede2a88a8ab6ed9748b8c0825bec0337872bf79283202c30fd` |
| `docs/reviews/ADR-DRAFT-R5-role-sft-v2.ru.md` | черновик ADR: Context / Decision (8 пунктов) / Alternatives (A–D + условие смены) / Positive / Negative (5) / Reversibility / Допущения AS-1…AS-3 | `sha256:75873d5af81a4e17032d7c6a08829d849619715d8eb4a95fbe13a33cd47c32e9` |
| `tools/tests/test_r5_schema_draft.py` | собственная проверка: мини-валидатор JSON Schema (stdlib) + страж «валидатор понимает каждый ключ схемы» + 30 мутантов + семантика спеки + дословность порогов/API + секции ADR + гигиена; `jsonschema` и оракул — дополнительные контроли с skip | `sha256:0b63a3f51d214545c1b168c8acf6b614cd68a052d29bfe2fe6e67efaf1c20e24` |
| `tools/tests/fixtures/r5_role_sft_v2_r5.example.json` | пример записи: 9 ID, 4 ключевых факта, выжимка 354 символа при бюджете 400; sha256 запиннен в тесте | `sha256:dde249488f9d92d1279bcbe6c2c40cef011f5ae02c95d7008da8abc2c727172f` |

sha256 сняты командой `sha256sum <5 файлов>` → exit 0 после финальных правок (п.10 §2).

## 2. Что проверено (команда → код возврата → число)

Все команды — в корне worktree, вне песочницы. Интерпретаторы: `~/venv-axiom-0112cpu-py312/bin/python3` (Python 3.12.3, pytest 9.1.1,
без `jsonschema`) и `/usr/bin/python3` (3.12.3, pytest 9.0.3, jsonschema 4.25.1).

| # | Команда | Код возврата | Число / наблюдение |
|---|---|---|---|
| 1 | `~/venv-axiom-0112cpu-py312/bin/python3 -m py_compile tools/tests/test_r5_schema_draft.py` | 0 | синтаксис OK |
| 2 | `TMPDIR=/tmp ~/venv-axiom-0112cpu-py312/bin/python3 -m pytest tools/tests/test_r5_schema_draft.py -q -p no:cacheprovider` | 0 | **43 passed, 2 skipped** (skip: `jsonschema` не установлен; `tools/r5_oracle.py` отсутствует — W4-1) |
| 3 | `TMPDIR=/tmp /usr/bin/python3 -m pytest tools/tests/test_r5_schema_draft.py -q -p no:cacheprovider` | 0 | **44 passed, 1 skipped** — эталонный `jsonschema` Draft 2020-12: пример валиден, все 30 мутантов отвергнуты, совпадает с мини-валидатором |
| 4 | `/usr/bin/python3 <scratch>/r5spec_metaschema.py` — черновик схемы против метасхемы Draft 2020-12 (`Draft202012Validator(META_SCHEMA).iter_errors`) и `check_schema` | 0 | `metaschema errors: 0`, `check_schema: OK` (скрипт во временном каталоге, не коммитится) |
| 5 | `arch-ml control score --no-color --ascii --trigger new_component=true --trigger cross_domain_integration=true --trigger significant_nfr=true --trigger financial_impact=false` (PATH с venv) | 0 | `Score: 3 (cross_domain_integration, new_component, significant_nfr триггеров) → маршрут Standard` — записан в шапку H16 |
| 6 | `spine control check . --constraints CONSTRAINTS.yaml --json` **до** правок (PATH с venv) | 1 | `Правил: 70, нарушений: 76 (error: 6, warn: 70)` — долг базы |
| 7 | та же команда **после** правок, одновременно с полным прогоном `pytest tools/tests` в фоне | 1 | `Правил: 70, нарушений: 77 (error: 7, warn: 70)`; ratchet (`r5spec_ratchet.py`, разность множеств `(rule, path, line, severity)`): **новых 1** — ADR-039 `command_succeeds`: «`python3 tools/check_claims.py --verify-properties` превысила таймаут 60s и была убита»; находок, адресованных моим файлам, — 0. Причина — конкуренция CPU с фоновым прогоном (см. п.8) |
| 8 | та же команда **после** правок, без фоновой нагрузки | 1 | `Правил: 70, нарушений: 76 (error: 6, warn: 70)`; ratchet: **новых 0, ушедших 0**, находок по моим файлам 0 — таймаут п.7 был артефактом нагрузки, дельта чиста (долг 76 — базы). Побочный эффект гейта: датчик дописал `evidence/facts/S-033.jsonl` — откачен `git checkout -- evidence/facts/S-033.jsonl` до коммита |
| 9 | `grep -n -E` с шаблоном «абсолютный домашний путь \| слова-заглушки C-007» по 5 новым файлам (шаблон — как в `test_artifacts_hygiene_no_placeholders_no_home_paths`) | 1 | совпадений нет (exit 1 у grep = чисто); гигиена закреплена этим тестом |
| 10 | `sha256sum <5 файлов>` после финальных правок | 0 | `HANDOFF-H16 … d11b145e…`, `schema … 6054a348…`, `ADR-DRAFT … 75873d5a…`, `test … 0b63a3f5…`, `example … dde24948…` — полные хеши в таблице §1 |
| 11 | `TMPDIR=/tmp ~/venv-axiom-0112cpu-py312/bin/python3 -m pytest tools/tests -q -p no:cacheprovider -rfE --no-header` — весь каталог тестов, в фоне (лимит 30 мин) | 143 | **завершён сигналом на ~95 %** (достигнут лимит фонового процесса), 23 маркера `F`, сводки нет — число «весь каталог зелёный/красный» **не заявляется**. Вместо него — соседняя батарея, п.11a |
| 11a | та же команда на 15 файлах ролевых контрактов: `test_r5_schema_draft.py test_build_role_sft.py test_eval_roles*.py test_role_oracle.py test_collect_role_datasets.py test_mine_r2_pairs.py test_build_role_data_v2.py test_build_r9_oracle_sft.py test_build_r2_accept_set.py test_build_r4_golden.py test_pocket_server.py test_role_render.py` | 1 | **282 passed, 2 failed, 2 skipped, 14 subtests passed in 29.70s**. Падения: (а) `test_r5_schema_draft.py::test_artifacts_hygiene_no_placeholders_no_home_paths` — отчёт сам содержал запрещённый литерал (самопопадание гигиены), исправлено, повторный прогон файла: **43 passed, 2 skipped**, exit 0; (б) `test_role_oracle.py::test_import_needs_only_stdlib_and_no_network` — `AssertionError: ['sitecustomize']`: системный `/usr/lib/python3.12/sitecustomize.py` грузится при старте любого python хоста, тест падает одинаково под venv и `/usr/bin/python3` — долг окружения, к моим файлам отношения не имеет (finding на Board) |
| 12 | `spine gate .` (PATH с venv, `NO_COLOR=1`) — обязательная приёмка TASK.md; первый вызов с `--no-color` → exit 2 (флага нет), повторён без него | 1 | `Итог: FAIL — провалено составляющих: 1`. Провалена только `fitness` (76 нарушений реестра — долг базы, п.6/8; «поймал 6 нарушений до ревью» = error: 6), C-069 merge-discipline: 13 находок по чужой истории (`merge-without-review`/`merge-verdict-invalid`, коммиты 76ce55a2…6d212e17), «Среда не откалибрована» (ADR-058/C-056 — нужен отчёт на GB10, AD-7). PASS: `delta_guard` (изменённых файлов 7, защищённых 0), `spine_lint` (0), `trace_check` (94 сущности, 8 звеньев, error 0), `model_validate` (0), `model_drift` (6/6), `secrets` (7 файлов, error 0; 5 warn `hex-token` на sha256-пинах отчёта — сняты подписью `sha256:` перед хешем, повторный прогон: находок 0), `arch_drift` (0 добавлено). SKIP: control_plane, rule_weakened, approval_conditions, runtime_drift, openspec_coverage, decision_quality, semantic_quality, sa_metamodel. Маршрут Fast, real 1m8s, аттестация `sha256:0267df7487310570724235215be0874901fb858fb830a6f579ec217eb82145d3`. Побочные файлы гейта: `evidence/facts/S-033.jsonl` (датчик, откачен), `.arch/swarm/coordination.jsonl` (создан гейтом, вне моих границ — не коммитится) |
| 13 | `git status --short` | 0 | 6 новых путей `??` (5 артефактов + отчёт), все внутри границ; `M evidence/facts/S-033.jsonl` — артефакт датчика гейта, откатывается до коммита |

### 2a. Итог по гейту и тестам

- Дельта чиста по ratchet: `control check` до/после — 76 → 76 нарушений, новых 0 (долг — базы, владелец архитектор).
- `spine gate .` красный **только** по долгу базы (`fitness`) и по истории merge-дисциплины; составляющие, адресованные изменённым файлам
  (`delta_guard`, `secrets`, `arch_drift`, `spine_lint`), — PASS. Общий PASS не заявляется.
- Весь каталог `tools/tests` за один прогон не завершён (лимит 30 мин фонового процесса, ~95 %, exit 143) — число не заявляется;
  соседняя батарея ролевых контрактов: 282 passed / 2 failed (оба разобраны в п.11a) / 2 skipped.
- Коммит (TASK.md): `git add -- <6 файлов>` → 0, `git commit` → 0 на `d8a40ec6`; только файлы дельты,
  `.arch/swarm/coordination.jsonl` (артефакт `spine gate`) не добавлялся — вне границ записи. Хеш коммита в отчёте не
  приводится (отчёт входит в коммит): `git log --oneline -1`.

## 3. Содержательное: что зафиксировала спека и что осталось

Сделано по линии W4-2:

- **Контракт записи** — отдельная версия `role-sft-v2-r5` (ADR-080 п.6), v1 не тронута. Поля — ровно по миссии §2; добавлены два
  механических уточнения: `meta.oracle_schema = "axiom/r5-oracle/v1"` (пин версии оракула в записи, AD-11) и `additionalProperties:
  false` (новое поле = новая версия схемы). Прокси «≤3K токенов» — `input.maxLength = 12000` по конвенции len/4 (ADR-080 п.3).
- **Пороги §3 и блок API §1 — дословно**; тест держит каноническую копию порогов и сверяет и спеку, и файл миссии (изменение миссии
  без обновления спеки даёт красный тест).
- **Остановки** (§5.4): нет ответов модели → `not_measured`; n < 100 → «направление»; разные sha256 двух прогонов → замер
  недействителен; источник без ID → `not_applicable`; красный тест схемы или `--selftest` ≠ 0 → генератор не строится.
- **Маршрут значимости** посчитан командой (Standard), не «на глаз».
- Черновик ADR готов к переносу в `docs/adr/` без переделки: секции C-001…C-003 на месте, статус Proposed, Negative с «кто заденет /
  митигация», Reversibility с точкой потери обратимости (первый прогон `sft_roles` на записях v2-r5).

Пробелы миссии §1, закрытые **предложениями спеки** (не порогами; вынесены на Board):

1. Цифры самого ID не являются значением факта — иначе дамп ID без чисел проходит ось фактов и обязательный мутант (г) даёт ложный PASS.
2. Источник с ID, но без чисел (`source_facts = 0`) — ось фактов vacuous (выполнена только при `invented_facts == []`), доля печатается
   отдельным счётчиком. В корпусе репозитория такие источники обычны: скан окон 8–15 строк (скрипт во временном каталоге) не нашёл ни
   одного окна с ≥5 ID и ≥3 «чистыми» парами «ID + число» при нуле неоднозначных строк; «чистые» пары — только в таблицах замеров
   ADR-050/ADR-054 (6–8 строк на файл), где чисел больше, чем ID.
3. Сопоставление ID↔число в строке с несколькими ID — «первое число после ID и до следующего ID»; граница ID читается как `\w`
   (`(?<!\w)…(?!\w)`).

Не сделано и не входило в линию: оракул (W4-1 — запуск `hr-20261201-070558-00` освобождён с `final_status=failed`,
`failure_reason=executor_error`), матрица мутантов (W4-3), замер базы и путь `r5` в `eval_roles.py` (W4-4), генератор записей (до
подписи ADR — ADR-080 п.6), обучение (AD-7).

## 4. Доска роя (публикует архитектор — у инстанса нет RW к доске)

| Тип | Заголовок | Суть | Границы |
|---|---|---|---|
| finding | W4-1 `r5-oracle` освобождён с `executor_error` | `board.jsonl` 07:06:52: `release offer-1 … final_status=failed, failure_reason=executor_error, verdict=ERROR, «команда приёмки завершилась по сигналу»` (run `hr-20261201-070558-00`, 54 с после запуска). `tools/r5_oracle.py` отсутствует; критерии A2/A3/A7 спеки H16 и тест-сверка с оракулом (`test_example_agrees_with_oracle_when_present`) не проверяемы до повторного запуска W4-1 | `tools/**` (W4-1) |
| finding | Гейт: `command_succeeds` таймаут 60 с под CPU-нагрузкой | ADR-039 `check_claims.py --verify-properties` убит по таймауту, когда `control check` шёл одновременно с полным `pytest tools/tests`; без нагрузки — 0 новых. Урок: гейт и тестовую батарею не запускать concurrently; таймаут — wall-clock | `CONSTRAINTS.yaml` (архитектор) |
| finding | `test_role_oracle.py::test_import_needs_only_stdlib_and_no_network` красный на хосте | `AssertionError: ['sitecustomize']`: Ubuntu ставит `/usr/lib/python3.12/sitecustomize.py`, он грузится при старте любого python; тест требует «в sys.modules только stdlib + local» и падает под venv и `/usr/bin/python3` одинаково. Долг окружения/теста, не дельты W4-2; вариант — запускать дочерний процесс с `-S` или добавить `sitecustomize`/`_distutils_hack` в allowlist | `tools/tests/test_role_oracle.py` (W2-11 owner) |
| finding | Пробелы семантики миссии §1 | (а) цифры ID ≠ значение факта (иначе мутант (г) — ложный PASS); (б) `source_facts = 0` не определён; (в) сопоставление ID↔число при нескольких ID в строке; (г) граница ID `\w` против `[A-Za-z0-9]`. В H16 §5.1 закрыты предложениями; W4-3 обязан покрыть (а)–(в) мутантами | `tools/**`, `evidence/facts/**` (W4-1/W4-3) |
| question | `invented(summary, source)` без ID-пространства репозитория | Разрез `unknown_ids`/`foreign_ids` требует пространства, которого нет в сигнатуре. На `passed` не влияет (оба = 0). Как передаётся — явная загрузка при импорте, параметр по умолчанию? Решение за W4-1/архитектором | `tools/r5_oracle.py` |
| question | `source_facts = 0` → vacuous: подтвердить | Если доля таких источников на корпусе n ≥ 100 велика, ось фактов не различает выжимку и дамп — условие смены выбора в ADR-черновике (третья ось: цитаты-подстроки `file:line`). Просьба: W4-4 печатает долю `facts_vacuous_n` в `r5-baseline-*.json` | `tools/measure_r5_baseline.py` (W4-4) |
| question | `expected.facts[].value` хранится нормализованным | Схема требует `^-?[0-9]+(\.[0-9]+)?%?$`. Если `facts()` оракула возвращает сырое значение (`90 %`, `24,5`) — нормализует генератор перед записью; подтвердить контракт W4-1 | `tools/r5_oracle.py`, `docs/specs/role-sft-v2-r5.schema.json` |
| practice | Собственная проверка черновика схемы без внешних зависимостей | Мини-валидатор JSON Schema-подмножества в тесте + страж «множество ключей схемы ⊆ понятных валидатору» (неизвестный ключ не может быть молча проигнорирован) + мутанты ≥20 + `jsonschema` как необязательный эталон (skip, если нет) + каноническая копия дословных порогов для сверки спеки с миссией. Контекст находки: `tools/tests/test_r5_schema_draft.py` (первое применение — W4-2). Adopt: W4-4 для теста пути `r5` в `eval_roles.py` может переиспользовать `validate()` импортом из этого файла | `tools/tests/**` |
| practice | Гигиенические литералы в тестах собираются из частей | Тест, запрещающий абсолютный домашний путь в артефактах, сам не должен его содержать: `_HOME_PREFIX = "/" + "home/"`. Иначе тест падает на самом себе (поймано на первом прогоне). То же для отчётов: команда grep с шаблоном в отчёте — самопопадание | `tools/tests/**`, `docs/reviews/**` |
| practice | Хеши-пины в отчётах подписывать `sha256:` | Компонент `secrets` гейта считает 32+ hex без подписи дайджеста кандидатом в `hex-token` (warn); `sha256:<hex>` не проверяется как секрет. 5 warn в отчёте → 0 после подписи (passport.rs:692). Adopt: W4-1/W4-3/W4-4 при пинах sha256 в отчётах и карточках | `docs/reviews/**`, `evidence/facts/**` |
| announce | Дубли offers на доске | `offer-4/5/6` (07:05:37) повторяют `offer-1/2/3` (07:04:48) по границам и описанию; харнесс клеймил и сразу освобождал дубли (`claim offer-5 → release offer-5`). Мой фактический claim — `offer-2`. Действия не требуется, если дубль не намеренный | `.arch/swarm/**` (архитектор) |

## 5. Допущения, открытые вопросы, конфликт с прошлыми решениями

- Д1: коммит — `TASK.md` требует «зафиксировать работу коммитом», `AGENTS.md` профиля — «git из песочницы недоступен, коммит делает
  контур». По скиллу implementation-инстанса выполнялся `TASK.md` (попытка `git add`/`git commit`); исход — в §2a. Неуспех — не
  выдумывался, фиксировался как есть.
- Д2 [inferred]: граница ID `\w` и сопоставление «первое число после ID» — чтение формулировки миссии «границы по не-буквам/не-цифрам»;
  оракул W4-1 может читать иначе — расхождение поймает `test_example_agrees_with_oracle_when_present` после его появления.
- Д3 [inferred]: «корпус беден парами ID+число» — по скану окон, не по замеру W4-4; число станет фактом только в `r5-baseline-*.json`.
- G1–G3: вопросы Board §4 (`invented()` ID-пространство; vacuous; нормализация `expected.facts`).
- Конфликтов с прошлыми решениями нет: ADR-080 п.6 соблюдён (отдельная версия схемы, код сборщика не пишется), v1 не менялась,
  `docs/adr/**` не тронут, пороги §3 — дословно.
