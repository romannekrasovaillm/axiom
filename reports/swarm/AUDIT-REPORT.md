# AUDIT-REPORT — датасет под роли ArchSpine: как собирается и что блокирует

- Дата: 2026-11-26
- Исполнитель: `openclaw-audit` (integration), offer-4, mission `chat-0dd9bb77`
- HEAD аудита: `4afd2264` (`arch(ADR-078): stage_set v2 ...`)
- Границы записи: `reports/swarm/**`, `docs/reviews/**`
- Предмет: роли R2 (NL→tool-call), R9 (контракт результата), R4 (ревью диффа) в ArchSpine;
  контракт `axiom/role-sft-v1`; ADR-070/071/077/078; спеки H1/H3/H15 и `SFT-ROLES-STAGE.delta`

| Вердикт аудита | **CONCERNS** |
|---|---|
| Следующий шаг | Зафиксировать источник реальных реплик R2 и слить исправление `not_measured`; без этого стадию `sft_roles` не запускать |

**Вердикт: CONCERNS.**

Проверка механическая: сборка ролей на реальном дереве `~/axiom`, два прогона с одним сидом,
сверка хешей, тесты, сравнение с неслитой веткой H15. Общий PASS не заявляется: часть чисел
относится к набору приёмки, а не к SFT-корпусу, и два блокера находятся в самом способе сбора.

Следующий шаг: решение по Q-1 (источник реальных реплик R2) и Q-2 (единица бюджета данных) до
любого прогона `sft_roles`; техническая часть — слить ветку `c8fb79ed` или перенести её проверки
`A4`/`not_measured` в действующий producer.

## 1. Короткий ответ

Датасет под роли **уже собирается детерминированно**, но в действующем HEAD это **набор для
приёмки, а не SFT-корпус**:

- один producer `tools/build_role_sft.py` и один контракт `axiom/role-sft-v1`;
- источники — реальная история: журналы `evidence/**/*.json` (R9), `git log -p` (R4),
  `.arch-handoff/mode-ledger.jsonl` (R2); синтетика допускается только в `train`;
- `golden` отделён сидом и не пересекается с `train`;
- карточка несёт `sha256`, сплиты, лицензии и счётчики; текст в карточку не попадает;
- повторная сборка с тем же сидом даёт побайтно те же jsonl (проверено дважды).

Чего в этом способе нет:

1. **R2 golden в HEAD собран из шаблонных фраз**, а не из реальных реплик (H15 A4). Это не
   косметика: B1–B3, посчитанные на таком golden, измеряют распознавание шаблона, а не роль.
2. **`eval_roles.py` без модели печатает `PASS`** для keyword-базы — H15 §5 требует
   `not_measured`. Исправление существует, но лежит в неслитой ветке.
3. **Стадии `sft_roles` нет** ни в `tools/a4_manifest.py`, ни в `tools/run_a4_pipeline.py`
   (действует только `stage_set v1`). Датасет пока некому потреблять — ровно та проблема,
   которую ADR-078 объявил решённой.
4. **Объём не сходится с бюджетом**: 3916 записей и оценка ≈1,54M токенов против 6000 записей
   и 20M токенов (ADR-071/078). R9 масштабируется до 5000 записей, R4 из реальной истории —
   максимум 170; синтетика R4 даёт объём, но не даёт измерения на реальных диффах.

## 2. Что проверено механически

| Проверка | Команда (сокращённо) | Результат |
|---|---|---|
| Тесты действующего producer | `pytest tools/tests/test_build_role_sft.py tools/tests/test_eval_roles.py -q` | **38 passed** |
| Сборка ролей R9/R4/R2, seed 1337, два прогона | `build_role_sft.py --repo ~/axiom --roles r9,r4,r2 --n-r9 1000 --n-r4 200 --synth-r4 2000 --n-r2 150 --synth-r2 150` | r9=1000, r4=2170, r2=746; train=3716, golden=200; `skipped_sources=126` |
| Детерминизм | `sha256sum` двух прогонов | train `e6354329…fae`, golden `f9a58552…74b` — совпали побайтно |
| Валидность записей | собственный валидатор producer на всех 3916 записях | 0 невалидных |
| Пересечение сплитов | id `golden ∩ train` | 0 |
| Приёмка R2 без модели | `eval_roles.py --golden … --roles r2 --n 150` | `PASS`, `subject=keyword_baseline`, `win_over_baseline=not_measured`, exit 0 |
| Максимальная выборка R9 | `--roles r9 --n-r9 5000` | 5000 записей, golden 149, `duplicates_share=0.15232` |
| Максимальная реальная выборка R4 | `--roles r4 --n-r4 5000 --synth-r4 0` | 170 записей, golden 11; больше история не даёт |
| Неслитая ветка H15 `c8fb79ed` | тесты + сборка + eval | **43 passed**; R2 golden 9, `golden_shortfall=141`; eval печатает `NOT_MEASURED` |
| Стадии A4 | `STAGE_SETS` в `tools/a4_manifest.py` | только `v1`; `sft_roles` отсутствует |

## 3. Целевой протокол сбора (что должно считаться «собранным»)

Единая цепочка для всех трёх ролей:

```
источник (реальная история)
  → producer tools/build_role_sft.py (оракул механический, LLM вне контура)
  → split: train | golden | golden_refusal (по версии контракта)
  → card: sha256, счётчики, сплиты, лицензии, источник, shortfall
  → канон ~/gb10-shared/datasets/axiom-role-sft-v1/ (в git только симлинк и карточка)
  → стадия sft_roles (stage_set v2)
  → eval_roles.py на golden (только после чекпойнта)
```

Правила, без которых набор не считается собранным:

1. **Один producer и один контракт.** Формат записи — `docs/specs/role-sft-v1.schema.json`;
   генератор, сервер и приёмка не вводят своих полей (AD-14).
2. **Golden — только реальная история.** Синтетика и мутации идут в `train` (и, по H15 A5, в
   отдельный `golden_refusal`, но такого сплита в схеме v1 нет — см. F-06).
3. **Отказ — рабочий исход.** Для R2 `null` — валидный ответ; доля отказов фиксируется, а не
   «оптимизируется» вниз.
4. **Shortfall публикуется.** Если реальных реплик не хватает, карточка пишет
   `golden_shortfall`, а не добивает golden шаблонами.
5. **Детерминизм.** Тот же seed → те же jsonl; проверка входит в приёмку.
6. **Масштаб назван.** `n=150` — объём приёмки, а не бюджет 8M; карточка обязана это писать.
7. **Канон вне git.** Данные и веса — только симлинками на `~/gb10-shared` (C-032/C-033, AD-6).

## 4. Факты прогона 2026-11-26 (seed 1337, HEAD `4afd2264`)

| Роль | Всего | train | golden | real train | synth train | Оценка токенов (len/4) |
|---|---:|---:|---:|---:|---:|---:|
| R9 | 1000 | 961 | 39 | 961 | 0 | ≈404K |
| R4 | 2170 | 2159 | 11 | 159 | 2000 | ≈865K |
| R2 | 746 | 596 | 150 | 446 | 150 | ≈275K |
| **Итого** | **3916** | **3716** | **200** | **1566** | **2150** | **≈1,54M** |

Дополнительно из карточки:

- `skipped_sources=126`, просмотрено `evidence_files=586`; цель H3 — `<100`, не достигнута;
- `golden_demoted_for_ngrams=56` — golden-записи, понижённые в train из-за 12-граммного пересечения;
- `duplicates_share=0.0` в основной сборке; при `--n-r9 5000` — `0.15232` (15% повторов);
- R9: 250 `complete`, 250 `partial`, 500 `blocked`, 250 hard-negative (25%);
- R4: real 170, synthetic 2000; golden 11 — только реальная история;
- R2: `expected_null=150` — все синтетические, все в train; в golden ожидаемых `null` — **0**.

Оценка токенов — по правилу `len/4` на текущих записях; для R2 она занижена, потому что
полные JSON-схемы MCP не подгружены (`tool_schemas=builtin`, `tool_schemas_count=0`). При
полных схемах запись R2 вырастет; это же объясняет расхождение с оценкой ADR-071 «3,3K
токенов/запись».

## 5. Находки

### F-01 · blocker · R2 golden в HEAD собран из шаблонов, а не из реальных реплик (H15 A4)

**Суть.** `R2_STEP_PHRASES` — авторский словарь из 3–4 фраз на инструмент; golden-реплики
берутся оттуда. Примеры: «Добавь запись в реестр ADR.», «Собери пакет передачи для исполнителя.»,
«Прочитай файл и опирайся на его содержимое.». `meta.source` при этом указывает на строку
`.arch-handoff/mode-ledger.jsonl:106`, в которой никакого текста реплики нет — только
`mode/step/tool/verdict/args_hash`. Маркера `replica_source=template` в `meta` нет.

**Доказательство.** Сборка HEAD: 150/150 golden R2 — шаблонные фразы; строка 106 журнала
содержит `{"mode":"reverse_discovery","step":"adr_registry",...}` без текста. Неслитая ветка
`c8fb79ed` добавляет тест «golden обязан строиться из реальных текстов, не из `R2_STEP_PHRASES`»
и на том же дереве даёт 9 golden вместо 150 (`golden_shortfall=141`).

**Влияние.** B1–B3 на таком golden недействительны: измеряется распознавание шаблона.
H15 A4 («дословная цитата, шаблонная подстановка — 0») не выполнен, хотя карточка и тесты HEAD
выглядят зелёными — тестов на A4 в HEAD нет.

**Границы.** `tools/build_role_sft.py`, `tools/tests/test_build_role_sft.py`,
`docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`.

### F-02 · blocker · `eval_roles.py` без модели печатает PASS для keyword-базы

**Суть.** При отсутствии `--base-url`/`--stub-responses` для R2 измеряется сама keyword-база;
`win_over_baseline=not_measured` печатается, но общий вердикт — `PASS`, exit 0.
H15 §5: «без `--samples` обязан печатать `subject=unmeasured` и `status=not_measured` (не PASS);
мерить keyword-базу против самой себя запрещено».

**Доказательство.** Вывод: `eval_roles: PASS R2=pass … tool_choice_accuracy=0.906667 …
expected_null_share=0.000000 … win_over_baseline=not_measured`, exit 0. Неслитая ветка
`c8fb79ed` на том же golden печатает `NOT_MEASURED` / `status=not_measured` и 43 теста зелёные.

**Влияние.** Зелёный `eval_roles` можно принять за приёмку роли, хотя модель не измерялась.
Это тот же класс дефекта, что уже был назван в H15 («PASS на базе против самой себя»).

**Границы.** `tools/eval_roles.py`, `tools/tests/test_eval_roles.py`.

### F-03 · blocker · стадии `sft_roles` нет; `stage_set v2` не реализован

**Суть.** `tools/a4_manifest.py::STAGE_SETS` содержит только `v1`
(`pretrain_checkpoint, spark_inference, rl_environment, sft, rl_base_scheme`);
`tools/run_a4_pipeline.py::STAGE_SET_V1` — тот же набор. `sft_roles` отсутствует.
ADR-078 «План записи» п.3 (дельта на `a4_manifest.py`) не исполнен.

**Влияние.** Ролевой датасет не имеет потребителя в конвейере: `pipeline_complete` по v2
невозможен, абляции V0–V4 не могут стартовать стадией. Это ровно та причина, по которой
ADR-078 вводил стадию.

**Границы.** `tools/a4_manifest.py`, `tools/run_a4_pipeline.py`, `docs/specs/SFT-ROLES-STAGE.delta.md`.

### F-04 · blocker · объём собранного не соответствует бюджету 6000 записей / 20M токенов

**Суть.** Бюджет ADR-071/078: R2 8M, R9 5M, R4 5M, общее 2M; всего ≈6000 записей. Фактически
основная сборка даёт 3916 записей (из них 2150 синтетики) и оценку ≈1,54M токенов; реальных
записей — 1566. R9 масштабируется до 5000 записей (≈2,28M токенов, 149 golden) — проверено;
R4 из реальной истории упирается в 170 записей / 11 golden; R2 в HEAD даёт 746 записей, но
golden недостоверен (F-01).

**Влияние.** При фактическом размере записи R2 ≈461 токен (без полных схем) 8M токенов —
это ≈17 тысяч записей, а не 2400; при полных схемах запись вырастет, но источник всё равно
ограничен (597 пригодных событий журнала; сессии — отдельный источник, см. Q-1). Бюджет и
число записей в ADR-071/078 не согласованы между собой: «6000 записей ≈20M» предполагает
≈3,3K токенов на запись, наблюдаемые записи R9/R4 — 400–1000.

**Границы.** ADR-071, ADR-078, `docs/specs/SFT-ROLES-STAGE.delta.md` (бюджет и единица учёта).

### F-05 · major · golden R9/R4 меньше заявленного n=150; R4 структурно не достигает 150

**Суть.** Основная сборка: R9 golden 39, R4 golden 11. H3 требует n=150 на роль для приёмки.
R9 можно поднять (`--n-r9 5000` → golden 149), R4 — нет: вся реальная история даёт 170 находок,
из них 10% → 11 golden; синтетика в golden запрещена (H3 §3). R4 golden 11 при пороге
покрытия ≥90% даёт шаг 9,1 п.п. — измерение бесполезно.

**Влияние.** Пороги R9 (`status_match=1.0`) и R4 (`coverage≥0.90`, `id_match=1.0`) не могут
быть проверены на заявленной мощности. Нужно либо решение о меньшем n с честным расчётом
мощности, либо разрешённый способ добить golden реальной историей/курированием.

**Границы.** `docs/specs/HANDOFF-H3-ROLE-DATA.ru.md`, `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §7,
методика приёмки `tools/eval_roles.py`.

### F-06 · major · сплит `golden_refusal` требуется, но запрещён схемой v1

**Суть.** H15 A5: синтетические null-мутации идут в отдельный сплит `golden_refusal`, golden —
только реальная история, доля реальных null > 0, размер `golden_refusal` ≥50. Схема
`role-sft-v1` допускает `split` только `train|golden`. В HEAD `golden_refusal` нет; golden R2
содержит 0 ожидаемых null (все 150 синтетических null — в train). В ветке `c8fb79ed` 5
синтетических мутаций попали в golden — это нарушает A5, хотя A4 там соблюдён.

**Влияние.** Требование H15 A5 невыразимо в действующем контракте: нужна версия схемы
`role-sft-v2` с новым сплитом (и, соответственно, дельта для сервера/приёмки) либо изменение
спеки. Без этого `golden_refusal` будет жить отдельным файлом вне контракта.

**Границы.** `docs/specs/role-sft-v1.schema.json`, `docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`,
`tools/build_role_sft.py`, `tools/eval_roles.py`.

### F-07 · major · аргументы R2 не собираются: 591 из 596 реальных записей имеют `arguments={}`

**Суть.** Журнал режимов хранит только `args_hash`, не значения аргументов. Producer ставит
`arguments={}` и `arguments_evidence=not_recorded`; доказанно пустые аргументы — только 5 из
596. Приёмочный порог R2 в спеке ролей говорит об «accuracy выбора инструмента **и
аргументов**», а `eval_roles.py` фактически считает только имя инструмента.

**Влияние.** R2-датасет учит выбор инструмента, но не заполнение аргументов; заявлять
accuracy аргументов нельзя. Источник аргументов — транскрипты сессий с блоками `tool_use`
(ветка `c8fb79ed` умеет их извлекать), журнал режимов для этого недостаточен.

**Границы.** `tools/build_role_sft.py`, `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §7,
`docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`.

### F-08 · major · allowlist и схемы инструментов R2 не запиннены

**Суть.** В карточке: `modes_dir=null`, `modes_files=0`, `allowlist_source=ledger`,
`tool_schemas=builtin`, `tool_schemas_count=0`. H15 §8 по умолчанию требует **пин снапшота**
(`assets/modes/*.yaml` и схемы MCP), потому что живой каталог меняется и приёмка не должна
зависеть от дня прогона. Сейчас легальность выводится из самого журнала, а не из продукта;
схемы аргументов — встроенный каталог.

**Влияние.** «Валидный вызов» проверяется по самосогласованному allowlist, а не по реальным
цепочкам ArchSpine; при смене режимов/схем данные и приёмка разъедутся. Это же объясняет
заниженный размер записи R2 (F-04).

**Границы.** `tools/build_role_sft.py`, `docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md` §3/§8,
`docs/specs/POCKET-INTEGRATION.ru.md`.

### F-09 · major · R4 на 92% синтетический, а машинные `finding_id` в продукте не эмитятся

**Суть.** R4 train: 2000 синтетики из 2159; реальных 159. Golden 11. ADR-070 §6 требует до
роли R4 эмиссию детерминированных `finding_id` в источниках (`delta_guard` отдаёт пути,
`arch_diff` — без id). В репозитории этой эмиссии нет; producer генерирует свои id.

**Влияние.** Датасет учит распределению четырёх правил мутатора, а не реальным находкам;
проверка `finding_id ∈ машинный отчёт` на реальном продукте невозможна, пока продукт не
эмитит id. R4 нельзя ставить в assist по одному датасету.

**Границы.** `tools/build_role_sft.py`, ADR-070 §6, `docs/specs/HANDOFF-H3-ROLE-DATA.ru.md`.

### F-10 · major · покрытие R9 неполное: `skipped_sources=126` при цели `<100`

**Суть.** Из 586 просмотренных json-файлов 126 не распознаны как журналы. H3 §2 ставила цель
`skipped_sources < 100`. В обеих сборках (HEAD и ветка) — 126.

**Влияние.** R9 видит не все журналы; распределение статусов и hard-negative смещено к
распознанным форматам. Для 5000 записей это даёт 15% повторов (`duplicates_share=0.15232`),
то есть часть объёма — повторное использование одних и тех же коротких журналов.

**Границы.** `tools/build_role_sft.py` (извлечение журналов), `evidence/**`.

### F-11 · process · журнал режимов не в git и отсутствует в рабочих worktree

**Суть.** `--roles r2` по умолчанию читает `.arch-handoff/mode-ledger.jsonl`. В рабочем
worktree роя этого файла нет (он есть только в `~/axiom`), сборка падает с
`журнал режимов не найден`. Сам журнал не версионируется (`.arch-handoff` исключён из
финального коммита), а содержит 657 строк реальной истории.

**Влияние.** R2-датасет не воспроизводим из чистого checkout: источник — локальное состояние
хоста. Для воспроизводимости нужен запиненный снапшот журнала (с приватностью/AD-6) или явное
объявление host-bound источника в карточке.

**Границы.** `.arch-handoff/mode-ledger.jsonl` (вне git), `tools/build_role_sft.py`,
`reports/swarm/**`.

### F-12 · docs · RUNBOOK-3DAY и changes/3day-slice описывают старую схему SFT

**Суть.** `docs/RUNBOOK-3DAY.ru.md` и `changes/3day-slice/DELTA.md` до сих пор ведут SFT на
ролевом файле (`axiom-role-sft-v1/train.jsonl`) и старыми объёмами (`R9 3000 + R4 2000`,
`--roles r9,r4`), тогда как ADR-078 вводит отдельную `sft_roles` с порядком R2 → микс.
`docs/specs/SFT-ROLES-STAGE.delta.md` — Proposed, но runbook её не знает.

**Влияние.** Следующий исполнитель может запустить доменный `sft` на ролевых данных и
получить неатрибутируемый чекпойнт — ровно то, что ADR-078 отверг (Alternative A).

**Границы.** `docs/RUNBOOK-3DAY.ru.md`, `changes/3day-slice/DELTA.md` (архитектор).

### F-13 · minor · ролевой датасет не зарегистрирован в каноне данных

**Суть.** `data/README.md` описывает только `sft_train_v12` и `axiom-domain-ds-v1`; ролевого
симлинка/карточки в `data/datasets/` нет. Единственная ссылка на канон —
`changes/3day-slice/DELTA.md` (`~/gb10-shared/datasets/axiom-role-sft-v1/`). В этом runtime
`~/gb10-shared` недоступен, поэтому live-проверка канона не выполнена.

**Влияние.** Стадия `sft_roles` не сможет найти вход по документированному контракту;
C-032/C-033-дисциплина (только симлинки) к ролям не применена. Нужна запись в `data/README.md`
и карточка `docs/datasets/axiom-role-sft-v1-card.md`.

**Границы.** `data/README.md`, `docs/datasets/**`, `docs/specs/SFT-ROLES-STAGE.delta.md`.

## 6. Доска роя (к публикации архитектором)

Инстанс не имеет RW-доступа к доске (ADR-183); ниже — готовые структурированные записи.
Машиночитаемая копия: `reports/swarm/board-records-2026-11-26.jsonl`.

### finding F-01 · R2 golden — шаблоны вместо реальных реплик

- Суть: `R2_STEP_PHRASES` наполняет golden; `meta.source` ссылается на строку журнала без текста;
  H15 A4 не выполнен.
- Доказательство: 150/150 golden HEAD — шаблоны; ветка `c8fb79ed` с A4-тестом даёт 9 golden и
  `golden_shortfall=141`.
- Границы: `tools/**`, `docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`.

### finding F-02 · eval_roles печатает PASS без модели

- Суть: keyword-база против себя даёт `PASS`/exit 0; H15 §5 требует `not_measured`.
- Доказательство: `subject=keyword_baseline`, `win_over_baseline=not_measured`, verdict `PASS`;
  ветка `c8fb79ed` печатает `NOT_MEASURED` и 43 теста зелёные.
- Границы: `tools/eval_roles.py`, `tools/tests/test_eval_roles.py`.

### finding F-03 · стадия `sft_roles` отсутствует

- Суть: `STAGE_SETS` и `STAGE_SET_V1` — только v1; ADR-078 план п.3 не исполнен.
- Доказательство: `tools/a4_manifest.py`, `tools/run_a4_pipeline.py`.
- Границы: `tools/**`, `docs/specs/SFT-ROLES-STAGE.delta.md`.

### finding F-04 · объём данных не соответствует бюджету

- Суть: 3916 записей / ≈1,54M токенов против 6000 / 20M; R4 real 170; R2 источник 597 событий.
- Доказательство: карточка основной сборки; `--n-r9 5000` даёт 5000/149 golden; R4 max 170/11.
- Границы: ADR-071/078, `docs/specs/SFT-ROLES-STAGE.delta.md`.

### finding F-05 · golden R9/R4 ниже n=150

- Суть: 39 и 11; R4 структурно не достигает 150 без синтетики/курирования.
- Границы: H3, §7 спеки ролей, `tools/eval_roles.py`.

### finding F-06 · `golden_refusal` невыразим в схеме v1

- Суть: split enum `train|golden`; A5 требует третий сплит и ≥50 записей.
- Границы: `docs/specs/role-sft-v1.schema.json`, H15 A5.

### finding F-07 · аргументы R2 отсутствуют в источнике

- Суть: 591/596 реальных записей `arguments={}`; журнал хранит только `args_hash`.
- Границы: `tools/build_role_sft.py`, `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §7.

### finding F-08 · allowlist и схемы MCP не запиннены

- Суть: `modes_dir=null`, `tool_schemas=builtin`; H15 §8 требует пин снапшота.
- Границы: `tools/build_role_sft.py`, H15 §3/§8.

### finding F-09 · R4 — 92% синтетики и нет эмиссии `finding_id` в продукте

- Суть: 2000/2159 train — синтетика; golden 11; ADR-070 §6 не исполнен.
- Границы: `tools/build_role_sft.py`, ADR-070 §6.

### finding F-10 · R9: `skipped_sources=126` > 100

- Суть: 126 нераспознанных журналов; 15% повторов при 5000 записях.
- Границы: `tools/build_role_sft.py`, `evidence/**`.

### finding F-11 · R2-сборка не воспроизводима в worktree

- Суть: `.arch-handoff/mode-ledger.jsonl` не в git; сборка R2 падает «журнал режимов не найден».
- Границы: `.arch-handoff/**` (вне git), `tools/build_role_sft.py`.

### question Q-1 · Какой источник реальных реплик R2 считать допустимым?

- Суть: H15 A4 называет транскрипты сессий и «живой контекст» журнала. В журнале текста нет;
  каталог `~/.arch-harness/sessions` в этом runtime пуст; фактический store сессий —
  `~/.arch-ml/sessions` (по `.scratch/usefulness/C-baseline.md:11` — 633 файла, 10 819 реплик
  ассистента), но он вне git и не запиннен.
- Варианты: (A) запинить выгрузку сессий с AD-6-скрабом и собирать golden только оттуда;
  (B) курировать 150 реальных реплик вручную с провенансом; (C) разрешить шаблоны и переименовать
  метрику (не рекомендуется — B1–B3 перестанут быть метрикой роли).
- Рекомендация: A + ветка `c8fb79ed` как producer; карточка обязана писать `sessions_files`,
  `golden_shortfall=0`, `replica_source`.
- Границы: `docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`, `tools/build_role_sft.py`,
  `~/gb10-shared/datasets/**`.

### question Q-2 · Что такое «20M токенов» — уникальные токены или токены с эпохами?

- Суть: при наблюдаемых ≈461 токене на запись R2 8M — это ≈17k записей, а не 2400; 6000
  записей ≈2,8M. Либо бюджеты ADR-071/078 считают эпохи/полные схемы, либо число записей
  занижено.
- Рекомендация: зафиксировать единицу (unique tokens vs tokens seen) и пересчитать R2/R9/R4
  в одной таблице до `sft_roles`; AD-8-смета должна считать `gpu_hours` по этой единице.
- Границы: ADR-071, ADR-078, ADR-008/C-041.

### question Q-3 · `golden_refusal`: схема v2 или отдельный файл?

- Суть: A5 требует сплит, схема v1 его запрещает.
- Рекомендация: `role-sft-v2` с `split: train|golden|golden_refusal` и дельтой для трёх
  потребителей; до этого — отдельный файл `golden_refusal.jsonl` и запись в карточке, но не
  выдавать его за golden.
- Границы: `docs/specs/role-sft-v1.schema.json`, `env/pocket_server.py`, `tools/eval_roles.py`.

### question Q-4 · Слить `c8fb79ed` или перенести только фиксы?

- Суть: ветка `arch/claude-code-1795662842418551723-1755705-1` (`c8fb79ed`) содержит
  `not_measured`, A4-тест, парсер сессий и сбор аргументов; 43 теста зелёные. В main этих
  исправлений нет; при этом ветка нарушает A5 (5 синтетических мутаций в golden) и даёт
  `golden_shortfall=141` без сессий.
- Рекомендация: слить ветку как базу, затем (1) вынести синтетические null в `golden_refusal`,
  (2) подключить `--sessions-dir` к запиненному store, (3) закрыть A4/A5 тестами до приёмки.
- Границы: `tools/**`, `docs/specs/**`.

### practice P-01 · Детерминированная пересборка как доказательство

- Суть: приёмка датасета — два прогона с одним сидом и сравнение `sha256` jsonl (карточка
  хранит хеши). Приём повторился в H3/H15 и в этом аудите.
- Контекст находки: F-04, F-11; `docs/specs/HANDOFF-H3-ROLE-DATA.ru.md` §4.
- Применение: adopt — выполнено в этом прогоне (хеши совпали).

### practice P-02 · Shortfall публикуется, а не добивается шаблонами

- Суть: если реальных реплик меньше запрошенного n, карточка пишет `golden_shortfall`, а
  producer не подставляет шаблонный текст.
- Контекст находки: F-01; ветка `c8fb79ed` (`golden_shortfall=141`).
- Применение: adopt — обязательное правило для R2 перед `sft_roles`.

### practice P-03 · Карточка без текста, с масштабом и лицензиями

- Суть: `no_text_included=true`, `scale.note` прямо говорит «n — объём приёмки, а не бюджет»,
  лицензии блоков перечислены. Приём снижает риск AD-6 и подмены масштаба.
- Контекст: карточка `axiom-role-sft-card/1`; H15 A7.
- Применение: adopt — сохранить в v2-карточке.

### conflict C-01 · Два producer расходятся по A4: 150 фальшивых или 9 честных

- Суть: HEAD даёт 150 golden R2 из шаблонов; ветка `c8fb79ed` — 9 golden из реальных текстов.
  Оба зелёные по своим тестам; это конфликт критериев, а не дефект кода.
- Решение: Q-1 + Q-4; до решения не считать R2-набор готовым.

### announce · Итог аудита

- Датасет ролей собирается детерминированно, но в HEAD это набор приёмки, а не SFT-корпус;
  R2 golden недостоверен, `sft_roles` отсутствует, `eval_roles` даёт ложный PASS.
- Отчёт: `reports/swarm/AUDIT-REPORT.md`; вердикт **CONCERNS**; общий PASS не заявляется.

## 7. Что делать дальше (порядок)

1. **Зафиксировать producer.** Слить/перенести `c8fb79ed`: `not_measured`, A4-тест, парсер
   сессий, сбор аргументов. Не оставлять main с шаблонным golden.
2. **Запинить источник R2.** Выгрузка сессий (`~/.arch-ml/sessions` или согласованный store) с
   AD-6-скрабом, `sha256` снапшота, `sessions_files` в карточке; `golden_shortfall=0` — критерий.
3. **Решить A5.** `role-sft-v2` с `golden_refusal` либо отдельный файл; синтетические null — не
   в golden.
4. **Реализовать `stage_set v2`.** Дельта `tools/a4_manifest.py`, `tools/run_a4_pipeline.py`,
   журнал `stage-journal.json`, приёмка §4 `SFT-ROLES-STAGE.delta.md`.
5. **Согласовать объём.** Таблица «роль → записи → токены (unique/seen) → gpu_hours»; AD-8-смета
   до запуска; R4 отдельно — решение о синтетике/курировании.
6. **Зарегистрировать канон.** `data/README.md` + `docs/datasets/axiom-role-sft-v1-card.md`,
   симлинк на `~/gb10-shared/datasets/axiom-role-sft-v1/`, C-032/C-033.
7. **Обновить runbook.** `docs/RUNBOOK-3DAY.ru.md` и `changes/3day-slice/DELTA.md` — под
   ADR-078 (`sft_roles`, порядок R2 → микс), иначе следующий исполнитель повторит старую схему.

## 8. Приложение: сырые числа и подтверждения

### 8.1 Основная сборка (HEAD `4afd2264`, seed 1337)

```
build_role_sft: r9=1000 r4=2170 r2=746 train=3716 golden=200 skipped_sources=126
train.jsonl  sha256 e63543295101f8427c2fcd6fd00cb312a05f370d254ace75b5067f6dc7774fae
golden.jsonl sha256 f9a585528e28bf4741779441a371353d0e84da75d5f63a51737a6c9076a9974b
schema-invalid: 0/3916; golden∩train by id: 0; дубли id: 0
```

Карточка: `counts.r9={records:1000,train:961,golden:39,hard_negative:250}`,
`counts.r4={records:2170,train:2159,golden:11,real:170,synthetic:2000}`,
`counts.r2={records:746,train:596,golden:150,real:596,synthetic:150,expected_null:150}`,
`evidence_files=586`, `skipped_sources=126`, `golden_demoted_for_ngrams=56`,
`duplicates_share=0.0`, `no_text_included=true`.

### 8.2 Приёмка R2 без модели (дефект)

```
eval_roles: PASS R2=pass latency=none:n/a
eval_roles: r2 subject=keyword_baseline n=150 schema_valid=1.000000
  tool_choice_accuracy=0.906667 se=0.023752 wilson95=[0.849436,0.943588]
  null_share=0.093333 expected_null_share=0.000000 invented_fields=0
  baseline_accuracy=0.906667 win_over_baseline=not_measured
exit=0
```

### 8.3 Неслитая ветка H15 (`c8fb79ed`)

```
43 passed (test_build_role_sft.py + test_eval_roles.py)
build: r9=1000 r4=2170 r2=231 train=3342 golden=59 skipped_sources=126
r2: records=231 train=222 golden=9 real=76 synthetic=150
    golden_real_success=2 golden_real_null=2 golden_mutations=5
    golden_null=7 golden_null_share=0.777778 golden_shortfall=141
eval: NOT_MEASURED R2=not_measured
      r2 subject=unmeasured status=not_measured n=9 win_over_baseline=not_measured
```

В ветке есть `--sessions-dir` и парсер сессий Spine/Claude/Qwen/flat с `tool_use` и
аргументами; в этом runtime `sessions_files=0` (каталог по умолчанию пуст), поэтому
shortfall — не дефект кода, а отсутствие источника.

### 8.4 Максимальная реальная выборка

```
--roles r9,r4 --n-r9 5000 --n-r4 5000 --synth-r4 0
r9=5000 (train 4851, golden 149, hard_negative 1250)
r4=170  (train 159, golden 11, real 170, synthetic 0)
duplicates_share=0.15232; R9 unique user texts 4208/4851
```

### 8.5 Стадии A4

```
STAGE_SETS = {"v1": ("pretrain_checkpoint","spark_inference","rl_environment","sft","rl_base_scheme")}
tools/run_a4_pipeline.py: STAGE_SET_V1 = ("pretrain_checkpoint", ..., "sft", "rl_base_scheme")
sft_roles: отсутствует в обоих
```

### 8.6 Воспроизводимость и границы

- Сборка выполнена из `~/axiom` (там есть `.arch-handoff/mode-ledger.jsonl`); в рабочем
  worktree роя этого файла нет — `--roles r2` падает с «журнал режимов не найден».
- `~/gb10-shared` в этом runtime недоступен; канонический каталог ролей live не проверен.
- Карточка и отчёт не содержат текста датасета и абсолютных домашних путей; тексты в git не
  коммитятся (AD-6, C-032/C-033).
