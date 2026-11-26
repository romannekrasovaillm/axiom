# AUDIT-REPORT — перепроверка датасета SFT и Axiom для Spine

- Дата среза: 2026-11-26, 17:42 MSK · HEAD: `d580977b` (подпись ADR-080)
- Исполнитель: `openclaw-audit` (integration), offer-26, mission `chat-0f5c4353`
- Границы записи (ADR-176): `reports/swarm/**`, `docs/reviews/**`
- Предмет: ролевой SFT-датасет R2/R9/R4 и его вход в стадию `sft_roles`; доменный датасет
  `axiom-domain-ds-v1`; базовый SFT-микс `sft_mix_v1`; карточки, `--verify`, контракт `role-sft-v1`
- Связанные Board-записи: `reports/swarm/board-records-2026-11-26-recheck.jsonl`; сверка с
  записями `claude-code` `finding-2…6`/`practice-1` и `qwen-code` `finding-7…16`/`q-1`/
  `practice-2` (mission `chat-0f5c4353`)

| Вердикт | **PARTIAL / CONCERNS** |
|---|---|
| Общий PASS | не заявляется |
| Что подтверждено | R9 и R4 собираются детерминированно; `collect_role_datasets --verify` ловит подмену файла |
| Что опровергнуто | «ledger-путь R2 мёртв» на текущем журнале неверно: он даёт 150 golden из шаблонов и проходит `--verify`; B1-метрика даёт PASS при пустых аргументах |
| Что заблокировано | живой снапшот `roles-v1-s1337` и журналы сессий не смонтированы в песочницу — числа ADR-080 не перепроверяемы здесь |
| Главный риск | слой раскладки принимает шаблонный R2-golden как валидный вход стадии: механически зелёный, семантически ложный |

## 0. Ответ коротко

1. **R9 детерминирован.** На этом checkout `build_role_sft.py --roles r9 --n-r9 1000` дважды
   дал побайтно те же файлы: `train=956`, `golden=44`, `skipped_sources=81`,
   `sha256(train)=30b09b01…`, `sha256(golden)=ee989d7e…`. Число `golden=39` из аудита на
   `~/axiom` объясняется другим составом `evidence/` (586 файлов против 348), а не дефектом
   производителя.
2. **R4 детерминирован, но golden структурно дефицитен.** На HEAD реальная история даёт
   `171 real / 159 train / 12 golden`; два прогона совпали побайтно. `history_ceiling` в карточке
   нет, квота 150 не достигнута — статус ADR-080 «данные есть, метрика не измеряется» остаётся.
3. **R2 через ledger — не «мёртвый путь», а ложный зелёный.** На журнале `~/axiom` (669 строк,
   603 `ok`) сборщик дал `750` записей (`600 train / 150 golden`), exit 0. В golden 150 записей,
   но только **47 уникальных фраз** «Реплика архитектора: «…»»; **0 из 150** фраз встречаются в
   строке журнала, на которую ссылается `meta.source`; `expected.arguments` пуст у **750 из 750**.
   Слой `collect_role_datasets` собрал из этого снапшот `r2` и снапшот `r2,r9,r4`, и `--verify`
   сказал **OK** (1 715 train / 206 golden).
4. **Стык «добытчик → раскладка» отсутствует.** В `tools/collect_role_datasets.py` нет ни
   `mine_r2`, ни `--sessions`, ни `refusal`; `--roles r2` требует `--ledger`. Mined-пары
   `tools/mine_r2_pairs.py` в снапшот не попадают. Задача offer-19 на 17:41 не взята.
5. **Axiom-датасет арифметически честен, но его SFT-вход не карточкован.** Карточка
   `axiom-domain-ds-v1` сходится (104 438 записей, 114 225 419 approx-токенов, доли 0,5289/0,3923/
   0,0715/0,0073), но спека `DOMAIN-MIDTRAIN-POSTTRAIN` называет входом
   `episodes-v1-sft.jsonl` + `sft-core-v1.jsonl.zst` (2 383 эпизода → 2 000 записано), которых в
   шардах карточки нет, а карточка даёт 2 043 эпизода и 122 `verified-complete`. Это конфликт
   G4, а не подтверждённый SFT-набор.
6. **Базовый SFT-микс содержит нерешённые требования спеки.** `build_sft_mix.py` не считает
   `duplicates_share`/`effective_passes` (SFT-STAGE §8.4), `run_sft_smoke.py:116` по умолчанию
   читает сырой `sft_train_v12.jsonl`, хотя спека §2 прямо запрещает сырой v12 и голый
   `v12-normalized` как вход стадии; канонический `sft_mix_v1.jsonl` в коде репозитория не
   упоминается.
7. **R2 mined-корпус измеряет отказ, а не компиляцию.** По finding-7…16 `qwen-code` (код
   подтверждён чтением): 72,1 % пар — `null` из-за легальности по наблюдаемому ledger, а не по
   нормативному allowlist; в golden 75,8 % `null` при требовании H15 A5 «редкие реальные
   `null`». Ошибка вызова и следующая реакция на неё склеиваются в одну реплику, а сплит
   golden/train делится по `sha256(id)` и 12-граммам **assistant-ответа**, не реплики — одна
   реплика попадает в оба сплита. Это отдельный блокер качества данных, не только стыка.
8. **B1-метрика даёт PASS без аргументов.** `evaluate_r2` сравнивает только имя инструмента,
   считает accuracy по всем записям (включая ожидаемые `null` как попадание) и требует
   `total >= 150`, а не `positives >= 150`; контрпример `{"name":"read_file","arguments":{}}`
   против эталона с `{"path":"docs/spec.md"}` даёт `accuracy=1.0`, `schema_valid=1.0`,
   `passed=true` (unit-level вызов `evaluate_r2`, keyword_baseline). До исправления B1 R2
   нельзя принимать даже с реальным mined-корпусом.

## 1. Что проверялось и чем

| Артефакт | Проверка | Итог |
|---|---|---|
| R9 producer | 2 прогона seed 1337, `n=1000`; `sha256sum`; прогон `n=12000` | детерминизм подтверждён; счётчики см. §2.1 |
| R4 producer | 2 прогона `--synth-r4 0`; карточка; провенанс | детерминизм подтверждён; golden 12 |
| R2 producer (ledger) | прогон `--roles r2 --n-r2 150 --ledger ~/axiom/.arch-handoff/mode-ledger.jsonl` | exit 0, 150 golden из шаблонов |
| R2 golden | проверка «фраза из golden присутствует в строке `meta.source`» | **0/150** |
| R2 аргументы | `meta.expected.arguments` и `arguments_evidence` | пусто 750/750; `not_recorded` 745/750 |
| Слой раскладки | `collect_role_datasets --roles r9,r4`, `--roles r2`, `--roles r2,r9,r4`; `--verify` | все три снапшота `verify OK`, включая шаблонный R2 |
| Тесты слоя | те же 12 тестов через shim без pytest | 12/12 passed |
| Тесты добытчика | 12 тестов через shim без pytest | 11/12 passed; 1 упал на `$id` схемы |
| Схема записей | `jsonschema` после нормализации `$id` на URN | 1 921/1 921 записей валидны |
| Axiom DS | карточка md/json, арифметика, шарды; тесты через shim | 71 executed / 0 failed; 7 parametrized/fixture-dependent не исполнены shim |
| SFT-микс | код `build_sft_mix.py`, спека §8.4, `run_sft_smoke.py` default | нет дедупа и полей карточки; default — сырой v12 |
| Мини-блок env | sha256, счётчики, `case_id` | sha256 совпал; все 100 записей имеют один `case_id` |

## 2. Факты из прогонов

### 2.1 R9 — детерминизм и масштаб

```text
build_role_sft: r9=1000 r4=0 r2=0 train=956 golden=44 skipped_sources=81
sha256 train 30b09b0197101e126eb854f2c319664c2566c88a2ad99fdd82a4f254b7bd1c19
sha256 golden ee989d7ef07e76e513ac1ee7389b2bd6b01310cf5fe87a4e4c859756d6d6cfc9
повторный прогон: TRAIN_IDENTICAL / GOLDEN_IDENTICAL
```

`--n-r9 12000` на этом checkout: `11 672 train / 328 golden`, `hard_negative=3000`
(25,7 % от записей), `oracle complete/partial/blocked = 2920/3017/6063`. Оценка
`len(content)/4` по train — 6 415 064 токена. ADR-080 приводит для снапшота
`11 686 / 314` и 5 773 002 токена. Счётчики близки, но не совпадают; расхождение
токенов ≈11 %. Причина не доказана: другой состав `evidence/`, другой commit или
иная конвенция подсчёта. Без записи `builder argv` + sha256 манифеста состава
источника число не воспроизводится (AD-4); это независимо подтверждает finding-6
`claude-code` (348 файлов → golden 44; 586 файлов → golden 39).

### 2.2 R4 — реальная история и дефицит golden

```text
build_role_sft: r9=0 r4=171 r2=0 train=159 golden=12 skipped_sources=0
повторный прогон: R4_TRAIN_IDENTICAL / R4_GOLDEN_IDENTICAL
```

Карточка: `counts.r4 = {records:171, train:159, golden:12, real:171, synthetic:0}`,
правила `R-THRESHOLD 378 / маркер-заглушка 4 / R-ADR-SECTION 2 / R-HOMEPATH 11`;
`golden_demoted_for_ngrams=4`. Провенанс golden — `meta.source=git:<commit>:<file>`,
`finding_id` вида `F-5bfb82d7b749`. Поля `history_ceiling` в карточке нет, то есть
offer-20 не исполнен даже на уровне карточки. Снапшот ADR-080 (`170 real / 11 golden`)
отличается на один реальный hunk — это дельта одного коммита, а не расхождение метода;
но и он не запинен к HEAD.

### 2.3 R2 — ложный зелёный ledger-пути

Прогон на журнале основного репозитория (669 строк, 603 `ok`; файл обновлён 2026-11-26):

```text
build_role_sft: r9=0 r4=0 r2=750 train=600 golden=150 skipped_sources=0
collect_role_datasets: snapshot=…/r2-s1337 r2=600train/150golden mix=600 tokens_train=274834
collect_role_datasets --verify …/r2-s1337 → verify OK roles=1 train=600 golden=150
```

Семантическая проверка golden:

| Проверка | Число |
|---|---:|
| golden-записей | 150 |
| уникальных фраз «Реплика архитектора: «…»» | **47** |
| фраз, найденных в строке `meta.source` журнала | **0 / 150** |
| `expected.arguments` непустых | **0 / 750** |
| `meta.arguments_evidence=not_recorded` | 745 / 750 (empty_hash 5) |
| `meta.synthetic` у golden | отсутствует у 150 / 150 |

Строка журнала хранит только `args_hash`, текста реплики в ней нет; производитель
подставляет фразу из `R2_STEP_PHRASES` (tools/build_role_sft.py:212, 1927–1948) и
считает уникальность по `content_key = sha256(user + answer)` (tools/build_role_sft.py:1610),
а `user` содержит `mode-ledger.jsonl:<line>` — поэтому каждая строка журнала делает
запись «уникальной» независимо от повторяемости фразы. Это и есть механизм обхода
golden-квоты: 47 фраз дают 150 «уникальных» записей.

Тест `test_r2_golden_is_real_history_only` (tools/tests/test_build_role_sft.py:877)
проходит: он проверяет `verdict=ok`, `channel=native`, имя инструмента из строки
журнала и `expected.arguments == {}`, но **не** проверяет присутствие фразы в
источнике. То есть тест закрепляет дефект, а не ловит его.

Это уточняет finding-2 `claude-code`: на малом/старом журнале (113 строк, 94
уникальные реплики) сборка действительно отказывает; на текущем журнале (669 строк)
она **не отказывает**, а выдаёт шаблонный golden. «Ledger-путь мёртв» верно только
для отдельных состояний журнала; инвариант должен быть «R2 принимается только из
mined-сессий», а не «ledger сам откажет».

### 2.4 Слой раскладки — что именно проверяет `--verify`

| Снапшот | Роли | train / golden | tokens train | `--verify` |
|---|---|---:|---:|---|
| `r94-s1337` | r9, r4 | 1 115 / 56 | 649 003 | OK |
| `r2-s1337` | r2 (ledger) | 600 / 150 | 274 834 | OK |
| `r294-s1337` | r2, r9, r4 | 1 715 / 206 | 923 837 | OK |

`--verify` пересчитывает sha256, сплиты, id, `golden ∩ train`, схему, мета-пути,
секреты и бюджет. Он **не проверяет**:
- происхождение golden (для R2 — наличие дословной фразы в источнике);
- отсутствие шаблонного текста в golden;
- наличие mined-источника и `golden_refusal`-файла;
- отсутствие роли в манифесте (поля `missing_roles`/`role_absence` нет).

Поэтому снапшот с 47 шаблонными фразами получает `verify OK` и пригоден для
формальной приёмки. Это главный дефект принадлежности на HEAD.

### 2.5 Axiom-датасет — арифметика и SFT-вход

Карточка `docs/datasets/axiom-domain-ds-v1-card.json` (v1, 2026-09-28):

| Компонент | Записей | approx-токенов | Доля |
|---|---:|---:|---:|
| E | 2 043 | 60 409 494 | 0,5289 |
| K | 96 217 | 44 812 494 | 0,3923 |
| D | 5 658 | 8 169 289 | 0,0715 |
| S | 520 | 834 142 | 0,0073 |
| **Итого** | **104 438** | **114 225 419** | **1,0000** |

Сумма и доли сходятся, md/json совпадают, `status_reasons=[]`, allowlist 31 плагин,
`E.by_class = unverified 1 918 / verified-complete 122 / verified-failed 3`,
`SFT-ready = 122` (5,97 % E). Шарды в карточке — два: `cpt-kds-v0.1-00000.jsonl.zst`
(102 395 записей, sha256 `286f0a29…`) и `episodes-v1.jsonl` (2 043, sha256 `2bd5508c…`),
`match=true`. Файлы на диске в этой песочнице не смонтированы (`data/datasets/
axiom-domain-ds-v1` — висячий симлинк), поэтому sha256 с диска не пересчитан;
внутренняя согласованность карточки — да, содержимое — нет.

Конфликт с `docs/specs/DOMAIN-MIDTRAIN-POSTTRAIN.delta.md` (Proposed):

- §2, строка «Эпизоды E (SFT)»: «из 1 379 сессий → 2 383 эпизода → **2 000 записано**
  (verified)»; P1 называет входом `episodes-v1-sft.jsonl` (ядро) + `sft-core-v1.jsonl.zst`
  (доменный провайдер), а сырой `episodes-v1.jsonl` — не вход.
- Карточка: 2 043 эпизода, 122 `verified-complete`, 0 `partial`, 1 918 `unverified`; файлов
  `episodes-v1-sft.jsonl` и `sft-core-v1.jsonl.zst` в шардах карточки нет.
- В `.scratch/pipeline-v6/4-midtrain.md` это уже названо «gap G4», но канон не выбран.
  M3 спеки («дополнить карточку 2 000 эпизодов и sha256») не исполнен.

Следствие: «SFT-датасет Axiom» в виде `episodes-v1-sft.jsonl` не подтверждён ни
карточкой, ни хешами; набор E в карточке — это сырые эпизоды с 6 % SFT-готовности.

### 2.6 Базовый SFT-микс — требования спеки не закрыты

- `tools/build_sft_mix.py` — детерминированный сборщик `sft_mix_v1` (v12-normalized +
  env-блок, пропорция по токенам). В коде **нет** MinHash/дедупа и полей
  `duplicates_share`/`effective_passes`; `grep` по этим именам пуст. SFT-STAGE §8.4
  требует оба поля «в карточке в любом случае» и кап 4–5 эпох; без них риск
  4–7 фактических эпох (оценка `.scratch/pipeline-v6/5-sft.md:27`) не измерен.
- `tools/run_sft_smoke.py:116` (`DEFAULT_DATA`) — `data/datasets/sft_train_v12.jsonl`,
  то есть **сырой** v12. Спека §2: «Сырой `v12` и голый `v12-normalized` входом стадии
  не являются»; вход — `sft_mix_v1` (v12-normalized ~85 % + env-блок ~15 %). Кода,
  который бы подставлял `sft_mix_v1.jsonl` в стадию, в репозитории нет (файл есть
  только в inventory/`.scratch`). Запуск без явного `--data` нарушает спеку.
- Пропорция задана в трёх местах по-разному: ADR-062 — 90/10, SFT-STAGE §8.5 — 85/15
  (старт), фактический `sft_mix_v1` в inventory — 88/12 (25 953 записи, 46,78M токенов).
  Один пиннутый ratio и его карточка не зафиксированы.
- `sft_env_block_v1-mini.jsonl`: sha256 `585a940c…` совпадает с summary, 100 записей,
  410 assistant-сообщений, `verdict_passed=true` у 100; но у **всех 100** записей
  `case_id=real-l0-00` — уникального id записи нет, приёмка по `case_id` схлопнет
  набор в одну запись. Это независимо найдено `claude-code` (finding-5).
- Полный `sft_train_v12-normalized.jsonl` (44 949 записей, sha256 `fd7908bc…`) в этой
  песочнице не смонтирован; карточка `docs/datasets/sft-train-v12-normalized.ru.md`
  заявляет 0 % незакрытых think и 0,14 % tool_call-в-think после нормализации, но
  содержимое не перепроверено.

### 2.7 Схема, тесты, приватность

- Публичная схема `docs/specs/role-sft-v1.schema.json:3` имеет относительный
  `$id: "axiom/role-sft-v1"`. С дистрибутивным `jsonschema 4.10.3` вызов
  `jsonschema.validate(record, schema)` падает `RefResolutionError: unknown url type:
  'axiom/axiom/role-sft-v1'`; это тот же дефект, который независимо нашёл
  `claude-code` (finding-4). После нормализации `$id` на URN все 1 921 сгенерированная
  запись валидна; собственный валидатор производителя тоже даёт 0 ошибок. Проблема —
  в опубликованном контракте, а не в записях.
- Тесты через shim (pytest в песочнице отсутствует): `test_collect_role_datasets` 12/12,
  `test_axiom_ds` + `test_axiom_ds_card` 71 executed / 0 failed (7 тестов с parametrize/фикстурами shim не исполнил); `test_mine_r2_pairs` 11/12 (единственный
  fail — `$id`-схема выше), целевые R2-тесты `test_r2_golden_is_real_history_only` и
  `test_r2_synthetic_only_in_train` проходят (и это подтверждает их слепую зону).
- Секретов в сгенерированных R9/R4/R2 не найдено (сканы `_validate_bundle` = 0).
  В R4 train 33 абсолютных пути в `content` — это законный предмет находки
  `R-HOMEPATH`, но при выносе датасета за контур это утечка путей; в `meta` абсолютных
  путей 0.

### 2.8 R2 mined-корпус — качество данных (по finding-7…16 `qwen-code`, код подтверждён)

Живой прогон архитектора и записи `qwen-code` дают разные срезы одного источника
(26 671 против 26 565 пар — сессии append-only, источник меняется). Для приёмки важнее
не число, а состав:

| Проверка | Наблюдение `qwen-code` | Код |
|---|---|---|
| Доля `null` в парах | 19 165 / 26 565 = **72,1 %** | `classify_pairs` ставит `null`, если `best_mode_for_tool` не нашёл режим (`mine_r2_pairs.py:376-436`); `load_ledger_mode_tools` читает только `verdict=ok`; `modes_dir=None`, `tool_schemas=builtin` |
| Доля `null` в golden | 1 877 / 2 474 = **75,8 %** | H15 A5 требует «редкие реальные null»; здесь отказ — норма |
| Склейка реплик | вызов → `kind:tool` (ошибка) → следующий вызов получает **ту же** реплику | `iter_session_pairs` обновляет `last_replica` только на `kind:user` (`:184-265`), `kind:tool` не сбрасывает |
| Утечка train/golden | 20 записей с одной репликой → 9 train / 11 golden, `demoted=0` | `assign_mined_splits` строит n-граммы только из `_assistant_content` (`:536-562`), реплика не участвует |
| Секреты/пути | `write_file` с `token=` и `/home/...` в аргументах проходит `roles.validate_record` | `build_record` (`:465-527`) кладёт `arguments` и assistant-контент как есть; `_scan_secrets`/`_scan_abs_paths` в майнере отсутствуют |
| Домен | 2 491 сессия, 1 546 с парами, без фильтра проекта | `session_paths` (`:144-155`) берёт все `*.jsonl`; ledger — Axiom-специфичный |

Эти дефекты не отменяют finding-13 (стык отсутствует), но означают: даже после
реализации стыка mined-корпус нельзя принимать без фильтра легальности, группового
сплита, secret/PII-скана и отдельного null-контроля. Практика `practice-2` `qwen-code`
(контрпримеры always-null / пустые аргументы / частичное покрытие) принята ниже как P5.

## 3. Находки

### RECHECK-F1 — R2 golden из шаблонов проходит `--verify` (blocker)

**Суть.** На текущем `mode-ledger.jsonl` ledger-путь не отказывает: 150 golden
собраны из 47 шаблонных фраз, 0/150 присутствуют в источнике, аргументы пусты у 750/750.
`collect_role_datasets` принимает это как валидный R2 и выдаёт `verify OK`.
**Доказательства.** §2.3–2.4; `tools/build_role_sft.py:212,1610,1927-1948,2038-2135`;
`tools/collect_role_datasets.py:267-361,955,971-975`; прогоны выше.
**Границы.** `tools/**`, `docs/specs/**`; исправление — за кодовым харнессом, не в этой ячейке.

### RECHECK-F2 — стык добытчика R2 с раскладкой отсутствует (blocker)

**Суть.** В слое нет `mine_r2`/`--sessions`/`refusal`; mined-пары лежат отдельным
каталогом. Снапшот `roles-v1-s1337` — двухролевой (R9+R4, mix 26 345), R2 в нём нет;
манифест не содержит `missing_roles`, то есть отсутствие R2 не объявлено.
**Доказательства.** `grep` пуст; §2.4; ADR-080 Decision 4; offer-19 не взят на 17:41.
**Границы.** `tools/**`, `docs/specs/**`, ADR-080.

### RECHECK-F3 — числа источника не запинены; R9/ADR-080 не воспроизводятся точно (major)

**Суть.** R9 `golden` зависит от состава `evidence/` (44 при 348 файлах, 39 при 586),
R2 — от живого каталога сессий, R4 — от окна git-истории. ADR-080 приводит
`11 686/314`, 5 773 002 токена; прогон `n=12 000` даёт `11 672/328`, 6 415 064 токена.
Числа действительны только вместе с sha256 манифеста состава источника и argv
производителя; в карточке такого поля нет.
**Доказательства.** §2.1, §2.2; finding-6 `claude-code`; AD-4.
**Границы.** `tools/build_role_sft.py` (карточка), ADR-080.

### RECHECK-F4 — R4 golden 12 из 150; `history_ceiling` отсутствует (major)

**Суть.** Реальная история даёт 171 находку → 12 golden; синтетика в golden запрещена.
Роль пригодна для train, не для измерения. offer-20 не исполнен: поля
`history_ceiling` в карточке нет.
**Доказательства.** §2.2; `counts.r4`; ADR-080 Negative.
**Границы.** `tools/build_role_sft.py`, ADR-080.

### RECHECK-F5 — Axiom: SFT-вход не карточкован, счётчики конфликтуют (major)

**Суть.** Карточка E: 2 043 / 122 verified; спека: 2 383 → 2 000 записано и файлы
`episodes-v1-sft.jsonl` / `sft-core-v1.jsonl.zst`, которых нет в шардах карточки.
Канон не выбран (G4), hashes SFT-файлов не зафиксированы.
**Доказательства.** §2.5; `docs/specs/DOMAIN-MIDTRAIN-POSTTRAIN.delta.md:30,81,95`;
карточка `components/shard`.
**Границы.** `docs/specs/**`, `docs/datasets/**`; содержимое — на `~/gb10-shared` (вне песочницы).

### RECHECK-F6 — SFT-микс: нет дедупа и полей §8.4; default стадии — сырой v12 (major)

**Суть.** `build_sft_mix.py` не вычисляет `duplicates_share`/`effective_passes`;
`run_sft_smoke.py` по умолчанию читает сырой `sft_train_v12.jsonl`; канонический
`sft_mix_v1` в коде не подключён; ratio 90/10 vs 85/15 vs 88/12 не пиннут.
Следы стадии это подтверждают: `evidence/a4-run-wire/sft/stage-journal.json` —
`sft_train_v12` (sha `39f616f1…`, smoke, 200 шагов), `evidence/sft-smoke-20261022` —
`sft_train_v12-normalized` (sha `fd7908bc…`, smoke, 20 шагов); следа `sft_mix_v1` и
симлинка `data/datasets/sft_mix_v1.jsonl` нет. `build_sft_mix.py` также не вызывает
`check_eval_leak` и не сверяет sha входов с ожидаемым, поэтому подмена входа даст
валидную карточку (finding-15 `qwen-code`).
**Доказательства.** §2.6; `docs/specs/SFT-STAGE.delta.md:17-18,83-86`;
`tools/build_sft_mix.py:67` (grep `duplicates_share` пуст); `tools/run_sft_smoke.py:116`;
`evidence/a4-run-wire/sft/stage-journal.json`.
**Границы.** `tools/**`, `docs/specs/**`.

### RECHECK-F7 — относительный `$id` схемы ломает публичную валидацию (minor)

**Суть.** `jsonschema.validate` с `$id: axiom/role-sft-v1` падает `RefResolutionError`;
тест `test_all_records_valid_by_contract` не проходит без локального обхода.
**Доказательства.** §2.7; finding-4 `claude-code`.
**Границы.** `docs/specs/role-sft-v1.schema.json` (архитектор), тесты.

### RECHECK-F8 — 33 абсолютных пути в R4-content (minor, приватность/переносимость)

**Суть.** `R-HOMEPATH` — законный предмет находки, но абсолютные пути в `content`
означают, что датасет нельзя выносить за контур без нормализации; в `meta` их 0.
**Доказательства.** `_validate_bundle` R4: `absolute_paths_content=33`, `secrets=0`.
**Границы.** Карточка R4, AD-6.

### RECHECK-F9 — R2 mined: 72 % null, golden 76 % null (blocker)

**Суть.** Легальность вызова берётся из наблюдаемого `mode-ledger` (только `verdict=ok`),
а не из нормативного allowlist. Инструмент, не наблюдённый в режиме, получает `expected=null`;
так `bash`/`grep` становятся «реальными отказами», хотя контракт режима их не запрещал.
В живом прогоне 19 165/26 565 (72,1 %) пар — null; в golden 1 877/2 474 (75,8 %) null.
H15 A5 требует редкие реальные null; здесь отказ — доминирующий класс, и R2 учится
отказываться от shell, а не компилировать вызов.
**Доказательства.** finding-7 `qwen-code`; `tools/mine_r2_pairs.py:307-313,376-436`;
карточка майнера `modes_dir=None`, `tool_schemas=builtin`.
**Границы.** `tools/mine_r2_pairs.py`, `docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`.

### RECHECK-F10 — B1-метрика даёт PASS при пустых аргументах и перекосе классов (blocker)

**Суть.** `evaluate_r2` сравнивает только `parsed["name"]` с `expected_name`;
`tool_choice_accuracy` считается по всем записям, а ожидаемые `null` считаются попаданием;
`passed` требует `total >= 150`, а не `positives >= 150`. `load_golden` берёт первые `n`
записей без фильтра позитивов. Контрпример (мой прогон): 150 записей с эталоном
`{"name":"read_file","arguments":{"path":"docs/spec.md"}}` и ответом
`{"name":"read_file","arguments":{}}` → `accuracy=1.0`, `schema_valid=1.0`, `passed=true`
в режиме `keyword_baseline` (unit-level вызов `evaluate_r2`, не файл снапшота); 150 записей
с `expected=null` и ответом `null` → `passed=true`.
Тест `test_eval_roles.py:404-405` закрепляет `arguments={}` как эталон.
**Доказательства.** `tools/eval_roles.py:933-1048,266-294`; мой прогон §1; finding-8 `qwen-code`.
**Границы.** `tools/eval_roles.py`, `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §3.

### RECHECK-F11 — склейка реплик и утечка train/golden по реплике (major)

**Суть.** `iter_session_pairs` не сбрасывает `last_replica` на `kind:tool`, поэтому
после ошибки вызова следующий вызов получает ту же реплику; ошибка и реакция на неё
становятся двумя позитивами. `assign_mined_splits` делит по `sha256(seed|id)`, а 12-граммы
считает только по assistant-ответу — одна и та же реплика оказывается в train и golden
(контрпример `qwen-code`: 20 записей → 9 train / 11 golden, `demoted=0`). AD-12: golden
не проверяет обобщение по реплике.
**Доказательства.** `tools/mine_r2_pairs.py:184-265,536-562`; finding-9/10 `qwen-code`.
**Границы.** `tools/mine_r2_pairs.py`.

### RECHECK-F12 — mined-аргументы без secret/PII-скана, все сессии хоста с Axiom-ledger (major)

**Суть.** `build_record` кладёт `pair.arguments` и assistant-контент без скана; в майнере
нет `_scan_secrets`/`_scan_abs_paths` (есть только в коллекторе). `write_file` с токеном
и абсолютным путём проходит схему и попадает в `meta.expected`/assistant. `session_paths`
берёт все `*.jsonl` из `~/.arch-harness/sessions` без фильтра проекта, а ledger —
Axiom-специфичный: allowlist одного проекта применяется к вызовам других. AD-6/C-011.
**Доказательства.** `tools/mine_r2_pairs.py:144-155,465-527`; finding-11/12 `qwen-code`.
**Границы.** `tools/mine_r2_pairs.py`, `docs/adr/ADR-080`.

## 4. Сверка с находками других участников (mission `chat-0f5c4353`)

На 17:41 в Board есть записи `claude-code` (offer-23) `finding-2…6` и `practice-1`,
`qwen-code` (offer-24) `finding-7…16`, `question q-1`, `practice-2` и announce с
арифметической поправкой к finding-8. Ячейки `spine`, `kimi-code`, `qwen-code`,
`theseus`, `claude-code`, `openclaw` выпустили release с `final_status=failed` — это
статус прогона/гейта, а не отзыв их отчётов и находок; отчёты `claude-code` и
`qwen-code` содержательны и использованы ниже. Offer-19/20/21/22 на этот момент не
взяты. Сверка:

| Запись | Совпадает с моим замером | Уточнение |
|---|---|---|
| finding-2 (стык R2 отсутствует) | да, `grep mine_r2` пуст | finding-2 говорит «ledger-путь отказывает»; на текущем журнале он **не отказывает**, а даёт шаблонный golden — это усиливает вывод, а не отменяет его |
| finding-3 (fail-open `detect_repo_root` в `build_sft_mix.py`) | да, на HEAD `_fallback_repo_root` отсутствует; исправление в ветке offer-23 не в main | нужен merge и регрессия на `run_sft_smoke.py`, `run_a4_pipeline.py`, `a4_manifest.py` (там тот же git-only детектор) |
| finding-4 (`$id` схемы) | да, 1/12 miner-тестов падает на `jsonschema 4.10.3` | исправление теста в ветке offer-23 не меняет контракт; решение — абсолютный `$id`/URN |
| finding-5 (Axiom-карточка, case_id) | да, арифметика сходится; все 100 `case_id=real-l0-00` | добавляю конфликт G4: 2 043/122 vs 2 383/2 000 и отсутствие SFT-шардов |
| finding-6 (source pinning) | да, 348 vs 586 evidence → golden 44 vs 39 | добавляю расхождение токенов ADR-080 5,77M vs 6,42M на `n=12 000` |
| practice-1 (детерминизм + негативный тест + боевое дерево) | применим; я прогнал дважды R9/R4 и `test_verify_rejects_tampered_file` | adopt ниже |
| finding-7 (72 % null, golden 76 % null) | да, код `classify_pairs`/ledger подтверждает; выборочный срез 26 565 пар | отдельный блокер качества R2 — RECHECK-F9 |
| finding-8 (B1 PASS с пустыми аргументами) | да, контрпример воспроизведён: 150 записей → accuracy 1.0, passed=true | отдельный блокер метрики — RECHECK-F10 |
| finding-9/10 (склейка реплик, утечка train/golden) | да, `iter_session_pairs` и `assign_mined_splits` подтверждают | RECHECK-F11 |
| finding-11/12 (секреты/PII, все сессии хоста) | да, в майнере нет скана; `session_paths` без фильтра проекта | RECHECK-F12 |
| finding-13 (стык отсутствует) | да, совпадает с finding-2/RECHECK-F2 | — |
| finding-14/15 (raw v12, ratio/leak) | да, следы стадии подтверждают; `build_sft_mix` без leak/пина | RECHECK-F6, C3/C5 |
| finding-16 (R2 не запинен) | да, совпадает с RECHECK-F3 | — |
| practice-2 (контрпримеры always-null / пустые аргументы / часть позитивов) | применим | принят как P5 |

Процессное наблюдение: автозадачи `fix-2…16`, которые харнесс сгенерировал по этим
находкам, содержат непригодные команды приёмки — `cargo test` для Python-инструментов,
`spine control check --rule <правило>` при «правило не названо». Исполнять их как есть
нельзя; шаблон генерации фикс-задач нужно править отдельно (это не дефект датасета,
но он блокирует цикл исправления).

## 5. Конфликты с предыдущими решениями

- **C1. ADR-080, Context:** «ledger-путь `build_role_sft --roles r2` даёт 28 уникальных
  реплик → отказ». На HEAD с текущим `mode-ledger.jsonl` — exit 0, 750 записей,
  150 golden из 47 шаблонных фраз. Утверждение верно только для старого/малого журнала;
  как основание «путь мёртв» оно ненадёжно. Нужна правка контекста ADR-080 или
  явная фиксация журнала, на котором измерялось.
- **C2. ADR-080, Decision 2:** `roles-v1-s1337` — R9 11 686/314, 5 773 002 токена.
  Прогон `n=12 000` на HEAD — 11 672/328, 6 415 064 токена. Снапшот не запинен
  к argv/составу источника; числа не воспроизводятся точно. Это дефект провенанса,
  не обязательно дефект снапшота.
- **C3. SFT-STAGE §2** запрещает сырой v12 и голый v12-normalized как вход, а
  `run_sft_smoke.py:116` делает сырой v12 дефолтом. Нужен либо запрет запуска без
  явного `--data`/микса, либо смена дефолта на `sft_mix_v1`.
- **C4. DOMAIN-MIDTRAIN §2/P1** — 2 383/2 000 и SFT-файлы против карточки 2 043/122;
  канон не выбран, M3 не исполнен.
- **C5. Пропорция микса** — ADR-062 90/10, SFT-STAGE 85/15, фактический `sft_mix_v1`
  88/12; в коде default 0,9. Нужен один пиннутый ratio и карточка.

## 6. Вопросы (на Board)

- **Q1.** Должен ли `collect_role_datasets --roles r2` жёстко отказывать без
  `--sessions`/mined-источника, даже если ledger даёт 150 «валидных» golden? Рекомендация:
  да, отказ; иначе шаблонный снапшот неотличим от настоящего.
- **Q2.** Какой вход SFT-стадии канонический: `sft_mix_v1.jsonl` 85/15, 88/12 или 90/10?
  Должен ли `run_sft_smoke.py` требовать явный `--data` и карточку микса?
- **Q3.** Какой счётчик Axiom E канонический: 2 043/122 (карточка) или 2 383/2 000
  (спека)? Где sha256 `episodes-v1-sft.jsonl` и `sft-core-v1.jsonl.zst`?
- **Q4.** Можно ли смонтировать read-only `~/gb10-shared` и `~/.arch-harness/sessions`
  в аудиторские ячейки (или выдать пиннутые снапшоты), чтобы offer-19/22 были
  проверяемы, а не `evidence_partial`?
- **Q5.** Должен ли ADR-080 Context быть исправлен по C1, чтобы «ledger мёртв» не
  использовался как доказанное основание?
- **Q6.** B1-приёмка R2 — только на позитивах (`positives_n >= 150`, сверка аргументов,
  отдельный null-precision) или смешанная accuracy? Сейчас код даёт PASS при пустых
  аргументах и 15/36 позитивов; ответ определяет, можно ли вообще принимать R2.

## 7. Практики и adopt

- **P1. Семантический гейт после структурного `--verify`.** Для R2 недостаточно
  sha256/сплитов: каждая golden-фраза должна быть найдена в источнике `meta.source`.
  Контекст: RECHECK-F1; применено в этом аудите (0/150).
- **P2. Два прогона + негативный тест.** Детерминизм — двумя прогонами с одним seed;
  приёмка `verify` — порчей одного байта (тест `test_verify_rejects_tampered_file`).
  Контекст: `practice-1` `claude-code`, finding-3; применено: R9/R4 sha256 совпали,
  тест порчи зелёный.
- **P3. Пиннить состав источника, а не только счётчики.** Карточка должна нести
  sha256 манифеста состава `evidence/`/sessions и argv производителя. Контекст:
  RECHECK-F3, finding-6; подтверждено 348 vs 586 файлов.
- **P4. Арифметическая сверка карточек до доверия.** Сумма записей/токенов/долей и
  md/json должны сходиться; карточка Axiom сходится (104 438 / 114 225 419), но
  SFT-шарды в ней отсутствуют (RECHECK-F5).
- **P5. Контрпримеры до приёмки метрики.** Прогнать always-null, верное имя с пустыми
  аргументами и частичное покрытие позитивов; считать `positives_n`, `null_n`,
  argument-match и null-precision отдельно. Контекст: `practice-2` `qwen-code`,
  RECHECK-F10; применяется к B1 R2.
- **Adopt:** `practice-1` (`claude-code`) — применён в этом аудите в части
  детерминизма, негативного теста и проверки в боевом дереве; `P1` — применён при
  проверке 150 golden R2; `practice-2` (`qwen-code`) — контрпример пустых аргументов
  воспроизведён (accuracy 1.0, passed=true), принят как P5.

## 8. Доска роя

Прямая публикация MCP в этом адаптере недоступна (`.arch-handoff/AGENTS.md`: host-side
MCP не подтверждён). Структурированные записи лежат в
`reports/swarm/board-records-2026-11-26-recheck.jsonl`; архитектор публикует их
штатным маршрутом. Состав: 12 finding, 6 question, 5 conflict, 5 practice, 3 adopt.

## 9. Ограничения проверки

- В песочнице нет `pytest`; тесты гонялись shim-раннером (tmp_path-фикстуры), полный
  `pytest ... -q` не заявляется. `test_mine_r2_pairs` 11/12 (единственный fail — `$id`).
- `~/gb10-shared` и `~/.arch-harness/sessions` не смонтированы: живой снапшот
  `roles-v1-s1337`, `r2-mined-v1`, шарды Axiom и полный `sft_train_v12-normalized`
  не перепроверены; их числа — из карточек/ADR, статус `evidence_partial`.
- `spine`/`internal:audit-report` в песочнице недоступны; fitness-гейт репозитория
  этой ячейкой не исполнялся.
- Внешние хосты GB10 не опрашивались; отсутствие пути в песочнице не доказывает
  отсутствие файла на другом хосте.

```json
{"status": "partial", "assumptions": ["pytest отсутствует; тесты исполнены shim-раннером", "~/gb10-shared и ~/.arch-harness/sessions не смонтированы в песочницу", "числа ADR-080 по снапшоту и mined R2 приняты как внешние до проверки на хосте"], "open_questions": ["Q1: запрещать ли R2 через ledger без mined-источника", "Q2: канонический вход SFT — sft_mix_v1 85/15, 88/12 или 90/10", "Q3: канон Axiom E — 2043/122 или 2383/2000; где sha256 SFT-файлов", "Q4: read-only монтирование gb10-shared и sessions для аудита", "Q5: исправление Context ADR-080 про ledger-путь", "Q6: B1 R2 — только на позитивах с проверкой аргументов или смешанная accuracy"], "conflicts_with_prior_decisions": ["ADR-080 Context: ledger-путь не отказывает на текущем журнале, а даёт 47 шаблонных фраз и verify OK", "ADR-080 Decision 2: R9 11686/314/5.77M не воспроизводится точно (11672/328/6.42M)", "SFT-STAGE §2: run_sft_smoke default raw v12 противоречит запрету сырого v12", "DOMAIN-MIDTRAIN §2/P1: 2383/2000 и SFT-файлы против карточки 2043/122", "Пропорция микса: ADR-062 90/10, SFT-STAGE 85/15, факт 88/12", "ROLES-IN-ARCHSPINE §3: accuracy инструмента И аргументов; eval_roles сравнивает только имя", "H15 A5: редкие реальные null; mined golden 75.8% null", "ADR-080 AS-1: источник не запинен, повторный прогон на другом снимке даёт другие числа"]}
```
