# W2-12 · Эксперимент B: подготовка SFT R9 v3-oracle (набор на оракульных контрактах, смета, план)

- Линия: W2-12, 29.11.2026. Исполнитель: ячейка `cc-gpu` (профиль волны 2).
- Основание: ADR-082 (контракт выхода; пороги — Decision п. 6, в задании — «§7»), ADR-086 п. 6 (контрольная нога учится на механическом оракуле, а не на шаблонных целях), ADR-083 (`chat-v1`), ADR-080/081 (снапшот, holdout), AD-4/AD-8/AD-12/AD-13; постановка владельца 29.11 «A и B параллельно».
- Зона записи: `tools/**`, `evidence/budget/**`, `evidence/facts/**`, `docs/reviews/**`.
- **GPU не использовался (AD-7):** только файлы, stdlib-тесты и чтение репозитория. `~/gb10-shared` из песочницы не виден — реальная сборка набора и прогон подготовлены как команды для архитектора.
- **Статус: подготовка завершена; коммит не сделан** — в песочнице нет git-объектной базы (worktree скопирован без `.git`, `git status` даёт `не является репозиторием`). Список файлов и готовая команда коммита — §6, шаг 0.
- Машиный факт линии: `evidence/facts/w2-sft-v3-oracle-prep-2026-11-29.json`; записи для Board (доступа к MCP из песочницы нет): `docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.board.jsonl`.

## 1. Что именно меняется против v2d — только цель

| Аспект | v2d (инкумбент) | v3-oracle |
|---|---|---|
| Записи, `id`, порядок | train-compact-v1, 11 686 | те же записи, те же `id` (`id_policy: source id`) |
| `system` | `SYSTEM_R9` | байт-в-байт тот же |
| `user` (рендер `compact-v1`) | плоская таблица шагов, потолок 1200 симв. | байт-в-байт тот же (вход — неподвижная точка `role_render.render_compact`) |
| Раскладка `chat-v1` | применяется стадией SFT (`net.data.message_token_mask`) | та же функция на тех же `messages` — префикс совпадает по построению |
| Цель `assistant` | шаблонные фразы со ссылками `step:<id>` («учтён по журналу») | `{"status":<оракул>,"assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}` |
| Рецепт | 4000 шагов, seq 512, lr 2e-4 cosine warmup 3 %, seed 1337, qat on, save_every 200, база `axiom-40m/step-00001221` | тот же |

Контракт цели пишет **та же функция, что у контрольной ноги ADR-086** — `teacher_think.minimal_r9_contract` (её же зовёт `tools/build_role_think_sft.py`); сборщик держит ссылку на тот же объект функции и проверяет это при импорте. Оракул — канонический `build_role_sft.oracle_status`; журнал извлекает `teacher_think.journal_steps` (как у контрольной ноги). Ничего не скопировано: в модуле сборщика нет собственного словаря контракта (тест разбирает AST).

**Оракул считается по видимому журналу.** Вход уже прошёл рендер `compact-v1`; у части записей таблица обрезана («… (+N шагов не показано)»). Модель может вывести статус только из показанных строк, поэтому цель — статус по показанным строкам, а расхождения с исходной меткой считаются открыто (`label_flips_vs_source` в манифесте), а не прячутся.

## 2. Сделано (файлы)

| Файл | Что |
|---|---|
| `tools/build_r9_oracle_sft.py` | `build` → `train-oracle-v1.jsonl` + `train-oracle-v1.ids.txt` + `manifest.json`; `verify` (sha, ids-файл, «цель == контракт оракула по видимому журналу», неподвижная точка рендера, golden ∩ train); `audit` (только чтение: метка против оракула до/после рендера — потолок `status_match`) |
| `tools/write_sft_roles_journal.py` | журнал стадии `sft_roles` из нативного журнала SFT: копии полей из трёх источников, согласованность до записи, абсолютные пути — отказ; самопроверка `check_stage_journal.check_journal` |
| `tools/run_sft_r9_oracle.sh` | план прогона (AD-7 → лок → SFT → журнал `sft_roles` → приёмка A/B `--render facade` → сравнимость → сводка); `--dry-run` только печатает |
| `evidence/budget/axiom-sft-r9-v3-oracle.json` | смета до запуска (генератор `tools/check_budget_gate.py`), preflight PASS |
| `tools/tests/test_build_r9_oracle_sft.py` | 38 тестов сборщика |
| `tools/tests/test_write_sft_roles_journal.py` | 15 тестов выводилки журнала (включая настоящий журнал v2e) |
| `tools/tests/test_run_sft_r9_oracle_plan.py` | 7 тестов плана (ловушки на PATH: dry-run ничего не запускает; занятые лок/карта — отказ до запуска; неизмеренный golden в манифесте — отказ до захвата карты) |
| `evidence/facts/w2-sft-v3-oracle-prep-2026-11-29.json` | числа этой линии + sha256 файлов |
| `docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.board.jsonl` | находки/вопрос/объявление для публикации архитектором |

Тесты написаны в стиле `unittest.TestCase`: идут и под pytest кейса, и под `python -m unittest` в окружении без pytest (в песочнице pytest и jax отсутствуют).

### 2.1. Смета (`evidence/budget/axiom-sft-r9-v3-oracle.json`, схема `budget-estimate/v1`)

| Поле | Значение | Источник числа |
|---|---|---|
| `run_ref` / `gpu_type` | `axiom-sft-r9-v3-oracle` / `GB10` | задание |
| `gpu_hours_estimate` (лимит стопа) | **2,6 GPU-ч** на прогон целиком (SFT + приёмка A/B) | задание («≤ 2,6») |
| ожидание | ≈ 1,7 GPU-ч | арифметика ниже |
| SFT | 4000 × 0,84 с = 0,93 GPU-ч + токенизация/компиляция/чекпойнты → 1,13 GPU-ч | v2d: 0,84 с/шаг при seq 512 (`evidence/facts/gpu-runs-2026-11-28.json`, reported); v2e: 1,62 с/шаг при seq 1024 → 0,81 с линейно (журнал v2e, измерено) |
| приёмка A/B | 2 × (загрузка ≈ 3 мин + 7–15 мин) → 0,5 GPU-ч с резервом ×2 | смета `axiom-eval-v2d-compact-r150.json` |
| `usd_estimate` / `limit_usd` | 0 / 0 | аренда запрещена (ADR-072) |
| `stop_rule` | фиксированные 4000 шагов (seq 512); чекпоинт каждые 200 (keep_last=3); превышение 2,6 GPU-ч суммарно — стоп после ближайшего чекпойнта; пороги не меняются | задание |

Файл создан генератором смет (`generated_by: tools/check_budget_gate.py`), `created_at` 2026-11-29T15:22:10Z — до всякого запуска. В плане таймаут SFT 6000 с + худший случай приёмки 2880 с = 8880 с < 9360 с (2,6 GPU-ч); `budget_preflight` отказывает, если таймаут SFT не оставляет резерва.

## 3. Числа из прогонов (CPU, песочница)

### 3.1. Тесты

```
python3 -m unittest tools.tests.test_build_r9_oracle_sft \
    tools.tests.test_write_sft_roles_journal tools.tests.test_run_sft_r9_oracle_plan
# Ran 60 tests in 13.224s — OK (skipped=1)
```

Пропущен один тест — токен-уровень префикса на настоящей `net.data.message_token_mask` + `pack_sequence_masked` (нужен jax); **его обязан исполнить архитектор в venv кейса**: `~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests/test_build_r9_oracle_sft.py -q`. Байтовый уровень идентичности префикса (system/user, порядок ключей ассистента) проверен здесь.
### 3.2. Реалистичный сквозной прогон (фикстуры настоящим генератором)

`build_role_sft.py` на `evidence/` репозитория (456 JSON) → 3 000 записей R9: train-compact 2 905, golden 95 → `build_r9_oracle_sft.py build` → `verify PASS (25/25)`. Это **не** канонический снапшот (тот собран из большего дерева и лежит на стенде), но тот же код-путь, что дал данные v2d:

| Показатель | Значение | Сверка с известным |
|---|---|---|
| обрезано рендером | 158 из 2 905 (5,44 %) | v1: 510 из 11 686 (4,36 %), F-DA-11 |
| переворотов метки относительно источника | 60: `blocked→complete` 43, `partial→complete` 17 | v1: 144 — все в обрезанных |
| из них в необрезанных | **0** | совпадает с F-DA-11 |
| групп одинакового входа (system+user) | 123 (309 лишних записей) | v1: 1 797 дублей по входу |
| из них — с разными исходными метками | 7 групп / 14 записей | v1: 22 группы / 49 записей |
| цель помещается в окно (прокси `len/4`, seq 512) | исходная 2 881/2 905 (24 обрезаны); оракульная 2 905/2 905 | см. конфлаунд §5.3 |
| golden: недостижимых при рендере (из 95) | 1 (`blocked→complete`), потолок 0,989 | см. §5.4 |
| время | сборка набора 1,65 с на 2 905 записей | ~7 с на 11 686 |

### 3.3. План и журнал

- `tools/run_sft_r9_oracle.sh --dry-run`: код 0, 55 строк команд, 0 строк в stderr, ни одной запущенной команды и ни одного созданного файла (тест с ловушками на PATH: `nvidia-smi`, `flock`, `curl`, `ln`, `setsid`, `timeout`, python). `--only accept` не печатает SFT, `--only sft` — приёмку.
- Живой режим на заглушках (без GPU): занятый лок → код 3 до всякого запуска; занятая карта → код 4; набор с неизмеренным golden (манифест `not_checked`) → код 5 до захвата карты (иначе выводилка журнала отказала бы после SFT); свободный лок → SFT запускается ровно с аргументами рецепта v2d (`--seq-len 512 --steps 4000 --lr 2e-4 --warmup-ratio 0.03 --seed 1337 --save-every 200 --qat-weights`, база `step-00001221`, пины `XLA_FLAGS=--xla_gpu_deterministic_ops`).
- `write_sft_roles_journal.py` на настоящем журнале v2e (`evidence/runs/axiom-sft-r9-v2e/stage-journal.json`): производный `sft_roles`-журнал — **PASS** у `tools/check_stage_journal.py` (в процессе и независимым CLI) с двумя честными предупреждениями (`scale: smoke` — раннер пишет это всегда; `determinism_pinned: false` — у v2e так и было). Сам нативный журнал v2e, как и нашёл W2-10, не проходит (`≥ 10` находок).
- Смета: `check_budget_gate.py --preflight axiom-sft-r9-v3-oracle` → PASS; `--verify --run-ref axiom-sft-r9-v3-oracle` → PASS.

## 4. Отклонения от задания и расхождения с кодом — решения архитектора

1. **Имя файла сметы.** В задании — `evidence/budget/axiom-sft-r9-v3-oracle-2026-11-29.json` при `run_ref: axiom-sft-r9-v3-oracle`. Гейт C-041 ищет файл `evidence/budget/<run-ref>.json` и требует равенства поля `run_ref` имени файла (`tools/check_budget_gate.py`: `verify_run` → `validate_estimate`); с датой в имени смета не открывает прогон ни по одному ключу — проверено: `--preflight axiom-sft-r9-v3-oracle-2026-11-29` → «смета отсутствует: запуск блокирован». Сделан канонический `evidence/budget/axiom-sft-r9-v3-oracle.json` (`run_ref` ровно как в задании, preflight PASS). Если нужна дата в имени — её получит и `run_ref` (одна правка + `git mv`), но тогда `run_ref` сметы разойдётся с именами журнала и чекпойнта.
2. **`--role-verify` не существует.** Полный набор флагов фасада (`env/pocket_server.py`, `build_parser`): `--config-path --ckpt --tokenizer-dir --host --port --prompt-format --role-render --seed --max-len --stub --decode-guard --no-repeat-ngram --role-max-tokens --schema --return-ids --guard-temperature --think-budget`. Флаг встречается только в тексте задания; с ним фасад не стартует. В плане его нет. Смысл «меряем модель» передан существующими флагами: `--role-render compact-v1` (рендер как в обучении v2d), `--decode-guard r9` (та же грамматика, что в приёмке v2d), `--think-budget 0` (блок мысли запрещён), `--guard-temperature zero` (принудительный T=0).
3. **Коммит** — не сделан: в песочнице нет git (см. §6, шаг 0).
4. **seq 512 — как у v2d, не как в журнале v2e.** Журнал v2e указан в задании как источник «steps/LR/seq», но v2e шёл с `seq_len 1024` (`pool.seq_len`); 512 — из сметы v2d и `evidence/facts/gpu-runs-2026-11-28.json`. Из журнала v2e взяты steps 4000, lr 2e-4, warmup 0.03, save_every 200, база и её `tree_hash`; LR v2d — величина reported (журнала v2d в репозитории нет); план сверяет рецепт с журналом v2d, если задан `--v2d-journal` (расхождение — отказ).
5. **Журнал `sft_roles`.** Раннер пишет `stage: "sft"` и ищет смету по зашитому `sft-smoke-<дата>.json`; сам он имя `sft_roles` не знает, производителя журнала в репозитории нет (W2-10 сделала только проверщик). Добавлен `tools/write_sft_roles_journal.py`: нативный журнал не переписывается, производный файл `sft_roles-journal.json` проходит контракт `SFT-ROLES-STAGE.delta.md` §3.
6. **«Пороги ADR-082 §7»** — в тексте ADR-082 пороги роли находятся в Decision, п. 6 (status_match = 1,0, false_complete = 0, invented_step_refs = 0, json_valid/schema_valid ≥ 0,95); они же в `tools/eval_roles.py`. Не менялись.

## 5. Предрегистрация: что считается и как читается

Пороги роли не меняются; исход — честный PASS/FAIL из `eval_roles.py`. Ниже — прочтение эксперимента, зафиксированное до запуска (константы напечатаны в `--dry-run`).

### 5.1. Что измеряется

Две ноги в одной сессии и раскладке: **A — v2d** (`~/gb10-shared/checkpoints/sft-checkpoints`, tree `834fe52e`, шаг 4000), **B — v3-oracle**. Обе: фасад `--role-render compact-v1`, `eval_roles.py --render facade --n 150 --min-n 150 --decode-guard r9`, T=0, seed 1337, golden `roles-v1-s1337/r9/golden.jsonl` (sha `abc3675d…`), первые 150 — ровно как в приёмке v2d. Записанные числа v2d (0,973 / 0,947 / 4 / 174) приводятся в сводке справочно: они сняты клиентским рендером на другой ревизии фасада и для сравнения непригодны (AD-11, находка архитектора от 29.11). Сравнимость ног проверяет `tools/check_eval_comparability.py --mode ab`.

### 5.2. Правила прочтения (предрегистрированы)

| Величина | Правило | Прочтение |
|---|---|---|
| `invented_step_refs`, `false_complete` | ссылок на ответ ≤ 0,1 (≤ 15 при n=150) и `false_complete` = 0 | **цели**: дефект снимается заменой цели |
| то же | иначе, и значения не лучше v2d той же сессии | **не цели**: ссылки наследуются не из шаблона — искать в базе/декоде |
| `status_match` | = 1,0 | порог достигнут |
| `status_match` | ниже 0,947 − 0,036 | **регрессия**: оракульные цели ухудшили статус — разбирать до выводов |
| `status_match` | ≈ потолок golden (см. 5.4), а потолок < 1 | остаток — **недостижимые записи golden**, не предел базы |
| `status_match` | в пределах 0,947 ± 0,036 (2 SE доли 0,95 при n=150) и потолок ≈ 1 | **предел базы подтверждён** (решение о носителе — ADR-082 Expiry) |
| `status_match` | выше 0,947 + 0,036, но ниже 1 | улучшение без достижения порога — интерпретация с 5.3 |

«invented ≈ 0» и «≈ 0,95» в постановке не операционализированы; границы 0,1 ссылки на ответ и ±0,036 — мои. **Архитектор вправе заменить их до запуска** (константы в начале `tools/run_sft_r9_oracle.sh`), после — нельзя.

### 5.3. Конфлаунд: длина цели при seq 512

У v2d при seq 512 часть целей не помещалась в окно (по отчётам 28–29.11 — 1 272 записи без цели в окне). Оракульная цель короче шаблонной в 3–4 раза (25 против ~90 токенов в прокси), поэтому в окно помещается больше целей — вместе с содержанием цели меняется и доля записей с видимой целью. Если `invented`/`false_complete` упадут, это может быть следствием не только снятия шаблонных фраз. Манифест набора несёт `window.source_target` и `window.oracle_target` (доли `fits/target_cut/no_target` при seq 512, с токенизатором — в токенах); сводка переносит их в `confound_target_length`. Разделить вклады одного прогона нельзя — это объявлено до запуска.

### 5.4. Потолок golden: записи, на которых статус не выводим из входа

Если golden-запись обрезана рендером так, что решающий шаг скрыт, модель, идеально выучившая правило по видимому журналу, ответит не меткой. Число таких записей среди первых 150 — верхняя граница `status_match`; при ненулевом значении порог 1,0 на этом golden недостижим независимо от модели. На репозиторной фикстуре (95 golden) такая запись есть (1); для канонического golden это измеряет шаг 3 плана команд (`audit --first 150`) — до прочтения результата.

### 5.5. Ожидаемые исходы

| Исход | Признаки | Что читать |
|---|---|---|
| E1 — цели | ссылки ≈ 0, `false_complete` = 0, статус не ниже v2d | дефект цели; дальше — качество статуса |
| E2 — предел базы | ссылки ≈ 0, статус ≈ 0,95 при потолке golden ≈ 1 | носитель: решение по ADR-082 Expiry |
| E3 — потолок golden | статус ≈ потолку < 1 | чинить данные/рендер оценки (политика обрезки golden), не модель |
| E4 — не цели | ссылки и `false_complete` не лучше v2d той же сессии | шаблон фраз не причина; база/декод |
| E5 — регрессия | статус ниже v2d более чем на 0,036 | оракульная цель ухудшила обучение; стоп, разбор |

## 6. Команды для архитектора по шагам

### Шаг 0 — коммит (в песочнице нет git)

```bash
cd <worktree ячейки>   # или ~/axiom после переноса файлов
git add tools/build_r9_oracle_sft.py tools/write_sft_roles_journal.py tools/run_sft_r9_oracle.sh \
        tools/tests/test_build_r9_oracle_sft.py tools/tests/test_write_sft_roles_journal.py \
        tools/tests/test_run_sft_r9_oracle_plan.py \
        evidence/budget/axiom-sft-r9-v3-oracle.json \
        evidence/facts/w2-sft-v3-oracle-prep-2026-11-29.json \
        docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.ru.md \
        docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.board.jsonl
git commit -m "W2-12: SFT R9 v3-oracle — набор на оракульных контрактах, смета, план, отчёт" \
           -m "Эксперимент B (ADR-086 п. 6, ADR-082). Против v2d меняется только цель. offer: <id линии W2-12>. GPU не использовался."
```

sha256 всех файлов — в `evidence/facts/w2-sft-v3-oracle-prep-2026-11-29.json` (`files`); перед коммитом сверьте: `sha256sum tools/build_r9_oracle_sft.py tools/run_sft_r9_oracle.sh tools/write_sft_roles_journal.py`.

### Шаг 1 — тесты в venv кейса (включая токен-уровень префикса, нужен jax)

```bash
cd ~/axiom
~/venv-axiom-0112cpu-py312/bin/python -m pytest \
  tools/tests/test_build_r9_oracle_sft.py tools/tests/test_write_sft_roles_journal.py \
  tools/tests/test_run_sft_r9_oracle_plan.py -q          # ожидание: 60 passed (пропусков нет)
bash tools/run_sft_r9_oracle.sh --dry-run > /tmp/w2-12-dry-run.txt && echo "dry-run rc=0, ничего не запущено"
```

### Шаг 2 — собрать набор (CPU, ~10 с)

```bash
cd ~/axiom
~/venv-axiom-0112cpu-py312/bin/python tools/build_r9_oracle_sft.py build \
  --input ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/train-compact-v1.jsonl \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \
  --tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model \
  --out-dir ~/gb10-shared/datasets/roles/roles-r9-oracle-s1337/r9
```

Для контроля «меняется только цель» берётся **v1** (11 686 — множество записей v2d). `train-compact-v2.jsonl` можно добавить вторым `--input`: его записи являются подмножеством v1, дубли по `id` посчитаются и уйдут; подавать v2 вместо v1 — уже другой эксперимент (другое множество записей, как у v2e).

### Шаг 3 — проверить набор и золотой потолок (CPU, AD-12)

```bash
~/venv-axiom-0112cpu-py312/bin/python tools/build_r9_oracle_sft.py verify \
  ~/gb10-shared/datasets/roles/roles-r9-oracle-s1337/r9 \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl        # -> verify: PASS
python3 - <<'PY'
import json, os
g = {json.loads(l)["id"] for l in open(os.path.expanduser(
    "~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl")) if l.strip()}
t = set(open(os.path.expanduser(
    "~/gb10-shared/datasets/roles/roles-r9-oracle-s1337/r9/train-oracle-v1.ids.txt")).read().split())
print("golden", len(g), "train", len(t), "пересечение", len(g & t))   # пересечение обязано быть 0
PY
~/venv-axiom-0112cpu-py312/bin/python tools/build_r9_oracle_sft.py audit \
  --input ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl --first 150
```

Что смотреть в манифесте до запуска: `n` (11 686, если не было записей без видимого журнала), `status_distribution`, `label_flips_vs_source` (у v1 ожидается порядка 144, все — `in_truncated`; `in_untruncated` обязан быть 0), `truncated_records` (порядка 510), `input_groups.conflicting_label_groups` (порядка 22), `window.*` — доли целей, помещающихся в seq 512. Вывод `audit` фиксирует потолок `status_match` для правила 5.2.

### Шаг 4 — смета и план

```bash
~/venv-axiom-0112cpu-py312/bin/python tools/check_budget_gate.py --preflight axiom-sft-r9-v3-oracle   # PASS
tools/run_sft_r9_oracle.sh --dry-run \
  [--v2d-journal ~/gb10-shared/runs/<каталог прогона v2d>/stage-journal.json]
```

### Шаг 5 — прогон (GB10, архитектор; ~1,7 GPU-ч ожидание, стоп на 2,6)

```bash
tools/run_sft_r9_oracle.sh \
  [--v2d-journal ~/gb10-shared/runs/<каталог прогона v2d>/stage-journal.json]
# порядок внутри: nvidia-smi util < 10 % и нет процессов SFT/RL/фасада ->
# flock ~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock (занят — код 3) ->
# SFT (pid: evidence/runs/axiom-sft-r9-v3-oracle/sft.pid, таймаут 6000 с) ->
# журнал sft_roles -> фасад A (v2d) -> фасад B (v3-oracle) -> сводка.
# остановка SFT: kill -TERM -- -$(cat evidence/runs/axiom-sft-r9-v3-oracle/sft.pid)
# только приёмка (если SFT уже исполнен): tools/run_sft_r9_oracle.sh --only accept
```

Коды возврата: 0 — исполнено и измерено (вердикт роли — в артефактах); 3 — лок занят; 4 — карта занята; 5 — вход/набор/рецепт; 6 — SFT или журнал; 7 — смета; 8 — приёмка/сравнимость; 9 — таймаут SFT.

### Шаг 6 — читать результат

- `evidence/runs/eval-sft-r9-v3-oracle/ab-run-summary.json` — обе ноги, пины значениями, `experiment_reading` (5.2), `confound_target_length` (5.3), `golden_floor` (5.4), бюджет факт/смета.
- `evidence/runs/eval-sft-r9-v3-oracle/comparability.json` — сравнимы ли ноги (иначе сравнение недопустимо).
- `evidence/runs/axiom-sft-r9-v3-oracle/sft_roles-journal.json` — журнал стадии по `SFT-ROLES-STAGE.delta.md` §3 (нативный `stage-journal.json` рядом, не изменён).
- Гигиена после: `~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests -q`; `spine control check . --changed-since <HEAD волны> --constraints CONSTRAINTS.yaml`.

## 7. Что не сработало / ограничения

- **Коммит не сделан** (нет git в песочнице); файлы переданы списком с sha256.
- **Токен-уровень идентичности префикса здесь не исполнен** (нет jax): тест есть, пропущен; байтовый уровень и проекция `chat-v1` проверены.
- **Канонические данные не видны** (`~/gb10-shared` вне песочницы): сборка на 11 686 записей, реальное распределение статусов, перевороты и потолок канонического golden — шаги 2–3 для архитектора. Числа §3.2 — репозиторная фикстура тем же код-путём, не снапшот.
- **LR v2d — reported** (журнала v2d в репозитории нет); при наличии журнала план сверяет рецепт сам (`--v2d-journal`).
- **Нога A требует чекпойнт v2d на месте** (`~/gb10-shared/checkpoints/sft-checkpoints`, tree `834fe52e`, `manifest.json`); если его нет — план откажет на шаге 0, сравнение с записанными числами v2d некорректно по AD-11.
- **«≈ 0» и «≈ 0,95»** — мои границы (5.2); заменяются до запуска.
- pytest-файлы соседних линий здесь не запускались (нет pytest); существующие модули не правились.

## 8. Изменённые файлы

Новые: `tools/build_r9_oracle_sft.py`, `tools/write_sft_roles_journal.py`, `tools/run_sft_r9_oracle.sh`, `tools/tests/test_build_r9_oracle_sft.py`, `tools/tests/test_write_sft_roles_journal.py`, `tools/tests/test_run_sft_r9_oracle_plan.py`, `evidence/budget/axiom-sft-r9-v3-oracle.json`, `evidence/facts/w2-sft-v3-oracle-prep-2026-11-29.json`, `docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.ru.md`, `docs/reviews/W2-SFT-V3-ORACLE-PREP-2026-11-29.board.jsonl`. Существующие файлы не правились.

## 9. Следующий шаг (не в этой линии)

- Архитектор: коммит (§6, шаг 0), тесты с jax, шаги 2–5; заменить границы прочтения (5.2), если нужно, до запуска.
- Решение по имени сметы (4.1) и по несуществующему `--role-verify` (4.2) — за архитектором; при появлении флага проверки в фасаде план дополняется одним аргументом в `facade_command`.
- Производителя журнала `sft_roles` стоит забрать в раннер (`run_sft_smoke.py` писать `stage: sft_roles` и брать смету по имени прогона) — тогда выводилка станет не нужна; сейчас это finding, не правка раннера.
- После прогона: манифест A4 `stage_set v2` получит след `sft_roles` (`evidence/a4-run-wire/sft_roles/stage-journal.json` — отдельный шаг, здесь не делался).
