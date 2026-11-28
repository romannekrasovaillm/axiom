# SPINE-AUDIT-2026-11-28: инварианты AD-4, AD-7, AD-8, AD-10, AD-12, AD-13 по факту

- Дата проверки: 2026-11-28, 22:15–22:40 MSK
- Роль: страж инвариантов (spine), offer-50; код не правился, ADR не писался
- Предмет: снимок worktree `swarm-sp-spine-1-18ec4b6375841933-4053405-0`
- HEAD по `.arch-handoff/.auto-head`: `9b754d9c9c783888588edd6baf2a7bded6588ec3`
- Вердикт: **инварианты AD-4, AD-7, AD-8, AD-12, AD-13 нарушены; AD-10 — покрытие неполное**
- Отчёт-спутник с машинными записями: `docs/reviews/SPINE-AUDIT-2026-11-28.board.jsonl`

## 0. Что проверялось и чем ограничена проверка

Проверка шла по артефактам и коду, а не по пересказу: у каждого утверждения ниже есть
`файл:строка` либо команда с выводом. Живой стенд GB10 в этой среде недоступен, поэтому
часть фактов имеет статус «подтверждено донесением/косвенными артефактами», а не
«снято с nvidia-smi». Это указано в каждом таком пункте.

Ограничения среды (важны для приёмки отчёта):

1. `git`-каталог отсутствует: `.git` ссылается на `~/axiom/.git/worktrees/...`,
   которого нет. `git status` завершается `fatal: не является репозиторием git`.
   Следствие: коммит, `git reflog`-аудит AD-13 и diff-проверки в этой среде невозможны.
   Команда приёмки из TASK.md (`spine control check ...`) тоже не исполнима:
   `spine: команда не найдена` (exit 127).
2. Файл миссии `.arch/swarm/MISSION-2026-11-28.md` отсутствует. Отдельного файла миссии нет; переданный текст совпадает с `.arch-handoff/TASK.md`
   по пунктам 1–6, аудит вёл по TASK.md.
3. `~/gb10-shared` не смонтирован, `nvidia-smi` отсутствует. Датасеты `roles-v1-s1337`,
   журналы прогонов и реестр локов `~/gb10-shared/.locks` в среде не читаются.
4. `pytest` не установлен (`No module named pytest`), поэтому pytest-сьюты стражей не
   исполнялись. Вместо них прогнаны собственные `--selftest` стражей и прямые негативные
   вызовы (раздел 7).
5. Запись разрешена только в `docs/reviews/**` и `evidence/facts/**` (ADR-176); корень
   рабочего дерева смонтирован read-only. Отчёт и board-экспорт лежат в `docs/reviews/`.

## 1. Сводка

| Инвариант | Вердикт | Нарушения |
|---|---|---|
| AD-4 (пиннинг снапшотов/данных/базы) | **FAIL** | Н-1, Н-2, Н-3 |
| AD-7 (одна GPU-нагрузка за раз) | **FAIL** | Н-4, Н-5 |
| AD-8 (смета до запуска) | **FAIL** | Н-6, Н-7 |
| AD-12 (eval чист до вердикта) | **FAIL** | Н-8, Н-9 |
| AD-13 (эксклюзивный захват чекаута) | **FAIL** | Н-10, Н-11 |
| AD-10 (стражи предметны) | **FAIL по покрытию** | Н-12 |

Ни один из шести пунктов миссии не даёт «нарушений нет». Ниже — доказательства и границы
каждого вывода.

## 2. AD-4 — пиннинг снапшотов, данных и базы

Правило: `ARCHITECTURE-SPINE.md:41` — каждый прогон ссылается на хеш/дату весов, хеш
датасета, версию среды и версию архитектурной базы; прогон без пиннинга не считается
доказательством; пути манифеста — относительные от корня репозитория, абсолютные запрещены.

### Н-1. Артефакты ролевой приёмки не пиннят чекпойнт, токенизатор и датасет

Свидетельство:

- `evidence/runs/eval-r9-v2/acceptance-50.json:1-57` — в отчёте есть `schema`,
  `generated_at`, `model: "axiom-arch-slice"`, `seed: 1337`, `n`, `measuring`; полей
  `checkpoint`, `tree_hash`, `tokenizer`, `dataset`, `prompt_version` нет.
- То же в `acceptance-50-guard.json:1-57` и `acceptance-20-guard5.json:1-57`.
- `tools/eval_roles.py:1507-1532` — фактический состав отчёта: `schema`, `prompt_version`,
  `render`, `render_max_chars`, `generated_at`, `model`, `seed`, `n`, `measuring`, `roles`,
  `latency`, `thresholds`, `verdict`. Ни чекпойнта, ни `tree_hash`, ни хеша токенизатора,
  ни хеша датасета, ни `leak_check` в отчёт не пишется.
- `docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md` и `evidence/facts/r9-v2b-eval-2026-11-28.json:5-16`
  называют чекпойнт и хеши в тексте, но это не поля артефакта приёмки: читатель отчёта
  `acceptance-*.json` не может отличить прогон одного чекпойнта от другого.
- `.arch-handoff/TASK.md:31` утверждает: «отчёт eval_roles несёт checkpoint.tree_hash и
  prompt_version=chat-v1». В перечисленных артефактах ни того, ни другого нет; утверждение
  не подтверждается файлами.

Дополнительно: правило C-072 требует пин чекпойнта значением
(`CONSTRAINTS.yaml:952-960`), но его glob — `evidence/**/eval-roles-*.json`
(`CONSTRAINTS.yaml:955`). Новые артефакты называются `acceptance-*.json` и под glob не
попадают. Прямая проверка регуляркой C-072 по трём acceptance-файлам даёт `FAIL 3/3`
(команда в разделе 7). То есть дыра не только в инструменте, но и в области действия
документарного стража.

Вердикт: **нарушение AD-4**. Числа приёмки R9 (`json_valid 0,0`, `status_match 0,0`)
остаются справочными до появления полного пина в самом артефакте.

### Н-2. Пины в фактах усечены; у v2d датасет без sha256

Свидетельство:

- `evidence/facts/r9-v2b-eval-2026-11-28.json:7-14`:
  `"checkpoint_tree_hash": "8331840f***"`, `"base": "... tree_hash feda38cc***"`,
  `"config": "... sha256 e520b4f9***"`, `"tokenizer": "... sha256 03277bf1***"`,
  `"train": "... sha256 878fb2fd***"`, `"golden": "... sha256 abc3675d***"`.
- `evidence/facts/r9-v2c-eval-2026-11-28.json:6-10`: чекпойнт задан путём
  `.../sft-checkpoints-v2c-archive/sft_step_4000`, но `tree_hash` самого чекпойнта нет;
  база — `feda38cc***`, токенизатор — `03277bf1***`, датасет — без sha256.
- `evidence/facts/sft-r9-result-2026-11-28.json:6-17`: чекпойнт задан путём
  `.../sft-checkpoints/sft_step_1408`, `tree_hash` нет; `base` — путь без хеша; в
  `data` (`:20`) только имя файла, без sha256.
- `evidence/budget/axiom-sft-r9-v2d-compact.json:16`: `"data": "roles-v1-s1337/r9/train-compact-v1.jsonl + card-compact-v1.json"`
  — ни sha256 исходного `train.jsonl`, ни sha256 компактного файла, ни версии/хеша
  рендерера `compact-v1`. Смета не позволяет доказать, что обучение шло на том же
  датасете, который потом принимался.
- `evidence/budget/axiom-sft-r9-v2c.json:17`: `"data": "... train.jsonl sha256 878fb2fd***"`
  — усечённый хеш.

Почему `***` — не пин: хеш с закрытой частью нельзя ни пересчитать, ни сравнить с
манифестом/карточкой; он не отличает один снапшот от другого при совпадении префикса.
Полные хеши в репозитории есть — `docs/adr/ADR-080-snapshot-rolevyh-datasetov-v1-realnyy-istochnik.md:43`
фиксирует `r9/train.jsonl` `878fb2fd...e36` и `r9/golden.jsonl` `abc3675d...6c2` целиком.
Дефект не в отсутствии данных, а в том, что артефакты прогонов их не несут.

Вердикт: **нарушение AD-4**. Пиннинг существует на уровне инструмента
(`tools/run_sft_smoke.py:2420-2438` пишет `dataset_card.sha256`, `:2486-2489` — хеш
токенизатора, `:2400` — seed), но не доведён до evidence-артефактов, которые читает
приёмка.

### Н-3. A4-манифест содержит `~/axiom/...`, а страж C-038 это пропускает

Свидетельство:

- `evidence/a4-skeleton-run-manifest.json:51`:
  `"checkpoint=~/axiom/evidence/a4-run-wire/sft-gb10/checkpoint"`.
- `ARCHITECTURE-SPINE.md:41`: пути в манифесте — относительные от корня репозитория,
  абсолютные запрещены (K11–K12).
- `tools/a4_manifest.py:367-385` (`find_absolute_path_tokens`): абсолютным считается
  только токен, начинающийся с `/`, либо значение после `=`; `~/...` не распознаётся.
- `python3 tools/a4_manifest.py --verify` → `PASS` (вывод в разделе 7).
- `tools/tests/test_a4_manifest.py:442-474` проверяет только `/home/...`; случая `~/...`
  в тестах нет.

Вердикт: **нарушение AD-4** (путь не относительный от корня) и одновременно дыра
покрытия C-038 (Н-12). Заявление `evidence/README.md` «абсолютных путей — 0» для этого
манифеста неверно: `~/axiom/...` — не относительный путь, а home-абсолютный.

### Что по AD-4 в порядке

- A4-манифест несёт полные `model_weights_sha256` (`ecab1078...c920`), `dataset_sha256`
  (`32981457...f45c`), `environment_version: v1.1`, `harness_version: 0.3.1`,
  `git_commit: 70bdf96e...`, пять стадий `executed` и `pipeline_complete: true`
  (`evidence/a4-skeleton-run-manifest.json`, поля верхнего уровня).
- Seed пиннится: SFT — `--seed` по умолчанию 1337 (`tools/run_sft_smoke.py:2282`) и
  поле `"seed": args.seed` в журнале (`:2400`); приёмка — `acceptance-50.json:5`;
  RLVR — `tools/run_rl_roles.py:1524`.
- Полные sha256 ролевого снапшота зафиксированы в ADR-080:43.

## 3. AD-7 — одна GPU-нагрузка за раз

Правило: `ARCHITECTURE-SPINE.md:64-66` — на Spark одновременно одна модельная нагрузка;
конкуренция снимается только через реестр локов `~/gb10-shared/.locks`; страж C-040.

### Н-4. Факт одновременных нагрузок 28.11

Свидетельство:

- `.arch-handoff/TASK.md:7` (миссия): «сейчас на GB10 одновременно sft-r9-v2d и два
  pocket_server (8097/8098)».
- `evidence/facts/role-model-v1-2026-11-28.json:159`: «`runtime_smoke`: не выполнен:
  GPU занят обучением v2d параллельной сессии (AD-7); CPU-путь Orbax падает на
  sharding=None». Это независимое от миссии свидетельство, что v2d занимал GPU в момент,
  когда другая сессия пыталась исполнять смоук.
- `evidence/facts/r9-v2c-eval-2026-11-28.json:11`: `"serving_code": "... порт 8097/8098 ..."`;
  `:34`: `"serve_lock": "~/gb10-shared/.locks/axiom-serve-8098.lock"` — сервер на 8098
  держал отдельный маркер.
- `docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md:65`: «два прогона приёмки шли на
  одном стенде; AD-7 ... соблюдался не строго (2–3 мин совместного GPU-времени на зонде)».
- Пиннутого чтения стенда за 28.11 нет: последние файлы `evidence/gb10-single-load-20260929.txt`
  и `...-20260930.txt` — сентябрьские. C-040 на 28.11 не снимался.

Вердикт: **нарушение AD-7**. Степень доказанности: сам факт — донесение архитектора плюс
письменные свидетельства участников; машинного `FAIL` C-040 с nvidia-smi за 28.11 в
репозитории нет. Это не отменяет нарушения, но означает, что «доказательство стенда»
отсутствует и его нужно снять при следующем запуске.

### Н-5. Взаимного исключения нет: лок никто не берёт

Свидетельство:

- `tools/run_sft_smoke.py:102-107`: импортируется `jax_preflight`, вызывается только
  `ensure_mem_fraction()`; `preflight_gate`/проверки лока нет.
- `tools/run_sft_smoke.py:2332-2337`: `--preflight-gate` по умолчанию `sft-start` — это
  гейт стадии, не AD-7.
- `grep -n "\.locks\|GB10_LOCK_DIR\|flock\|fcntl" tools/run_sft_smoke.py tools/run_rl_roles.py env/pocket_server.py`
  → **0 совпадений**. Ни обучение, ни RL-стадия, ни фасад не acquire-ят лок.
- `tools/check_gb10_single_load.py:1-50, 300-363`: страж только читает `nvidia-smi` и
  реестр; он не создаёт лок и не блокирует запуск. C-040 имеет `requires: [stand]`
  (`CONSTRAINTS.yaml:529-538`), то есть на рабочей машине даёт SKIP.
- `tools/jax_preflight.py:306-370` умеет требовать файл-разрешение в каталоге локов, но
  SFT его не вызывает; RLVR не импортирует `jax_preflight` вовсе.
- `evidence/permits/` и `tools/check_colocation_permit.py:1-20` фиксируют, что разрешение
  на колокацию — решение владельца, а не файл, который пишет исполнитель. Это правильный
  ограничитель, но он не заменяет очередь: без лока запуск вообще не должен стартовать.

Вердикт: **нарушение AD-7** по механизму: инвариант объявлен `[ADOPTED]`, но очередь
не реализована; C-040 — post-hoc детектор, а не средство снятия конкуренции.

## 4. AD-8 — смета до запуска

Правило: `ARCHITECTURE-SPINE.md:73-75` — каждому прогону предшествует смета
`evidence/budget/<run-ref>.json`; отсутствие сметы блокирует запуск; страж C-041;
`--preflight` после ADR-072 — структурная проверка сметы.

### Н-6. Сметы ролевых прогонов не проходят собственный валидатор C-041

Проверка `verify_run` (та же функция, которую вызывает `--preflight` и `--verify`) по
шести сметам ролевого контура:

| Смета | Вердикт C-041 | Причина |
|---|---|---|
| `axiom-sft-r9` | FAIL | нет `stop_rule`; `budget_method` без маркеров AD-8 |
| `axiom-sft-r9-v2` | FAIL | нет `stop_rule`; `budget_method` без маркеров AD-8 |
| `axiom-sft-r9-v2c` | FAIL | `budget_method` без маркеров AD-8 |
| `axiom-sft-r9-v2d-compact` | FAIL | `budget_method` без маркеров AD-8 |
| `axiom-eval-r9-v2b` | FAIL | `budget_method` без маркеров AD-8 |
| `axiom-rl-roles-v1` | FAIL | `budget_method` без маркеров AD-8 |

Причина одна: `tools/check_budget_gate.py:218-227` требует в `budget_method` ссылку на
калибровку arXiv 2412.19437/343 TFLOP/s либо формулу `6·N·D` с `recompute`. Сметы ролей
считаны по измеренной цене шага (`axiom-sft-r9-v2d-compact.json:7` — «цена шага при
seq 1024 — 1,61 с ... 4 000 × 0,9 ≈ 1,0 ч»), и этой ссылки не содержат. Формально это
дефект смет (не соответствуют контракту `evidence/budget/README.md`), фактически —
ещё и дефект стража: он не знает про метод «измеренная цена шага GB10», хотя ADR-072
разрешает считать в GPU-часах GB10.

При этом `python3 tools/check_budget_gate.py --verify` даёт **PASS** и печатает только
пять прогонов: `a4-skeleton`, `a5-rerun`, `sft-smoke`, `rl-smoke`, `a4-gb10`. Ролевых
смет в списке нет, потому что реестр `DECLARED_RUN_REFS` статичен
(`tools/check_budget_gate.py:67`) и пополняется только вручную; `load_manifests`
(`:174-177`) видит лишь `*run-manifest*.json`, а стадии SFT/RL/eval таких манифестов не
пишут. `evidence/budget/README.md` прямо предупреждает: «Объявляя новый прогон, дополните
реестр `DECLARED_RUN_REFS` ... иначе у прогона не будет ни сметы, ни требования». Реестр
не пополнен — требование не действует.

Вердикт: **нарушение AD-8** для v2d и RLVR: смета есть как файл, но C-041 её не
принимает; фактический гейт её не проверяет. Для v1/v2c/eval — тот же класс.

### Н-7. У v2d нет факта; RLVR-инструмент не fail-closed по смете

Свидетельство:

- Поиск по рабочему дереву (без `.scratch`/`env`) даёт для `axiom-sft-r9-v2d-compact`
  только `evidence/budget/axiom-sft-r9-v2d-compact.json:2` и упоминание в
  `.arch-handoff/TASK.md`. Нет `stage-journal.json`, `result.json`, acceptance или
  факта с `started_at`/`gpu_hours_actual`. Сравнить факт со сметой 1,2 GPU-ч не с чем.
- `tools/run_rl_roles.py:1110-1138` (`budget_block`): если файл сметы отсутствует,
  `limit = 1.5` (`:1128-1129`), `used = 0.0` жёстко (`:1130`), `within_limit` истинно;
  вызов — при сборке журнала (`:1237`), то есть **после** стадии, а не до старта.
  Отсутствие сметы не блокирует запуск, что противоречит AD-8.
- `tools/run_rl_roles.py:111` задаёт `BUDGET_PLAN`, но проверки существования файла до
  `run_stage` нет.
- `run_rl_roles` ещё не исполнялся на реальном носителе: `evidence/facts/role-model-v1-2026-11-28.json:161-164`
  фиксирует `rlvr_stage_gap` — инструмент потребляет кассету, генератора роллаутов и шага
  оптимизатора нет. Смета «до запуска» для RLVR существует (`axiom-rl-roles-v1.json:8`,
  created_at `19:05`), но прогона, к которому она относится, нет; её собственная
  валидность — FAIL по Н-6.

Вердикт: **нарушение AD-8**: у v2d нет факта, у RLVR — нет механизма fail-closed и нет
исполненной стадии; «смета до запуска» для RLVR — пока только намерение.

## 5. AD-12 — eval-набор чист до вердикта

Правило: `ARCHITECTURE-SPINE.md:106` — любой eval-набор, по которому выносится вердикт,
несёт в карточке `leak_check` (нулевое пересечение с каждым кандидатным миксом и обучающим
набором: подстрока + 12-граммы, фильтр против всего источника); без `leak_check` число
справочное. `docs/specs/EVAL-HYGIENE.delta.md:14-15` повторяет это буквально.

### Н-8. У R9 golden нет leak_check; приёмочный вердикт вынесен без него

Свидетельство:

- `tools/collect_role_datasets.py:351-360` проверяет только пересечение по `id` и по
  полному содержимому записи; `:383` пишет `golden_in_train = len(overlap) + len(content_overlap)`.
  Проверки подстрокой и 12-граммовыми окнами здесь нет; поля `leak_check` в карточке нет.
- `tools/build_role_sft.py:2413-2443` действительно понижает golden-записи, делящие
  12-граммы с train, и считает `golden_demoted_for_ngrams` (`:2754`). Но результат этого
  счётчика в репозиторий не попал: карточки снапшота `roles-v1-s1337` в `data/`/`evidence/`
  нет (поиск карточек даёт только `eval_holdout-axiom40m-v1-card.json`), а
  `docs/reviews/SFT-DATASETS-RECHECK-2026-11-27.ru.md` §2 фиксирует только `id_overlap=0`.
- `tools/eval_roles.py:1507-1532` не пишет `leak_check`; `acceptance-*.json` его не
  содержат (Н-1).
- `evidence/facts/sft-r9-result-2026-11-28.json:28` — «golden ... (314, в обучение не
  входил)» — это обещание, а не `leak_check`: нет метода, даты, числа пересечений и
  перечня наборов, с которыми сверялось.
- `docs/adr/ADR-081-...md:37` (Decision 5) прямо сохраняет буквальное правило AD-12 для
  ролевых/поведенческих замеров (R9/R4/R2): их наборы проверяются тем же прибором.
  Следовательно, послабление «против потреблённого префикса» на R9 golden не
  распространяется.

Вердикт: **нарушение AD-12**. Механизм 12-граммовой демоции в сборщике есть, но
доказательство для снапшота и приёмки в репозитории отсутствует; числа R9 —
справочные, вердикт по ним не вынесен.

### Н-9. Текущий SFT-микс пересекается с пиннутым holdout на 0,37%

Свидетельство:

- `evidence/facts/sft-datasets-recheck-2026-11-27.json:30-34`:
  `"leak_vs_pinned_holdout": {"sampled": 3000, "records_with_12gram_overlap": 11, "share": 0.0037}`.
- Карточка `evidence/eval/eval_holdout-axiom40m-v1-card.json:46-50` исключает
  `data/datasets/sft_mix_v1.jsonl` с sha256 `572ba892...bd21`; проверенный в recheck микс —
  `sft_mix_v1-48k` (20507 записей, `:11`), то есть другой артефакт, которого в списке
  исключений карточки нет.
- `docs/specs/EVAL-HYGIENE.delta.md:14` требует пересечения с каждым кандидатным миксом и
  всеми SFT/RL-наборами; ADR-081 §1 — все SFT-миксы, существующие на дату сборки.

Вердикт: **нарушение AD-12** для PPL-вердикта по текущему SFT-миксу: 11 из 3000
семплированных записей имеют 12-граммовое пересечение с holdout. Число мало, но
инвариант буквальный: либо микс исключается/дедуплицируется, либо holdout
пересобирается с новым `leak_check`. Это смежная находка, не отменяющая Н-8.

### Что по AD-12 в порядке

- `tools/check_eval_leak.py --selftest` реально краснеет на подстроке и 12-граммовом
  окне и зеленеет на чистой паре (9 проверок, вывод в разделе 7).
- Карточка `eval_holdout-axiom40m-v1-card.json:53-63` честно печатает оба числа:
  `verdict_consumed: clean`, `overlap_count: 0`, `verdict_whole_source: leak`,
  `overlap_whole_source: 1.0`. Для PPL это соответствует ADR-081; для ролей — нет (Н-8).

## 6. AD-13 — живой прогон эксклюзивно захватывает чекаут

Правило: `ARCHITECTURE-SPINE.md:115` — между запуском пакета и финальным коммитом в
дереве нет чужих правок; параллельные работы — только через worktree-изоляцию.
Механического стража нет: `model/AD-13-zahvat-chekauta-ispolnitelem.md:7-8` —
`verified_by: []`, `unverifiable: процедурный аудит`.

### Н-10. `keep_last=3` удалил чекпойнты нового прогона; дефект закреплён тестом

Свидетельство:

- `evidence/facts/role-model-v1-2026-11-28.json:35`: «каталог один на все прогоны,
  `keep_last=3` сортирует по номеру шага → чекпойнты 200..1000 удалялись на фоне
  v1-чекпойнтов 1350/1400/1408».
- `docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md:64`: то же, с указанием, что v1
  перенесён в `sft-checkpoints-v1-archive`, а прогон перезапущен.
- `tools/run_sft_smoke.py:147` — `KEEP_LAST_STEP_CHECKPOINTS = 3`;
  `:1508-1517` — `entries[-keep_last:]` по номеру шага, плюс защита только `final_step`;
  `:1660-1662` — вызов ретенции после сохранения.
- `tools/tests/test_sft_checkpointing.py:461-484`: тест `test_retention_keeps_last_three_and_final`
  удаляет шаг 2 при наличии 2,4,6,8; тест `test_retention_keeps_final_step_of_this_run`
  оставляет чужой шаг 10 и удаляет 2 при final_step=6. То есть поведение «чужие более
  поздние каталоги вытесняют ранние чекпойнты нового прогона» закреплено как ожидаемое,
  а не предотвращено.
- `tools/run_sft_smoke.py:1294-1309`: канонический каталог выводится из родителя
  `ckpt_dir` (каталог прогона/`--out`), поэтому два прогона с одним `--out` попадают в
  один каталог; `--ckpt-dir` по умолчанию `<out>/checkpoint` (`:2302-2303`).
- Смета v2d (`evidence/budget/axiom-sft-r9-v2d-compact.json:10`) требует чекпойнт каждые
  200 шагов, но **не задаёт отдельный `--ckpt-dir`**. Если v2d запущен с тем же `--out`,
  что v2b/v2c, дефект воспроизводится: ранние чекпойнты v2d будут удалены чужими
  каталогами с большими номерами шагов.

Вердикт: **нарушение AD-13** (подтверждённый исторический случай v2b) и **риск
повторения** для v2d, пока каталог не разделён по run-ref. Это дефект инструмента, а не
модели, как и сказано в отчёте 28.11.

### Н-11. Две сессии в одном дереве и два прогона приёмки на одном стенде

Свидетельство:

- `docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md:65`: «Параллельно в том же дереве
  работала вторая сессия архитектора ... два прогона приёмки шли на одном стенде; AD-7 ...
  соблюдался не строго».
- `evidence/facts/role-model-v1-2026-11-28.json:159`: GPU занят обучением v2d параллельной
  сессии — то есть в момент смоука в дереве/на стенде уже была другая живая работа.
- `model/AD-13-zahvat-chekauta-ispolnitelem.md:7-8`: механического стража нет; проверка —
  процедурный аудит «окно прогона ↔ git reflog». В этой среде git-каталога нет, поэтому
  аудит окна не выполнен; сам факт параллельной работы зафиксирован письменно.

Вердикт: **нарушение AD-13** процедурное: эксклюзивного захвата чекаута не было;
worktree-изоляция не применялась. Для приёмки пакета это конфликт, даже если результаты
согласованы.

## 7. AD-10 — стражи предметны?

Правило: `ARCHITECTURE-SPINE.md:90` — каждый high/critical несёт `kind` и `evidence`;
каждый AD имеет ≥1 behavioural-стража или `[PENDING-EVIDENCE]`; C-036 обязателен.

### Н-12. Стражи не декорация, но покрытие неполное

Что реально работает (проверено командами, вывод ниже):

- C-036 (`tools/check_constraints_meta.py`) → `PASS`, 16 AD, 7 behavioural, 10
  `[PENDING-EVIDENCE]`, нарушений 0. Негативные фикстуры есть:
  `tools/tests/test_check_constraints_meta.py:109-258` — documentary-страж на AD без
  PENDING даёт FAIL; правило без `kind`/`evidence` даёт FAIL.
- C-040 (`tools/check_gb10_single_load.py`): на этой машине `NOT-VERIFIED` exit 1
  (fail-closed); прямой вызов `assess([2 процесса], [])` → `FAIL`, exit 2; `assess([1 процесс], [lock другого pid])`
  → `FAIL`, exit 2. Тесты `tools/tests/test_check_gb10_single_load.py:62-75` проверяют
  ровно эти исходы.
- C-043 (`tools/check_eval_leak.py --selftest`): 9 проверок, мутанты «подстрока» и
  «12-граммовое окно» → exit 1; чистая пара → exit 0; нечитаемый вход → exit 1.
- C-065 (`tools/check_colocation_permit.py --selftest`): 13/13 мутантов убито.
- C-071 (`tools/check_run_env_pin.py --selftest`): 7/7 сценариев; при этом на реальном
  `evidence/runs` страж **красный**: `[run-no-journal] нет journal.json (evidence/runs/eval-r9-v2)`,
  exit 1. Это правильное поведение, но означает, что артефакты приёмки лежат в каталоге
  прогона без журнала и XLA-окружение не запиннено.
- C-041: pytest-тесты покрывают missing/over-limit/late/NaN
  (`tools/tests/test_check_budget_gate.py:110-330`); при этом deployed `--verify` не
  видит ролевые сметы (Н-6).

Дыры покрытия (каждая воспроизведена):

1. **C-038 не ловит `~/...`**: `a4_manifest --verify` → PASS при
   `evidence/a4-skeleton-run-manifest.json:51`; тесты знают только `/home/...`
   (`test_a4_manifest.py:442-474`). Класс «home-absolute путь» не покрыт.
2. **C-041 не видит новые прогоны**: `--verify` PASS на пяти исторических сметах, при
   этом шесть ролевых смет FAIL по `budget_method`. Реестр статичен
   (`check_budget_gate.py:67`), run-manifest стадии не пишут.
3. **C-072 не покрывает `acceptance-*.json`**: glob только `eval-roles-*.json`
   (`CONSTRAINTS.yaml:955`); прямая проверка трёх acceptance-файлов по шаблону C-072 —
   FAIL 3/3. C-073 покрывает только `*shadow*.json`.
4. **C-071 красный на реальном каталоге** `evidence/runs/eval-r9-v2`: нет `journal.json`;
   acceptance-артефакты не несут XLA-окружение. Это не ложный красный — это отсутствие
   журнала прогона.
5. **pytest-сьюты не исполнены в этой среде** (нет pytest). Собственные selftest-ы
   стражей исполнены; негативные вызовы C-040/C-041 сделаны вручную. Для приёмки
   пакета нужно прогнать `python3 -m pytest tools/tests/test_check_*.py -q` в среде с
   pytest и приложить вывод.

Вердикт: **нарушение AD-10 по покрытию**. Стражи предметны там, где они есть (C-036,
C-040, C-043, C-065, C-071 демонстрируют негативные исходы), но четыре класса нарушений
(AD-4 home-path, AD-8 новые прогоны, AD-4 acceptance-pin, AD-7 очередь) не ловятся
гейтом.

## 8. Что проверено и признано соответствующим (чтобы не смешивать с нарушениями)

- A4-манифест: полные хеши весов/датасета, `environment_version`, `harness_version`,
  `git_commit`, пять стадий `executed`, `pipeline_complete: true`
  (`evidence/a4-skeleton-run-manifest.json`). C-038 `--verify` PASS.
- Seed 1337 во всех трёх контурах: SFT (`tools/run_sft_smoke.py:2282,2400`), приёмка
  (`acceptance-50.json:5`), RLVR (`tools/run_rl_roles.py:1524`).
- Полные sha256 ролевого снапшота R9 — в ADR-080:43.
- C-036 PASS (0 нарушений), C-043 selftest 9/9, C-040 fail-closed и негативная логика,
  C-065 selftest 13/13, C-071 selftest 7/7.
- ADR-081 корректно различает вердиктное и справочное число для PPL и прямо сохраняет
  буквальное правило AD-12 для ролей (ADR-081:37) — это не противоречие, а граница
  применимости.

## 9. Предложения архитектору (не ADR, не правка кода)

### 9.1. Очередь AD-7: один flock на весь стенд + обязательный acquire

Предлагаемое правило (реализуется в `tools/` и `env/pocket_server.py`, решение — за
архитектором):

1. Единый мьютекс `~/gb10-shared/.locks/gb10-load.lock`, захват через `flock(LOCK_EX|LOCK_NB)`
   на всё время нагрузки. `flock` снимается ядром при смерти процесса — брошенных
   блокировок нет; метаданные (`pid`, `run_ref`, `what`, `started_at`, `host`, `expected_mib`)
   пишутся в тот же файл после захвата.
2. Обёртка `tools/gpu_run.py`: захватывает flock, проверяет отсутствие второго держателя,
   пишет стартовый снимок `nvidia-smi` в `evidence/gb10-single-load-<run>.txt`, затем
   `exec`-ит стадию с `GB10_LOCK_HELD=1`; на выходе — конечный снимок и `gpu_hours_used`.
   `run_sft_smoke`, `run_rl_roles`, `pocket_server` отказываются стартовать без
   `GB10_LOCK_HELD=1`.
3. `--wait` — очередь: `flock` с таймаутом, печать позиции; без `--wait` — отказ с
   `exit 3` и именем держателя.
4. Второй `pocket_server` на другой порт — это вторая нагрузка; либо один процесс
   обслуживает несколько портов, либо второй не стартует. Колокация — только через
   owner-permit C-065 (`approved_by`, `expires`, `scope`, `receipt`), который проверяет
   обёртка, а не исполнитель.
5. `check_gb10_single_load.py --expect-holder <run_ref>`: проверяет, что держатель —
   именно этот прогон, и что `nvidia-smi` видит ≤1 модельного процесса; иначе FAIL.
6. C-040 в гейте: `requires: [stand]` оставить, но добавить `preflight`-правило
   «лок взят» для стадий; без лока стадия не стартует, а не «стартует и потом краснеет».

### 9.2. AD-4: единая схема пина для прогона и приёмки

- Обязательные поля каждого run/acceptance-артефакта: `checkpoint.tree_hash` (64 hex),
  `base.tree_hash`, `dataset.sha256` (64 hex), `tokenizer.sha256` (64 hex),
  `prompt_version`, `render`, `seed`, `env.jax_version`, `env.xla_*`, `harness_version`,
  `git_commit`, `started_at`, `finished_at`, `budget_ref`.
- Запрет `***` и любых сокращений в evidence-полях; полный хеш либо отказ.
- `budget.links.data` — объект `{path, sha256, transform, transform_sha256}`; для
  compact-v1 — хеш `role_render.py`/версия рендера.
- C-072: glob расширить до `evidence/**/eval-roles-*.json` **и** `evidence/**/acceptance-*.json`;
  C-073 — аналогично для теней.
- `a4_manifest.py`: отклонять токены, начинающиеся с `~`/`$HOME`, и пути после `=`,
  начинающиеся с `~`; добавить негативный тест `checkpoint=~/...` (сейчас его нет).

### 9.3. AD-8: смета как вход стадии, а не отчёт после

- `run_sft_smoke`/`run_rl_roles`/`eval_roles` перед стартом вызывают
  `check_budget_gate.py --preflight <run_ref>` и падают fail-closed, если смета
  отсутствует/невалидна/датирована позже дня старта. `BUDGET_PLAN` не должен
  подставлять `1.5` при отсутствии файла.
- Каждая стадия пишет `*run-manifest*.json` с `run_ref`, `run_date`, `started_at`,
  `gpu_hours_estimate`, `gpu_hours_used`, `stop_rule`, `budget_ref`; `--verify` тогда
  увидит прогон через `load_manifests`.
- `gpu_hours_used` считать по `wall_clock_s` и фактическому `nvidia-smi`/энергии, а не
  константой 0.0; при `used > limit` — остановка после ближайшего чекпойнта.
- Сметы v1/v2/v2c/v2d/eval/rl привести к контракту `budget/README.md`: добавить
  `stop_rule` (v1/v2) и ссылку на метод AD-8 (`6·N·D` с recompute или arXiv 2412.19437/343),
  либо расширить whitelist C-041 на метод «измеренная цена шага GB10» с обязательной
  ссылкой на источник замера.

### 9.4. AD-12: leak_check как поле, а не как обещание

- Карточка ролевого снапшота и acceptance-отчёт несут `leak_check`:
  `{tool, ngram, sources[], overlap_count, overlap_ngram, report_path, report_sha256, date}`.
- Для ролей — буквальное правило AD-12/ADR-081 §5: `golden` против `train` (подстрока +
  12-граммы) и против всех SFT/RL-наборов; `overlap_count` должен быть 0.
- `check_eval_leak.py` вызывать на реальных файлах перед приёмкой; C-043 расширить с
  selftest до поведенческого прогона на артефактах (или отдельным правилом с
  `[PENDING-EVIDENCE]`, снятым после первого такого прогона).
- Пересобрать holdout или исключить `sft_mix_v1-48k` и записать новый `leak_check`; для
  PPL допустимо потреблённое основание ADR-081, но оба числа должны быть в карточке.

### 9.5. AD-13: пространство имён чекпойнтов и лок чекаута

- Каталог чекпойнтов — `sft-<run_ref>/sft_step_<N>`, где `run_ref` включает run-id, а не
  только имя `--out`; ретенция работает только внутри своего пространства имён и
  отказывается удалять каталоги чужого прогона без `--allow-foreign-checkpoints`.
- v2d-смета обязана назвать `--ckpt-dir` (отдельный от v2b/v2c) до запуска.
- `tools/gpu_run.py` берёт `.arch-handoff/run.lock` (pid/session/started_at) на всё время
  прогона; второй запуск в том же чекауте — отказ, не «согласование по факту».
- Тест: чужой `sft_step_10` не должен приводить к удалению `sft_step_2` текущего прогона;
  сейчас `test_retention_keeps_final_step_of_this_run` фиксирует обратное.

### 9.6. AD-10: негативные тесты на конкретные классы

- Добавить тесты: `~/`-путь в A4-манифесте → FAIL; acceptance без checkpoint → FAIL;
  новая смета вне реестра → FAIL; смета с датой позже `run_date` → FAIL; два лока/процесса
  → FAIL; отсутствие `journal.json` в каталоге прогона → FAIL.
- Прогнать `python3 -m pytest tools/tests/test_check_*.py tools/tests/test_a4_manifest.py -q`
  в среде с pytest и приложить вывод к приёмке; в этой среде pytest отсутствует, поэтому
  отчёт опирается на selftest-ы и прямые вызовы.
- C-036 оставить обязательным; он уже ловит documentary-страж без PENDING.

## 10. Доска роя

Прямого MCP-доступа к доске в этом адаптере нет (`.arch-handoff/AGENTS.md`: «подтверждённого
host-side MCP нет: используй доску, вшитую в задание; публикацию выполнит архитектор»).
Машинные записи выложены в `docs/reviews/SPINE-AUDIT-2026-11-28.board.jsonl` — их можно
влить в `.arch/swarm/board.jsonl` как есть.

| ID | Тип | Severity | Заголовок | Инвариант |
|---|---|---|---|---|
| F-SPINE-28-01 | finding | high | Приёмка не пиннит чекпойнт/токенизатор/датасет; C-072 не покрывает acceptance | AD-4 |
| F-SPINE-28-02 | finding | high | Пины в фактах усечены `***`; у v2d датасет без sha256 | AD-4 |
| F-SPINE-28-03 | finding | high | A4-манифест содержит `~/axiom/...`, C-038 PASS | AD-4/AD-10 |
| F-SPINE-28-04 | finding | high | Одновременные нагрузки 28.11: v2d + pocket_server 8097/8098 | AD-7 |
| F-SPINE-28-05 | finding | high | Лок AD-7 никто не берёт; C-040 — post-hoc | AD-7/AD-10 |
| F-SPINE-28-06 | finding | critical | Шесть ролевых смет FAIL по C-041; `--verify` их не видит | AD-8 |
| F-SPINE-28-07 | finding | high | У v2d нет факта; RLVR не fail-closed по смете, `used=0` | AD-8 |
| F-SPINE-28-08 | finding | high | R9 golden/acceptance без `leak_check`; вердикт справочный | AD-12 |
| F-SPINE-28-09 | finding | medium | Текущий SFT-микс: 11/3000 12-граммовых пересечений с holdout | AD-12 |
| F-SPINE-28-10 | finding | high | `keep_last=3` удалил чекпойнты v2; тест закрепляет дефект | AD-13 |
| F-SPINE-28-11 | finding | high | Две сессии в одном дереве и два прогона на одном стенде | AD-13 |
| F-SPINE-28-12 | finding | high | Дыры покрытия стражей: C-038/C-041/C-072/C-071 | AD-10 |
| Q-SPINE-28-01 | question | medium | Какое правило очереди AD-7 принять: flock-обёртка или per-run лок? | AD-7 |

## 11. Команды и выводы (воспроизводимость)

Все команды выполнены из корня снимка; вывод сокращён до значимых строк.

```text
$ python3 tools/check_budget_gate.py --verify
Страж лимита стоимости (AD-8, C-041): сметы прогонов до запуска
  [a4-skeleton] OK: usd 0.2 ≤ лимит 2
  [a5-rerun] OK: usd 0.6 ≤ лимит 3
  [sft-smoke] OK: usd 0.1 ≤ лимит 1
  [rl-smoke] OK: usd 0.6 ≤ лимит 3
  [a4-gb10] OK: usd 0.3 ≤ лимит 2; смета 2026-09-29 не позже дня прогона 2026-09-29
Итог: PASS — сметы 5 прогонов валидны ... (C-041)
$ python3 tools/check_budget_gate.py --preflight axiom-sft-r9-v2d-compact
Preflight ...: смета не открывает прогон (AD-8):
  - budget_method: не ссылается на метод AD-8 (калибровка arXiv 2412.19437, 343 TFLOP/s,
    либо формула training-FLOPs 6·N·D с recompute)
$ python3 tools/check_budget_gate.py --preflight axiom-rl-roles-v1
  - budget_method: не ссылается на метод AD-8 ...   (тот же FAIL)
```

```text
$ python3 tools/check_eval_leak.py --selftest
[selftest] PASS: чистая пара → exit 0
[selftest] PASS: мутант «подстрока» → exit 1
[selftest] PASS: мутант «12-граммовое окно» → exit 1
[selftest] PASS: нечитаемый вход → exit 1 (fail-closed)
[selftest] PASS: прибор краснеет на утечке и не краснеет на чистой паре
exit=0
$ python3 tools/a4_manifest.py --verify
верификация манифеста A4: PASS (evidence/a4-skeleton-run-manifest.json)
$ python3 tools/check_constraints_meta.py
... Сводка: AD — 16; behavioural-страж — 7; [PENDING-EVIDENCE] — 10; нарушений — 0
Итог: PASS
$ python3 tools/check_gb10_single_load.py
НЕ ПРОВЕРЕНО: nvidia-smi недоступен или стенд недоступен — занятость GPU не подтверждена
exit=1
$ python3 - <<'PY'  # прямой негативный вызов assess
FAIL 2 FAIL: более одной модельной нагрузки — подтверждено (модельных нагрузок: 2)
FAIL 2 FAIL: более одной модельной нагрузки — подтверждено (модельных нагрузок: 2)
PY
$ python3 tools/check_run_env_pin.py --runs-dir evidence/runs --quiet
[run-no-journal] нет journal.json (evidence/runs/eval-r9-v2)
C-071: FAIL — прогонов 1, находок 1   (exit=1)
$ python3 tools/check_run_env_pin.py --selftest
7/7 сценариев покрыто
$ python3 tools/check_colocation_permit.py --selftest
13/13 мутантов убито
```

```text
$ python3 - <<'PY'  # проверка шаблонов C-072/C-073 и acceptance-файлов
C-072 FAIL evidence/sft-v1-2026-11-26/eval-roles-r9-50.json
C-073 FAIL evidence/shadow/r9-shadow-2026-11-27.json
if-glob-were-acceptance FAIL evidence/runs/eval-r9-v2/acceptance-20-guard5.json
if-glob-were-acceptance FAIL evidence/runs/eval-r9-v2/acceptance-50-guard.json
if-glob-were-acceptance FAIL evidence/runs/eval-r9-v2/acceptance-50.json
PY
```

```text
$ python3 - <<'PY'  # шесть ролевых смет через verify_run (та же функция, что у C-041)
axiom-sft-r9 -> FAIL | stop_rule: поле отсутствует или пусто; budget_method: не ссылается на метод AD-8
axiom-sft-r9-v2 -> FAIL | stop_rule: поле отсутствует или пусто; budget_method: не ссылается на метод AD-8
axiom-sft-r9-v2c -> FAIL | budget_method: не ссылается на метод AD-8
axiom-sft-r9-v2d-compact -> FAIL | budget_method: не ссылается на метод AD-8
axiom-rl-roles-v1 -> FAIL | budget_method: не ссылается на метод AD-8
axiom-eval-r9-v2b -> FAIL | budget_method: не ссылается на метод AD-8
PY
```

```text
$ grep -rn "sft-r9-v2d\|axiom-sft-r9-v2d\|v2d-compact" --include='*.json' --include='*.md' \
    --include='*.yaml' --include='*.py' --exclude-dir=.scratch --exclude-dir=env .
.arch-handoff/TASK.md:7: ... одновременно sft-r9-v2d ...
.arch-handoff/TASK.md:8: ... у sft-r9-v2d есть ли запись ...
./evidence/budget/axiom-sft-r9-v2d-compact.json:2: "run_ref": "axiom-sft-r9-v2d-compact"
```

## 12. Итог для приёмки

- Нарушения: AD-4 — 3, AD-7 — 2, AD-8 — 2, AD-12 — 2, AD-13 — 2, AD-10 — 1
  (покрытие). Все с `файл:строка` или командой в разделах 2–7.
- «Нарушений нет» не заявляется ни по одному из шести пунктов миссии.
- Код не правился; ADR не писался; предложения вынесены архитектору в разделе 9.
- Ограничения: нет git-каталога, нет `~/gb10-shared`, нет `nvidia-smi`, нет pytest,
  нет CLI `spine`. Поэтому живой AD-7 и фактические GPU-часы v2d не перемерены, а
  приёмка `spine control check` и финальный коммит не выполнены; это указано как граница
  доказательства и блокер среды, а не как «зелёный».
