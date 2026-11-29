# W2-INVARIANTS-2026-11-29: аудит AD-4, AD-7, AD-8, AD-12, AD-13 (+AD-10, AD-2)

- Дата проверки: 2026-11-29, вечер MSK
- Линия: W2-7, обновление offer-50 под состояние 29.11
- Роль: страж инвариантов (spine), не реализатор; код и ADR не правились
- Предмет: SFT v2d/v2e, RLVR rl3/rl4, приёмки n=150, manifest A4, стражи `tools/`
- Вердикт: **AD-4, AD-7, AD-8, AD-12, AD-13 — нарушены; AD-10 — по пяти названным стражам нарушений нет; AD-2 — нарушений нет**
- Машинные записи: `evidence/facts/w2-invariants-2026-11-29.json`
- Board-экспорт: `docs/reviews/W2-INVARIANTS-2026-11-29.board.jsonl`

## 0. Что проверялось и чем ограничена проверка

Проверка шла по артефактам и коду: у каждого утверждения ниже есть `файл:строка` либо команда с выводом. Пересказ миссии доказательством не считался.

Ограничения среды:

1. **Файл миссии отсутствует.** `.arch/swarm/MISSION-2026-11-29-wave2.md` в снимке нет; аудит вёлся по `.arch-handoff/TASK.md` (91 строка) и объявлениям Board, вшитым в задание.
2. **GB10 не проверялся.** ssh запрещён волной, `nvidia-smi` из песочницы недоступен, `~/gb10-shared` не смонтирован. Всё, что требует живого стенда, помечено «не проверено из песочницы».
3. **git-каталог отсутствует.** `.git` ссылается на отсутствующий worktree-каталог; `git status`/`git log` в этой среде не работают. Коммит в песочнице невозможен; запись разрешена только в `docs/reviews/**` и `evidence/facts/**`.
4. **pytest не установлен** (`ModuleNotFoundError: No module named pytest`). Поэтому pytest-файлы не исполнялись; использованы встроенные `--selftest` стражей и прямые прогоны.
5. **Датасеты снапшота не смонтированы.** В `data/datasets/roles-v2/` лежат только карточка, манифест и отчёт пересечения; самих `train*.jsonl` и `golden*` нет.
6. **Команда приёмки не исполнима.** `spine control check ...` → `spine: команда не найдена` (exit 127); бинарь `spine` в среде отсутствует. Это ограничение среды, а не результат гейта.

## 1. Сводка

| Инвариант | Вердикт | Нарушения |
|---|---|---|
| AD-4 (пиннинг снапшотов/данных/базы) | **FAIL** | W2-AD4-01 … W2-AD4-11 |
| AD-7 (одна GPU-нагрузка за раз) | **FAIL** | W2-AD7-01, W2-AD7-02; очередь не поставлена |
| AD-8 (смета до запуска) | **FAIL** | W2-AD8-01 … W2-AD8-06 |
| AD-12 (eval чист до вердикта) | **FAIL** | W2-AD12-01, W2-AD12-02 |
| AD-13 (эксклюзивный захват чекаута) | **FAIL** | W2-AD13-01 … W2-AD13-03 |
| AD-10 (стражи предметны) | **PASS по пяти стражам** | нарушений нет; исполнение pytest-мутантов не подтверждено |
| AD-2 (вердикт механический) | **PASS** | нарушений нет |

## 2. AD-4 — пиннинг снапшотов, данных и базы

Правило: `ARCHITECTURE-SPINE.md:37-41` — прогон без пиннинга не считается доказательством; в манифесте — относительные пути. Для ролей действует `stage_set v2` (`docs/adr/ADR-078-stage-set-v2-otdelnaya-stadiya-sft-roles-rolevoy.md:27`), но спайн AD-4 всё ещё фиксирует `stage_set v1` (`ARCHITECTURE-SPINE.md:41`).

### 2.1. Матрица пинов

| Прогон | Чекпойнт | Датасет sha256 | Токенизатор | Seed | Golden sha256 | Guard | Раскладка | Вердикт |
|---|---|---|---|---|---|---|---|---|
| sft-r9-v2d | выход не запинен; в приёмке mutable-каталог + префикс `834fe52e` | **нет** (смета — только имена файлов) | префикс `03277bf1` в факте; в приёмке только путь | приёмка 1337; обучение — нет журнала | полный `abc3675d…f6c2` | r9 | compact-v1 | partial |
| sft-r9-v2e | полный `b63db00e…808a`, roundtrip ok | полный `e7c82a1a…17b5` | полный `03277bf1…5658` в журнале; в приёмке только путь | 1337 | полный `abc3675d…f6c2` | r9 | compact-v1 в приёмке; в журнале поля нет | mostly complete; журнал помечен smoke |
| rl3 | init — префикс `834fe52e`; policy — полный `fa9d3f98…1435` | **нет** (пути train/golden без sha) | полный `03277bf1…5658` | 1337 | полный `633e48ad…a1d0` только в приёмке шага 20 | r9 только в приёмке | compact-v1 только в приёмке | partial |
| rl4-anchor | нет артефактов | нет | нет | нет | нет | нет | нет | не проверено: артефактов нет |
| eval v2d n=150 | mutable-каталог + префикс `834fe52e`; `pins.complete=true` | н/п | только путь, без хеша | 1337/1337 | полный `abc3675d…f6c2`, match | r9 | compact-v1 | partial |
| eval v2e n=150 | полный `b63db00e…808a` | н/п | только путь, без хеша | 1337/1337 | полный `abc3675d…f6c2`, match | r9 | compact-v1 | partial |
| eval v2c n=150 | **полей pins/health/checkpoint/tree_hash нет** | нет | нет | 1337 | нет | нет | нет | unpinned |
| eval rl3 step20 n=150 | полный `fa9d3f98…1435` | н/п | только путь, без хеша | 1337 | полный `633e48ad…a1d0` | r9 | compact-v1 | partial |

Источники матрицы: `evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json:45-77`; `evidence/runs/eval-v2e-compact/acceptance-r9-150-compact.json:45-77`; `evidence/runs/eval-r9-v2c/acceptance-150.json:1-57`; `evidence/runs/eval-rl3-onpolicy-r9-v2d-full/rl-step-000020-guard-r9-150.json:45-77`; `evidence/runs/axiom-sft-r9-v2e/stage-journal.json:47,64,135,4223-4230`; `evidence/runs/rl3-onpolicy-r9-v2d-full/stage-journal.json:210-224,1139-1141`; `evidence/budget/axiom-sft-r9-v2d-compact.json:7`.

### 2.2. Нарушения AD-4

**W2-AD4-01 (critical). Приёмка v2c n=150 не пиннит ничего.**
`evidence/runs/eval-r9-v2c/acceptance-150.json:1-57` — 57 строк, ключей `pins`, `health`, `checkpoint`, `tree_hash` нет ни одного (grep: 0/0/0). При этом `evidence/facts/role-model-v1-2026-11-28.json:166-168` подаёт 0,98/0,973 как приёмку лучшего чекпойнта v2c. Отчёт без идентичности чекпойнта и раскладки — справочное число (ADR-083 §5, урок LSN-ebf28aa5); вердикт по нему не выносится.

**W2-AD4-02 (critical). rl4-anchor: пинов нет вообще.**
Прогон известен только по тексту `docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:73` (LR 1e-5, KL β=0,1, стоп по golden). Поиск по репозиторию не находит ни одного файла `rl4`/`rl-4`; в `evidence/budget/` 22 файла, ни одного с `run_ref` rl4. Ни журнала, ни приёмки, ни сметы, ни пина.

**W2-AD4-03 (high). v2d: выход, датасет и seed обучения не запинены.**
`evidence/facts/gpu-runs-2026-11-28.json:40` прямо фиксирует: «выходной каталог и хеш не запинены — риск AD-4». `evidence/budget/axiom-sft-r9-v2d-compact.json:7` ссылается на `train-compact-v1.jsonl + card-compact-v1.json` без sha256. Приёмка `evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json:50-54` пишет изменяемый каталог `sft-checkpoints` и `tree_hash: 834fe52e` (8 hex). Журнала v2d в репозитории нет.

**W2-AD4-04 (high). Валидатор пинов принимает префикс за полный пин.**
`tools/eval_roles.py:491-506`: `build_pins` проверяет только непустоту `checkpoint.tree_hash` и `tokenizer`; длина и формат хеша не проверяются. Поэтому 8-hex `834fe52e` и путь токенизатора дают `missing: []` и `pins.complete: true` (`evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json:76-77`). «complete» в артефакте не означает полноту пина.

**W2-AD4-05 (high). В приёмках n=150 нет хеша токенизатора — только путь.**
`evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json:54`, `evidence/runs/eval-v2e-compact/acceptance-r9-150-compact.json:54`, `evidence/runs/eval-rl3-onpolicy-r9-v2d-full/rl-step-000020-guard-r9-150.json:54` — поле `tokenizer` содержит строку пути; `tokenizer_hash` отсутствует. В журналах v2e и rl3 полный хеш есть, но в артефакт приёмки он не переносится.

**W2-AD4-06 (high). rl3: журнал не пиннит данные и init.**
`evidence/runs/rl3-onpolicy-r9-v2d-full/stage-journal.json:222-224` — `sft_checkpoint.tree_hash: 834fe52e` (8 hex); `:1139-1141` — `inputs.train` и `inputs.golden` только путями, без sha256; полей `decode_guard`/`render` в журнале нет. Итоговый `policy_checkpoint` запинен полностью (`:457-470`), но инициализация и данные — нет.

**W2-AD4-07 (high). Один базовый чекпойнт — два разных tree_hash.**
`evidence/facts/role-model-v1-2026-11-28.json:11` — `c2e7102a…`; `evidence/runs/axiom-sft-r9-v2e/stage-journal.json:135` — `feda38cc…`; расхождение уже отмечено в `evidence/facts/gpu-runs-2026-11-28.json:40`. Пока у `axiom-40m/step-00001221` два пина, утверждение «обучено от той же базы» недоказуемо.

**W2-AD4-08 (high). Журнал v2e сам объявляет smoke, но чекпойнт используется как полный.**
`evidence/runs/axiom-sft-r9-v2e/stage-journal.json:5` — `"scale": "smoke"`; `:103-106` — `not_full_stage`: «СМОУК: стадия исполнена в смоук-масштабе; закрытием стадии в полном объёме не является». При этом 4000 шагов, 2,075 GPU-ч и приёмка n=150 поданы как полноценный результат (`evidence/facts/sft-r9-v2e-result-2026-11-29.json:10-22`). Либо журнал ошибочно помечает полноценный прогон смоуком, либо приёмка опирается на незакрытую стадию.

**W2-AD4-09 (critical). stage_set v2 отсутствует; sft_roles и RLVR ролей не покрыты.**
См. §2.3. `tools/a4_manifest.py:93-102` содержит только `STAGE_SETS["v1"]`; манифест `evidence/a4-skeleton-run-manifest.json:3` — `stage_set_version: "v1"`; `pipeline_complete: true` (`:65`) вычислен по пяти стадиям v1. `docs/adr/ADR-078-stage-set-v2-otdelnaya-stadiya-sft-roles-rolevoy.md:27` объявляет v2 действующим, `:79` требует дельту к `a4_manifest.py`, `docs/specs/SFT-ROLES-STAGE.delta.md:58` требует `pipeline_complete: false`, пока не исполнены остальные стадии v2. Ни `sft_roles`, ни `rl_roles` в манифесте нет.

**W2-AD4-10 (medium). C-072 не покрывает acceptance-файлы.**
`CONSTRAINTS.yaml:952-957`: glob C-072 — `evidence/**/eval-roles-*.json`. Новые артефакты называются `acceptance-*.json` и под правило не попадают. Прямая проверка шаблона C-072: v2c — False (пина нет), v2d/v2e — True. Документарный страж не видит ровно те файлы, по которым выносятся вердикты.

**W2-AD4-11 (medium). Карточка датасета в журнале v2e описывает другую линию сборки.**
`evidence/runs/axiom-sft-r9-v2e/stage-journal.json:33-39` — `dataset_symlink.target` указывает на `roles-v2-s1337/r9/train-compact-v2.jsonl`; `:41-56` — `dataset_card.source` говорит «gb10-shared/datasets/train-compact-v2.jsonl (симлинк; сборка build_sft_v12.sh = v10.1 + v11)», `blocks[0].source` — «<не объявлен>», `license` — «не установлена», `provenance` — «не объявлено». Sha256 при этом совпадает с карточкой `roles-v2`, то есть содержимое, вероятно, верное, но провенанс записи описывает доменный SFT-микс, а не ролевой снапшот. Пин содержимого без провенанса не доказывает, что обучение шло на разрешённом источнике (AD-4/ADR-080).

### 2.3. Manifest A4 и stage_set v2 для ролевого пайпа

`evidence/a4-skeleton-run-manifest.json`:

| Стадия stage_set v2 (ADR-078) | В манифесте | Что это фактически | Покрывает ролевой пайп |
|---|---|---|---|
| `pretrain_checkpoint` | `executed` (`:19-20`, tree `ecab1078…`) | 1 шаг A4-скелета, не 40M-чекпойнт `axiom-40m/step-00001221` | **нет** |
| `spark_inference` | `executed` (`:28-29`) | инференс A4 | нет |
| `rl_environment` | `executed` (`:36-37`, tasks=10, pass=0) | среда A4 | нет |
| `sft` | `executed` (`:45-46`) | доменный SFT, не ролевой | нет |
| `sft_roles` | **absent** | стадии нет в `STAGE_SETS` | **нет** |
| `rl_base_scheme` | `executed` (`:55-56`, 10 шагов) | базовая RL-схема, не RLVR ролей | нет |
| `rl_roles` (RLVR ролей) | **absent** | `run_rl_roles.py` вне манифеста | **нет** |

`pipeline_complete: true` относится только к v1 и не должен читаться как полнота ролевого пайпа. Для ролевого пайпа покрыто **0 из 3** обязательных звеньев: 40M pretrain подменён 1-шаговым A4-чекпойнтом, `sft_roles` отсутствует, RLVR ролей отсутствует. Это ложное доказательство AD-4 при приёмке ролей.

## 3. AD-7 — одна GPU-нагрузка за раз

Правило: `ARCHITECTURE-SPINE.md:60-67`; конкуренция снимается только через реестр локов `~/gb10-shared/.locks`.

### 3.1. Нарушения

**W2-AD7-01 (critical, 28.11). Три заявленные нагрузки одновременно.**
`evidence/facts/gpu-runs-2026-11-28.json:375-401`: `verdict: VIOLATION`, `declared_concurrent`: `sft-r9-v2d-compact` + `serve-8097` (sft_step_1408) + `serve-8098` (sft_step_4000). Активного разрешения на колокацию нет: `evidence/permits` — 0 разрешений, `co-run-axiom-slice` отозван 2026-11-25. Живой `nvidia-smi` не проверен из песочницы (`:398` — NOT-VERIFIED).

**W2-AD7-02 (critical, 29.11). rl4-anchor и прогон 2 на одной карте.**
`docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:73`: «На той же карте в тот же момент шёл прогон `rl4-anchor`… фасад 8095 делится один, `git checkout` в `~/axiom-rl` сменил код под работающей стадией». Прогон 2 упал на шаге 1 (`no_viable_groups`), `golden_before` показал 0,3 вместо 0,92 — мерил чужое состояние. Числа прогона 2 в отчёт не идут. Это и AD-7, и AD-13.

### 3.2. Механизм очереди

В репозитории **нет исполняемой очереди**:

- Ранбук имеет статус «ранбук предложен» — `docs/reviews/GPU-QUEUE-2026-11-28.ru.md:3`.
- Прямая запись: «Очередь `run.lock` — НЕ ЗАВЕДЕНА В АРТЕФАКТАХ» — `docs/reviews/GPU-QUEUE-2026-11-28.ru.md:15`.
- Обёртка `gpuq-run` описана только текстом — `docs/reviews/GPU-QUEUE-2026-11-28.ru.md:163-165`; исполняемого файла в репозитории нет.
- Профиль `cc-gpu` появился в `.arch/swarm/profiles.yaml:21-28`, но без поля `gpu: true`; правило «GPU только cc-gpu» остаётся непроверяемой практикой.
- `tools/check_gb10_single_load.py` — наблюдаемость (OK при 0/1 нагрузке), не мьютекс; `tools/check_colocation_permit.py` проверяет разрешения, не очередь.

**Обязательность.** AD-7 как инвариант обязателен. Механизм очереди — practice `GPU-Q-P1` со статусом `proposed` (`docs/reviews/GPU-QUEUE-2026-11-28.board.jsonl:6`), механической обязательности нет. Утверждение «offer-53 сделано» артефактами не подтверждается: записи Board имеют статусы `open`/`proposed`, runbook — «предложен».

## 4. AD-8 — смета до запуска

Правило: `ARCHITECTURE-SPINE.md:69-77`; смета — `evidence/budget/<run-ref>.json`; отсутствие сметы блокирует запуск; смета, составленная после старта, прогон не открывает.

### 4.1. Прогоны 28–29.11

| Прогон | Смета | Создана | Старт | Порядок | Лимит | Факт | Вердикт |
|---|---|---|---|---|---|---|---|
| sft-r9-v2d | `axiom-sft-r9-v2d-compact.json` | 28.11 20:40 | 28.11 15:41 (MISSION-28:13; журнала нет) | **после старта ~5 ч** | 1.2 | 0,933 reported | **FAIL** |
| sft-r9-v2e | `axiom-sft-r9-v2e.json` | 29.11 04:09:24Z | 29.11 04:30:08Z | до старта 20 мин 44 с | 2.6 | 2,075 measured | PASS по порядку/лимиту; журнал smoke |
| eval v2d compact | `axiom-eval-v2d-compact-r150.json` | 29.11 04:09:24Z | started_at нет; generated_at 04:27:04Z | при ~17 мин старт ≈04:10, запас ~36 с; недоказуем | 0.5 | ~0,28 (17 мин) | PASS по дате; старт не запинен |
| eval v2e compact | отдельной нет; конверт `axiom-sft-r9-v2e.json` | 29.11 04:09:24Z | started_at нет; generated_at 06:42:21Z | родительская смета до SFT-старта 04:30:08Z | 2.6 общий | 0,3 reported | **GAP: нет run-ref** |
| rl3 | `axiom-rl-roles-r9-v1.json` | 29.11 04:09:24Z | 29.11 10:40:34Z | до старта 6 ч 31 мин | estimate 3,0; limit 10,0 | 1,407 по журналу; 3,3 на контур | **FAIL: контур 3,3 > estimate 3,0; журнал пишет 0,0** |
| rl4-anchor | **нет** | — | 29.11 (narrative) | — | — | — | **FAIL** |
| прогон 2 (lr 2e-5) | **нет** | — | 29.11 (narrative) | — | — | — | **FAIL** |

### 4.2. Нарушения AD-8

**W2-AD8-01 (critical). Смета v2d — после старта и не проходит preflight.**
`evidence/budget/axiom-sft-r9-v2d-compact.json:8` — `created_at 2026-11-28T20:40:00+03:00`; `.arch/swarm/MISSION-2026-11-28.md:13` — старт v2d 15:41. При 0,84 с/шаг прогон должен был закончиться до появления сметы. `python3 tools/check_budget_gate.py --preflight axiom-sft-r9-v2d-compact` → FAIL: `budget_method` не ссылается на метод AD-8.

**W2-AD8-02 (critical). rl4-anchor и прогон 2 — без смет.**
`docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:73` подтверждает оба запуска. В `evidence/budget/` 22 файла, ни одного с `run_ref` rl4 или 2e-5. Отсутствие сметы — блокирующее условие запуска (AD-8).

**W2-AD8-03 (high). rl3: журнал пишет `gpu_hours_used=0.0`, план — старая смета; факт 3,3 > оценки 3,0.**
`evidence/runs/rl3-onpolicy-r9-v2d-full/stage-journal.json:210-215`: `plan: evidence/budget/axiom-rl-roles-v1.json` (старая смета 1,5 ч), `gpu_hours_used: 0.0`, `within_limit: true`. `tools/run_rl_roles.py:179` — `BUDGET_PLAN` захардкожен; `:3053-3081` — `budget_block`, `:3073` — `used = 0.0` с комментарием «офлайн-кассета», хотя прогон живой. В смете `axiom-rl-roles-r9-v1.json:5,14,37` — estimate 3,0, spent 3,3, limit 10,0; `stop_rule:9` содержит одновременно «потолок 3,0» и «потолок 10».

**W2-AD8-04 (medium). У приёмки v2e compact нет отдельной сметы.**
`evidence/budget/axiom-sft-r9-v2e.json:7` включает приёмку в stop_rule, но отдельного `evidence/budget/axiom-eval-v2e-compact*.json` нет. Расход 0,3 GPU-ч учтён только в `docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:6`.

**W2-AD8-05 (medium). Зелёный C-041 не покрывает ни один прогон 28–29.11.**
`tools/check_budget_gate.py:67` — `DECLARED_RUN_REFS` из 5 исторических имён; `--verify` печатает PASS по ним и не видит v2d/v2e/eval/rl3/rl4. `--preflight`: v2d FAIL, v2e PASS, eval v2d PASS, rl3 PASS. Зелёный гейт стоимости при непроверенных сметах — ложное доказательство AD-8.

**W2-AD8-06 (low). Учёт GPU-часов расходится.**
`docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:6` суммирует 0,3 + 2,08 + 0,3 + 0,23 ≈ 2,9; `evidence/facts/rlvr-onpolicy-2026-11-29.json:115-120` фиксирует `rlvr_total_spent: 3.3` при лимите 10. Разные итоги одного контура не позволяют сверить факт с лимитом без ручного разбора.

## 5. AD-12 — eval-набор чист до вердикта

Правило: `ARCHITECTURE-SPINE.md:102-109` — без `leak_check` число справочное, вердикт не выносится.

**W2-AD12-01 (critical). Пересечение golden∩train не измерено, а вердикты n=150 вынесены.**
`data/datasets/roles-v2/overlap-report.json:35-36`: `status: not_measured`, `reason: «golden не смонтирован: пересечение golden∩train не измерялось»`. `data/datasets/roles-v2/r9/card.json:35-41` — `golden: null`, `status: not_mounted`; `:260-261` — та же причина; `:360` — `train_only_golden_not_mounted`. `data/datasets/roles-v2/manifest.json:17-18,63` — `golden.status: not_mounted`. Приёмки v2d/v2e сгенерированы 29.11 (`evidence/runs/eval-v2d-compact/acceptance-r9-150-compact.json:6`; `evidence/runs/eval-v2e-compact/acceptance-r9-150-compact.json:6`) и несут вердикт FAIL, но не `leak_check`. Число «0» не доказано ни для v1, ни для v2; это обещание, не артефакт.

**W2-AD12-02 (high). verify-clean считает `not_measured` успешной проверкой.**
`evidence/runs/roles-v2-s1337/verify-clean.json:52-55` — `golden.mounted: ok=true, details=not_mounted`; `:67-69` — `overlap.status: ok=true, details=not_measured`; итоговый `status: ok`. Страж снапшота не отличает «проверено и чисто» от «не проверялось» и разрешает приёмку без AD-12.

**Что в порядке.** Инструмент `check_eval_leak` предметен: `--selftest` краснеет на подстроке и 12-граммовом окне, зеленеет на чистой паре (8 проверок). Проблема не в инструменте, а в отсутствии прогона на реальном golden. Пересчитать из песочницы невозможно: датасеты снапшота не смонтированы (в `data/datasets/roles-v2/` только карточки) — **не проверено из песочницы**.

## 6. AD-13 — живой прогон эксклюзивно захватывает чекаут

Правило: `ARCHITECTURE-SPINE.md:111-118` — между запуском пакета и финальным коммитом в дереве нет чужих правок; параллельные работы — только через worktree-изоляцию.

**W2-AD13-01 (critical). Два прогона в одном чекауте и на одном фасаде.**
`docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:73`: rl4-anchor и прогон 2 делили `~/axiom-rl` и фасад `:8095`; `git checkout` сменил код под работающей стадией. Прогон 2 упал на шаге 1 и мерил чужое состояние (`golden_before` 0,3 вместо 0,92). `evidence/runs/rl3-onpolicy-r9-v2d-full/stage-journal.json:22` подтверждает `base_url: http://127.0.0.1:8095/v1`. Эксклюзивного захвата чекаута не было.

**W2-AD13-02 (high). Лок кампании объявлен, но артефакта захвата нет.**
`docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md:75` называет лок-файл `~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock`, но в `evidence/` нет ни лока, ни owner-файла, ни записи о взятии/освобождении. Захват недоказуем; правило «одна карта — одна стадия» остаётся процедурным пожеланием.

**W2-AD13-03 (medium). Для RL-чекпойнтов keep_last не объявлен.**
`tools/run_rl_roles.py:3900-3913` — каталог чекпойнтов, но политики хранения нет (`grep keep_last` — 0 совпадений). Журнал rl3 фиксирует только итоговый `policy_checkpoint` (`evidence/runs/rl3-onpolicy-r9-v2d-full/stage-journal.json:457-470`), промежуточные `step-0000NN` не описаны. Для v2e, наоборот, `keep_last=3` соблюдён: `evidence/runs/axiom-sft-r9-v2e/stage-journal.json:164-180` — 20 сохранённых, 18 удалённых (200–3400), остались 3600/3800/4000; каталог `sft-ckpt-v2e` изолирован, дефект 28.11 не воспроизведён.

## 7. AD-10 — стражи предметны?

Правило: `ARCHITECTURE-SPINE.md:86-99` — каждый AD-инвариант имеет ≥1 поведенческого стража; мутант должен валить стража. Проверены пять названных стражей.

| Страж | Мутантный тест (файл:строка) | Что доказывает | Прогон |
|---|---|---|---|
| `check_eval_leak` | `tools/tests/test_check_eval_leak.py:63` (подстрока), `:77` (12-граммовое окно), `:196` (токенный источник) | мутант → exit 1/LEAK; чистая пара → 0 | `--selftest`: PASS, 8 проверок |
| `check_reward_isolation` | `tools/tests/test_check_reward_isolation.py:326` (импорт судьи), `:347` (LLM-клиент), `:357` (внешний HTTP), `:451` (нет контура) | мутант → VIOLATION; нет контура → NOT_VERIFIED | живой прогон: PASS, 0 нарушений; встроенного `--selftest` нет |
| `check_run_heartbeat` | `tools/tests/test_check_run_heartbeat.py:30` (упавший без следа), `:45` (протухший heartbeat), `:60` (пустой каталог), `:66` (без phase) | каждый мутант → Finding | `--selftest`: 9/9 |
| `check_run_env_pin` | `tools/tests/test_check_run_env_pin.py:33` (нет preallocate), `:39` (autotune строкой), `:45` (нет backend) | мутант → UNPINNED | `--selftest`: 7/7 |
| `check_merge_discipline` | `tools/tests/test_check_merge_discipline.py:46` (merge без Reviewed-by/Verdict) | мутант → NO_REVIEW | `--selftest`: 4/4 |

**Вердикт: по пяти названным стражам нарушений нет.** Отсутствующих мутантных тестов не найдено. Оговорка: pytest не установлен, поэтому pytest-файлы не исполнялись; для четырёх стражей прошли встроенные selftest, для `check_reward_isolation` — живой прогон PASS и статический разбор мутантных тестов. Смежные дыры (`check_budget_gate`, `verify-clean not_measured=ok`, `build_pins` без проверки длины хеша) вынесены в AD-4/AD-8/AD-12, а не в AD-10.

## 8. AD-2 — вердикт механический, не модельный

Правило: `ARCHITECTURE-SPINE.md:21-27` — LLM-судья никогда не в контуре награды; страж C-039 — `tools/check_reward_isolation.py`.

**Нарушений нет.** Доказательства:

- `tools/run_rl_roles.py:64-65` прямо фиксирует: «Судейская модель (LLM) и внешние API в контур награды не вводятся (AD-2/C-039)».
- `tools/run_rl_roles.py:373-456` — `reward_r9`/`reward_r4`/`reward_r2` считают награду по механическим валидаторам `eval_roles` (структура, статус, `step:`-ссылки, allowlist R2); масштабирования награды нет.
- `tools/run_rl_roles.py:457-479` — `grade_content` вызывает `eval_roles.parse_content` и `reward_*`; никакого модельного вызова.
- `tools/run_rl_roles.py:861-870` — `HTTPProvider` — транспорт роллаутов к фасаду, не оценка.
- `tools/eval_roles.py:72-87` — импорты stdlib + `role_render`, без LLM-клиентов; `:898-931` — `valid_r9_contract`/`valid_r4_item`/`valid_r2_call` — структурные проверки.
- `python3 tools/check_reward_isolation.py` → **PASS**, 0 нарушений; 6 судейских модулей найдены только в тестовых копиях `evidence/rl-smoke-20261022/...` и вне контура награды.

## 9. Что изменилось с аудита 28.11

- Появился полный пин v2e: tree_hash, sha256 датасета и токенизатора, seed, base manifest, config_sha256 (`evidence/runs/axiom-sft-r9-v2e/stage-journal.json`).
- `eval_roles.py` теперь пишет `pins` в acceptance-артефакты (v2d/v2e/rl3-step20); старый v2c-артефакт остался без пинов.
- v2e получил изолированный каталог `sft-ckpt-v2e`; `keep_last=3` удалил только свои шаги — дефект 28.11 не воспроизведён.
- Все пять названных стражей AD-10 имеют мутантные тесты; ранее покрытие было неполным.
- Появился профиль `cc-gpu`, но без `gpu: true`; `gpuq-run` и `run.lock` в репозитории так и не появились.
- Новые сметы v2e/eval-v2d/rl-roles-r9 проходят preflight, кроме v2d; C-041 `--verify` по-прежнему видит только 5 исторических прогонов.

## 10. Доска роя

Прямого MCP-доступа к доске в этом адаптере нет (`.arch-handoff/AGENTS.md`: «подтверждённого host-side MCP нет: используй доску, вшитую в задание; публикацию выполнит архитектор»). Машинные записи — в `docs/reviews/W2-INVARIANTS-2026-11-29.board.jsonl`; их можно влить в `.arch/swarm/board.jsonl` как есть.

| ID | Тип | Severity | Заголовок | Инвариант |
|---|---|---|---|---|
| F-W2-01 | finding | critical | Приёмка v2c n=150 без пинов | AD-4 |
| F-W2-02 | finding | critical | rl4-anchor: нет журнала/приёмки/сметы | AD-4/AD-8 |
| F-W2-03 | finding | critical | stage_set v2 отсутствует; sft_roles/RLVR не покрыты | AD-4/AD-10 |
| F-W2-04 | finding | critical | 29.11: rl4-anchor + прогон 2 на одной карте | AD-7/AD-13 |
| F-W2-05 | finding | critical | v2d смета после старта; rl4/прогон 2 без смет | AD-8 |
| F-W2-06 | finding | critical | golden∩train = not_measured, вердикты вынесены | AD-12 |
| F-W2-07 | finding | high | Пин-валидатор принимает префикс; rl3 used=0.0 | AD-4/AD-8 |
| F-W2-08 | finding | high | Один базовый чекпойнт — два tree_hash | AD-4 |
| P-W2-01 | practice | high | Пин — только полный вычисленный хеш | AD-4 |
| Q-W2-01 | question | medium | Какой tree_hash канонический для step-00001221? | AD-4 |
| Q-W2-02 | question | medium | scale=smoke в v2e — намеренно или дефект? | AD-4 |
| Q-W2-03 | question | medium | offer-53 «сделано» или «предложено»? | AD-7 |

## 11. Команды и выводы (воспроизводимость)

```bash
python3 -m json.tool evidence/facts/w2-invariants-2026-11-29.json > /dev/null   # OK

python3 tools/check_reward_isolation.py
# PASS — награда считается из артефактов, судья вне контура; 0 нарушений

python3 tools/check_eval_leak.py --selftest        # PASS, 8 проверок
python3 tools/check_run_heartbeat.py --selftest    # 9/9 сценариев
python3 tools/check_run_env_pin.py --selftest      # 7/7 сценариев
python3 tools/check_merge_discipline.py --selftest # 4/4 сценария

python3 tools/check_budget_gate.py --verify
# PASS — только 5 исторических прогонов; ролевых 28–29.11 в списке нет

python3 tools/check_budget_gate.py --preflight axiom-sft-r9-v2d-compact
# FAIL: budget_method не ссылается на метод AD-8

python3 tools/check_budget_gate.py --preflight axiom-sft-r9-v2e            # PASS
python3 tools/check_budget_gate.py --preflight axiom-eval-v2d-compact-r150 # PASS
python3 tools/check_budget_gate.py --preflight axiom-rl-roles-r9-v1        # PASS

grep -c '"pins"' evidence/runs/eval-r9-v2c/acceptance-150.json   # 0
grep -c '"health"' evidence/runs/eval-r9-v2c/acceptance-150.json # 0
grep -c '"checkpoint"' evidence/runs/eval-r9-v2c/acceptance-150.json # 0

spine control check . --baseline .arch-handoff/accept-baseline.json --json \
  --base 3e4eaf14baacf96f87370a34efcfc9f9653dd374
# exit 127: spine: команда не найдена (среда песочницы)
```

## 12. Итог для приёмки

- **AD-4 — FAIL.** Пиннинг улучшился для v2e, но v2c-приёмка unpinned, v2d не запинен, rl4 не имеет артефактов, rl3 частичен, пины принимают префиксы, база имеет два tree_hash, а stage_set v2 отсутствует в коде — ролевой пайп не покрыт.
- **AD-7 — FAIL.** 28.11 — три одновременные нагрузки; 29.11 — rl4-anchor и прогон 2 на одной карте и общем фасаде, прогон 2 невалиден. Очередь не поставлена; `cc-gpu` без `gpu: true`; `gpuq-run`/`run.lock` отсутствуют.
- **AD-8 — FAIL.** Смета v2d после старта; rl4 и прогон 2 без смет; rl3-журнал пишет 0,0 и старый план; C-041 не видит новые прогоны.
- **AD-12 — FAIL.** Пересечение golden∩train не измерено; `not_measured` трактуется как ok; вердикты n=150 вынесены без leak_check.
- **AD-13 — FAIL.** Два прогона в одном чекауте/фасаде, код сменён под работающей стадией; лок кампании только в прозе; keep_last для RL не объявлен.
- **AD-10 — нарушений нет** по пяти названным стражам: у каждого есть мутантный тест; четыре selftest прошли, reward isolation — живой PASS.
- **AD-2 — нарушений нет**: награда RLVR механическая, LLM-судья в контуре отсутствует.

Финальный JSON-контракт — в ответе исполнителя; машинные детали — в `evidence/facts/w2-invariants-2026-11-29.json`.
