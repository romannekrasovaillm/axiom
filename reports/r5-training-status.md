# Axiom R5 / GB10 — статус обучения и разрывы с PROMPT

Срез: **2026-12-20 17:09 UTC** (14:09 на `spark-44c3`). Тип: `generated_fact`; приоритеты и план — **[inferred]**. Живые процессы, чекпоинты и данные не изменялись.

## Короткий итог

**Looped-претрейн идёт; R5 Recall/AttnRes ещё не обучается.** Сейчас завершён шаг **1831**, последний подтверждённый полный checkpoint — **1830**. До планового шага 2495 остаётся 664 шага, при текущем темпе ориентировочно **79 часов**. R5-watchdog ждёт checkpoint 1900, но его сценарий запуска **не готов к доказательному эксперименту**: есть checkpoint-race, train/test leakage, несуществующие eval-аргументы, отсутствует generation-driver, а Recall сравнивается с контролем с другим градиентным путём.

Утверждать «маленькая модель всех порвала» пока нельзя. Есть сильный fixture-сигнал SFT и работающие R5-примитивы, но нет свежего независимого результата R5, полного GB10 A/B и production-quality доказательства.

## Фактический статус обучения

| Параметр | Проверенное состояние |
|---|---|
| Хост | `spark-44c3` / `10.55.0.2`, NVIDIA DGX Spark GB10 |
| Активная нога | `looped-unit.service`, `looped-watchdog.service`; обе `active` |
| PID обучения | 2390, состояние `running` |
| Run dir | `spark-44c3:/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped` |
| Последний шаг | **1831**; heartbeat `2026-12-20T17:09:13Z` |
| Последняя метрика | loss **2.918209**, LR `0.0002019726`, 440.60 с/шаг, **594.97 tok/s** |
| Среднее последних 100 шагов | loss **3.044012**, медиана **430 с/шаг**, **609.47 tok/s** |
| Токены | `479 985 664`; цель по текущей команде — 2495 шагов, около 654 млн токенов |
| Остаток | 664 шага; оценка **~79 ч** по медиане последних 100 шагов |
| Численное здоровье | NaN/Inf в `metrics.jsonl` не найдены; градиентный clip в сохранённых строках не срабатывал |
| Последний целый checkpoint | `checkpoints/step-00001830`; cursor, meta и оба `commit_success.txt` подтверждены |
| Restore | **не проверялся** в этом срезе; наличие файлов не равно успешному restore |
| GPU на предыдущем снимке | 96% util, **88 °C**, 51–55 W; процесс занимал около 8.8 GiB |
| R5 | `axiom-r5-watchdog.service active`, ждёт `keep/step-00001900`; R5 output и R5 loss отсутствуют |
| До переключения на R5 | От 1831 осталось 69 шагов, ориентировочно 8–8.5 ч плюс до 10 минут опроса |

**Важно:** watchdog остановит текущую ногу не на 2495, а на 1900, если его не заменить проверенным пакетом. Это соответствует прежнему решению владельца о переключении, но текущая реализация переключения имеет P0-дефекты.

### Что уже доказано по качеству

- Historical SFT soup3/s1337: facade **0.9847** против **0.7710** hard1 baseline; raw accuracy **0.8702** против **0.7023**. Но это fixture с дублями/near-duplicates и выбранным лучшим seed, **не fresh holdout**.
- Historical 1665: `ntp_onpad=2.492253`, PMI 51.2%. Это не доказательство downstream/L3 качества CPT-1730 или будущего R5.
- Hybrid router на небольшой несвежей выборке: worst seed 0.9237 → 0.9621, но n=47/10 и calibration недостаточна.
- Fresh general-quality защита на 12 подготовленных документах есть, но она не свежая и не заменяет независимый R5 test.

## Что уже реализовано и проверено CPU-тестами

- Looped core, Recall, cross-loop AttnRes, SFT mixture глубин и intermediate boundary norm присутствуют в R5-коде.
- `net/tests/test_looped.py`: **54 passed, 1 skipped**.
- `tools/tests/test_sft_loops.py`: **30 passed**.
- `tools/tests/test_r5_mirror_pairs.py`: **11 passed**.
- Это unit/import/smoke доказательства, **не** full-size k1 parity, не B1/B2 generation и не качество на GB10.

## Чего не хватает

### P0 — закрыть до остановки looped-ноги и запуска R5

1. **Checkpoint commit + restore вместо гонки каталога.** Сейчас `watch_r5.sh` ждёт лишь появление `keep/step-00001900`, а каталог создаётся до записи params/opt/meta/cursor. Нужны cursor `step==1900`, оба `commit_success`, полный manifest и успешный dry-run restore. Ошибка/timeout ⇒ ногу не останавливать.
2. **Независимый train/dev/test.** Все 300 записей SFT train породили 1024 mirror-пары: 123 source-файла разделены на 98 dev + 25 test, train=0. Текущий mirror разрешён только как transformed-train sanity. Нужен disjoint split по source family и текстовым near-duplicates; test не открывать для подбора гиперпараметров.
3. **Настоящий generation + scoring.** `r5_mirror_eval.py` принимает готовые predictions; B1/B2/A+ generation отсутствует. Нужен frozen full-forward driver с full-roles AE/tokenization, raw predictions и manifest SHA/config/tokenizer/data. Gold/facade не должен подменять ответ модели.
4. **Исправить eval CLI и запретить заглушки.** Живой watchdog передаёт `eval_roles.py` несуществующие `--ckpt-dir/--data/--out`, а mirror eval запускает только с `--help`. `DONE` допустим только после фактических eval-артефактов для A, B1, B2 и A+.
5. **Убрать gradient confounding.** Recall/AttnRes принудительно используют full BPTT; F без них может остаться на TBPTL-1. Для вывода о Recall нужен F-full против D-full и согласованные AttnRes-контроли. TBPTL-1 оставить отдельной абляцией.
6. **Исполнить протокол, а не выдать smoke за победу.** Текущий план — один seed 1337, A/B по 200 шагов и A+ 250 без time-match. PROMPT требует time-matched A/A+, B1/B2, три paired seed, затем C/D/F и необходимые H/E/G. Сокращённый запуск допустим только с меткой `SMOKE` и без Positive/Negative verdict.
7. **Единый exact SHA и чистая доказательная цепочка.** Full-scale parity PASS относится к другому SHA и k=1. Нужны полные SHA256 base/config/tokenizer/data/optimizer, exact remote tree, свежие tests/fitness и full-size parity до quality-run.

### P1 — закрыть для надёжного результата и повторения

- **Atomic SFT checkpoints:** сейчас export удаляет прежний checkpoint до подтверждения нового. Нужны versioned generation + atomic cursor/rename; прежний валидный checkpoint сохраняется до commit.
- **Resume equivalence:** тест uninterrupted 8 шагов против stop/resume на 3: per-microbatch k, loss sequence, params/opt digests и data cursor. GPU bitwise determinism отдельно не утверждать без повторного run.
- **Elastic-k и decode:** K={1,2,3,4} с фактическим k-счётчиком и bounded memory; текущий decode/GGUF не доказывает Recall/AttnRes. Не делать serving claim до профиля.
- **Свежая blind SFT-оценка:** не менее 100 новых нетоксичных проб, stratified split и source-disjoint lineage; fresh label policy, raw/facade/strategy со строгими критериями RUBRIC.
- **Реальный profile:** минимум 32 consecutive measured step для A/B, фактические токены по типам глубины, optimizer/checkpoint/eval учитывать в GB10-часах.
- **Температура:** 88 °C при 96% util зафиксировано; перед длинной R5-серией проверить throttle/thermal telemetry и не выдавать это за независимую модельную метрику.

## План доведения до ума

1. **Инженерный допуск (A4), без GPU-качества:** завершить два запущенных code-harness прогона, повторить CPU tests, dry-run всех CLI, restore checkpoint, leakage gate, exact SHA manifest. Живой watchdog не заменять до этих проверок.
2. **SMOKE на GB10:** только после допуска; короткая серия проверяет обучение/сохранение/eval, но не решает вопрос полезности Recall.
3. **Полный paired-эксперимент:** A/B1/B2/A+ в seed order 1337 → 42 → 7, равный wall-clock, затем matched C/D/F и conditional H/E/G. Primary: paired mirror и NTP/k1/k2, raw vs verifier отдельно, доверительные интервалы и все нулевые результаты.
4. **Свежая оценка качества:** новый blind holdout, CPT downstream/L3, elastic-k и fresh general-quality. Только после этого рассматривать router calibration/promotion; release пока HOLD.
5. **Отчёт:** `REPORT_Looped_Axiom_R5_GB10.md` с plan, manifest, config, run logs, paired raw results, скоростью, checkpoint integrity и явным списком непроверенных веток.

## Рой агентов

### Исследовательская волна — завершена

| ID | Направление | Результат |
|---|---|---|
| `sa-20261220-195730-00-3687583-0` | Runtime GB10 | DONE; подтвердил активную looped-ногу, checkpoint 1830 и отсутствие R5 output. Отчёт `reports/swarm/r5-runtime-gb10.md` |
| `sa-20261220-195730-01-3687583-0` | Полный PROMPT gap-аудит | DONE; 48 пунктов: 8 DONE / 28 PARTIAL / 11 GAP / 1 NOT VERIFIED. Отчёт `reports/swarm/r5-prompt-gap.md` |
| `sa-20261220-195730-02-3687583-0` | Качество и eval | DONE; отделил historical fixture signal от fresh holdout, задал 5 accept/reject экспериментов. Отчёт `reports/swarm/r5-quality-eval.md` |
| `sa-20261220-195730-03-3687583-0` | Код и воспроизводимость | DONE; вердикт NOT READY, нашёл checkpoint-race, невалидный eval, tokenizer mismatch, atomicity/resume/elastic-k пробелы. Полный отчёт получен через `subagent_result`; отдельный файл агент не создал |
| `sa-20261220-195730-04-3687583-0` | Recipe/frontier | DONE; выделил gradient confounding и mirror leakage, предложил matched Recall/norm/fixed-k эксперименты. Отчёт `reports/swarm/r5-recipe-frontier.md` |

### Инженерная волна — запущена в фоне, результат ещё НЕ проверен

Оценка значимости (A2): **Standard, score 2** (`new_component`, `data_contract_change`). До реализации создан **ADR-092 Proposed**, commit `ee920cfa` в изолированной Axiom-ветке. Readiness: **CONCERNS** — именно найденные P0 являются предметом исправления; разрешены только новые изолированные файлы и CPU-тесты, не живой запуск.

| ID | Исполнитель | Поручение и границы |
|---|---|---|
| `hr-20261220-200931-05-3687583-0` | `claude-code` | Fail-closed preflight/orchestrator: полный checkpoint+restore до stop, disjoint-data gate, exact hashes, полный/обязательно маркированный SMOKE protocol, реальные eval artefacts. Никаких ssh/systemctl/обучения. **RUNNING** |
| `hr-20261220-200932-06-3687583-0` | `claude-code` | Frozen full-forward mirror generation A/B1/B2/A+, full-roles tokenization, raw predictions и scorer integration; CPU tiny/fake tests. Никаких GB10/ssh/обучения. **RUNNING** |

Рабочая изолированная копия: `/home/roman/jev-slm/.arch-harness/worktrees/axiom-r5-hardening`. После завершения нужны `subagent_result` по обоим ID, проверка автокоммита/тестов/границ и отдельный merge. **В живой `watch_r5.sh` ничего не устанавливалось.**

## Доказательства

Первичные источники и проверенные снимки:

1. PROMPT: `/home/roman/.arch-harness/state/attachments/s1/1-PROMPT_Looped_Axiom_Recall_AttnRes_R5_GB10.md.txt`, 150 строк; §§3–7 задают generation, матрицу, seeds, paired test, checkpoints, profile и budget.
2. Живой runtime: `spark-44c3:/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/{heartbeat.json,metrics.jsonl,journal.json,checkpoints/cursor.json}`; свежий heartbeat шага 1831 и последняя строка metrics получены прямым SSH-read.
3. Checkpoint 1830: `checkpoints/step-00001830/{meta.json,params/commit_success.txt,opt_state/commit_success.txt}`; restore не выполнялся и не выдаётся за проверенный.
4. R5 automation: `spark-44c3:/home/roman/gb10-shared/runs/axiom-looped-r5/{watch_r5.sh,reproduce.sh,PLAN,watcher.log}`; `r5_mirror_eval.py --help` выполнен, `eval_roles.py --help` подтвердил несовместимость аргументов.
5. Mirror lineage: `/home/roman/archspine-axiom-test/looped-r5/mirror/manifest.json` — `train_records: 300`, `source_files: 123`, `split_mapping.dev: 98`, `split_mapping.test: 25`, `closed: true`.
6. CPU tests фактически запущены на PC с `JAX_PLATFORMS=cpu`: 54 passed/1 skipped; 30 passed; 11 passed. Первый совмещённый pytest-запуск дал collection collision двух `conftest`; тесты затем запущены раздельно и прошли — это не скрытый FAIL модели.
7. ADR: `/home/roman/jev-slm/.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-092-r5-fail-closed-orkestraciya-i-nezavisimaya.md`, commit `ee920cfa`, статус Proposed.

Проверка отчёта: файл существует, содержит фактический runtime, разделы пробелов/роя и ссылки на `PROMPT_Looped_Axiom_Recall_AttnRes_R5_GB10.md`.

## Незакрытые вопросы и допущения

- 2495 считается конечным шагом текущей looped-команды по `--steps 765` и resume-точке; это не означает, что владелец обязан дожидаться её вместо R5.
- ETA примерная: стоимость шага варьируется с composition loops; для R5 нельзя переносить looped tok/s напрямую.
- Не проверены: restore 1830, полный training-state hash, fresh R5 quality, B1/B2 generation, atomic crash recovery, elastic-k и реальный throttle impact.
- Результаты двух инженерных агентов ещё не получены; их запуск не равен исправлению. Живой watchdog остаётся прежним и содержит описанные P0.
- Подписи/решения человека: перевод ADR-092 из Proposed, merge результатов code-harness и замена живого watchdog. Текущий ход этих действий не выполнял.
