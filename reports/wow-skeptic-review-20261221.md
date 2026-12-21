# Независимая ревизия wow-демо AXIOM — 2026-12-21

**Статус:** auditor_draft (self-graded), независимое read-only ревью. Новые обучение и inference не запускались; другие файлы не изменялись. Проверены демо-пакет, сырые per-window/per-row результаты и существующие отчёты. Дополнительно пересчитаны парные разницы CE и точности SFT.

## 1. Вердикт

Защитимый рассказ есть, но это пока **«работающий 199M research-контур, честный отрицательный elastic-k результат и сильный исторический SFT-сигнал»**, а не «looping улучшил модель» и не «модель понимает архитектуру». Текущий пакет уже правильно отказывается от доказательства «вау-качества» и прямо называет pretrain ≠ SFT (`reports/axiom-wow-demo-20261221.md:3-5`, `reports/axiom-wow-demo-20261221.md:50-54`, `reports/axiom-wow-demo-20261221.md:65-73`). Эту честность надо сохранить, но вынести ограничения из сносок в главный сюжет.

## 2. Пять самых сильных доказательств ценности

### S1. Один текущий checkpoint действительно прогнан на k=1/2/4, с сырыми окнами и стоимостью

Для `step-00001850` сохранены параметры, разбиение слоёв, 24 окна × 255 предсказываемых токенов, CE каждого окна и CPU-время (`reports/wow-eval-k-20261221.json:2-28`, `reports/wow-eval-k-20261221.json:271-279`). Это доказывает работоспособность механики variable-k и измеримость её цены, а не полезность дополнительных проходов.

Независимый пересчёт `per_seq`: k=2 хуже k=1 на **21/24** окон, k=4 — на **24/24**; средние ΔCE совпали с отчётом (+0,024811 и +0,146056). Парный bootstrap по 24 окнам (20 000 resamples, seed 20261221) дал 95% CI ΔCE **[+0,0145; +0,0339]** для k=2 и **[+0,1252; +0,1669]** для k=4. Сырые строки, а не только средние, делают отрицательный вывод особенно убедительным (`reports/wow-eval-k-20261221.json:29-269`).

### S2. Есть реальный длительный training/runtime и штатное восстановление, не только unit-модель

На GB10 зафиксированы 199M-модель, около 480M токенов, медиана 609 tok/s, конечные loss без NaN/Inf и целые Orbax-checkpoints (`reports/r5-training-status.md:13-27`). После остановки нога восстановилась с `step-00001840`, пересчитала незакоммиченные шаги и продолжила с прежним темпом (`reports/r5-training-resumed-20261221.md:12-21`). Для checkpoint 1840 также зафиксированы commit-маркеры и ранее пройденный CPU restore/forward/gradient parity (`reports/r5-training-stopped.md:12-20`). Это сильное доказательство **операционной выполнимости**, но не downstream-качества.

### S3. Исторический SFT recipe даёт большой парный эффект на реальных per-row predictions

На одном 131-row fixture: soup3/s1337 — 129/131 think-stripped и 114/131 raw, hard1 baseline — 101/131 и 92/131 (`training/results/deep1665/eval_tune1463_soup3_tokDS.f32h.json:1-10`, `training/results/deep1665/eval_ax199-hard1-s1337_prod.f32h.json:1-10`). Независимый пересчёт rows подтвердил эти количества и совпадение порядка ID. Сохранённый разбор даёт 28 исправлений кандидатом против 0 baseline, McNemar p=7,45e-9 и кластерный bootstrap Δ=+21,31 п.п., 95% CI [+10,77; +32,87] п.п. (`reports/swarm/r5-quality-eval.md:23-38`). Это лучший имеющийся task-level сигнал ценности **recipe**, но не fresh holdout и не результат текущего looped-checkpoint.

### S4. Rule+model cascade улучшает тот же исторический fixture на трёх seeds

Текущий первичный отчёт содержит три seeds, per-task inputs, paired bootstrap и явную политику маршрутизации (`training/results/hybrid_router_v2_soup3_3seed.md:5-25`). На carve-out mean accuracy растёт с 0,954 model-only до 0,987 hybrid v2; парная Δ к лучшему из rules/model +3,3 п.п., 95% CI [+1,5; +5,1] п.п. (`training/results/hybrid_router_v2_soup3_3seed.md:27-44`). По seeds hybrid mean=0,9873, min=0,9771 (`training/results/seed_stability_soup3_3seed.md:44-48`). Ценность — практический способ сочетать детерминированные правила и модель; calibration/release-quality этим не доказаны (`reports/swarm/r5-quality-eval.md:63-70`).

### S5. Full-scale k=1 parity оформлен как настоящее инженерное доказательство

На immutable checkpoint 1730 и конкретном code commit пройдены 271 проверка: forward 16, decode 19, gradient 243; зафиксированы tolerances, checkpoint/environment hashes и `actual_loops=1` (`artifacts/axiom-dory-production/full-scale-parity.json:2-43`). Логи подтверждают 18/18 actual-k и 37/37 decode-guard tests (`artifacts/axiom-dory-production/actual-k-tests.log:1-2`, `artifacts/axiom-dory-production/decode-guard-tests.log:1-2`). Это защитимый пример качества инженерного контура; сам артефакт честно исключает downstream quality и production (`artifacts/axiom-dory-production/full-scale-parity.json:43`).

## 3. Что доказано, а что нет

### Доказано

- На текущем checkpoint variable-k исполняется и измеряется; при увеличении k на этом срезе CE и время ухудшаются.
- Исторические SFT/router артефакты содержат большой внутренний fixture-сигнал с per-row данными и paired-статистикой.
- Отдельная старая ревизия имеет полный k=1 engineering parity; обучение и resume на GB10 реально работают.

### Не доказано

- Что k>1 улучшает качество, сохраняет его при меньшей стоимости или пригодно для serving.
- Что текущий `step-00001850` лучше исходного checkpoint на ролях, свежем holdout или внешних задачах.
- Что генерации доказывают понимание ADR; что R5/Recall/AttnRes обучены и полезны; что продукт готов к production. Это согласуется с итоговым разделением фактов и гипотез в независимой оценке (`reports/swarm/r5-quality-eval.md:84-90`).

### W1. Ужесточить главный тезис elastic-k: сейчас k=1 доминирует, а не «глубина по требованию бесплатна»

k=2 тратит 1,43× времени k=1, k=4 — 2,39×; при этом CE растёт (`reports/wow-eval-k-20261221.json:20-27`, `reports/wow-eval-k-20261221.json:271-275`). Поэтому dial k нельзя подавать как выигрышный compute-control. Рекомендуемая формулировка: **«механика работает; на step-1850 дополнительные проходы систематически вредят CE и замедляют CPU inference; это negative control и диагностический инструмент»**. Существующий текст это признаёт, но вывод должен стоять в заголовке демо, а не только под таблицей (`reports/axiom-wow-demo-20261221.md:32-35`).

### W2. Убрать генерации из доказательства доменного понимания

Шесть примеров — лишь по 12 greedy-токенов продолжения обрезанных ADR (`reports/wow-demo-examples-20261221.jsonl:1-6`). ADR-004 повторяет конец самого prompt «стадия Jev никогда не разрешает…», ADR-005 — только что показанные CPU/RAM/GB, ADR-001 — фразу из контекста (`reports/wow-demo-examples-20261221.jsonl:1`, `reports/wow-demo-examples-20261221.jsonl:4-5`). Локальное копирование объясняет их не хуже, чем выученное знание домена. Показывать их можно только как raw pretrain/negative control. Для положительного вывода нужны source-disjoint промпты, полноценные ответы, pre-loop/SFT/no-loops baselines и заранее заданный scorer.

### W3. Не называть текущий CE-срез доказанно held-out и самодостаточно воспроизводимым

JSON содержит путь `val-batches/D.bin`, но лишь усечённый SHA `4b61a7a5***`; нет exact code commit, полного dataset/config/tokenizer digest и split-lineage (`reports/wow-eval-k-20261221.json:2-18`). Название каталога `val-batches` само по себе не доказывает отсутствие train overlap. `--check` в сценарии демо проверяет наличие файлов, а не независимость данных или correctness (`reports/axiom-wow-demo-20261221.md:56-64`). Перед показом добавить полные SHA, commit/environment, индексы окон и машинный leak/split manifest.

### W4. Жёстко разделить checkpoint/code/dataset между доказательствами

Текущий elastic-k — step-1850; SFT сравнение — другие historical recipes; full parity — step-1730 и commit `574855dd`, k=1 (`artifacts/axiom-dory-production/full-scale-parity.json:4-6`, `artifacts/axiom-dory-production/full-scale-parity.json:25-28`). Независимый отчёт прямо предупреждает, что parity не переносится на текущий R5 SHA (`reports/swarm/r5-recipe-frontier.md:13-16`). На каждом слайде нужна строка **checkpoint / code SHA / dataset SHA / k / train-vs-eval status**; иначе сумма правдивых результатов создаст ложное впечатление одной доказанной модели.

### W5. Сверить противоречащие сводки перед использованием seed-результатов

В обзоре качества для seeds 2027/31337 raw exact указаны 0,8015 и 0,8473 (`reports/swarm/r5-quality-eval.md:27-30`), тогда как названные первичные JSON сейчас содержат `acc_as_scored` 0,8550 и 0,9084; пересчёт `ok_raw` дал 112/131 и 119/131 (`training/results/deep1665/eval_tune1463_s2027_soup3.f32h.json:1-9`, `training/results/deep1665/eval_tune1463_s31337_soup3.f32h.json:1-9`). Это не меняет главный s1337-эффект, но мешает доверять сводной seed-таблице. До reconciliation публиковать только независимо пересчитанные primary values и приложить per-row hash; отдельно сохранить предупреждение о selection bias и near-duplicates (`reports/swarm/r5-quality-eval.md:32-39`, `reports/swarm/r5-quality-eval.md:55-59`).

## 4. Что сильного уже есть, но демо пропустило

1. **Готовый offline visual wow-demo.** Уже есть Playwright-проверенный HTML с k-dial, Pareto, per-window таблицей, desktop/mobile screenshots, нулём внешних запросов и явным negative-control label (`artifacts/axiom-dory-production/FINAL-REPORT.md:33-41`, `artifacts/axiom-dory-production/wow-validation.json:3-24`, `artifacts/axiom-dory-production/wow-ux-validation.json:3-17`). Его стоит обновить данными step-1850, а не строить показ только вокруг Markdown/JSON.
2. **Новый source-disjoint R5 eval asset.** Аудит PASS: 486 пар, zero overlap по normalized text/source family/source file/record id (`reports/r5-source-split-audit.json:2-24`). Train=300 исходных записей; dev=446 пар, test=40 (`reports/r5-source-split-build.json:30-78`). Это закрывает прежний data-split пробел **как подготовку данных**, но predictions ещё не получены; test содержит лишь 8 исходных records/4 groups, поэтому нельзя выдавать 40 transformed pairs за 40 независимых примеров.
3. **Измеренное доменное обучение базы 1665.** Holdout loss улучшился с 2,633 до 2,492 (−0,142 nat), нет dead experts, а P(eos) на границе документа 0,96–0,998 против ~1e-5 внутри (`training/results/deep1665/REPORT.md:12-20`, `training/results/deep1665/REPORT.md:42-49`). Это более содержательный model-story, чем обрывки ADR. Обязательная противовес-строка: holdout best-effort, leak-check не выполнялся, внешний PMI остаётся на уровне случайности (`training/results/deep1665/REPORT.md:50-59`).
4. **Механистическая диагностика повторов.** На step-1840, 20 окон из пяти доменных файлов, среднее ‖s_t‖/‖x‖=3,221; сохранены значения по каждому проходу и файлу (`reports/boundary-norm-measure-wide-20261221.json:3-12`, `reports/boundary-norm-measure-wide-20261221.json:38-62`). Это хороший следующий слайд «почему исследуем boundary norm», но не доказательство, что norm или nGPT-blend улучшат качество.

## 5. Рекомендуемый показ коллегам

**Название:** «AXIOM 199M: воспроизводимый research-контур и честный negative control looped compute».

1. Открыть матрицу происхождения доказательств; текущий step-1850 и historical step-1730/1665 визуально разделить.
2. Показать обновлённый существующий HTML: 24 per-window точки, ΔCE и wall time; вывод — k=1 доминирует, k>1 пока не promotion candidate.
3. Показать historical SFT head-to-head как «recipe signal на development fixture», с raw и think-stripped метриками и leakage caveat на том же слайде.
4. Raw ADR-генерации оставить в appendix; основное live-демо не строить на 12-токенных продолжениях.
5. Следующий единственный качественный гейт: frozen source-disjoint predictions для текущего checkpoint и matched baselines, paired cluster statistics, полные artifact hashes. До него не обещать fresh generalization, ролевое R5-качество, serving-выигрыш или production.

**Допущение ревизии:** исторические результаты допустимы в одном рассказе только с явной маркировкой «не текущий checkpoint». Если требуется демо исключительно текущей модели, остаются S1/S2 и отрицательный elastic-k результат; положительного downstream wow-доказательства сейчас нет.
