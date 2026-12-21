# AXIOM wow v2 — редактор тезиса для архитекторов

**Статус:** auditor_draft; только редакционный разбор существующего пакета. Новые обучение, inference и метрики не создавались. Ниже «доказано» означает «подтверждено указанным артефактом пакета», а не независимый аудит или production readiness; исходная ревизия также маркирована self-graded (`reports/wow-skeptic-review-20261221.md:3`).

## Редакторский вердикт

Рекомендуемый заголовок: **«AXIOM 199M: проверяемый исторический SFT-сигнал и измеренный negative control looped compute»**.

Главная правка — не склеивать три разных объекта в одну победную историю: historical SFT `deep1665-soup3-1463-tokDS`, pre-loop step1730 и post-loop step1880. SFT-генерации сохранены 2026-12-18 и лишь перепроверены verifier’ом 2026-12-21 (`reports/wow-role-eval-20261221.json:80`); post1880 — промежуточный checkpoint после 150 looped-шагов (`reports/wow-ab-architecture-20261221.json:26`, `reports/wow-ab-architecture-20261221.json:30`). Ревизор прямо требует разделять checkpoint/code/dataset (`reports/wow-skeptic-review-20261221.md:61`).

## Семь более сильных и честных формулировок

### Тезис 1. SFT-сигнал — с двумя метриками, а не с одним красивым процентом

> **«На историческом development fixture из 131 задачи АрхСпайна сохранённые greedy-ответы SFT soup3 приняты исходным verifier’ом в 114/131 случаев в сыром виде и в 129/131 после снятия `<think>`; внутренний SFT baseline — 92/131 и 101/131 соответственно. Это сильный сигнал обучаемости машинно проверяемым контрактам, но не fresh-holdout и не сравнение с внешней SOTA».**

Числа и paired-разница: `reports/wow-role-eval-20261221.json:5`, `reports/wow-role-eval-20261221.json:7`, `reports/wow-role-eval-20261221.json:9`, `reports/wow-role-eval-20261221.json:16`, `reports/wow-role-eval-20261221.json:18`. Baseline: `reports/wow-role-eval-20261221.json:37`, `reports/wow-role-eval-20261221.json:39`. Граница вывода обязательна в той же фразе: 90 уникальных normalized prompts, near-duplicates и selection bias (`reports/wow-role-eval-20261221.json:79`), внешнего SOTA baseline нет (`reports/wow-role-eval-20261221.json:83`).

### Тезис 2. Эффект надо локализовать: прежде всего tool-routing

> **«На think-stripped метрике прирост к внутреннему baseline сосредоточен в маршрутизации инструментов: 98/100 против 70/100. Findings и decision contracts у обеих веток уже насыщены — 16/16 и 15/15. Поэтому результат поддерживает утверждение об улучшенном tool-routing и проверяемых JSON, но не универсальное “понимание архитектуры”».**

Роли кандидата: `reports/wow-role-eval-20261221.json:12`, `reports/wow-role-eval-20261221.json:13`, `reports/wow-role-eval-20261221.json:14`; baseline: `reports/wow-role-eval-20261221.json:41`. Основная метрика не измеряет общее chat-качество (`reports/wow-role-eval-20261221.json:81`). Конкретные проверяемые форматы — маршрут `fitness_check`, finding и contract — видны в `reports/wow-strong-examples-20261221.jsonl:4`, `reports/wow-strong-examples-20261221.jsonl:5`, `reports/wow-strong-examples-20261221.jsonl:6`.

### Тезис 3. Шесть примеров — доказательство целостности проверки, не средняя генерация

> **«Шесть отобранных положительных примеров показывают формат работы: prompt/raw побайтово сверены с историческими eval-артефактами, ожидания взяты из исходных задач, а повторный `sim.verify` принял 6/6. Live inference здесь не выполнялся; примеры не оценивают частоту успеха и не доказывают доменное понимание».**

Два запуска зафиксировали одинаковый stdout валидатора (`reports/wow-reproducibility-20261221.json:65`, `reports/wow-reproducibility-20261221.json:68`, `reports/wow-reproducibility-20261221.json:69`). Сам валидатор проверяет источник prompt/raw/expectations (`reports/validate_wow_strong_examples_20261221.py:106`, `reports/validate_wow_strong_examples_20261221.py:107`, `reports/validate_wow_strong_examples_20261221.py:108`), а JSON разбирает после think-strip (`reports/validate_wow_strong_examples_20261221.py:110`). Все записи прямо маркированы `existing_eval_artifact_not_regenerated` и selected-positive, например `reports/wow-strong-examples-20261221.jsonl:1`.

### Тезис 4. Looped compute — измеренный negative control, а не «эластичный интеллект»

> **«На post1880, 32 общих окна ×128 tokens, k=2 дал ΔCE −0,01419 с 95% CI через ноль, а k=4 ухудшил CE на +0,07120 [+0,04501; +0,09826] и стоил 2,50× warm wall-time. k=4 не promotion/default candidate; k=2 остаётся неопределённой исследовательской гипотезой».**

Источник: `reports/wow-ab-architecture-20261221.json:64`, `reports/wow-ab-architecture-20261221.json:66`, `reports/wow-ab-architecture-20261221.json:68`, `reports/wow-ab-architecture-20261221.json:69`, `reports/wow-ab-architecture-20261221.json:72`. Это same-checkpoint regression на срезе с 12-gram train overlap 0,978–0,996, не holdout (`reports/wow-ab-architecture-20261221.json:50`, `reports/wow-ab-architecture-20261221.json:51`). Teacher-forced CE не равен generation quality или serving (`reports/wow-ab-architecture-20261221.json:124`). Не переносить сюда другие числа ревизора для step1850: это другой срез (`reports/wow-skeptic-review-20261221.md:13`).

### Тезис 5. Плоская training memory — полезный инженерный факт с узкой областью действия

> **«В GB10 training loadtest с TBPTL-1, seq_len=8192 и micro_batch=1 переход k=1→k=4 увеличил peak memory лишь на 0,79%, но step time — на 25,3%. Это измеренная характеристика стоимости обучения, а не выигрыш качества, плоская CPU-inference memory или готовность serving».**

Условия и исходные величины: `reports/wow-ab-architecture-20261221.json:89`, `reports/wow-ab-architecture-20261221.json:91`, `reports/wow-ab-architecture-20261221.json:92`, `reports/wow-ab-architecture-20261221.json:93`, `reports/wow-ab-architecture-20261221.json:94`; интерпретация и random-tokens caveat: `reports/wow-ab-architecture-20261221.json:97`. Отдельно запрещён перенос RSS всего процесса на per-arm CPU memory (`reports/wow-ab-architecture-20261221.json:126`).

### Тезис 6. Архитектурные механизмы пока не равны архитектурным эффектам

> **«Список KDA+MLA+AttnRes/Recall/nGPT — это карта гипотез, не доказанный вклад каждого механизма. Standard AttnRes присутствует во всех измеренных arms и не изолирован; Recall, cross-loop AttnRes и nGPT не оценены; ролевое качество R5 — NOT_MEASURED. Следующий архитектурный результат должен быть отдельным trained ablation, а не ещё одним названием в конфиге».**

Первичные статусы: `reports/wow-ab-architecture-20261221.json:60`, `reports/wow-ab-architecture-20261221.json:61`, `reports/wow-ab-architecture-20261221.json:99`, `reports/wow-ab-architecture-20261221.json:101`. Основной wow-текст сам признаёт это для расширений (`reports/axiom-architect-wow-20261221.md:19`, `reports/axiom-architect-wow-20261221.md:20`), но финальный тезис снова начинается с перечня механизмов (`reports/axiom-architect-wow-20261221.md:90`).

### Тезис 7. Следующий wow — свежий независимый результат, а не ещё один отбор успешных примеров

> **«Следующий убедительный результат — frozen source-disjoint predictions текущего checkpoint и matched baselines с per-document/cluster paired statistics и полными artifact hashes. До него корректно говорить “измеримый research-контур”, но не обещать fresh generalization, ролевое R5-качество, serving-выигрыш или production».**

Это совпадает с рекомендацией A/B (`reports/wow-ab-architecture-20261221.json:132`, `reports/wow-ab-architecture-20261221.json:133`) и независимой ревизии (`reports/wow-skeptic-review-20261221.md:82`). Asset частично подготовлен: 486 пар и zero-overlap audit PASS (`reports/r5-source-split-audit.json:7`, `reports/r5-source-split-audit.json:20`, `reports/r5-source-split-audit.json:23`), но test — 40 transformed pairs лишь из 8 records/4 groups (`reports/r5-source-split-build.json:67`, `reports/r5-source-split-build.json:68`, `reports/r5-source-split-build.json:76`, `reports/r5-source-split-build.json:77`, `reports/r5-source-split-build.json:12`). Predictions этим не созданы (`reports/wow-skeptic-review-20261221.md:70`); для confirmatory-вывода сначала расширить число независимых test groups или явно сохранить exploratory-статус.

## Слабые места текущего пакета

| Место | Почему ослабляет или искажает тезис | Конкретная правка |
|---|---|---|
| Финальный абзац `reports/axiom-architect-wow-20261221.md:90` | Склеивает historical SFT и looped-архитектуру в образ одной доказанной модели. Ролевой R5 A/B фактически `NOT_MEASURED` (`reports/wow-ab-architecture-20261221.json:99`). | Над каждым слайдом печатать **checkpoint / generation date / dataset / k / eval status**. SFT и looped показывать как два разных evidence objects. |
| Заголовочные 98,47% и 77,10% в `reports/axiom-architect-wow-20261221.md:92` | Это think-stripped exact; raw exact ниже — 87,02% и 70,23% (`reports/wow-role-eval-20261221.json:9`, `reports/wow-role-eval-20261221.json:40`). В финале вторая пара исчезает. | Всегда давать **raw + think-stripped** одной парой. Не называть 98,47% просто «exact». |
| «Полные SHA-256» в `reports/axiom-architect-wow-20261221.md:66` и `reports/axiom-architect-demo-20261221.md:100` | Фактически commit, weights, dataset и raw artifacts содержат маскированные префиксы, например `714f0874***` и `38213c90***` (`reports/wow-reproducibility-20261221.json:8`, `reports/wow-reproducibility-20261221.json:20`). Это прямое несоответствие текста артефакту. | До восстановления полных digest писать **«SHA-256 prefixes и размеры»**, не «полные hashes». Для внешней проверки добавить полные commit/config/tokenizer/data/weights hashes. |
| «Два независимых процесса» и «повтор elastic-k на общих окнах» в `reports/axiom-architect-wow-20261221.md:70`, `reports/axiom-architect-wow-20261221.md:71` | Независимы процессы, но не реализации: дважды запущен один валидатор (`reports/wow-reproducibility-20261221.json:65`, `reports/wow-reproducibility-20261221.json:69`). Post1880 repeat описан только для первого окна (`reports/wow-reproducibility-20261221.json:73`). | Писать **«два повторных запуска одного валидатора»** и **«повтор первого post1880 окна; отдельный pre-loop repeat»**, без обобщения на полный rerun. |
| «Живой формат» в `reports/axiom-architect-demo-20261221.md:51` | Live выполняется validator, а не модель; генерации исторические (`reports/axiom-architect-demo-20261221.md:128`, `reports/axiom-architect-demo-20261221.md:130`). | Переименовать в **«машинная проверка сохранённых генераций»**. Слово live резервировать для fresh inference. |
| «Строгий JSON» без оговорки в `reports/axiom-architect-wow-20261221.md:46` | Часть raw outputs начинается с `<think>`; validator сначала делает strip (`reports/validate_wow_strong_examples_20261221.py:110`, `reports/wow-strong-examples-20261221.jsonl:2`). | Писать **«strict JSON после снятия think»**; отдельно показывать raw exact 114/131. |
| «Рабочий компонент АрхСпайна» в `reports/axiom-architect-wow-20261221.md:25` | Верно как описание fixture-поведения, но легко читается как production readiness. Пакет сам отрицает свежий holdout, внешний baseline и serving (`reports/axiom-architect-wow-20261221.md:80`, `reports/axiom-architect-wow-20261221.md:86`). | Заменить на **«кандидат в проверяемый исполнитель на historical development fixture»**. Production — только после отдельного release gate. |
| Метаданные примера `reports/wow-strong-examples-20261221.jsonl:3` | `utility` говорит «для проекта `/srv/alpha`», но prompt этого пути не содержит, а ожидаемый `path="."`. Это не меняет PASS, но подрывает доверие к отобранной витрине. | Перед демо исправить описание или заменить пример; не интерпретировать его как проверку выбора проектного пути. |

## Дубли: что сократить без потери доказательности

1. **SFT-числа повторены трижды:** полная таблица (`reports/axiom-architect-wow-20261221.md:30`), ожидаемый вывод демо (`reports/axiom-architect-demo-20261221.md:40`) и финальный тезис (`reports/axiom-architect-wow-20261221.md:92`). Оставить одну таблицу; в финале — одну фразу raw + think-stripped и ссылку на paired-статистику.
2. **Отрицательный k-результат повторяется в разборе, сценарии и Q&A:** `reports/axiom-architect-wow-20261221.md:52`, `reports/axiom-architect-demo-20261221.md:91`, `reports/axiom-architect-demo-20261221.md:124`. Оставить один график/таблицу и одно решение «k=4 не default»; Q&A ссылается на тот же evidence ID.
3. **Примеры продублированы в полном разборе и демо:** `reports/axiom-architect-wow-20261221.md:42`, `reports/axiom-architect-demo-20261221.md:53`. В устном показе достаточно трёх разных ролей — route/finding/contract; полный JSONL остаётся приложением.
4. **Воспроизводимость повторяется дважды:** `reports/axiom-architect-wow-20261221.md:64`, `reports/axiom-architect-demo-20261221.md:98`. Объединить в один слайд с точной матрицей «что повторено / что нет» вместо повторного rhetorical finale.
5. **Ограничения не удалять, а централизовать.** Они уже повторены в основном тексте (`reports/axiom-architect-wow-20261221.md:80`) и Q&A (`reports/axiom-architect-demo-20261221.md:111`). В v2 одна матрица ниже заменяет разрозненные оговорки; в устных ответах сохранить короткие ссылки на её строки. Ограничение должно быть на том же слайде, что и соответствующее число, а не только в appendix.

## Рекламные места и замены

| Вместо | Почему | Писать |
|---|---|---|
| «Сильный результат» (`reports/axiom-architect-wow-20261221.md:25`) | Оценка без объекта и рамки. | «129/131 после think-strip и 114/131 raw на historical development fixture». |
| «Уже работает как проверяемый компонент» (`reports/axiom-architect-wow-20261221.md:3`) | «Работает» легко расширяется до production и текущего looped checkpoint. | «Исторический SFT checkpoint прошёл verifier на development fixture». |
| «Уровень доказательности… не “поверьте модели”» (`reports/axiom-architect-wow-20261221.md:75`) | Риторика превосходит факт: полные hashes отсутствуют, fresh generation не повторена. | «Повторены scoring и отдельные проверки; полный e2e rerun — следующий гейт». |
| «А не красивая презентация» (`reports/axiom-architect-demo-20261221.md:11`) | Спор с воображаемым оппонентом не добавляет сведений. | Показать raw output, verifier command и результат; без оценки презентации. |
| «Вы можете… проверить меня» (`reports/axiom-architect-demo-20261221.md:105`) | Сейчас внешний проверяющий получает префиксы digest и внешние абсолютные пути, не самодостаточный reproduction bundle (`reports/wow-reproducibility-20261221.json:18`, `reports/wow-reproducibility-20261221.json:19`, `reports/wow-reproducibility-20261221.json:20`). | «Приложены пути, размеры, prefixes и команды; полные hashes и fresh rerun нужны для независимой проверки». |
| «Не продаём… как магию» (`reports/axiom-architect-wow-20261221.md:93`) | Разговорная самозащита слабее прямого решения. | «k=2 незначим на этом срезе; k=4 хуже и дороже; default не меняем». |

## Доказано / не доказано / следующий гейт

| ID / утверждение | Доказано артефактом | Не доказано | Следующий гейт | Ключевые свидетельства |
|---|---|---|---|---|
| **E1. Historical SFT recipe** | На n=131 пересчитаны 114 raw и 129 think-stripped принятых ответа; baseline 92/101; candidate-only discordant pairs 28 против 0. | Fresh generation, независимый holdout, OOD, внешний SOTA, перенос на текущий looped R5. Номинальный McNemar не устраняет зависимость дублей. | Заморозить source-disjoint suite; fresh-generate текущим checkpoint и matched baselines; заранее зафиксировать scorer; per-document/cluster paired CI. | `reports/wow-role-eval-20261221.json:17`, `reports/wow-role-eval-20261221.json:18`, `reports/wow-role-eval-20261221.json:29`, `reports/wow-role-eval-20261221.json:79`, `reports/wow-role-eval-20261221.json:80`, `reports/wow-role-eval-20261221.json:83` |
| **E2. Tool-routing и контрактные форматы** | Think-stripped r2: 98/100 против 70/100; r4/r9: 16/16 и 15/15 у обеих веток. Zero-shot base на этом strict fixture — 0/131. | Общее понимание ADR, качество свободных ответов, преимущество по всем ролям. 0/131 zero-shot не означает отсутствие любых способностей вне strict contract. | Новые source-disjoint задачи по каждой роли, hard negatives и matched decoding; публиковать raw и think-stripped отдельно. | `reports/wow-role-eval-20261221.json:12`, `reports/wow-role-eval-20261221.json:41`, `reports/wow-role-eval-20261221.json:46`, `reports/wow-role-eval-20261221.json:52`, `reports/wow-role-eval-20261221.json:81` |
| **E3. Шесть strong examples** | Prompt/raw/expectations связаны с первичными строками; повторный validator зафиксировал 6/6 PASS и byte-identical stdout. | Live/fresh generation, средняя вероятность успеха, независимость отбора, доменное понимание. | Показать fresh inference; заранее выбрать случайную или полную выборку, а не только positive examples; сохранить failures рядом с passes. | `reports/wow-reproducibility-20261221.json:65`, `reports/wow-reproducibility-20261221.json:69`, `reports/wow-reproducibility-20261221.json:70`, `reports/wow-role-eval-20261221.json:80`, `reports/wow-strong-examples-20261221.jsonl:1` |
| **E4. Variable-k на post1880/pre1730** | Same-checkpoint k sweep измерен; на post1880 k=2 незначим, k=4 хуже и дороже; на pre1730 k=2/4 хуже. | Полезность k>1, generalization, ролевая точность, serving. Нельзя вычитать CE между разными checkpoint/length и приписывать разницу looped-обучению. | Matched pre/post на clean frozen document-held-out окнах, lengths 128/1024; per-document CI; randomized interleaved timing; generation/role accuracy. | `reports/wow-ab-architecture-20261221.json:68`, `reports/wow-ab-architecture-20261221.json:69`, `reports/wow-ab-architecture-20261221.json:72`, `reports/wow-ab-architecture-20261221.json:82`, `reports/wow-ab-architecture-20261221.json:83`, `reports/wow-ab-architecture-20261221.json:122`, `reports/wow-ab-architecture-20261221.json:123` |
| **E5. Training memory/time** | При конкретном GB10/TBPTL-1 loadtest k=4: +0,79% peak и +25,3% step time. | Качество, retrieval/long-context quality, per-arm inference memory, TTFT/p99. | Отдельный процесс на arm, randomized interleave, serving decode с TTFT/p50/p99 и quality на том же checkpoint. | `reports/wow-ab-architecture-20261221.json:93`, `reports/wow-ab-architecture-20261221.json:94`, `reports/wow-ab-architecture-20261221.json:97`, `reports/wow-ab-architecture-20261221.json:100`, `reports/wow-ab-architecture-20261221.json:125`, `reports/wow-ab-architecture-20261221.json:126` |
| **E6. AttnRes / Recall / nGPT** | Standard AttnRes заявлен в двух блоках во всех measured arms; Recall/cross-loop/nGPT помечены planned/not measured, R5 role quality не измерена. | Изолированный положительный вклад любого из этих механизмов; наличие опции в коде не является trained A/B. | Обучить и замерить A/A+/B раздельно; nGPT — только с собственными trained weights; одинаковые data/code/eval и ablation attribution. | `reports/wow-ab-architecture-20261221.json:60`, `reports/wow-ab-architecture-20261221.json:61`, `reports/wow-ab-architecture-20261221.json:99`, `reports/wow-ab-architecture-20261221.json:101`, `reports/wow-ab-architecture-20261221.json:127` |
| **E7. Воспроизводимость** | Пересчитан scoring сохранённых SFT rows; два запуска одного example-validator дали тот же вывод; повторены отдельные elastic-k окна. | Fresh-generation reproduction, полный независимый rerun, self-contained bundle. Записанные commit/SHA — префиксы, не полные идентификаторы. | Полные commit/config/tokenizer/data/weights/eval SHA-256, split-lineage и environment manifest; fresh rerun другим процессом на зафиксированном пакете; сравнение raw outputs и aggregates. | `reports/wow-role-eval-20261221.json:80`, `reports/wow-reproducibility-20261221.json:8`, `reports/wow-reproducibility-20261221.json:20`, `reports/wow-reproducibility-20261221.json:65`, `reports/wow-reproducibility-20261221.json:73`, `reports/wow-reproducibility-20261221.json:87` |
| **E8. Source-disjoint asset** | Audit сообщает PASS: 486 pairs, zero overlap по normalized text/source family/source file/record id; dev=446, test=40. | Predictions и качество на asset ещё не получены. Сорок test pairs не равны 40 независимым наблюдениям: 8 source records/4 groups. | Заморозить manifest и scorer; расширить test groups для confirmatory gate либо маркировать exploratory; затем fresh predictions текущей модели и matched baselines с cluster statistics. | `reports/r5-source-split-audit.json:7`, `reports/r5-source-split-audit.json:20`, `reports/r5-source-split-audit.json:23`, `reports/r5-source-split-build.json:12`, `reports/r5-source-split-build.json:76`, `reports/r5-source-split-build.json:77`, `reports/wow-skeptic-review-20261221.md:70` |

## Рекомендуемый пятиминутный порядок v2

1. **0:00–0:20 — рамка:** «historical SFT signal + current looped negative control», на экране три разных checkpoint/evidence ID, не единый безымянный «199M».
2. **0:20–1:40 — SFT:** одна таблица raw + think-stripped, baseline и role split; рядом видимая строка «development/selection fixture, не fresh holdout».
3. **1:40–2:30 — машинная проверка:** route + finding + contract из сохранённых generations; команда validator; явная подпись «selected positives / not live inference».
4. **2:30–4:00 — архитектурный A/B:** post1880 k=2/k=4, CI и warm time; отдельный небольшой блок training memory/time; никакого вывода о пользе AttnRes/Recall/nGPT.
5. **4:00–5:00 — гейт:** source-disjoint fresh predictions, matched baselines, cluster statistics, полные hashes; production/serving вне текущего claim.

## Приоритет редакторских правок

- **P0, фактическое:** убрать «полные SHA-256», пока в артефакте префиксы; разделить historical SFT и looped checkpoints; не смешивать step1850 из ревизии со step1880 из текущего A/B.
- **P1, смысловое:** всегда показывать raw вместе с think-stripped; переименовать «живой формат»; сузить «рабочий компонент» до fixture-поведения.
- **P2, композиционное:** оставить один полный набор чисел, одну evidence matrix и один следующий гейт; рекламные противопоставления заменить наблюдаемыми фактами.

**Итоговая редакторская позиция:** сильная версия не обещает больше, а точнее называет объект, метрику и границу. В этом пакете убедительны исторический SFT-сигнал, машинно проверяемые контракты и честный отрицательный k-результат; не доказаны перенос на свежие данные, вклад новых механизмов и production-качество.
