# WOW v4 — независимый senior architecture review v3

**Статус:** auditor_draft / independent review, offer-38.  
**Предмет:** `reports/wow-v3-architect-review.md` как вторичный обзор и, приоритетно, актуальные первичные JSON/Markdown, per-row predictions, scoring code и pinned AXIOM source.  
**Граница:** обучение и inference заново не запускались; свежие quality-результаты не придумывались.

## Executive verdict

AXIOM — сильный **research/demo-контур с проверяемыми контрактами**, но не доказанный production и не доказанная generalization. Самый убедительный численный сигнал — paired historical SFT A/B для soup3 и offline cascade v2 на старом carve-out. Это отдельные evidence tracks: их нельзя переносить на post-loop step1880. Для looping k=2 эффект неопределён, k=4 — измеренный negative control: качество хуже, стоимость выше. Поэтому v4 должен быть **evidence-gated усилением системы**, а не добавлением новых архитектурных акронимов.

## Что независимо перепроверено

- Из актуальных per-row candidate/baseline JSON пересчитаны все 131 пар: think-stripped candidate-only:baseline-only = **28:0**, raw = **31:9**. Это совпало с `reports/wow-role-eval-20261221-paired.json:2-18`; расчёт воспроизводится кодом `reports/wow-role-eval-20261221-paired.py:9-34`.
- Повторно выполнен `PYTHONDONTWRITEBYTECODE=1 python3 reports/validate_wow_strong_examples_20261221.py reports/wow-strong-examples-20261221.jsonl`: **6/6 PASS, rc=0**. Это проверка выбранных примеров, не success rate.
- Pinned KDA/MLA/AttnRes/loop_sampler совпали по SHA-256 между `/home/roman/axiom-r5` и доступным worktree; `model.py` различался, поэтому looping/TBPTL ниже описан **только по фактическому pinned `/home/roman/axiom-r5/net/model.py`**, а не по более новому worktree.
- В v3-review встречается 48-row aggregate, тогда как актуальный canonical paired artifact содержит 131 задачу. Все выводы ниже используют только актуальные 131-row файлы; расхождение вынесено в ограничения версионирования.
- Claim `architect-v4` / `wow-v4-architecture` отклонён Board: агент отсутствует в `profiles.yaml`. Работа продолжена по явному назначению родителя; Board/profiles вручную не изменялись.

## Сильные факты

1. **Historical paired A/B содержит сильный сигнал в обоих опубликованных протоколах.** На 131 общей задаче soup3 против named internal baseline: think-stripped 129/131 против 101/131, discordant = 28:0; raw exact 114/131 против 92/131, discordant = 31:9. Главный эффект — r2: 98/100 против 70/100; r4 и r9 насыщены у обоих. Источники: `reports/wow-role-eval-20261221-paired.json:2-18`, `reports/wow-role-eval-20261221.json:11-21`, `reports/wow-role-eval-20261221.json:31-45`.

2. **Cascade имеет содержательное разделение decision rights, а не просто «две модели подряд».** Детерминированный ответ разрешён для exact-template и R4/R9; `inferred`/`no_match` направляются модели; abstain остаётся управляемым отказом. На pooled 131: 62 rule actions, 51 model call (38,93%), 18 abstain; model-only 95,42%, cascade 98,73%, paired Δ=+3,31 п.п. [1,53;5,09], harm 0,667. Источники: `training/hybrid_router_score.py:232-262`, `training/results/hybrid_router_v2_soup3_3seed.json:1`, `training/results/hybrid_router_v2_soup3_3seed.md:5-21`.

3. **Looping-обзор не скрывает отрицательный результат.** В same-checkpoint post1880 k=2 даёт ΔCE=-0,014194 с CI [-0,029246;+0,000518], то есть преимущество не доказано; k=4 даёт +0,071196 [+0,045010;+0,098255] при 2,501× warm time. Smoke k=1/2/4 повторился с равными CE на 6 decimal places. Это качественный negative control: `reports/wow-ab-architecture-20261221.json:64-76`.

4. **Контур verifier действительно executable и fail-closed для проверенных классов порчи.** Проверяются строгий JSON, byte-exact raw/prompt/expected, task_id и исходный `sim.verify`; exact-set проверки отклоняют усечение, дубли и подмену набора. Код: `reports/validate_wow_strong_examples_20261221.py:103-125`, `reports/validate_wow_strong_examples_20261221.py:140-166`. Фактический финальный прогон этого review: 6/6 PASS.

5. **Looping реализован как shared recurrent core, а не как повторный вызов несвязанных слоёв.** Физическая топология 2 input + 4 shared recurrent + 2 output; проход повторяет только core с re-injection `s+x`. При k=1 сохраняется исходная граница, при больших k промежуточный выход нормализуется: `/home/roman/axiom-r5/net/model.py:677-704`, `/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:27-44`.

6. **Reproducibility package связывает выводы с raw rows и кодом.** Manifest содержит commit IDs, SHA-256/bytes checkpoint, baseline predictions и dataset; отдельно зафиксированы repeat determinism и caveat, что это scoring/artifact reproduction, а не fresh generation: `reports/wow-reproducibility-20261221.json:5-15`, `reports/wow-reproducibility-20261221.json:17-62`, `reports/wow-reproducibility-20261221.json:64-89`.

## Технический разбор

### KDA

KDA — gated delta rule с состоянием `M_t = D_t ⊙ M_(t-1)(I-βkk^T)+βvk^T`; чтение идёт как `M_t^Tq`. Забывание `D_t=exp(-g_t)` применяется к state, а не ко всей истории токенов. В конфиге 256 input head dimensions, 128 state head dimensions и два KDA heads на recurrent block; `impl=chunked` — обучающий путь: `/home/roman/axiom-r5/net/kda.py:1-15`, `/home/roman/axiom-r5/net/kda.py:54-60`, `/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:55-65`.

Это архитектурно разумный bounded-state слот, но **chunked training throughput не равен streaming latency**. Recurrent streaming, state memory и численная эквивалентность chunked/recurrent должны измеряться отдельно.

### MLA

MLA использует q low-rank 1024→8×256 и kv rank 256, затем up-projection в K dim512 и V dim256; attention в dense path остаётся по всем T токенам: `/home/roman/axiom-r5/net/mla.py:1-11`. Compression параметров/проекций не должна автоматически называться compressed KV-cache: streaming cache хранит up-projected K и V для каждой позиции: `/home/roman/axiom-r5/net/mla.py:604-619`. Для 18 слоёв это 18×(512+256)=**13 824 скаляра K/V на токен** до учёта dtype; absorbed low-rank cache в показанном streaming path не реализован.

### AttnRes

AttnRes вычисляет `y_l=x_(l-1)+f_l(Σ_(m<l) softmax_l(Wa_m)·x_m)`: attention идёт по всем предыдущим block outputs, а не по вариативному источнику отдельных каналов. Это устойчивый dense global memory с обучаемой фиксированной матрицей `W`, без runtime routing-сети: `/home/roman/axiom-r5/net/attnres.py:1-10`. Standard-вариант подключён только к input/output блокам; `last_residual=true` добавляет trained input projection: `/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:17-25`.

Следствие из full-prefix формулы: при L блоках граф содержит O(L²) пар и O(L²d) арифметику для weighted sums. Малое L=8 делает это дешёвым; перенос на длинную последовательность слоёв требует sliding-window/top-m или иного bounded варианта.

### Looping и TBPTL

Variable-k разделяет параметры и вычисления: четыре core-слоя используют общие веса, но k проходов стоят почти линейно. Train distribution k=1/2/4 = 0,6/0,3/0,1, а inference default k=2; adaptive early stopping отсутствует: `/home/roman/axiom-r5/net/loop_sampler.py:9-49`.

TBPTL-1 ставит `stop_gradient` на вход не-final проходов и на промежуточный `u`; градиент final pass и input/output блоков сохраняется: `/home/roman/axiom-r5/net/model.py:697-704`, `/home/roman/axiom-r5/net/model.py:928-942`. Это **обрезание графа между проходами core**, а не усечение token-level attention history. Recall и cross-loop AttnRes принудительно требуют full BPTT; `recall_tbptl` — отдельный opt-in только для Recall: `/home/roman/axiom-r5/net/model.py:794-806`.

### Cascade

Маршрутный сигнал `raw/match_type` доступен без gold; gold/ok используются для последующей оценки. Поэтому paired counterfactual routing корректен как offline experiment: `training/hybrid_router_score.py:1-27`. Однако сохранённый scoring artifact не доказывает deployed online semantic verifier: production claim требует отдельного исполняемого accept/reject контура без эталонного ответа, timeout/fail-closed policy и журнала решений.

## Ограничения

1. **Selection bias, дубли и независимость строк в SFT A/B.** Набор использовался для разработки/выбора: 119 уникальных ID и 90 нормализованных prompt на 131 строку, near-duplicates остаются; seed 1337 — лучший из трёх. Nominal row-wise McNemar сам назван exploratory и не снимает зависимость кластеров: `reports/wow-role-eval-20261221.json:26-29`, `reports/wow-role-eval-20261221.json:77-83`.

2. **Fresh external/generalization gate ещё не закрыт.** Внешнего SOTA baseline на frozen suite нет, а manifest прямо ограничивает вывод artifact/scoring reproduction. Prepared source-split audit PASS сам по себе не является model evaluation. На момент инвентаризации review есть `artifacts/r5-source-disjoint-v1/test.jsonl`, но нет `reports/r5-source-disjoint-v1-predictions.json` или `artifacts/r5-source-disjoint-v1/predictions.json`: `reports/r5-source-split-audit.json:1-13`, `reports/wow-reproducibility-20261221.json:86-89`.

3. **Think-stripped и raw нельзя смешивать.** У candidate 27 ответов содержат `<think>`, у baseline 61; stripped accuracy выше raw. Оба paired-результата положительны, но это разные контракты выпуска; 129/131 не разрешено подавать как raw exact: `reports/wow-role-eval-20261221.json:4-21`, `reports/wow-role-eval-20261221.json:77-82`.

4. **CE loops нельзя превращать в role-quality claim.** Post-loop измерен на 32 окнах ×128 tokens из пяти исходных записей с 12-gram overlap 0,978–0,996 к pretrain; pre-loop baseline — другое checkpoint/length окружение (1024 tokens). Разница checkpoints не атрибутируется loop training; post-loop role quality помечена NOT_MEASURED: `reports/wow-ab-architecture-20261221.json:40-61`, `reports/wow-ab-architecture-20261221.json:99-101`.

5. **Нет component attribution.** Standard AttnRes присутствует во всех измеренных loop arms; Recall=0, cross-loop=false, nGPT=false; отдельных trained no-loop/AttnRes-off/Recall/nGPT arms и post-loop A/A+/B нет. Поэтому нельзя приписать результат KDA, MLA, AttnRes или TBPTL по отдельности: `reports/wow-ab-architecture-20261221.json:34-38`, `reports/wow-ab-architecture-20261221.json:99-101`.

6. **Memory claims ограничены конкретными paths.** KDA streaming не benchmarked; MLA cache хранит up-projected K/V; AttnRes full-prefix не масштабируется как bounded long-memory. Это следует из кода, а не из отсутствующих latency estimates: `/home/roman/axiom-r5/net/mla.py:604-619`, `/home/roman/axiom-r5/net/attnres.py:1-10`.

7. **Train/inference looping semantics не совпадают.** Default k=2 не является наиболее частым train k=1, adaptive stop не реализован, а k=4 проиграл same-checkpoint gate. Пока k=2 допустим лишь как experiment flag, k=4 — как контроль, не production default: `/home/roman/axiom-r5/net/loop_sampler.py:24-49`, `reports/wow-ab-architecture-20261221.json:64-76`.

8. **TBPTL memory result нельзя экстраполировать.** GB10 loadtest сравнивает k=1 и k=4 при 8192 tokens, но steps различаются (10 против 50), data=random, maxRSS относится ко всему процессу. Peak bytes k4/k1=1,007875 (+0,79%), а step time=1,252898; это один training loadtest, не serving p99 или общий memory scaling law: `reports/wow-ab-architecture-20261221.json:89-97`.

9. **Cascade проверен на знакомом carve-out и имеет heterogeneity.** Per-seed model-only колеблется 93,13–97,71%, hybrid 98,47–99,24%; pooled fractional outcomes не допускают exact McNemar, а row bootstrap не cluster bootstrap. Harm 0,667 — среднее по seeds, не наблюдаемая дробная задача: `training/results/hybrid_router_v2_soup3_3seed.md:25-37`, `training/results/hybrid_router_v2_soup3_3seed.md:73-84`.

10. **Offline cascade ≠ доказанный online verifier/economics.** Routing gold-free, но accuracy вычислена по сохранённым `ok`/gold. Нет свежего end-to-end accept/reject trace без gold и нет $/accepted task; 38,93% model calls — только dataset-specific call rate, не автоматическая экономия: `training/hybrid_router_score.py:1-27`, `training/results/hybrid_router_v2_soup3_3seed.md:86-87`.

11. **Evidence summaries изменяемы без встроенной версии.** v3-review описывает 48-row paired aggregate, а актуальный canonical paired JSON содержит n=131; generator перезаписывает тот же путь. Это не отменяет актуальный пересчёт 28:0/31:9, но делает обязательными dataset/result hash, schema version и неизменяемый snapshot для каждой публикации: `reports/wow-v3-architect-review.md:8-10`, `reports/wow-role-eval-20261221-paired.json:2-18`, `reports/wow-role-eval-20261221-paired.py:42-43`.

12. **Validator подтверждает целостность примеров, не покрытие домена.** Exact-set guards сильны для canonical package, но 6 deliberately selected positives не оценивают частоту успеха, устойчивость к новым инструментам или correctness свободной архитектурной рекомендации: `reports/validate_wow_strong_examples_20261221.py:21-28`, `reports/validate_wow_strong_examples_20261221.py:90-99`, `reports/validate_wow_strong_examples_20261221.py:140-166`.

## Рекомендации v4

### P0 — заморозить evidence contract до новых прогонов

1. **Выпускать три несвязанных claim:** (a) historical SFT paired A/B, (b) same-checkpoint loop CE/cost, (c) offline cascade. Для каждого сохранять `schema_version`, полный SHA-256 dataset/predictions/code/config, checkpoint identity, decoding и timestamp. Запретить overwrite canonical summary: создавать новый versioned artifact и обновлять отдельный index. Это устраняет drift 48↔131 и смешение evidence tracks.
2. **Fresh test выполняется один раз после freeze.** Зафиксировать source-disjoint tasks, document/source clusters, candidate и matched internal/external baselines, prompts, decoding budgets и verifier до predictions. Тест не использовать для выбора seed, soup, k, router thresholds или examples. Dev/tune/test разделить по исходному документу и prompt lineage, а не только по transformed row.
3. **Raw exact — основной release contract; think-stripped — отдельная диагностика.** Если product допускает think-prefix, это должен быть явный отдельный API/режим с собственным gate. Публиковать candidate/baseline per-row outputs, paired gain/harm и CI по исходным кластерам; не показывать только наиболее выгодный протокол.
4. **Сохранить fail-closed verifier.** При malformed JSON, source mismatch, missing/duplicate example, verifier exception или timeout результат — reject/abstain, а не pass. Добавить negative controls на timeout, tool/schema drift, fixture substitution и unavailable verifier; успешные selected examples не использовать как estimate accuracy.

### P0 — looping допустить только через matched quality/cost gate

5. **Default оставить k=1.** k=2 остаётся experimental до свежего качественного выигрыша; k=4 не включать как serving default. Сравнить pre-loop, post-loop и matched no-loop SFT на одних clean document-held-out окнах и одной длине за прогон; отдельно lengths 128/1024/8192, free-running role tasks и per-document CI. Randomized/interleaved latency и отдельный процесс на arm обязательны.
6. **Заранее определить acceptance:** минимальный практический Δ качества, верхняя граница harm, budget latency/memory и $/accepted task. k>1 принимается только если paired cluster CI и экономика проходят одновременно; CE improvement без role-quality и serving gate недостаточен. Train default и inference default выровнять либо явно обосновать distillation/calibration для k=2.

### P1 — доказать вклад компонентов, а не наличие кода

7. **Матрица ablations с одинаковым initialization/data/token/optimizer budget:** no-loop; shared-loop only; +standard AttnRes; +Recall; +cross-loop AttnRes; nGPT отдельным обученным arm. Для каждого k сравнить TBPTL-1 и full BPTT там, где это допустимо. Публиковать quality, peak memory, step time и stability; нельзя заполнять отсутствующий arm аналогией.
8. **KDA:** проверить chunked↔recurrent numerical equivalence на одинаковых входах, затем streaming TTFT/decode/p50/p99, state bytes и деградацию по длине. **MLA:** измерить фактический up-projected cache; отдельным экспериментом absorbed low-rank cache с quality/latency/memory parity. **AttnRes:** сначала ablation при L=8; bounded sliding-window/top-m внедрять только если long-L profiling подтверждает проблему O(L²d).
9. **Adaptive looping не добавлять как неизмеренный stop-probability head.** Сначала получить пользу фиксированного k; затем обучить/calibrate early-exit на dev и проверить совместный quality–compute frontier на fresh test. В serving нужен hard max-k, deterministic fallback и учёт фактически выполненных проходов.

### P1 — перевести cascade из offline evidence в проверяемый runtime

10. **Freeze router v2 перед fresh test.** Сохранить gold-free route reason (`exact_template`, `inferred`, `no_match`, `abstain`), policy/config hash, model call, verifier verdict, latency и fallback для каждого request. Пороги и abstain calibration настраивать только на dev; fresh test не пересматривать по итогам harm.
11. **Разделить offline scorer и online verifier.** Offline `ok`/gold остаётся evaluation-only. Runtime model output принимается лишь task-specific semantic verifier без gold; непроверяемый свободный ответ идёт в abstain/human review. Показать end-to-end traces и отдельно метрики rule-only/model-only/cascade на одних запросах.
12. **Публиковать экономику accepted task:** model-call rate, tokens/call, verifier cost, TTFT, p50/p99, throughput, concurrency, state/KV/AttnRes memory, GB10-hours и стоимость. Сравнение — model-only против cascade при равном accepted-quality floor, а не только accuracy против числа вызовов.

### Минимальные release gates

| Claim | Обязательный gate | Состояние первичных артефактов |
|---|---|---|
| Historical SFT improvement | paired raw+stripped, per-row hashes, limitations | **Подтверждён только для historical 131** |
| Fresh generalization | frozen source-disjoint predictions + matched baselines + cluster CI | **Не показан** |
| Loop k=2 benefit | matched clean quality + cluster CI вне нуля + cost budget | **Не доказан** |
| Loop k=4 default | quality и стоимость не хуже k=1 | **Не пройден на post1880** |
| Cascade offline | paired per-seed/per-slice gain/harm | **Показан на знакомом carve-out** |
| Cascade runtime/production | gold-free verifier traces + fresh gate + serving/TCO | **Не показан** |
| Component value | trained matched ablations | **Не показан** |

## Итог

Сохранить сильное ядро v3: shared-loop implementation, deterministic rules slot, executable verifier, raw+stripped reporting и честные negative controls. В v4 главный прирост доверия дадут **immutable evidence snapshots, fresh source-disjoint paired evaluation, component ablations и end-to-end economics**. До этих гейтов корректная формулировка: «перспективный проверяемый research-контур», а не «production-ready 199M» и не «доказанный wow-effect looping».

## Board process

`swarm_board_claim(from="architect-v4", task="wow-v4-architecture")` отклонён: профиль не зарегистрирован. Это зафиксировано как ограничение claim, а не как отказ в выполнении назначенного review. Board publication: `finding-72`, `published=true`, timestamp `2026-12-21T14:12:53.713648411+03:00`; announce `published=true`, `announced=true`, timestamp `2026-12-21T14:12:58.749068117+03:00`. Оба от `architect-v4`; finding содержит `evidence=file:reports/wow-v4-architect-review.md`. Публикация не влияет на технический verdict.
