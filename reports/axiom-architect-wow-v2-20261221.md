# AXIOM wow v2 — архитекторский разбор (2026-12-21)

Статус: `auditor_draft`, усиление по итогам **4 независимых агентов**
(`reports/axiom-wow-swarm-v2-20261221.md`). Это не новая оценка модели:
ниже собраны только проверенные артефакты, их точная область действия и
следующий измерительный гейт.

## Финальный тезис

> **AXIOM — 199M research-контур, в котором модель, обученная с нуля,
> встроена не в «магический чат», а в детерминированные правила и машинный
> verifier АрхСпайна. Historical SFT и rule+model cascade дают сильный
> внутренний сигнал: точные маршруты, findings и контракты. Looped-часть
> отдельно доказывает variable-k execution и измеренную цену повторов, но не
> прирост качества. Следующий уровень доказательства — fresh source-disjoint
> predictions и matched baselines.**

Почему это сильнее исходного тезиса: **не склеиваем разные чекпойнты в одну
победную историю и показываем не только модель, но и полезную архитектуру
«правила → модель → verifier»**.

## Три факта, которые могут вызвать уважение архитекторов

### 1. Historical SFT: 28 исправлений и 0 проигранных строк

`deep1665-soup3-1463-tokDS`, 131 задача АрхСпайна, сохранённые greedy-ответы
2026-12-18, повторный scoring 2026-12-21:

| Протокол | AXIOM soup3 | Внутренний SFT baseline | Парный исход |
|---|---:|---:|---|
| Exact после снятия `<think>` | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | 31:9 |

По ролям: r2 — 98/100 против 70/100; r4 — 16/16; r9 — 15/15; база без SFT —
0/131. Эффект локализован прежде всего в **tool-routing**, а не в общем
«понимании архитектуры».

Источники: `reports/wow-role-eval-20261221.json`,
`reports/wow-role-eval-20261221-paired.json`.

### 2. Solution architecture сильнее одиночной модели

В отдельном prefill-thinkeval протоколе на том же carve-out:

- model-only: **0,954**;
- rules+model cascade v2: **0,987**;
- paired Δ: **+3,3 п.п., 95 % CI [+1,5; +5,1]**;
- в модель идут лишь **51/131 задач (38,9 %)**, остальное — правила/abstain.

Источник: `training/results/hybrid_router_v2_soup3_3seed.md`.

Это архитектурно важнее одного процента: **LLM не подменяет детерминированный
контур, а используется там, где правила не покрывают запрос**.

### 3. Измеренная цена variable-k, без сказки о «бесплатной глубине»

GB10 training loadtest, TBPTL-1, seq_len=8192, micro_batch=1:

- k=1 → k=4: peak memory **+0,79 %**;
- step time **+25,3 %**.

Источник: `reports/wow-ab-architecture-20261221.json`, секция
`cost_memory_gb10_training_existing`.

Это полезный ресурсный результат: память почти плоская **в этом loadtest**,
но время растёт; никакого «больше проходов = лучше модель» из него не следует.

## Что именно в архитектуре

- **199 464 819 total parameters**; active backbone/token — около 42,8M по
  model manifest (total ≠ active).
- **KDA + MLA:** 6 KDA + 2 MLA в looped-ноге; KDA имеет recurrent state,
  MLA здесь использует dense reference path — sparse/serving path не доказан.
- **AttnRes:** 2 блока по 4 слоя; learned pseudo-query выбирает предыдущие
  residual deltas. Механизм присутствует, но его вклад **не изолирован A/B**.
- **Looped:** физически `2 input + 4 shared recurrent + 2 output`; повторяются
  только 4 core-слоя. `train_loops=[1,2,3,4]`, `inference_loops=2`.
- **TBPTL-1:** ранние проходы отрезаны `stop_gradient`, градиент идёт через
  последний core-pass и input/output. Recall/cross-loop AttnRes требуют full
  BPTT, поэтому memory-result TBPTL на них не переносится.

KDA/MLA/AttnRes/Recall/nGPT — **карта механизмов, а не доказанный вклад каждого**.

## Negative control: looping пока не выигрывает

Post-loop step1880, CPU fp32, 32 общих окна ×128 tokens:

| k | ΔCE к тому же checkpoint при k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | [−0,02925; +0,00052] | 1,51× |
| 4 | +0,07120 | [+0,04501; +0,09826] | 2,50× |

k=2 не доказал улучшение; k=4 ухудшил CE и дороже. На pre-loop step1730,
32×1024, k=2 и k=4 также хуже k=1. **k=4 — не default и не promotion.**

Важно: eval slice имеет 12-gram overlap 0,978–0,996 с pretrain, поэтому это
same-checkpoint regression, не независимый holdout и не role quality.

## Шесть примеров, которые можно показать

`reports/wow-strong-examples-20261221.jsonl`: маршрут `fitness_check(no_exec=true)`,
`mode_status`, `spine_lint`, `adr_registry`, finding с точными
`ARCHITECTURE-SPINE.md:6`/quote/severity и decision contract.

Это **deliberately selected positive examples**, не средняя вероятность успеха.
Их сила — целостность проверки: prompt/raw побайтово сверены с первичными
артефактами, expected взяты из исходных задач, strict JSON и `sim.verify`.
Проверка: **6/6 PASS**; повреждение raw или сохранённого PASS даёт `rc=1`.

## Доказано / не доказано / следующий гейт

| Утверждение | Статус | Что именно подтверждено / что нужно |
|---|---|---|
| SFT даёт сильный сигнал на задачах АрхСпайна | **Доказано в узкой области** | 131 строк development fixture, reverify scoring; нужен свежий независимый holdout |
| Прирост прежде всего в tool-routing | **Доказано на fixture** | r2 98/100 против 70/100; нужен тот же замер на новых данных |
| Rule+model cascade полезен | **Доказано на том же carve-out** | 0,954→0,987, 3 seeds, paired CI; нужен fresh protocol на новых источниках |
| Переменное k исполняется на общих весах | **Доказано** | Один checkpoint, k=1/2/4, CE и время; это не quality gain |
| k=4 улучшает модель | **Не подтверждено / опровергнуто на срезе** | CE хуже, время 2,50×; нужны другие обученные arms |
| KDA/MLA/AttnRes/Recall/nGPT дали эффект | **Не доказано по компонентам** | Нужны отдельные обученные ablations |
| Модель готова к production | **Не доказано** | Нет fresh holdout, serving TTFT/p99, concurrency, внешнего baseline, полного TCO |
| Детерминизм модели | **Доказана лишь повторяемость проверки** | 2 запуска validator, ограниченные CE repeats; fresh decode/cross-device не доказаны |
| Source-disjoint результат есть | **Пока нет predictions** | Asset: 486 pairs/PASS; test 40 пар из 8 records/4 groups; нужны predictions и paired cluster stats |

## Воспроизводимость: точная формулировка

`reports/wow-reproducibility-20261221.json` + независимый аудит
`reports/wow-v2-repro-audit.md`:

- 9/9 путей существуют; **полные 64-символьные SHA-256 и размеры совпали**;
- pinned code commits существуют, `axiom-r5` совпадает с HEAD;
- validator дважды даёт одинаковый stdout и **6/6 PASS**;
- negative controls возвращают `rc=1`;
- post1880: 3/3 CE repeat; pre1730: 24/24 CE repeat.

Это **воспроизводимость артефактов/scoring**, а не доказательство fresh
generation, полного train rerun или побитового cross-device результата.
Пробелы: model manifest и fixture tree не хешированы, часть repeat-paths
абсолютна, `/tmp/eval-slice.bin` отличается от показанного `D.bin`.

## Следующий гейт

1. Frozen predictions на `artifacts/r5-source-disjoint-v1` (486 pairs),
   отдельно test=40 pairs с учётом малого числа исходных groups.
2. Matched baselines: тот же SFT recipe без loops, pre-loop checkpoint и
   отдельные обученные Recall/AttnRes/nGPT arms.
3. Per-document/cluster paired statistics, полные model/data/code manifests.
4. Отдельный serving-замер: TTFT, p50/p99, tokens/s, concurrency, GB10-hours
   и $/accepted task — только после этого говорить об экономике.

## Материалы для показа

- Короткое демо: `reports/axiom-architect-demo-v2-20261221.md`.
- Свод роя: `reports/axiom-wow-swarm-v2-20261221.md`.
- Независимое ревью: `reports/wow-v2-architect-review.md`.
- Аудит hashes/повторов: `reports/wow-v2-repro-audit.md`.
