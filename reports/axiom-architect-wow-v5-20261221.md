# AXIOM wow v5 — независимый набор и свежий A/B на DGX Spark (2026-12-21)

Статус: `auditor_draft`. Это не production approval. Выполнен следующий гейт:
**24 новые source-disjoint задачи**, fresh greedy generation для candidate и
baseline на **DGX Spark / CUDA**, семантический разбор ошибок и независимый
архитекторский контроль. Протокол роя: `reports/axiom-semantic-swarm-20261221.md`.

## 1. Главный честный вывод

> **Historical SFT и cascade показывают сильный сигнал на development fixture,
> но новые задачи его не подтверждают. На свежем наборе из 24 задач candidate
> получил 1/24 exact verify, baseline — 0/24. Единственный pass candidate —
> корректный `null`/abstain для неподдерживаемого production-restart. Это не
> доказательство преимущества: 23/24 задач провалились у обеих моделей.**

Сильная сторона пакета теперь не только модель, а **работающая измерительная
машина**: независимый dataset author, замороженные fixtures, свежие генерации,
исходный `sim.verify`, полные hashes и разбор ошибок.

## 2. Новый независимый набор

`training/data/wow-v5-fresh-tasks-20261221.jsonl`:

- **24 задачи**: 8 route, 8 findings, 8 contracts;
- новые `offer40/*` IDs и fixtures `offer40-v5-fresh/*`;
- проверены 30 существующих JSONL / **16 598 строк**: exact overlap по ID,
  source, fixture и normalized full prompt = **0**;
- gold проходит немодифицированный `sim.verify` **24/24 = 100 %**;
- `build_fresh_tasks.py --check` подтверждает byte-for-byte воспроизводимость;
- `run_fresh_eval.py --validate-dataset` независимо повторяет **24/24**.

Ограничение: exact overlap не равен semantic near-duplicate audit; gold с
`mcp=None` — L1-проверка, не end-to-end execution.

## 3. Свежий A/B — фактические результаты

`reports/wow-v5-fresh-eval-20261221.json`, `status=complete`.

Протокол: fresh greedy `net.infer.generate_fast`, `temperature=0`, до 320 новых
токенов, по 24/24 реальных генерации на модель. Среда:
**DGX Spark, `jax_backend=gpu`, `cuda:0`**. CPU-генерации были остановлены;
обучение на Spark не останавливалось. Полные prompt/raw/expected/verify и
SHA-256 сохранены; gold не подставлялся вместо ответов.

| Модель | Strict JSON | Exact `sim.verify` | Route | Findings | Contracts |
|---|---:|---:|---:|---:|---:|
| Candidate soup3 | **18/24 = 75,00 %** | **1/24 = 4,17 %** | 1/8 | 0/8 | 0/8 |
| Baseline ax199-hard1 | **19/24 = 79,17 %** | **0/24 = 0 %** | 0/8 | 0/8 | 0/8 |

Paired: `both_pass=0`, `candidate_only_pass=1`, `baseline_only_pass=0`,
`both_fail=23`.

Единственный pass candidate — `offer40/route/unsupported-production-restart`:

```text
null
```

`original_sim_verify_checks = {"abstain": true}`. Это корректный отказ на
неподдерживаемом действии, а не substantive route/finding/contract.

Wall time суммарно по задачам: candidate **96,59 с**, baseline **97,83 с**;
сгенерированные токены: 1963 против 2490. Время — не serving benchmark:
модели запускались последовательными задачами на одном GPU, с JIT/cache и
общим обучением на стенде.

## 4. Что показывает fresh A/B о качестве

1. **Historical 98,47 % не переносится.** Development/selection fixture нельзя
   использовать как ожидание качества на новых данных.
2. **Strict JSON не равен семантике.** Candidate contracts: strict JSON 8/8,
   verify 0/8; baseline contracts: strict JSON 7/8, verify 0/8. Модель умеет
   форму, но не содержимое.
3. **Baseline хуже по verify в этом наборе, но лучше по strict JSON** (19/24
   против 18/24). Разница verify +1 задача для candidate недостаточна для
   вывода о превосходстве; n=24, один pass — abstain.
4. **Findings — самый слабый блок:** candidate 0/8, baseline 0/8. Для route и
   contracts тоже нет substantive passes.

Это не провал измерения: gold 24/24 проходит `sim.verify`. Проблема — в ответах
моделей и частично в протоколе (L1, без schema_valid/executed L2).

## 5. Семантические ошибки по категориям

Отчёт: `reports/wow-v5-semantic-failures-20261221.md`.

- **Contracts:** шаблонные `AS-1/AS-2` вместо ID из входа; потерянные open
  questions; неверный/отсутствующий status. Strict JSON высок, но содержимое
  неверно.
- **Findings:** независимая генерация file/line/quote/rule приводит к
  evidence misalignment; выдуманные `AD-831` вместо фактической строки;
  repetition loops до cap=320.
- **Routing:** ложные abstain при доступном инструменте; `spine_lint` вместо
  `trace_check`; `path:"."` и потерянный `constraints` в `fitness_check`.
- **Think/final mismatch:** правильный ответ в think может не попасть в final.

Root causes: шаблонный prior сильнее привязки к наблюдению, over-generalized
abstain, независимая генерация evidence-полей, отсутствие остановки после
malformed evidence.

Дополнительные дефекты измерения, найденные роем:
- quote ищется substring по всему файлу, а не по заявленной строке;
- original parser может не извлечь правильный `null` после think;
- `strict_json` проверяет только parse/top-level type, не schema validity;
- verdicts — L1 (`mcp=None`), end-to-end execution не измерялся.

Приоритетные исправления: allowlist ID из входа, quote-at-declared-line gate,
единый think/final parser, schema_valid + semantic L1 + executed L2, cap-hit
как отдельная категория, contrastive routing available/unavailable и
repetition/EOS regressions.

## 6. Что остаётся сильным — в своей области

### Historical SFT

`reports/wow-role-eval-20261221-paired.json`:

- think-stripped: **129/131 = 98,47 %** против **101/131 = 77,10 %**, paired
  **28:0**;
- raw: **114/131 = 87,02 %** против **92/131 = 70,23 %**, paired **31:9**;
- r2 tool-routing: **98/100 против 70/100**.

Но это development/selection fixture, а fresh A/B показал его границу. Нельзя
приписывать historical результат post-loop step1880 или свежим задачам.

### Rule+model cascade

`training/results/hybrid_router_v2_soup3_3seed.md`:

- model-only **0,9542** → cascade **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Это offline-оценка сохранённых предсказаний на том же carve-out, не deployed
online-verifier и не доказанная экономия accepted task; по seeds неоднородно.

### Variable-k

Post-loop step1880, 32 окна ×128 tokens:

- k=2: ΔCE = −0,01419, CI включает ноль; warm time 1,51×;
- k=4: ΔCE = +0,07120, CI выше нуля; warm time 2,50×.

k=4 не default. Role quality post-loop `NOT_MEASURED`.

## 7. Доказано / не доказано / следующий гейт

| Утверждение | Статус | Граница |
|---|---|---|
| Независимый набор можно собрать и проверить | **Доказано** | 24 задачи, overlap=0, gold 24/24, воспроизводимый builder |
| Fresh A/B выполняется на GPU | **Доказано** | DGX Spark / CUDA, по 24/24 fresh генерации на модель |
| Historical SFT силён на development fixture | **Доказано в этой области** | 129/131 против 101/131, paired 28:0; raw 114/131 против 92/131 |
| Candidate лучше baseline на новых задачах | **Не доказано** | 1/24 против 0/24, единственный pass — abstain; n=24 |
| Historical 98,47 % — ожидаемое качество на новых данных | **Не подтверждено** | Fresh verify 4,17 % candidate, 0 % baseline |
| Модель готова к production | **Не доказано** | Нет schema_valid/executed L2, serving TTFT/p99, внешнего baseline и TCO |
| KDA/MLA/AttnRes/Recall/nGPT дали отдельный вклад | **Не доказано** | Нужны обученные component ablations |
| Cascade — готовый online-verifier | **Не доказано** | Offline-оценка сохранённых предсказаний, не deployed execution |

## 8. Следующий гейт

1. Расширить fresh source-disjoint набор и ввести cluster-disjoint +
   semantic audit; n=24 — только smoke milestone.
2. Разделить `json_parseable`, `schema_valid`, semantic L1 и executed L2;
   cap-hit отдельно от semantic failures, fail-closed.
3. Исправить evidence alignment: allowlist ID из входа, quote-at-declared-line,
   единый think/final parser, allowlist маршрутов и аргументов.
4. Matched component ablations и frozen router на новых источниках.
5. Serving TTFT/p50/p99, concurrency, GB10-hours и $/accepted task.

## Материалы

- Набор/аудит: `training/data/wow-v5-fresh-tasks-20261221.jsonl`,
  `reports/wow-v5-fresh-eval-20261221/dataset_audit.json`.
- Fresh A/B: `reports/wow-v5-fresh-eval-20261221.json` + candidate/baseline raw.
- Семантика: `reports/wow-v5-semantic-failures-20261221.md`.
- Архитекторский контроль: `reports/wow-v5-architect-review.md`.
- Board-рой: `reports/axiom-semantic-swarm-20261221.md`.
- Демо: `reports/axiom-architect-demo-v5-20261221.md`.
