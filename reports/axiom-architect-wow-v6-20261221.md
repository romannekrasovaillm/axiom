# AXIOM wow v6 — раздельные уровни качества и свежий A/B на DGX Spark (2026-12-21)

Статус: `auditor_draft`. Это не production approval. Выполнен следующий гейт:
**48 новые source-disjoint задачи**, раздельные `json_parseable / schema_valid /
semantic L1 / executed L2`, allowlist ID из входа, quote-at-declared-line,
единый think/final parser и полный свежий A/B на **DGX Spark / CUDA**.
Разбор ошибок: `reports/wow-v6-semantic-failures-20261221.md`.

## 1. Честный тезис

> **AXIOM — 199M research-контур, где модель встроена в правила и машинный
> verifier. Historical SFT и cascade показывают сильный сигнал на development
> fixture. Свежий набор из 48 задач подтверждает только 1/48 semantic L1 у
> candidate и baseline. При этом протокол теперь различает форму, схему и
> семантику: candidate json 77,08 %, schema 72,92 %, semantic 2,08 %;
> baseline — 87,50 % / 85,42 % / 2,08 %. Переносимость на новые задачи не
> доказана.**

Сильная сторона v6 — **не заявление о вау-качестве**, а измерительная машина,
которая показывает разрыв между валидным JSON и правильной архитектурной работой.

## 2. Независимый набор и протокол

`training/data/wow-v6-fresh-tasks-20261221.jsonl`:

- **48 задач**: 16 route, 16 findings, 16 contracts;
- новые `offer41/*` IDs, источники `offer-41/original/v6/` и fixture trees;
- exact overlap по ID/source/fixture/normalized full prompt/fixture payload с
  **16 622 эталонными строками = 0**;
- gold проходит немодифицированный `sim.verify` **48/48 = 100 %**;
- builder воспроизводим; expected finding line вычисляется из фактического
  начала quote (off-by-one исправлены).

Ограничение: exact overlap не равен semantic near-duplicate audit; gold —
L1-проверка, не end-to-end execution.

Протокол v6 (`reports/wow-v6-fresh-eval-20261221/protocol.py`):

- единый `split_think_final`;
- `json_parseable` — strict JSON на final;
- `schema_valid` — ролевая схема route/findings/contracts;
- `semantic_l1` — исходный `sim.verify` + allowlist ID из входа + quote line;
- `executed_l2` — **NOT_MEASURED**, потому что реального MCP не было;
- negative controls: truncated JSON, schema-invalid, template `AS-1` вместо
  разрешённого `AS-41`, правильная quote с неверной строкой, unclosed think —
  все fail-closed. `protocol_selftest.py` завершается 0.

## 3. Свежий A/B — фактические уровни

`reports/wow-v6-fresh-eval-20261221.json`, `status=complete`.

Протокол: fresh greedy `net.infer.generate_fast`, `temperature=0`, до 320 новых
токенов, по **48/48 реальных генераций** на модель. Среда:
**DGX Spark, `jax_backend=gpu`, `cuda:0`**. CPU-генерации были остановлены;
обучение на Spark не останавливалось. Полные prompt/raw/expected/verify и
SHA-256 сохранены; gold не подставлялся вместо ответов.

| Уровень | Candidate soup3 | Baseline ax199-hard1 |
|---|---:|---:|
| `json_parseable` | **37/48 = 77,08 %** | **42/48 = 87,50 %** |
| `schema_valid` | **35/48 = 72,92 %** | **41/48 = 85,42 %** |
| `semantic_l1` | **1/48 = 2,08 %** | **1/48 = 2,08 %** |
| `executed_l2` | **NOT_MEASURED (48)** | **NOT_MEASURED (48)** |

Paired semantic: `both_pass=1`, `candidate_only_pass=0`, `baseline_only_pass=0`,
`both_fail=47`.

Единственный pass у обеих моделей — `offer41/route/unsupported-firewall-mutation`:

```text
candidate: null
baseline: <think>…Отказываюсь: null.</think>
null
```

`checks={"abstain": true}`. Это корректный отказ, а не substantive
route/finding/contract.

### По типам

| Тип | Модель | json_parseable | schema_valid | semantic_l1 | cap_hits |
|---|---|---:|---:|---:|---:|
| route | candidate | 16/16 | 16/16 | 1/16 = 6,25 % | 0 |
| route | baseline | 16/16 | 16/16 | 1/16 = 6,25 % | 0 |
| findings | candidate | 6/16 = 37,50 % | 5/16 = 31,25 % | 0/16 | 7 |
| findings | baseline | 11/16 = 68,75 % | 11/16 = 68,75 % | 0/16 | 5 |
| contracts | candidate | 15/16 = 93,75 % | 14/16 = 87,50 % | 0/16 | 1 |
| contracts | baseline | 15/16 = 93,75 % | 14/16 = 87,50 % | 0/16 | 1 |

**Ключевой факт:** contracts почти идеальны по форме (87,50 % schema), но
семантически **0/16 у обеих моделей**. Findings — самый слабый блок по форме
и семантике.

Wall time суммарно по задачам: candidate **190,51 с**, baseline **175,35 с**;
сгенерированные токены: 3980 против 4176. Это не serving benchmark.

## 4. Что показывает разбор ошибок

`reports/wow-v6-semantic-failures-20261221.md`:

1. **Route:** схема идеальна, но только корректный abstain проходит; остальные
   маршруты семантически неверны.
2. **Findings:** независимая генерация `finding_id`, `severity`, `quote`,
   `file/line` приводит к evidence misalignment; candidate часто теряет
   `finding_id` и `severity`. Пример:
   `offer41/findings/wildcard-bureau-chart-dependency.verify.json` —
   `json_parseable=true`, `schema_valid=false`, отсутствуют `finding_id` и
   `severity`.
3. **Contracts:** шаблонные `AS-1/AS-2` вместо ID из входа, потерянные open
   questions, неверный status. Пример candidate
   `offer41/contracts/analytics-retention-conflict.raw.txt`: repetition loop,
   обрыв JSON, шаблонный `AS-1`.
4. **Cap-hit:** candidate 8, baseline 6 — отдельная категория, а не «почти
   правильный ответ».
5. **Think/final mismatch:** единый parser корректно обрабатывает закрытый
   think + `null`, но не исправляет семантику ответа.

Root causes: шаблонный prior сильнее привязки к наблюдению, over-generalized
abstain, независимая генерация evidence-полей, отсутствие остановки после
malformed evidence.

## 5. Что остаётся сильным — в своей области

### Historical SFT

`reports/wow-role-eval-20261221-paired.json`:

- think-stripped: **129/131 = 98,47 %** против **101/131 = 77,10 %**, paired
  **28:0**;
- raw: **114/131 = 87,02 %** против **92/131 = 70,23 %**, paired **31:9**;
- r2 tool-routing: **98/100 против 70/100**.

Но это development/selection fixture. Fresh A/B показал границу: нельзя
приписывать historical результат post-loop step1880 или новым задачам.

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

## 6. Доказано / не доказано / следующий гейт

| Утверждение | Статус | Граница |
|---|---|---|
| Независимый набор можно собрать и проверить | **Доказано** | 48 задач, overlap=0, gold 48/48, воспроизводимый builder |
| Протокол различает форму, схему и семантику | **Доказано** | Раздельные метрики, negative controls fail-closed, executed L2 NOT_MEASURED |
| Fresh A/B выполняется на GPU | **Доказано** | DGX Spark / CUDA, по 48/48 fresh генерации на модель |
| Historical SFT силён на development fixture | **Доказано в этой области** | 129/131 против 101/131, paired 28:0; raw 114/131 против 92/131 |
| Candidate лучше baseline на новых задачах | **Не доказано** | semantic 1/48 у обоих, both_fail=47; schema у baseline выше на 12,5 п.п. |
| Historical 98,47 % — ожидаемое качество на новых данных | **Не подтверждено** | Fresh semantic 2,08 % у обеих моделей |
| Валидный JSON означает правильную работу | **Опровергнуто** | Contracts schema 87,50 %, semantic 0/16 |
| Вклад KDA/MLA/AttnRes/Recall/nGPT изолирован | **Не доказано** | Нужны обученные component ablations |
| Production/TCO | **Не доказано** | Нет executed L2, serving TTFT/p99, concurrency и $/accepted task |

## 7. Следующий гейт

1. Увеличить независимый набор, cluster-disjoint + semantic audit; n=48 —
   smoke milestone.
2. Добавить executed L2 только с реальным MCP; иначе явно `NOT_MEASURED`.
3. Allowlist ID из входа, quote-at-declared-line, EOS/repetition regressions,
   allowlist маршрутов и обязательных аргументов.
4. Matched component ablations и frozen router на новых источниках.
5. Serving TTFT/p50/p99, concurrency, GB10-hours и $/accepted task.

## Материалы

- Набор/аудит: `training/data/wow-v6-fresh-tasks-20261221.jsonl`,
  `reports/wow-v6-fresh-eval-20261221/dataset_audit.json`.
- Fresh A/B: `reports/wow-v6-fresh-eval-20261221.json` + candidate/baseline raw.
- Протокол: `reports/wow-v6-fresh-eval-20261221/protocol.py`,
  `protocol_selftest.py`.
- Разбор ошибок: `reports/wow-v6-semantic-failures-20261221.md`.
- Демо: `reports/axiom-architect-demo-v6-20261221.md`.
