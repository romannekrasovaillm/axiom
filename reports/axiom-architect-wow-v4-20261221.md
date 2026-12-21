# AXIOM wow v4 — архитекторский разбор (2026-12-21)

Статус: `auditor_draft`, собрано по результатам **нового настоящего Board-роя**
(offers `offer-36…39`, 4 исполнителя, все `done`, findings `70…74`). Протокол:
`reports/axiom-wow-swarm-v4-20261221.md`.

Это не production approval. Главное отличие v4: **есть полноценный свежий A/B
на новых задачах**, и он заставляет ужесточить тезис, а не приукрасить его.

## 1. Честный финальный тезис

> **AXIOM — 199M research-контур, где модель встроена в правила и машинный
> verifier АрхСпайна. Historical SFT и cascade показывают сильный внутренний
> сигнал на development fixture. Но свежая оценка на 12 новых source-disjoint
> задачах дала лишь 1/12 exact verify у кандидата и baseline. Значит,
> переносимость на новые задачи не доказана. Следующий результат — не новые
> проценты на старом наборе, а устойчивость на независимых данных.**

Для архитекторов это сильнее маркетингового «98 %»: показана работающая
измерительная машина, которая способна опровергнуть собственную победную историю.

## 2. Новый ключевой факт: fresh A/B завершён

`reports/wow-v4-fresh-eval-20261221.json`, `status=complete`.

### Данные и протокол

- **12 новых задач**: 4 route, 4 findings, 4 contracts.
- Новые IDs, исходные документы и fixture trees; gold проходит `sim.verify`
  **12/12**.
- Exact ID/source/fixture/normalized-full-prompt overlap с 16 586
  существующими строками = **0**. Это не доказательство отсутствия
  семантических near-duplicates.
- **Fresh greedy CPU inference** `net.infer.generate_fast` для
  `deep1665-soup3-1463-tokDS` и `ax199-hard1-s1337`.
- По 12/12 реальных генераций на модель; полные prompt/raw/expected,
  per-task verdicts, SHA-256 чекпойнтов, токенизаторов, dataset и кода.
  Ожидаемые строки не подставлялись вместо ответов модели.

### Результаты original `sim.verify`

| Модель | Route | Findings | Contracts | Итого | Strict JSON |
|---|---:|---:|---:|---:|---:|
| Candidate soup3 | 1/4 | 0/4 | 0/4 | **1/12 = 8,33 %** | 10/12 = 83,33 % |
| Baseline ax199-hard1 | 0/4 | 1/4 | 0/4 | **1/12 = 8,33 %** | 11/12 = 91,67 % |

Paired: `both_pass=0`, `candidate_only=1`, `baseline_only=1`, `both_fail=10`.
Разница verify rate = **0 п.п.**; strict JSON у baseline на 8,33 п.п. выше.

**Вывод:** на этом маленьком свежем наборе кандидат не лучше baseline, а
исторические 129/131 не переносятся. n=12 недостаточно для статистического
обобщения, но достаточно, чтобы запретить утверждение «доказано качество на
новых задачах».

### Пример полезного failure signal

- Candidate единственный раз прошёл route `unavailable-sequence-render`
  корректным `null` (abstain).
- Baseline единственный раз прошёл finding `duplicate-ledger-ad` с правильным
  file/line/quote/severity/id.
- Contracts не прошёл **никто из 4 задач у обеих моделей**, хотя strict JSON
  часто был валиден: проблема не только формат, но и содержимое.

Это даёт конкретный следующий гейт: улучшать семантическую точность, а не
добиваться лишь валидного JSON.

## 3. Что остаётся сильным — в своей области

### 3.1. Historical SFT: парный эффект подтверждён на fixture

`reports/wow-role-eval-20261221-paired.json`:

- think-stripped: **129/131 = 98,47 %** против **101/131 = 77,10 %**,
  paired **28:0**;
- raw: **114/131 = 87,02 %** против **92/131 = 70,23 %**, paired **31:9**;
- r2 tool-routing: **98/100 против 70/100**; база без SFT 0/131.

Независимый агент v4 пересчитал per-row записи и подтвердил эти числа.
Но это development/selection fixture: 90 уникальных normalized prompts на
131 строку, selection bias, нет внешнего matched baseline. Fresh A/B показал,
что **эта область не равна новым задачам**.

### 3.2. Rule+model cascade: архитектурно полезная схема

`training/results/hybrid_router_v2_soup3_3seed.md`, отдельный
prefill-thinkeval, три seeds:

- model-only **0,9542** → cascade v2 **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53; +5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Архитектурный смысл: модель вызывается только там, где правила не покрывают
запрос, а не заменяет детерминированный контур. Но это offline-оценка
сохранённых предсказаний на том же carve-out, не deployed online-verifier и
не доказанная экономия accepted task; по seeds эффект неоднороден.

### 3.3. Variable-k исполняется, но качества не добавляет

Post-loop step1880, один checkpoint, 32 окна ×128 tokens:

- k=2: ΔCE = −0,01419, CI включает ноль; warm time 1,51×;
- k=4: ΔCE = +0,07120, CI выше нуля; warm time 2,50×.

k=4 не default. Отдельный GB10 training loadtest: peak memory +0,79 %,
step time +25,3 %. Это не serving, не TTFT/p99 и не TCO. Role quality
post-loop `NOT_MEASURED`.

## 4. Техническая анатомия по независимому разбору

- **199 464 819 total params**; active backbone/token 42 789 356 — total ≠ active.
- **KDA:** recurrent state существует, но текущий proof идёт через chunked
  path; streaming/1M-выигрыш не доказан.
- **MLA:** dense reference/oracle; decode кэширует up-projected K/V, не только
  latent, поэтому доказанной экономии KV-cache нет.
- **AttnRes:** additive, full-prefix O(L²d); отдельный вклад не изолирован.
- **Looping:** физически 2 input + 4 shared recurrent + 2 output; повторяются
  только 4 core-слоя, не вся сеть.
- **TBPTL-1:** ранние проходы отрезаны `stop_gradient`; Recall/cross-loop
  AttnRes требуют full BPTT — memory-result TBPTL на них не переносится.

Implemented ≠ evaluated: отдельные обученные Recall/AttnRes/nGPT arms нужны.

## 5. Provenance v4: проверка самой проверки

`reports/wow-v4-repro-hardening.json`:

- полные SHA-256 `sim.py`, validator, grammar, model manifest, dataset и
  дополнительных артефактов;
- fixture tree `/tmp/archspine-sim-v1`: **537 файлов**, tree hash совпал,
  `restore_fixtures.py --check` → gold-check OK;
- validator дважды: оба `rc=0`, **6/6 PASS**, stdout побайтово одинаков;
- negative controls: `truncated`, `duplicate`, `raw_corruption`,
  `expected_corruption`, `stale_machine_check` — все ожидаемо `rc=1`;
- команды, Python 3.11.8, полные stdout/stderr и их SHA-256 сохранены.

Это воспроизводимость scoring/provenance, не fresh generation и не полный
training rerun. Канонический набор примеров теперь защищён exact-set и
uniqueness-проверками, а не только содержимым отдельных строк.

## 6. Доказано / не доказано / следующий гейт

| Утверждение | Статус | Доказательство и граница |
|---|---|---|
| SFT даёт сильный сигнал на development fixture | **Доказано** | 129/131 против 101/131, paired 28:0; raw 114/131 против 92/131 |
| Cascade полезен как solution architecture | **Доказано на carve-out** | 0,9542→0,9873, CI; нужен fresh frozen-policy holdout и cost accepted task |
| Кандидат лучше baseline на новых задачах | **Не подтверждено** | Fresh: 1/12 у обоих, both_fail=10; n=12, нужен больший набор |
| Исторические 98,47 % — ожидаемое качество на новых данных | **Не подтверждено** | Fresh: 8,33 % exact verify; development fixture ≠ source-disjoint |
| Variable-k исполняется | **Доказано** | Один checkpoint, k=1/2/4, CE/time; quality gain не следует |
| k=4 улучшает модель | **Опровергнуто на срезе** | CE хуже, warm time 2,50×; k=4 не default |
| Вклад KDA/MLA/AttnRes/Recall/nGPT изолирован | **Не доказано** | Нужны обученные component ablations |
| Production/TCO | **Не доказано** | Нет serving TTFT/p99, concurrency, внешнего baseline и $/accepted task |
| Воспроизводимость scoring | **Доказана в заявленной области** | Полные hashes, fixture tree, повторный validator, negative controls |

## 7. Следующий гейт

1. Увеличить fresh source-disjoint набор и разбить по независимым документам;
   per-document/cluster paired statistics, immutable versioned snapshots.
2. Разобрать failure profile: почему contracts 0/4 у обеих моделей, candidate
   findings 0/4, baseline route 0/4. Не менять gold под ответы.
3. Matched component ablations и frozen router на новых источниках.
4. Serving TTFT/p50/p99, concurrency, GB10-hours и $/accepted task.

## Материалы

- Рой: `reports/axiom-wow-swarm-v4-20261221.md`.
- Fresh eval: `reports/wow-v4-fresh-eval-20261221.json` + raw dirs.
- Provenance: `reports/wow-v4-repro-hardening.json`.
- Независимый review: `reports/wow-v4-architect-review.md`.
- Демо: `reports/axiom-architect-demo-v4-20261221.md`.
