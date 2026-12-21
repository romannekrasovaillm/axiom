# AXIOM wow v7 — статьи применены, честный отрицательный контроль (2026-12-21)

Статус: `auditor_draft`. Это не production approval. Выполнены:
**48 новые source-disjoint задачи**, раздельные уровни проверки, article-inspired
elastic-depth cascade на **DGX Spark / CUDA**, Board-рой, Plaza-заявка и
исследование GLM-5.4/Kimi по первоисточникам.

## 1. Честный финальный тезис

> **AXIOM — 199M research-контур, где модель встроена в правила и машинный
> verifier. Historical SFT и cascade показывают сильный сигнал на development
> fixture. Свежий набор из 48 задач показал его границу: 0/48 semantic L1 у
> article-inspired elastic cascade и 0/48 у single-pass. Статьи помогли не
> получить вау, а измерить, где заканчивается полезность дополнительных
> вычислений: 3× токенов и 4× wall time при нулевом выигрыше.**

Это сильнее рекламного «98 %»: есть независимый dataset, реальные генерации,
уровни json/schema/semantic/L2 и negative control.

## 2. Что сделано по статьям

### Dory / Universal Transformer / ACT

- **Elastic depth `k=1→2→4`** на реальном looped-чекпойнте `step-00001910`.
- Baseline — **single-pass k=1 того же чекпойнта**.
- Per-task compute: все depths оцениваются, затем выбирается кандидат
  **без gold** по schema, input-grounded gates, repetition/cap и compute budget.
- Это per-task elastic compute, а не learned per-position halting (ACT) и не
  настоящий self-speculative cache.

### GLM-5.4

Первоисточники: https://z.ai/blog/glm-5.4, https://docs.z.ai/guides/llm/glm-5.4

- 28 слоёв GLM-5 base исполняются в две итерации на 750B scale; per-token gated
  progressive updates; sparse KV/sliding window/index reuse.
- Continued training; iso-parameter абляции 1B/4B/30B/750B; примерно +10 %
  training compute в 30B.
- Для AXIOM: **adoption HOLD**. Нужна отдельная `k=2` gated-update абляция с
  `k=1` parity, изолированная от Recall/AttnRes/boundary_norm, fresh holdout и
  equal-compute/wall-clock контроли. Sparse KV/index optimizations пока не
  переносить: AXIOM использует dense reference/full-forward.

### Kimi

- **K2:** около 1T total/32B active, 61 слой, 384 routed experts top-8 + shared,
  MLA, 128K. Pretrain 15,5T tokens с MuonClip/QK-Clip. Agentic post-training:
  simulated environments, rubric filtering, rejection sampling, RLVR с
  self-critique.
- **K2 Thinking:** 256K, reasoning/function calls, weight-only INT4 QAT для MoE;
  Heavy Mode = 8 параллельных траекторий + агрегация и дополнительная стоимость.
- **Kimi Linear:** 48B total/3B active, **20 KDA + 7 full-attention/MLA** слоёв,
  отношение примерно 3:1 — ближе всего к гибриду AXIOM.
- Для AXIOM: matched KDA+MLA/full-MLA абляции при одинаковых данных/compute/seeds;
  verifiable trajectory synthesis + rejection SFT перед RLVR; KDA streaming↔chunk
  parity, state reset/carry и batch-invariance.

## 3. Свежий A/B: фактические результаты

`reports/wow-v7-research-cascade-20261221.json`, `status=complete`.

Протокол: fresh greedy `net.infer.generate_fast`, `temperature=0`, до 320 новых
токенов на попытку, по **48/48 реальных генераций** на модель. Полные
prompt/raw/expected/attempts и SHA-256 сохранены. Selection не использует gold.

| Уровень | Candidate elastic k=1→2→4 | Baseline single-pass k=1 |
|---|---:|---:|
| `json_parseable` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `schema_valid` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `semantic_l1` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `executed_l2` | **NOT_MEASURED (48)** | **NOT_MEASURED (48)** |

Paired: `both_pass=0`, `candidate_only_pass=0`, `baseline_only_pass=0`,
`both_fail=48`.

**Выигрыш статей на semantic L1: Δ = 0 п.п.** Ни одна из 48 задач не решена ни
elastic cascade, ни single-pass.

### Стоимость

| Метрика | Candidate | Baseline |
|---|---:|---:|
| Токены всех попыток | **46 080** | **15 360** |
| Wall time | **1485,63 с** | **370,29 с** |
| Cap-hits | **48** | **48** |

**3,00× токенов**, **4,01× wall time**. Это не «подумать дольше и стать умнее»,
а честная стоимость полного набора глубин.

## 4. Почему это не просто «плохая модель»

- Historical SFT: **129/131 = 98,47 %** против **101/131 = 77,10 %**,
  paired **28:0**; raw **114/131 = 87,02 %** против **92/131 = 70,23 %**.
  Но это development/selection fixture с near-duplicates и selection bias.
- Rule+model cascade: **0,9542 → 0,9873**, paired Δ **+3,31 п.п.**,
  CI **[+1,53;+5,09]**, модель вызывается только для 51/131 задач. Это offline-
  оценка сохранённых предсказаний, не deployed online-verifier.
- Looping post1880: k=2 ΔCE = −0,01419, CI включает ноль; k=4 ΔCE = +0,07120,
  warm time 2,50×. Role quality post-loop `NOT_MEASURED`.

**Historical SFT и cascade остаются сильными в своей области, но свежий A/B
показал, что эта область не равна новым задачам.**

## 5. Что было исправлено по независимому eval-review

`reports/frontier-eval-review.md` нашёл дефекты ранней версии cascade:

- преждевременный stop у wrong route/пустых findings/contracts — теперь все
  глубины оцениваются (`EARLY_STOP=False`);
- repetitive non-null мог победить clean null — теперь `clean` приоритетнее
  `non_null`;
- v6 baseline смешивал модели — теперь явная пометка **no cross-checkpoint delta**;
- tokens/cap учитывались только selected — теперь суммируются все attempts;
- resume проверяет attempts и соответствие `model_label`/`checkpoint_sha256`.

Подтверждено: прямого gold-flow в selection нет; уровни и знаменатели корректны;
L2 = `NOT_MEASURED`, не ложный pass.

## 6. Доказано / не доказано / следующий гейт

| Утверждение | Статус | Доказательство и граница |
|---|---|---|
| Historical SFT силён на development fixture | **Доказано в этой области** | 129/131 против 101/131, paired 28:0; raw 114/131 против 92/131 |
| Cascade полезен как solution architecture | **Доказано на carve-out** | 0,9542→0,9873, CI; нужен fresh frozen-policy holdout и cost accepted task |
| Elastic depth реально исполняется | **Доказано** | Реальный looped checkpoint, k=1/2/4, 48/48 попыток на модель |
| Elastic depth улучшает модель | **Не подтверждено** | 0/48 semantic L1 у candidate и baseline; cost 3× tokens, 4× wall |
| GLM-5.4/Kimi подходят AXIOM как готовые рецепты | **Не доказано** | Только исследовательская программа; matched ablations обязательны |
| Валидный JSON означает правильную работу | **Опровергнуто** | Даже schema-валидные ответы не дают semantic L1 на новых задачах |
| Production/TCO | **Не доказано** | Нет executed L2, serving TTFT/p99, concurrency и $/accepted task |

## 7. Следующий гейт

1. **Семантическая база перед compute:** allowlist ID из входа,
   quote-at-declared-line, allowlist маршрутов и обязательных аргументов,
   EOS/repetition regressions.
2. **Matched `k=2` gated-update абляция** с `k=1` parity, отдельно от
   Recall/AttnRes/boundary_norm, fresh source-disjoint holdout и
   equal-compute/wall-clock контроль.
3. **KDA streaming↔chunk parity**, state reset/carry и batch-invariance.
4. **Verifiable trajectory synthesis + rejection SFT** перед RLVR;
   self-judge не является финальным PASS.
5. Только после quality baseline — matched component ablations и
   serving/QAT/speculative decoding.

## Материалы

- Рой и Plaza: `reports/axiom-frontier-swarm-20261221.md`.
- Research GLM/Kimi: `reports/frontier-research-glm-kimi-20261221.md`.
- Анализ эффекта статей: `reports/wow-v7-research-improvement-20261221.md`.
- Свежий A/B: `reports/wow-v7-research-cascade-20261221.json` + raw dirs.
- Протокол: `reports/wow-v7-research-cascade-20261221/research_cascade.py`,
  `protocol_selftest.py`.
- Демо: `reports/axiom-architect-demo-v7-20261221.md`.
