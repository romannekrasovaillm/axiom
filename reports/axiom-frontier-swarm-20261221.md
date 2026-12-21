# Board-рой и Plaza для AXIOM frontier — 2026-12-21

Статус: `auditor_draft` координатора. Запущены **4 независимых Board-задания**,
**4 фоновых субагента**, **дополнительный архитекторский субагент** и заявка
в Plaza. Новые training не запускались; inference выполняется отдельным
article-inspired cascade на DGX Spark.

## 1. Независимые задания и отчёты

| Board / исполнитель | Роль | Отчёт | Статус |
|---|---|---|---|
| `offer-43` GLM-5.4 research / `sa-20261221-165744-21-4064337-2` (`glm54-researcher`) | verification | `reports/frontier-glm54-research.md` | **done**, finding-78 |
| `offer-44` Kimi research / `sa-20261221-165744-22-4064337-2` (`kimi-researcher`) | verification | `reports/frontier-kimi-research.md` | **done**, finding-79 |
| `offer-45` architecture review / `sa-20261221-165744-23-4064337-2` (`frontier-architect`) | adversarial | `reports/frontier-architecture-review.md` | **done**, координатор добил независимым `sa-20261221-170633-26-4064337-2` (`general`) |
| `offer-46` eval review / `sa-20261221-165744-24-4064337-2` (`frontier-eval-reviewer`) | adversarial | `reports/frontier-eval-review.md` | **done**, найдены P0–P2 дефекты и подтверждения |

Отдельный независимый архитекторский разбор: 5 сильных сторон и 7 приоритетных
улучшений по Dory/UT/ACT/GLM/Kimi. Рекомендация — HOLD для production/frontier
claims и `k=4` default; GO для обратимой research-программы.

## 2. Plaza и субагенты

- `plaza status`: pool running=0, activeSwarms=0, stalledSwarms=0, knownAgents=3.
- `plaza propose launch_swarm` создана заявка **`plz-1797861464-E95F`** с
  кодовой фразой **`E95F`**. Она **pending**: инструмент сам ничего не
  исполняет, требуется повтор человеком. Я не выдаю запуск Plaza за состоявшийся.
- Независимо от Plaza реальная работа запущена через Board task-offers и
  `subagent_run`; найденные отчёты и Board-находки перечислены выше.

## 3. Что дал рой по существу

### GLM-5.4 (`reports/frontier-glm54-research.md`)

- Официальные материалы Z.ai: **28 слоёв GLM-5 base исполняются в две итерации
  на 750B scale**; per-token gated progressive updates, совместное использование
  sparse KV с отдельным sliding window, повторное использование sparse-attention
  indices.
- Обучение: continued training уже предобученной базы; проверки 1B/4B/30B/750B;
  в 30B iso-parameter абляции заявлено примерно **+10% training compute**.
- Agentic post-training, точные формулы gates, RL/RLVR, доступность весов и
  лицензии — **[ТРЕБУЕТ ПРОВЕРКИ]**.
- Для AXIOM: adoption **HOLD**. Кандидат — отдельная `k=2` gated-update абляция
  с `k=1` parity, изолированная от Recall/AttnRes/boundary_norm, fresh
  source-disjoint holdout и equal-compute/wall-clock контроль. KV/index
  optimizations пока не переносить: AXIOM использует dense reference/full-forward.

### Kimi (`reports/frontier-kimi-research.md`)

- **K2/K2-Instruct:** около 1T total/32B active, 61 слой, 384 routed experts
  top-8 + shared, MLA, 128K. Pretrain 15,5T tokens с MuonClip/QK-Clip.
  Agentic post-training: simulated environments, rubric filtering, rejection
  sampling, RLVR с self-critique.
- **K2 Thinking:** 256K, чередование reasoning/function calls, weight-only INT4
  QAT для MoE; Heavy Mode = 8 параллельных траекторий + агрегация и дополнительная
  стоимость. Это claims вендора, не AXIOM.
- **Kimi Linear:** 48B total/3B active, **20 KDA + 7 full-attention/MLA** слоёв,
  отношение примерно 3:1. Ближе всего к гибриду AXIOM. Заявленные 75% KV-saving
  и до 6× decoding не переносятся автоматически.
- Для AXIOM: P0 — verifiable trajectory synthesis + rejection SFT, self-judge не
  финальный PASS; доказать KDA streaming↔chunk parity, state reset/carry,
  batch-invariance. P1 — matched KDA+MLA/full-MLA и MuonClip-абляции при
  одинаковых данных/compute/seeds.

### Architecture review (`reports/frontier-architecture-review.md`)

- 5 сильных сторон: обратимый Dory/UT-style loop 2/4/2, KDA+MLA 3:1, stateful
  decode, deterministic difficulty-aware RLVR, изолированные экспериментальные
  флаги и честный evaluator.
- 7 приоритетов: grounded semantic quality; причинно чистые matched baselines;
  adaptive compute с selected-vs-oracle полной стоимостью; изолированные
  boundary/gates абляции и train/decode parity; verifier-gated agentic data
  engine; KDA/MLA numerical parity и независимый long-context benchmark;
  serving/QAT/speculative decoding только после quality baseline.

### Eval review (`reports/frontier-eval-review.md`)

Подтверждено: прямого gold-flow в selection нет; уровни и знаменатели корректны;
L2 = `NOT_MEASURED`, не ложный pass; внутренняя v7-пара использует одинаковые
checkpoint/config/tokenizer paths; paired-арифметика корректна.

Найденные дефекты исправлены координатором в cascade:
- преждевременный stop у wrong route/пустых findings/contracts — теперь все
  глубины оцениваются (`EARLY_STOP=False`);
- repetitive non-null мог победить clean null — теперь clean идёт раньше
  non_null в `selection_score`;
- v6 baseline смешивал модели — теперь явная пометка «no cross-checkpoint delta»;
- tokens/cap учитывались только для selected — теперь суммируются все attempts;
- resume проверяет attempts и соответствие model_label/checkpoint_sha256.

## 4. Связь с фактическим A/B

Article-inspired cascade `reports/wow-v7-research-cascade-20261221/` реализован
и прогоняется на **DGX Spark / CUDA**, на **48 тех же задачах**. Historical SFT
не looped (`loop.enabled=False`), поэтому для честного elastic-depth теста
используется реальный looped-чекпойнт `step-00001910`:
candidate = elastic k=1→2→4, baseline = single-pass k=1 того же чекпойнта.
Selection не использует gold; полные raw/attempts/metrics/hashes сохраняются.
