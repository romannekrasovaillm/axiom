# Research: GLM-5.4 и Kimi для AXIOM — первоисточники и применимость (2026-12-21)

Статус: `auditor_draft`. Это исследование по первоисточникам и независимым
исполнителям Board-роя, а не воспроизведение vendor benchmarks. Отчёты
исполнителей: `reports/frontier-glm54-research.md`,
`reports/frontier-kimi-research.md`, `reports/frontier-architecture-review.md`.

## 1. Что подтверждено первоисточниками

### GLM-5.4 / Z.ai

Официальные страницы: https://z.ai/blog/glm-5.4 и https://docs.z.ai/guides/llm/glm-5.4

- **28 слоёв GLM-5 base исполняются в две итерации на 750B scale**. Это прямая
  аналогия с looped-ядром AXIOM: параметры повторяются, а не увеличиваются.
- **Per-token gated progressive updates**: обновления состояния по токенам,
  совместное использование sparse KV с отдельным sliding window и повторное
  использование sparse-attention indices.
- Обучение — **continued training уже предобученной базы**, проверки
  1B/4B/30B/750B; в 30B iso-parameter абляции заявлено примерно
  **+10 % training compute**. В 200K long-context SFT заявлено сокращение
  вывода на 10–14 % — это vendor-specific результат, не гарантия для AXIOM.
- Agentic interface: function calling, JSON, streaming/tool streaming,
  сохранение thinking.
- **[ТРЕБУЕТ ПРОВЕРКИ]**: agentic post-training, RL/RLVR, точные формулы gates,
  rollout infrastructure, доступность весов и лицензии.

Применимость к AXIOM:

- У AXIOM уже есть continued training с loop `[2,4,2]`. Но локальные результаты
  не подтверждают выигрыш: post-loop k=2 ΔCE = −0,01419 с CI, включающим ноль;
  k=4 ухудшил CE на +0,07120 (`reports/wow-ab-architecture-20261221.json`).
- Boundary-state ratio ≈3,15 на втором проходе
  (`reports/boundary-norm-measure-20261221.json`) — гейтинг/нормы важнее,
  чем простое увеличение k.
- **Не переносить** sparse KV/index optimizations: AXIOM использует dense
  reference и full-forward experimental decoder.

Решение по GLM-5.4: **adoption HOLD**. Исследовательский кандидат — отдельная
`k=2` gated-update абляция с `k=1` parity, изолированная от Recall/AttnRes/
boundary_norm, fresh source-disjoint holdout и equal-compute/wall-clock контроль.

### Kimi / Moonshot AI

#### K2 / K2-Instruct

Первоисточники: https://arxiv.org/html/2507.20534v2,
https://github.com/MoonshotAI/Kimi-K2

- Около **1T total / 32B active**, 61 слой, **384 routed experts top-8 + shared**,
  MLA, 128K context.
- Pretrain на **15,5T tokens** с **MuonClip/QK-Clip**.
- Agentic post-training: эволюция доменов/tools/agents, simulated environments,
  rubric-фильтрация, rejection sampling и RLVR с self-critique.

#### K2 Thinking

Первоисточники: https://www.kimi.com/blog/kimi-k2-thinking.html,
https://huggingface.co/moonshotai/Kimi-K2-Thinking

- **256K context**, чередование reasoning/function calls, **weight-only INT4 QAT**
  для MoE.
- Заявленные 200–300 вызовов и примерно 2× generation speedup — claims вендора,
  не AXIOM. **Heavy Mode = 8 параллельных траекторий с последующей агрегацией**
  и дополнительная стоимость, а не бесплатный выигрыш.

#### Kimi Linear

Первоисточники: https://arxiv.org/html/2510.26692v2,
https://github.com/MoonshotAI/Kimi-Linear

- **48B total / 3B active**, **20 KDA + 7 full-attention/MLA слоёв**,
  отношение примерно **3:1**.
- Release checkpoints обучены на **5,7T tokens**, а matched architecture
  comparisons выполнены на **1,4T** — эти значения нельзя смешивать.
- Заявленные **75 % KV-saving** и до **6× decoding** не переносятся автоматически.

Это ближе всего к архитектуре AXIOM (KDA+MLA гибрид). Для AXIOM полезны не
размеры MoE, а **matched KDA+MLA/full-MLA абляции при одинаковых данных,
compute и seeds**.

#### Kimi k1.5

- Полезны **partial rollouts**, online mirror descent, отбор accurately
  evaluable prompts и long2short.
- **[ТРЕБУЕТ ПРОВЕРКИ]**: точные parameter count/topology для k1.5; нельзя
  заимствовать параметры K2.

## 2. Что именно применено в AXIOM v7

| Идея из источников | Применение в article-inspired cascade | Что не переносится |
|---|---|---|
| GLM/Dory looped weights | **Per-task elastic depth k=1→2→4** на реальном looped-чекпойнте `step-00001910`; baseline = single-pass k=1 того же чекпойнта | Нет обещания, что k>1 лучше; это измеряемый эксперимент |
| Universal Transformer / ACT | Адаптивное вычисление: глубина выбирается по задаче и structural outcome, а не фиксированная для всех | Нет learned per-position halting; это per-task policy, не ACT внутри сети |
| Dory self-speculative decoding | Кандидаты на разных k и выбор **без gold** по schema/input-grounded gates, repetition/cap и compute budget | Не реализован настоящий self-speculative cache; это selection cascade |
| Dory elastic KV / last-loop cache | Не используется: decoder остаётся full-forward | Нет заявленной экономии KV или serving speedup |
| Kimi K2/Kimi Linear hybrid KDA+MLA | В research-разборе: matched KDA+MLA/full-MLA абляции как следующий шаг | Не копируются MoE, vocab, KV speedups |
| Kimi K2 Thinking Heavy Mode | Не используется: вместо 8 траекторий только depths 1/2/4 с честной полной стоимостью | Нет бесплатного Heavy Mode и self-judge как PASS |
| Kimi agentic post-training | В roadmap: verifiable trajectory synthesis + rejection SFT перед RLVR | Нет нового RL-обучения в этом ходе |

Важно: **historical SFT модели soup3 и ax199-hard1 не looped**
(`loop.enabled=False`). Поэтому elastic depth честно проверяется на реальном
looped-чекпойнте, а не имитируется на historical SFT.

## 3. Что было исправлено по независимому eval-review

`reports/frontier-eval-review.md`:

- преждевременный stop у wrong route/пустых findings/contracts — теперь все
  глубины оцениваются (`EARLY_STOP=False`);
- repetitive non-null мог победить clean null — теперь `clean` приоритетнее
  `non_null`;
- v6 baseline смешивал модели — теперь явная пометка **no cross-checkpoint delta**;
- tokens/cap учитывались только selected — теперь суммируются все attempts;
- resume проверяет attempts и соответствие `model_label`/`checkpoint_sha256`.

Подтверждено: прямого gold-flow в selection нет; уровни и знаменатели корректны;
L2 = `NOT_MEASURED`, не ложный pass.

## 4. Следующий гейт

1. Завершить fresh A/B на 48 задачах и опубликовать полные raw/metrics/hashes.
2. Сделать matched `k=2` gated-update абляцию с `k=1` parity, отдельно от
   Recall/AttnRes/boundary_norm, с fresh source-disjoint holdout и
   equal-compute/wall-clock контролями.
3. Проверить KDA streaming↔chunk parity, state reset/carry и batch-invariance.
4. После качественного baseline — matched component ablations, verifiable
   trajectory synthesis + rejection SFT, затем serving/QAT/speculative decoding.
5. Не делать production/frontier-claims, пока semantic L1 и executed L2 не
   подтверждены на независимых данных.

Итоговый вывод: идеи GLM/Kimi полезны как **исследовательская программа**, а
не как готовая победа. AXIOM остаётся research-контуром, где модель встроена
в правила и машинный verifier; frontier-claims допустимы только после
независимых matched-абляций и качественных измерений.
