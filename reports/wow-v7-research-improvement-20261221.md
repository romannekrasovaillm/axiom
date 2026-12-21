# Эффект статей: article-inspired elastic-depth cascade v7 (2026-12-21)

Статус: `auditor_draft`. Это анализ фактического свежего A/B на **DGX Spark / CUDA**,
а не заявление о новом качестве. Полный отчёт:
`reports/wow-v7-research-cascade-20261221.json`.

## 1. Что было применено из статей

1. **Dory / Universal Transformer / ACT:** per-task elastic depth `k=1→2→4`
   на реальном looped-чекпойнте `step-00001910`; baseline — single-pass `k=1`
   того же чекпойнта. Общие веса, переменная глубина.
2. **Dory self-speculative decoding:** кандидаты на разных k и выбор **без gold**
   по schema, input-grounded gates, repetition/cap и compute budget.
3. **GLM-5.4:** gated progressive updates и повторное использование слоёв —
   взята как исследовательская гипотеза для будущей `k=2` абляции, не как
   готовый выигрыш.
4. **Kimi K2 / Kimi Linear:** matched hybrid KDA+MLA/full-MLA и agentic
   post-training с verifiable trajectories + rejection SFT — в roadmap,
   не в обучении этого хода.
5. **Kimi K2 Thinking Heavy Mode:** не применён. Вместо 8 траекторий только
   depths 1/2/4 с явной полной стоимостью попыток.

Historical SFT модели (`soup3`, `ax199-hard1`) **не looped**
(`loop.enabled=False`). Поэтому elastic depth проверяется на реальном looped
чекпойнте, а не имитируется на historical SFT.

## 2. Фактический A/B: 48 задач

`status=complete`, 16 route / 16 findings / 16 contracts.
По 48/48 реальных генераций на модель, полные prompt/raw/expected/attempts и
SHA-256 сохранены.

| Уровень | Candidate elastic k=1→2→4 | Baseline single-pass k=1 |
|---|---:|---:|
| `json_parseable` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `schema_valid` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `semantic_l1` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `executed_l2` | **NOT_MEASURED (48)** | **NOT_MEASURED (48)** |

Paired: `both_pass=0`, `candidate_only_pass=0`, `baseline_only_pass=0`,
`both_fail=48`.

**Эффект статей на semantic L1: Δ = 0 п.п.** Никакого улучшения качества
elastic-depth selection не дал: обе конфигурации провалились во всех 48 задачах.

## 3. Стоимость elastic-depth

| Метрика | Candidate | Baseline |
|---|---:|---:|
| Сгенерированные токены (все попытки) | **46 080** | **15 360** |
| Wall time, суммарно | **1485,63 с** | **370,29 с** |
| Cap-hits | **48** | **48** |

Отношение: **3,00× токенов**, **4,01× wall time**. Это ожидаемая стоимость
полного набора depths, а не бесплатное «подумать дольше».

## 4. Что означает результат

1. **Elastic depth не помогает на этой модели и наборе.** Причина не в
   преждевременном stop: все depths были оценены, и ни одна не дала валидного
   ответа.
2. **Selection без gold не спасает:** даже выбор лучшего кандидата по schema и
   hygiene не исправляет семантику looped pretrain на ролевых задачах.
3. **Cap-hit = 48 у обеих конфигураций:** это поведение decode/repetition,
   а не доказательство «сложности задач».
4. **Baseline single-pass дешевле и не хуже:** k=1 остаётся default для demo.

## 5. Исправления по независимому eval-review

`reports/frontier-eval-review.md` нашёл дефекты ранней версии cascade:

- преждевременный stop у wrong route/пустых findings/contracts — исправлено:
  все глубины оцениваются (`EARLY_STOP=False`);
- repetitive non-null мог победить clean null — исправлено: `clean` идёт раньше
  `non_null` в `selection_score`;
- v6 baseline смешивал модели — теперь явная пометка **no cross-checkpoint delta**;
- tokens/cap учитывались только selected — теперь суммируются все attempts;
- resume проверяет attempts и соответствие `model_label`/`checkpoint_sha256`.

Подтверждено: прямого gold-flow в selection нет; уровни и знаменатели корректны;
L2 = `NOT_MEASURED`, не ложный pass.

## 6. Что не доказано и нельзя обещать

- Нет улучшения semantic L1 от elastic-depth каскада.
- Нет доказательства преимуществ GLM-5.4/Kimi в AXIOM.
- Нет executed L2: реальный MCP не подключался.
- Нет fresh quality baseline для Recall/cross-loop AttnRes/nGPT.
- Нет production TTFT/p99, concurrency и $/accepted task.

## 7. Следующий исследовательский шаг

1. **Семантическая база перед compute:** allowlist ID из входа, quote-at-line,
   allowlist маршрутов и обязательных аргументов; исправить repetition/EOS.
2. **Matched `k=2` gated-update абляция** с `k=1` parity, отдельно от
   Recall/AttnRes/boundary_norm, fresh source-disjoint holdout и
   equal-compute/wall-clock контролями.
3. **KDA streaming↔chunk parity**, state reset/carry и batch-invariance.
4. **Verifiable trajectory synthesis + rejection SFT** перед RLVR;
   self-judge не является финальным PASS.
5. Только после quality baseline — matched component ablations и
   serving/QAT/speculative decoding.

## 8. Вывод для демо

> **Идеи статей дали честный отрицательный контроль: elastic depth реально
> исполняется на общих весах, но на 48 ролевых задачах не дал ни одного
> валидного ответа и стоил 3× токенов и 4× времени. Это не продажа вау, а
> доказанная граница текущего подхода.**
