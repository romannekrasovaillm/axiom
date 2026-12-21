# AXIOM — независимый senior architecture review до frontier

**Дата среза:** 2026-12-21. **Статус:** `auditor_draft`; это не production approval и не новый эксперимент.  
**Область:** research-срез AXIOM 199M и его looped/KDA/MLA/ролевой контур, а не вся продуктовая линейка `jev-slm`.

## Вердикт

**Архитектурный каркас сильный и заметно ближе к Dory/Kimi Linear, чем к обычному малому Transformer; до frontier не хватает прежде всего доказанной полезной работы, адаптивной стоимости и systems/evidence discipline.** Сейчас нельзя ни объявлять frontier-качество, ни делать `k=2`/`k=4` production-default на основании имеющихся A/B:

- конфигурация действительно содержит 199 464 819 total / 42 789 356 active параметров, 6 KDA + 2 MLA и loop 2/4/2 с обучаемой смесью `k={1,2,3,4}` (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:5`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:79`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:107`);
- после 150 looped-шагов `k=2` дал лишь −0,01419 CE с CI через ноль, а `k=4` — +0,07120 CE при 2,50× warm wall-time; ролевое качество этих веток не измерено (`reports/wow-ab-architecture-20261221.json:63`, `reports/wow-ab-architecture-20261221.json:99`);
- на 48 свежих задачах candidate и baseline имеют только 1/48 semantic L1, причём единственный pass — корректный abstain, не содержательный route/finding/contract (`reports/axiom-architect-wow-v6-20261221.md:58`, `reports/axiom-architect-wow-v6-20261221.md:65`, `reports/axiom-architect-wow-v6-20261221.md:68`);
- executed L2, serving TTFT/p99/concurrency и стоимость accepted task не измерены (`reports/axiom-architect-wow-v6-20261221.md:156`).

**Главный приоритет:** не добавлять очередной loop-механизм, а замкнуть цепочку `наблюдение → grounded output → детерминированный verifier → реальный tool result → стоимость accepted task`. Loop-гипотезы следует развивать параллельно малыми, изолированными и обратимыми экспериментами.

## Метод и границы доказательств

1. Первично прочитаны конфигурация и код loop/sampling/decode, ADR-090/091, свежий v6 A/B, loop-k A/B и boundary-norm probe. Ссылки ниже ведут на конкретные строки.
2. **Код/конфиг доказывают наличие механизма, но не его качество.** ADR-090 и ADR-091 имеют статус `Proposed` (`.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-090-axiom-looped-ngpt-recept-dory1-0-4b-obschiy.md:3`, `.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-091-eksperiment-looped-axiom-recall-i-mezhprohodnyy.md:3`). Planned-only arms не засчитаны как результаты (`reports/wow-ab-architecture-20261221.json:60`).
3. Внешние результаты Dory, GLM и Kimi — **утверждения авторов/вендоров**, здесь не воспроизведённые. Официальные URL перечислены в конце; GLM/Kimi взяты из двух research-отчётов (`reports/frontier-glm54-research.md:10`, `reports/frontier-kimi-research.md:17`).
4. **[ДОПУЩЕНИЕ]** «Frontier» здесь означает не число параметров и не vendor benchmark, а сочетание: качество на независимых задачах, адаптивный compute, проверяемые agentic trajectories, long-context/runtime efficiency и воспроизводимая стоимость результата.
5. Новых обучений, inference-прогонов и независимых репликаций внешних результатов этот review не выполнял.

## Сравнение с пятью ориентирами

| Ориентир | Что уже есть у AXIOM | Принципиальный разрыв |
|---|---|---|
| **Dory1.0-4B** | Входной/общий recurrent/выходной блок 2/4/2, реинжекция входа, shared weights, смесь глубин, TBPTL-1, elastic-k и last-loop cache (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:9`, `.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:22`). | Dory связывает looping с масштабным continued training, SFT+RLVR, difficulty curriculum и token-efficiency результатами; у AXIOM role quality looped-ноги и выигрыш output tokens не измерены. Self-speculative decoding обоснованно отложен: нет parallel verify-from-state (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:25`, `.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:29`). |
| **Universal Transformer (UT)** | Есть recurrence **по глубине** с shared transition и parallel refinement позиций — концептуально та же ось, что у UT; код прямо описывает shared recurrent block (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:677`). | Нет dynamic per-position halting. Текущий `k` один на вызов/батчевой слот, а не выученная глубина каждой позиции. UT сам показывает, что dynamic halting помогает не везде; это исследование, не автоматическое улучшение [UT]. |
| **ACT** | Difficulty-aware назначение `k` в RLVR уже реализовано как чистая функция по profiled pass-rate и квотам (`.arch-harness/worktrees/axiom-r5-hardening/net/loop_sampler.py:117`). | Это curriculum по промптам, не ACT: нет дифференцируемого halting unit, ponder/time cost и остановки по состоянию. Фиксированный default `inference_loops=2` задан конфигом (`.arch-harness/worktrees/axiom-r5-hardening/net/config.py:192`). ACT требует явного компромисса accuracy/latency и чувствителен к весу time cost [ACT]. |
| **GLM-5.4** | Совпадают continued training от pretrained checkpoint, weight sharing и latent depth вместо дополнительных параметров; старт looped-ноги с `k=1` parity задокументирован (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-to-archspine.md:9`). | Нет независимых per-token gated progressive updates, sparse KV/index reuse второго прохода и подтверждённого systems co-design. Точная формула/инициализация GLM gates не раскрыта в просмотренных материалах; adaptive compute назван будущей работой, не готовой функцией (`reports/frontier-glm54-research.md:23`, `reports/frontier-glm54-research.md:31`). |
| **Kimi Linear / K2 / K2 Thinking** | Структурно совпадают KDA+MLA 3:1; есть stateful KDA/MLA decode и RLVR-примитивы (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:82`, `.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:190`). | Совпадение названий не даёт Kimi-результатов. Локальный срез использует `attn_dense_reference=true`, long-context частичен, вклад KDA/MLA не изолирован (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:65`, `reports/wow-ab-architecture-20261221.json:100`). Не построен K2-масштабный контур синтеза trajectories + verifier-gated RL; INT4 QAT выключен (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:51`). |

## Сильные стороны

### S1 — Рекуррентность спроектирована как обратимое continued training, а не как новый несовместимый стек

**Факт.** Loop 2/4/2 сохраняет целые группы `[K,K,K,M]`, реинжекция и shared parameters реализованы в `_forward_looped`; `anchor` сохраняет `k=1` parity с plain checkpoint (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:654`, `.arch-harness/worktrees/axiom-r5-hardening/net/model.py:693`). Смесь глубин детерминирована по `(seed, step, microbatch)`, а rotating override сохраняет путь `k=1` (`.arch-harness/worktrees/axiom-r5-hardening/net/loop_sampler.py:78`). Есть явный fallback к CPT-ноге (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-to-archspine.md:19`).

**Оценка.** Это сильнее наивного «повторим слои в inference»: сохраняются параметровый бюджет, воспроизводимость обучения и обратимость решения. Архитектурно AXIOM уже использует главную идею Dory/UT — покупать глубину compute, а не новыми весами. Но это **сила конструкции**, не доказанный прирост качества.

### S2 — Гибрид KDA/MLA и stateful decode дают рациональную основу для efficiency, без ложного переноса чужих чисел

**Факт.** Срез имеет 6 KDA + 2 MLA, отношение 3:1 и 42,79M active из 199,46M total (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:79`). Decode несёт по одному KDA state и MLA cache на слой; рекуррентные проходы перезаписывают состояние, поэтому last-loop footprint не растёт с `k` (`.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:190`, `.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:344`). Число проходов входит в identity скомпилированной программы (`.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:412`).

**Оценка.** Выбор архитектуры хорошо согласуется с Kimi Linear и Dory: локальная линейная память + периодическое полное внимание + latent recurrence + bounded cache. При этом отчёты корректно не присваивают заявленные Kimi 75% KV saving / 6× throughput: локальный MLA decode хранит up-projected K/V, а активна dense-reference конфигурация (`reports/frontier-kimi-research.md:122`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:102`).

### S3 — Difficulty-aware RLVR и вычислительная глубина уже соединены проверяемыми примитивами

**Факт.** `route_loops_by_difficulty` сортирует промпты по profiled pass-rate, добавляет детерминированный jitter и заполняет глубокие квоты более сложными примерами (`.arch-harness/worktrees/axiom-r5-hardening/net/loop_sampler.py:124`). Recipe map предусматривает fixed-k rollout groups, фактический `k` в Rollout и fail-closed отказ при provider без `loops` (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:26`). Профилирование отбрасывает константно простые/невозможные промпты (`0 < mean < 1`) (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:28`).

**Оценка.** Это правильный мост от Dory/ACT к полезному adaptive compute: глубина назначается не по эвристике «чем длиннее prompt, тем труднее», а по измеренной вероятности успеха. Сейчас доказана реализация примитива, но не обученный ролевой выигрыш: trained A/A+/B отсутствуют (`reports/wow-ab-architecture-20261221.json:34`, `reports/wow-ab-architecture-20261221.json:60`).

### S4 — Экспериментальные механизмы изолированы флагами, а gradient confounding явно распознан

**Факт.** `boundary_norm`, shortcut-consistency aux loss, Recall и cross-loop AttnRes выключены по умолчанию; `k=1` не оплачивает дополнительные связи (`.arch-harness/worktrees/axiom-r5-hardening/net/config.py:130`, `.arch-harness/worktrees/axiom-r5-hardening/net/config.py:139`, `.arch-harness/worktrees/axiom-r5-hardening/net/config.py:152`, `.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:17`). Для Recall/cross-loop требуется full BPTT, поэтому введён отдельный `full_bptt` контроль — без него нельзя отличить эффект связи от эффекта градиентного пути (`.arch-harness/worktrees/axiom-r5-hardening/net/config.py:174`). ADR-091 заранее фиксирует матрицу, seeds и правило Positive/Negative, а также статус-кво как рабочую альтернативу (`.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-091-eksperiment-looped-axiom-recall-i-mezhprohodnyy.md:20`, `.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-091-eksperiment-looped-axiom-recall-i-mezhprohodnyy.md:23`).

**Оценка.** Это зрелая экспериментальная архитектура: новые идеи не переписывают базовый путь молча, а отрицательный исход оставляет работоспособный fallback. Наличие gradient-matched control особенно важно — без него красивый выигрыш Recall был бы причинно не interpretable.

### S5 — Измерительный контур различает форму, семантику и исполнение и публикует отрицательный результат

**Факт.** Fresh v6 содержит 48 новых source-disjoint задач, exact overlap с 16 622 эталонными строками равен нулю, а gold проходит исходный verifier 48/48 (`reports/axiom-architect-wow-v6-20261221.md:24`). Отдельно измеряются `json_parseable`, `schema_valid`, `semantic_l1`, `executed_l2`; negative controls fail-closed, а L2 без реального MCP честно остаётся `NOT_MEASURED` (`reports/axiom-architect-wow-v6-20261221.md:37`). Сохранены полные prompt/raw/expected/verify и SHA-256, gold не подставлялся в ответы (`reports/axiom-architect-wow-v6-20261221.md:50`).

**Оценка.** Главная сила v6 — способность опровергать собственный wow-narrative: contracts имеют 87,50% schema, но 0/16 semantic (`reports/wow-v6-semantic-failures-20261221.md:27`). Это необходимый фундамент для Kimi-style RLVR и банковского acceptance. Ограничение тоже существенно: exact overlap не заменяет semantic near-duplicate/cluster audit, а 48 задач — smoke, не оценка генерализации (`reports/axiom-architect-wow-v6-20261221.md:34`, `reports/axiom-architect-wow-v6-20261221.md:170`).

## Приоритетные улучшения до frontier

### P1 — [P0] Сначала закрыть grounded semantic gap, а не маскировать его JSON и дополнительными проходами

**Факт.** Candidate хуже baseline по форме на свежем наборе: JSON 77,08% против 87,50%, schema 72,92% против 85,42%; semantic одинаков — 1/48 (`reports/axiom-architect-wow-v6-20261221.md:58`). Route проходит только abstain, findings — 0/16, contracts — 0/16 (`reports/wow-v6-semantic-failures-20261221.md:25`). Root causes уже видны в raw: шаблонные ID, независимо сгенерированные file/line/quote/severity, потерянные open questions и repetition до cap (`reports/axiom-architect-wow-v6-20261221.md:97`).

**Рекомендация.**

1. Перевести критические поля из свободной генерации в **input-bound representation**: route — только из grammar; `AS/Q/ADR/F`-ID — только из allowlist входа; quote — span, выбранный из фактического источника; line вычислять из span, а не генерировать независимо. Схему обеспечивать constrained decoding, но семантику — отдельным verifier.
2. Сделать malformed evidence fail-stop/repair с ограниченным бюджетом: отсутствует required ID/severity, quote не начинается на declared line, неизвестный route/argument — не продолжать генерацию до cap и не выдавать substantive PASS.
3. Пересобрать SFT-примеры вокруг контрастных пар: доступный/недоступный инструмент, правильная/сдвинутая quote, сохранённый/потерянный open question, истинный/ложный abstain. Синтетические кандидаты допустимы только после машинной фильтрации исходным verifier.
4. Публиковать отдельно substantive route/findings/contracts, correct abstain, false abstain, cap-hit, semantic L1 и executed L2. Constrained JSON не засчитывать как решение задачи.

**Gate продолжения:** candidate должен превзойти замороженный baseline на новом family/cluster-disjoint blind наборе по substantive semantic L1 без деградации guards; затем повторить на реальном MCP L2. Увеличение `k` не является ответом на этот gate.

**Frontier-связь:** Kimi K2 переносит прежде всего инженерию разнообразных, проверяемых trajectories, а не только веса; self-judge не заменяет независимый verifier (`reports/frontier-kimi-research.md:73`, `reports/frontier-kimi-research.md:132`).

### P2 — [P0] Построить причинно чистый matched benchmark: plain → loop → каждый механизм отдельно

**Факт.** Текущий loop-k slice не является независимым holdout: 12-gram overlap по потокам 0,978–0,996 (`reports/wow-ab-architecture-20261221.json:40`). Post-loop оценка — 32 коротких окна по 128 tokens из пяти исходных записей; window-bootstrap не является document-level CI, latency шла последовательно, а teacher-forced CE не равен generation/role quality (`reports/wow-ab-architecture-20261221.json:120`). Plain-нога не доведена до того же шага, поэтому эффект looped continued training отделён от обычного продолжения не полностью (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-to-archspine.md:34`). Fresh v6 сравнивает разные candidate/baseline checkpoints и не заменяет loop component ablation (`reports/axiom-architect-wow-v6-20261221.md:58`).

**Рекомендация.**

- Зафиксировать один base checkpoint/tokenizer/data order. Минимальные ветки: **A** plain continuation; **B** простой shared loop; **C** B + один стабилизатор; **D** B + Recall; **E** B + cross-loop AttnRes; nGPT — отдельная ветка с собственными весами. Для Recall/cross-loop обязателен gradient-matched `F-full` контроль.
- Вести два сравнения: equal tokens/optimizer steps и equal wall-clock/GB10-hours; параметры gates/дополнительных связей учитывать явно. Не вычитать CE между 128- и 1024-token протоколами.
- Train/dev/test разделить по документу, source family и semantic clusters до генерации примеров. Использовать per-document paired CI, минимум несколько seeds, lengths 128/1024 и downstream role generation; randomized interleaved latency и отдельный процесс на arm для памяти.
- Заранее опубликовать primary metric, допустимый regression `k=1`, guard criteria и правило остановки. Все null/negative результаты сохранять.

**Gate продолжения:** механизм получает дальнейший бюджет только при воспроизводимом downstream выигрыше против соответствующего matched control на чистом holdout и при отсутствии guard/`k=1` регрессий. Один CE-slice или unit tests такого решения не заменяют.

**Frontier-связь:** Dory и Kimi Linear опираются на post-training/matched comparisons; GLM также использует continued training и отдельные абляции. Переносить их выводы без локальной идентификации нельзя (`reports/frontier-kimi-research.md:100`, `reports/frontier-glm54-research.md:35`).

### P3 — [P0] Перейти от фиксированного `k` к измеренной политике adaptive compute; `k=4` не делать default

**Факт.** Сейчас default — `inference_loops=2`, допустимый caller override — до 64 (`.arch-harness/worktrees/axiom-r5-hardening/net/config.py:202`, `.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:396`). Но `k=2` пока статистически неопределён, а `k=4` ухудшил CE и стоил 2,50× warm time (`reports/wow-ab-architecture-20261221.json:64`). Difficulty routing относится к RLVR curriculum, а не к остановке на inference; UT per-position halting и ACT ponder cost отсутствуют. GLM прямо называет adaptive compute будущим направлением (`reports/frontier-glm54-research.md:31`).

**Рекомендация.**

1. Немедленно зафиксировать `k=4` только как research arm. Production-кандидаты — `k=1` и пока недоказанный `k=2`, без преждевременного promotion.
2. Сначала реализовать **request-level** политику: всегда есть дешёвый `k=1`; эскалация на `k=2` разрешена только по заранее заданным non-gold сигналам и независимым validators. Schema-valid пустой ответ, неизвестный route, malformed evidence, repetition/cap — не сигналы «хорошо, можно остановиться».
3. В research-прогоне генерировать все `k∈{1,2,4}` на одном checkpoint, но публиковать раздельно **selected**, **oracle-attainable** и fixed-k результаты. Считать все attempts: total generated tokens, wall time, p50/p99, memory и GB10-hours/accepted task, а не только выбранную попытку.
4. Лишь после положительного request-level результата исследовать UT/ACT per-position halting: bounded max-`k`, differentiable halting, явный ponder/time penalty, train/decode parity и защита от нулевого/максимального compute collapse. Вес time cost подбирать на dev и заморозить до test.

**Gate продолжения:** selected-политика должна на одном checkpoint дать не меньше substantive semantic качества, чем лучший заранее выбранный fixed-k baseline, при меньшей полной стоимости либо измеримо лучшее качество в том же budget; калибровка и guard regressions публикуются отдельно. Oracle gap нельзя выдавать за реально достигнутый выигрыш router.

**Frontier-связь:** UT добавляет dynamic per-position halting; ACT обучает остановку через time cost; Dory направляет сложные промпты в глубокие loops; GLM пока не предоставляет готовый adaptive-compute рецепт [UT][ACT][D][G1].

### P4 — [P1] Стабилизировать межпроходное состояние одной абляцией за раз и запретить train/decode расхождение

**Факт.** Boundary probe на step1840 (2 окна × 256 tokens) измерил overall `||s||/||x||=3,061`; ratio растёт от 2,911 на первом проходе до 3,173 на четвёртом (`reports/boundary-norm-measure-20261221.json:3`, `reports/boundary-norm-measure-20261221.json:9`, `reports/boundary-norm-measure-20261221.json:54`). Это диагностический сигнал, а не доказательство причины плохого `k=4`. GLM связывает per-token gated progressive updates именно с ростом activation norms, но точные формула/инициализация/код не опубликованы в просмотренных материалах (`reports/frontier-glm54-research.md:25`). Отдельный инженерный риск уже виден в коде: при `boundary_norm="intermediate"` train и decode **намеренно расходятся** для `k≥3` (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:705`). Текущий основной конфиг использует `anchor`, поэтому это латентный риск опции, а не утверждение об активном serving mismatch (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:107`).

**Рекомендация.**

1. Начать с `k=2` и одного base checkpoint. Сравнить: простой loop; `intermediate boundary_norm`; отдельный per-token gated residual/progressive update. Не добавлять в первый эксперимент Recall, cross-loop AttnRes, nGPT и aux loss.
2. Для gates заранее определить собственную минимальную формулу и инициализацию, сохранить `k=1` parity; логировать распределение gate по проходам/токенам, `||s_t||/||x||`, `||s_t-s_{t-1}||`, grad/update norms и стоимость. Не называть реализацию «GLM gate» — это локальная гипотеза по мотивам вендорского описания.
3. До любого inference A/B синхронизировать train и decode для включённой нормы/gates. Добавить numerical parity: full forward ↔ stateful prefill/decode, `k=1/2/4`, одинаковые tokens/state reset; при mismatch эксперимент завершается `INCOMPLETE`, а не quality PASS.
4. nGPT residual blend рассматривать отдельно: он реализован opt-in, но в текущей ноге выключен и обученного nGPT A/B нет (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:16`, `reports/wow-ab-architecture-20261221.json:61`).

**Gate продолжения:** численный parity, неизменённый `k=1`, отсутствие роста нестабильности и повторяемый downstream выигрыш против простого loop при учтённой цене. Снижение norm ratio само по себе не является улучшением модели.

**Frontier-связь:** Dory даёт нормированную рекуррентную базу; GLM добавляет раздельные per-token gates и systems co-design; AXIOM должен сначала доказать, какой именно стабилизатор работает на его KDA/MLA residual stream [D][G1].

### P5 — [P1] Построить verifier-gated agentic data engine вместо расширения исторического SFT

**Факт.** Historical SFT силён на development fixture (129/131 think-stripped против 101/131), но fresh semantic падает до 1/48 у обеих моделей; перенос historical результата на post-loop и новые задачи запрещён самим отчётом (`reports/axiom-architect-wow-v6-20261221.md:122`). Реального MCP в v6 не было, поэтому обучение и оценка пока не доказывают executed behavior (`reports/wow-v6-fresh-eval-20261221.json:24`). K2 описывает эволюцию доменов/инструментов/агентов, simulated environments, rubric-фильтрацию, rejection sampling и RLVR; при этом self-critique не является объективной истиной (`reports/frontier-kimi-research.md:73`).

**Рекомендация.**

1. Создать генератор задач и multi-turn trajectories над **allowlisted read-only MCP** с варьированием доменов, tool sets, прав пользователя, unavailable tools и ошибок наблюдений. Не расширять права AXIOM ради сходства с Kimi.
2. Каждый эпизод снабжать immutable manifest: model/config/tokenizer/code hashes, tool schema version, repo/index/environment snapshot, prompt/raw, observations, budget, verifier version и outcome. Partial rollout допускается только при совпадающем snapshot; stale observation не считать свежим фактом.
3. Сначала сравнить текущий SFT с rejection-sampled SFT при одинаковом data/compute budget. On-policy RLVR начинать только после преимущества rejection SFT на frozen holdout. Машинные rewards — `sim.verify`, schema/evidence/tool-result checks, guard/negative controls; LLM-judge — лишь кандидат/rubric, никогда финальный PASS.
4. Включить reward-hacking controls: выдуманные ID, пустой ответ, weak self-authored rubric, false abstain, ложный DENY, truncation/cap, stale tool result и повтор вызова. Сохранять evidence IDs/quotes/hashes в versioned summary; не скрывать старые observations безвозвратно.
5. Использовать уже реализованный Dory difficulty profiling для выбора промптов с `0<pass_rate<1`, но не путать более глубокий rollout с более качественным ответом.

**Gate продолжения:** воспроизводимый paired выигрыш на fresh family-disjoint L1, затем реальный MCP L2 с нулевым ростом guard-нарушений и полной стоимостью accepted task. Сравнение с single-rollout baseline обязательно включает все rollouts и synthesis cost.

**Frontier-связь:** это самый переносимый слой K2/k1.5 и Dory: diverse verifiable environments, rejection/RLVR и difficulty curriculum; банковский независимый verifier должен быть строже self-critique [K2][K15][D].

### P6 — [P1] Довести KDA/MLA от структурного сходства с Kimi Linear до numerical parity и измеренной long-context efficiency

**Факт.** Kimi Linear использует channel-wise forgetting, специализированную DPLR-параметризацию и chunkwise algorithm; matched architectural comparisons выполнены на 1,4T-token runs, а заявленные до 75% KV saving и 6× decode throughput относятся к их модели/kernels/стенду (`reports/frontier-kimi-research.md:52`, `reports/frontier-kimi-research.md:100`). В AXIOM KDA объявлен `chunked`, но текущий config включает dense MLA reference и отключает KDA window branch из pinned proof (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:55`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:102`). Stateful decode хранит **up-projected** K/V в fp32, а не доказанный latent-cache эквивалент Kimi (`.arch-harness/worktrees/axiom-r5-hardening/net/infer.py:150`). Post-loop long-context качество, retrieval accuracy и degradation-vs-length не измерены (`reports/wow-ab-architecture-20261221.json:100`).

**Рекомендация.**

1. Сначала correctness: chunked training/proof ↔ recurrent streaming decode на одинаковых входах; явные state reset/carry/episode boundary; prefill/decode и batch invariance; MoE routing parity. Любое расхождение блокирует benchmark эффективности.
2. Затем matched full-MLA против KDA+MLA: одинаковые tokenizer, data order/mix, tokens, compute/parameter budget и seeds; качество на независимом holdout и agent tasks, не только CE.
3. Long-context наращивать ступенчато: 8K/16K/32K, затем 64K; 128K/1M только после базового gate. Измерять needle/multi-hop retrieval, evidence correctness, degradation-vs-length и loop `k` отдельно.
4. Профилировать TTFT, TPOT, p50/p99, cold/warm, peak memory, KV/state bytes и concurrency на целевом hardware. Sparse index/KV reuse второго прохода и fused kernels проектировать только по профилю; GLM sparse-KV sharing нельзя механически переносить на dense-reference/local MLA pool (`reports/frontier-glm54-research.md:63`).

**Gate продолжения:** numerical parity плюс paired quality не хуже full-MLA при заранее заданном ресурсном выигрыше; публикуются фактические bytes и latency, а не коэффициенты Kimi. До этого «Kimi Linear inside» — только сходство семейства.

### P7 — [P2] После correctness/quality baseline заняться serving co-design, QAT и speculative decoding с полным учётом стоимости

**Факт.** Production/TCO сейчас не доказаны: нет serving TTFT/p99, concurrency и $/accepted task (`reports/axiom-architect-wow-v6-20261221.md:167`). Dory-style self-speculative decoding отложен, поскольку текущий streaming decode не имеет parallel chunk verify-from-state; без него проверка стоит те же последовательные шаги (`.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:29`). `qat_enabled=false` (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:51`). K2 Thinking применяет post-training INT4 QAT к **MoE components**, а не ко всей модели, и заявленные ~2× нельзя переносить на AXIOM (`reports/frontier-kimi-research.md:46`, `reports/frontier-kimi-research.md:85`).

**Рекомендация.**

- Сначала выпустить воспроизводимый BF16/FP8 serving baseline для fixed `k=1/2`: cold/warm TTFT, TPOT, p50/p99, memory, concurrency, output tokens и GB10-hours/accepted task. Отдельно учитывать adaptive attempts и synthesis/eval overhead.
- QAT сравнивать на одном checkpoint/prompts с BF16/FP8 по semantic L1/L2, evidence accuracy, abstention, guard negatives, длинным эпизодам и реальной скорости. Начинать с малого обратимого эксперимента; не смешивать эффект quantization со сменой модели.
- Self-speculative decoding возвращать только после реализации и parity-теста parallel verify-from-state; иначе он не имеет архитектурного механизма ускорения. GLM-like KV/index reuse — отдельный experiment после P6.
- Heavy Mode/parallel rollouts использовать только как измеримый research arm. Восемь траекторий с reflective aggregation нельзя сравнивать с single-rollout без нормировки compute/latency; это не production-default (`reports/frontier-kimi-research.md:85`, `reports/frontier-kimi-research.md:172`).

**Gate продолжения:** оптимизация принимается при неухудшенном downstream/guard качестве и повторяемом снижении полной стоимости accepted task на целевом hardware. Ускорение отдельного kernel без end-to-end выигрыша недостаточно.

## Что сознательно не приоритизировать

1. **Не делать `k=4` default и не увеличивать число tool calls ради сходства с K2 Thinking.** Локальный `k=4` уже хуже по CE и дороже; 200–300 calls — capability claim другого стека, не банковский SLO (`reports/wow-ab-architecture-20261221.json:130`, `reports/frontier-kimi-research.md:172`).
2. **Не запускать big-bang «Recall + cross-loop + nGPT + gates + aux loss».** Это уничтожит атрибуцию и увеличит gradient/runtime confounding; вклад компонентов сейчас не изолирован (`reports/wow-ab-architecture-20261221.json:99`).
3. **Не заменять ModelSlot на K2/Kimi Linear и не конвертировать веса ради benchmark.** Масштаб, лицензии, custom code, ARM64/serving и data-egress требуют отдельного решения (`reports/frontier-kimi-research.md:192`).
4. **MuonClip — не ответ на наблюдаемый boundary-norm рост по умолчанию.** K2 QK-Clip адресует exploding attention logits после Muon update, а локальный probe измеряет residual-state ratio. Сначала instrumentation max attention logits/update norms; лишь при подтверждённой проблеме — малая matched Muon/MuonClip абляция (`reports/frontier-kimi-research.md:66`, `reports/boundary-norm-measure-20261221.json:9`).
5. **Не принимать LLM self-judge, schema-valid JSON или oracle-best-`k` за accepted result.** Нужны независимый verifier, реально выбранная политика и полный учёт attempts.

## Предлагаемый порядок финансирования

| Этап | Состав | Условие перехода |
|---|---|---|
| **0. Integrity** | P1 semantic gates, P2 dataset/manifest/matched controls, train/decode parity из P4/P6 | Fresh scoring воспроизводим; конфиг/checkpoint/data/code hashes полны; отрицательные контроли и parity проходят |
| **1. Полезность** | Grounded trajectories + rejection SFT (P5); fixed `k=1/2` и request-level selected/oracle eval (P3) | Paired substantive semantic выигрыш на blind holdout; затем реальный MCP L2 |
| **2. Loop value** | Изолированные boundary/gates/Recall/cross-loop/nGPT experiments (P2/P4) | Повторяемый downstream выигрыш против matched control при неухудшенном `k=1` и честной цене |
| **3. Efficiency** | KDA/MLA long-context и serving (P6), затем QAT/speculative/kernel co-design (P7) | Неухудшенное качество и меньшая стоимость accepted task на целевом hardware |

## Официальные и авторские первоисточники

Внешние числа и capability claims ниже не воспроизводились в этом review. Два исследовательских досье с критическими оговорками: `reports/frontier-glm54-research.md:1` и `reports/frontier-kimi-research.md:1`.

- **[D]** NVIDIA/Nemotron Labs, *Dory1.0-4B: A Looped Normalized-GPT*: https://arxiv.org/html/2611.03998 — elastic depth, continued training, SFT/RLVR, difficulty curriculum, last-loop KV, token efficiency; локальный маппинг: `.arch-harness/worktrees/axiom-r5-hardening/docs/dory-recipe-map.md:1`.
- **[UT]** Dehghani et al., *Universal Transformers*: https://arxiv.org/html/1807.03819 — recurrence over depth, shared transition, dynamic per-position halting и его неоднозначные результаты.
- **[ACT]** Graves, *Adaptive Computation Time for Recurrent Neural Networks*: https://arxiv.org/html/1603.08983 — differentiable halting, mean-field state/output, time/ponder cost и чувствительность к его весу.
- **[G1]** Z.ai, *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*: https://z.ai/blog/glm-5.4 — shared-weight repeated block, gated progressive updates, hybrid KV/index reuse; формула gates и полный recipe не раскрыты.
- **[G2]** Официальная документация Z.ai, *GLM-5.4*: https://docs.z.ai/guides/llm/glm-5.4 — API/thinking/tools/structured output/context и вендорские serving-заявления.
- **[K2]** Moonshot AI, *Kimi K2: Open Agentic Intelligence*: https://arxiv.org/html/2507.20534v2 — MuonClip, agentic data synthesis, RLVR + self-critique; официальный репозиторий: https://github.com/MoonshotAI/Kimi-K2.
- **[K2T]** Moonshot AI, *Introducing Kimi K2 Thinking*: https://www.kimi.com/blog/kimi-k2-thinking.html — interleaved reasoning/tools, MoE INT4 QAT, test-time scaling и eval-оговорки.
- **[K15]** Moonshot AI, *Kimi k1.5: Scaling Reinforcement Learning with LLMs*: https://arxiv.org/html/2501.12599v4 — long-context RL, partial rollouts, prompt difficulty/evaluability, long2short.
- **[KL]** Moonshot AI, *Kimi Linear: An Expressive, Efficient Attention Architecture*: https://arxiv.org/html/2510.26692v2 — KDA/DPLR/chunkwise, 3:1 hybrid и matched comparisons; официальный репозиторий: https://github.com/MoonshotAI/Kimi-Linear.

## Итоговое архитектурное решение

**Решение:** `HOLD` для production/frontier-claims и для `k=4` default; `GO` только на обратимую research-программу P1–P4 с integrity gates. P5 идёт как основной путь полезности, P6/P7 — после численной и качественной базы.

**Обоснование:** AXIOM уже имеет сильные Dory/UT-style recurrence, KDA/MLA hybrid, deterministic curriculum и честный evaluator. Но свежий substantive semantic результат фактически отсутствует, looped role quality не измерено, а `k=4` даёт отрицательный сигнал. Дополнительные механизмы без этой базы увеличат сложность быстрее, чем доказанную ценность.

**Отвергнутые альтернативы:** копирование весов/чисел frontier-моделей; big-bang архитектура; увеличение глубины/rollouts без budget; self-graded PASS; serving-оптимизации до parity и quality baseline.

**Риски:** маленький и частично leaky evaluation; semantic near-duplicates вне exact audit; train/decode divergence у opt-in норм; gradient confounding; неподтверждённая KDA efficiency; reward hacking и stale tool observations. Эти риски не закрыты самим наличием флагов или unit tests.

**Артефакт результата:** настоящий review. Он не меняет код, ADR, конфиги или обученные checkpoints и не объявляет новые измерения.

**Следующий гейт:** один versioned run manifest + fresh cluster-disjoint substantive semantic/L2 протокол + matched fixed-k/plain/loop baselines + selected-vs-oracle adaptive report с полной стоимостью. Только после него имеет смысл решать, какой loop-механизм заслуживает статуса Accepted.
