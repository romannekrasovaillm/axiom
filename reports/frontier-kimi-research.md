# offer-44 — Kimi по первоисточникам и применимость к AXIOM

**Статус:** auditor_draft; исследование источников, не production approval и не независимое воспроизведение результатов Moonshot AI.  
**Дата обращения к источникам:** 2026-12-21.  
**Граница версий:** рассмотрены только именованные ниже Kimi k1.5, Kimi K2/K2-Instruct, Kimi K2 Thinking и Kimi Linear 48B-A3B. Это не утверждение, что один из них — самая новая версия Kimi на дату чтения. Наличие и свойства более новых/промежуточных релизов (включая любые K2.x/K3.x) — **[ТРЕБУЕТ ПРОВЕРКИ]** по отдельным официальным карточкам. Параметры разных карточек ниже не смешиваются.

**Board:** первым шагом вызван `swarm_board_claim(from="kimi-researcher", task="frontier-kimi-research")`. Claim **отклонён**: `агент 'kimi-researcher' не зарегистрирован в profiles.yaml`. Профили не изменялись; работа выполнена по прямому назначению родителя. Успешный claim не заявляется. Итог исследования опубликован на Board как **finding-79** (`topic=finding`, `task=frontier-kimi-research`, evidence `file:reports/frontier-kimi-research.md`).

## 1. Короткий вывод

1. **Для AXIOM наиболее непосредственно релевантен Kimi Linear, а не перенос весов K2.** И там, и там применяются KDA и MLA; официальная конфигурация Kimi Linear содержит 20 KDA-слоёв и 7 полных attention-слоёв, а локальный AXIOM — 6 KDA + 2 MLA. Но совпадение семейства и отношения 3:1 не доказывает перенос качества, экономии KV-cache или ускорения: масштаб, реализация decode и доказательная база различаются.
2. **Самый переносимый результат K2 — инженерия данных и проверяемых траекторий:** эволюция доменов/инструментов/агентов, симуляции, rubric-фильтрация, rejection sampling и RL с verifiable rewards. Для банка LLM-judge и self-critique должны быть лишь генераторами кандидатов; окончательный reward/verdict — у детерминированных гейтов и независимого holdout.
3. **MuonClip — кандидат на малую matched-абляцию, не готовый рецепт.** В K2 он стабилизировал 15,5T-token pretrain по отчёту авторов, но выигрыш на 199M AXIOM, совместимость с локальными KDA/MLA и влияние на качество **[ТРЕБУЕТ ПРОВЕРКИ]**.
4. **K2 Thinking показывает test-time scaling через interleaved reasoning/tool calls, QAT INT4 и parallel aggregation.** Это не основание увеличивать AXIOM сверх 20 шагов или скрывать старые наблюдения: бюджет, fail-closed guards, воспроизводимость и стоимость accepted task важнее демонстрационной длины эпизода.
5. **Прямая замена ModelSlot на K2/K2 Thinking/Kimi Linear не обоснована.** Даже Kimi Linear имеет 48B total при 3B active, а K2 — около 1T total при 32B active. ARM64, память/TTFT/p99/TCO, безопасность custom code, лицензия и качество на задачах АрхСпайна — **[ТРЕБУЕТ ПРОВЕРКИ]**.

## 2. Первоисточники и статус доказательств

Все внешние ссылки ниже — официальные страницы Moonshot AI/Kimi, официальные репозитории/модельные карточки `MoonshotAI`/`moonshotai` или авторские tech reports на arXiv. Числа из них — **заявления/замеры авторов**, здесь не воспроизводившиеся.

| ID | Первоисточник | Что подтверждает |
|---|---|---|
| K2-TR | [Kimi K2: Open Agentic Intelligence, arXiv:2507.20534v2](https://arxiv.org/html/2507.20534v2) | Архитектура, MuonClip, 15,5T tokens, agentic synthesis и общая RL-схема |
| K2-REPO | [Официальный репозиторий MoonshotAI/Kimi-K2](https://github.com/MoonshotAI/Kimi-K2) | Таблица параметров, варианты Base/Instruct, tool-calling loop и inference engines |
| K2-BLOG | [Официальный K2 tech blog](https://www.kimi.com/blog/kimi-k2.html) | Детали синтеза инструментальных данных и self-judging RL |
| K2-CARD | [Kimi-K2-Instruct: официальная карточка](https://huggingface.co/moonshotai/Kimi-K2-Instruct), [config](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json) | Точные поля конфигурации, 128K context, FP8 checkpoint |
| K2T-BLOG | [Introducing Kimi K2 Thinking](https://www.kimi.com/blog/kimi-k2-thinking.html) | Interleaved reasoning/tools, QAT INT4, test-time scaling и eval-оговорки |
| K2T-CARD | [Kimi-K2-Thinking: официальная карточка](https://huggingface.co/moonshotai/Kimi-K2-Thinking), [config](https://huggingface.co/moonshotai/Kimi-K2-Thinking/blob/main/config.json) | 256K context, topology, INT4 config и протокол оценки |
| K15-TR | [Kimi k1.5: Scaling Reinforcement Learning with LLMs, arXiv:2501.12599v4](https://arxiv.org/html/2501.12599v4) | Long-context RL, partial rollouts, policy optimization, long2short |
| KL-TR | [Kimi Linear, arXiv:2510.26692v2](https://arxiv.org/html/2510.26692v2) | KDA, DPLR/chunkwise algorithm, 3:1 hybrid и matched comparisons |
| KL-REPO | [Официальный репозиторий MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear) | 48B/3B, 5,7T release checkpoints, kernels/deployment |
| KL-CARD | [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct), [config](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json) | 27 слоёв, список KDA/full-attn, 1M model length, MoE config |
| K2-LIC | [Modified MIT License Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/LICENSE) | Лицензионная оговорка именно для K2; не распространяется автоматически на другие модели |

Локальная база сравнения: `docs/plans/AXIOM-V0-SPEC.md:10-16,34,52-69,75-80`; `docs/adr/ADR-010-dva-kontura-obucheniya-axiom-jax-i-pytorch.md:21-33`; `reports/axiom-architect-wow-v3-20261221.md:75-90,132-151`.

## 3. Архитектура — только подтверждённое для каждой версии

### 3.1 Kimi K2 / K2-Instruct

- MoE Transformer с **около 1T total и 32B activated parameters**; Base и post-trained Instruct — разные артефакты. Instruct назван авторами **non-thinking/reflex-grade**, поэтому переносить на него свойства K2 Thinking нельзя [K2-TR; K2-REPO].
- По официальной карточке: **61 слой, из них 1 dense; 384 routed experts, top-8 на токен + 1 shared expert; hidden size 7168; MoE intermediate 2048; 64 attention heads; MLA; SwiGLU; vocab 163 840; max positions 131 072 (128K)** [K2-CARD].
- Config описывает MLA-параметры (`kv_lora_rank=512`, `q_lora_rank=1536`, `qk_nope_head_dim=128`, `qk_rope_head_dim=64`) и block-FP8 (`e4m3`, weight block 128×128) для опубликованного checkpoint. Это свойства конкретной поставки весов, не универсальное требование к любому fine-tune [K2-CARD].
- В tech report архитектура названа ultra-sparse MoE + MLA, близкая к DeepSeek-V3 и выбранная по scaling-law analysis. Это **не Kimi Linear**: в K2 не заявлен гибрид KDA/MLA [K2-TR].

### 3.2 Kimi K2 Thinking

- Официальная карточка повторяет базовую топологию K2 (1T/32B active, 61 слой, 384 experts/top-8 + shared, MLA), но задаёт **256K context**. Config содержит `max_position_embeddings=262144` и YaRN `factor=64` от исходных 4096 positions [K2T-CARD].
- Это thinking-agent: reasoning чередуется с function calls. Подробный новый pretrain или полная рецептурная карта Thinking-версии в просмотренных blog/card не раскрыты — **[ТРЕБУЕТ ПРОВЕРКИ]**, а не следует считать её «просто K2 с более длинным prompt».
- QAT выполняется на post-training для **weight-only INT4 MoE components**. Config использует `compressed-tensors`, 4-bit grouped weights (`group_size=32`) и содержит исключения, включая attention и shared experts. Следовательно, формулировка «вся модель INT4» была бы неверной [K2T-BLOG; K2T-CARD].

### 3.3 Kimi Linear 48B-A3B

- **48B total / 3B activated**, released Base и Instruct checkpoints; официальная карточка задаёт **1 048 576 tokens model length** [KL-REPO; KL-CARD].
- KDA расширяет Gated DeltaNet **channel-wise/fine-grained forgetting** вместо coarse head-wise gate. Специализированная DPLR-параметризация и chunkwise algorithm нужны для аппаратной эффективности; «linear attention» само по себе не описывает реализацию [KL-TR].
- Гибрид чередует KDA и периодические полные MLA-слои **3:1**. В config это наблюдаемо как 20 `kda_layers` и 7 `full_attn_layers` при 27 слоях; также 256 experts, top-8 + 1 shared, hidden size 2304 [KL-TR; KL-CARD].
- Авторы сообщают **до 75% сокращения KV-cache и до 6× decoding throughput при 1M context**, а repository summary показывает до 6,3× TPOT в конкретном сравнении. Это результаты их модели, kernels и тестового стенда, не ожидаемые коэффициенты AXIOM [KL-TR; KL-REPO].
- KDA kernel открыт в FLA, заявлена vLLM-интеграция; карточка использует `trust_remote_code=True`, `torch>=2.6`, `fla-core>=0.4.0`. Для банка это отдельный supply-chain и compatibility gate, а не невидимая замена attention [KL-REPO; KL-CARD].

### 3.4 Kimi k1.5

Tech report подтверждает multimodal text+vision модель и long-CoT/short-CoT варианты, но в просмотренных официальных разделах не даёт достаточных оснований записать сюда число параметров, tokenizer или точную attention/MoE-топологию. Все такие числа для k1.5 — **[ТРЕБУЕТ ПРОВЕРКИ]**; они не заимствуются из K2 [K15-TR].

## 4. Обучение

### 4.1 K2: pretraining и MuonClip

- K2 pre-trained на **15,5T tokens**; авторы сообщают **zero loss spike**. Это наблюдение одного описанного run, а не гарантия стабильности любого MuonClip-run [K2-TR].
- Muon применяется с weight decay и consistent update RMS scaling. Мотивация — token efficiency; сравнительное преимущество Muon над AdamW авторы связывают с их предыдущим Moonlight, а не с отдельным полным набором ablations в карточке K2 [K2-TR; K2-BLOG].
- Проблема масштабирования — exploding attention logits. **QK-Clip после optimizer update масштабирует Q/K projection weights**, ограничивая источник роста logits, вместо clipping только готового logit. Авторы также объясняют, почему их вариант QK-Norm не подходил к MLA [K2-TR; K2-BLOG].
- Не следует превращать «15,5T без spike» в доказательство лучшего качества на малой модели: нужны одинаковые данные/compute/seed и downstream metrics. Гиперпараметры threshold, частота срабатываний и перенос на AXIOM — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 4.2 K2: agentic post-training и general RL

Официальные источники описывают многостадийный post-training, а не один SFT-набор [K2-TR; K2-BLOG]:

1. **Эволюция покрытия:** сотни доменов и тысячи real MCP + synthetic tools; сотни агентов с разными наборами инструментов.
2. **Генерация задач и траекторий:** agents взаимодействуют с simulated environments и user agents, создавая multi-turn tool-use эпизоды.
3. **Rubric-фильтрация:** задачи имеют rubrics; LLM judge оценивает результаты симуляции и отфильтровывает данные. Полученные траектории пригодны для rejection sampling и RL.
4. **RLVR + non-verifiable rewards:** для math/competition coding доступны проверяемые награды; для открытых задач модель выступает собственным critic по rubric.
5. **Обновление critic:** on-policy rollouts с verifiable rewards используются для постоянного улучшения critic на текущей policy; так авторы связывают проверяемый и непроверяемый контуры.

Важная граница: описание **не делает self-judge объективной истиной**. В AXIOM нельзя заменять им `fitness_check`, `sim.verify`, owner acceptance или независимый evaluator. Точные data mix, число отброшенных/принятых эпизодов и стоимость синтеза из просмотренных публичных разделов не установлены — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 4.3 K2 Thinking: QAT и test-time scaling

- Официальный источник заявляет **end-to-end training для чередования reasoning и function calls** и устойчивость до 200–300 последовательных вызовов. Это capability claim авторов, не универсальный безопасный лимит агента [K2T-CARD; K2T-BLOG].
- **INT4 QAT на post-training** применяется к MoE weights; авторы сообщают примерно **2× generation speed-up**, а все свои benchmark results публикуют для INT4. Для AXIOM ускорение и «lossless» качество **[ТРЕБУЕТ ПРОВЕРКИ]** на собственных decision/tool metrics и hardware [K2T-BLOG; K2T-CARD].
- **Heavy Mode** — inference-стратегия: параллельно выполняются 8 trajectories, затем модель рефлексивно агрегирует outputs. Это не этап обучения и не бесплатный прирост: стоимость и задержку нужно считать отдельно [K2T-CARD].
- Полные сведения о новом pretraining, RL data mix и optimizer для K2 Thinking в использованных blog/card не раскрыты — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 4.4 Kimi k1.5: long-context RL и long2short

- Последовательность стадий: **pretraining → vanilla SFT → long-CoT SFT → RL** [K15-TR].
- RL context масштабирован до **128K**. **Partial rollouts** повторно используют большую часть прежней траектории вместо генерации каждой новой с нуля; это метод снижения стоимости длинных rollouts [K15-TR].
- Policy optimization использует вариант **online mirror descent**, sampling strategy, length penalty и data recipe. Авторы подчёркивают отсутствие необходимости в MCTS, value functions и process reward models в их схеме; это не доказательство, что такие методы бесполезны в других задачах [K15-TR].
- Prompt set отбирается по diverse coverage, balanced difficulty и accurate evaluability. SFT-модель генерирует 10 ответов, pass rate служит proxy сложности; легко взламываемые/угадываемые задания фильтруются. Это прямо релевантно reward-hacking resistance AXIOM [K15-TR].
- **Long2short** включает length penalty и model merging для переноса пользы long-CoT в более короткие ответы. Точная применимость к 199M и чувствительность tool JSON к такому merging — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 4.5 Kimi Linear: как не перепутать два token count

- Сравнения архитектур в tech report выполнены на **1,4T-token training runs** с matched recipe [KL-TR].
- Отдельно опубликованные Base/Instruct checkpoints заявлены как обученные на **5,7T tokens** [KL-REPO; KL-CARD].
- Это разные утверждения: нельзя писать, что все fair comparisons сделаны на 5,7T. Точные data mix и optimizer release-run в просмотренных карточках не указаны — **[ТРЕБУЕТ ПРОВЕРКИ]**.

## 5. Агентные техники и их фактические границы

| Техника | Что подтверждает первоисточник | Что нельзя выводить |
|---|---|---|
| Native tool calling K2 | Official README показывает цикл `finish_reason=tool_calls → execute → role=tool → next completion`; требуется inference engine с native Kimi tool parser [K2-REPO] | Модель сама по себе не реализует sandbox, ACL, retry или детерминированный executor |
| Синтез доменов/tools/agents/tasks | Hundreds of domains, thousands of real MCP/synthetic tools, hundreds agents, simulation + rubric filter [K2-BLOG] | Синтетическое разнообразие не равно покрытию банковских рисков или отсутствию leakage |
| Self-critique rubric reward | Model-as-own-critic для non-verifiable tasks, critic обновляется через on-policy RLVR [K2-TR; K2-BLOG] | Self-PASS не равен независимому PASS; reward hacking остаётся возможным |
| Interleaved thinking/tools | K2 Thinking обучен reasoning между function calls; заявлены 200–300 sequential calls [K2T-CARD] | Длинный эпизод не означает корректность, безопасность или приемлемую стоимость |
| Context management Thinking eval | При превышении 256K в agentic eval **скрывались все предыдущие tool outputs** [K2T-CARD] | 256K не является долговременной памятью; скрытие evidence может ломать аудит и цитирование |
| Heavy Mode | 8 parallel rollouts + reflective aggregation [K2T-CARD] | Нельзя сравнивать heavy score с одиночным AXIOM без нормировки compute/latency |
| Partial rollouts k1.5 | Повторное использование префиксов прежних trajectories снижает стоимость long-context RL [K15-TR] | Нельзя переиспользовать stale tool state без контроля snapshot/version |

**Eval-оговорки особенно важны.** Для K2 Thinking авторы фиксируют temperature=1.0 и 256K context; HLE имел limit 120 steps, agentic-search — 300; coding scores усреднены по 5 runs, использованы свои harness/system prompt modifications. На kimi.com chat намеренно уменьшены tools/turns, поэтому chat не обязан воспроизводить benchmark. Доступ к Hugging Face блокировали в части тестов из-за риска leakage [K2T-BLOG; K2T-CARD]. Следовательно, benchmark number без scaffold, budget и dataset hygiene не является характеристикой одной модели.

## 6. Применимость к AXIOM

### 6.1 Стартовая асимметрия, которую нельзя стирать

Локальный evidence report фиксирует **199 464 819 total parameters**, 6 KDA + 2 MLA и looped execution. KDA proof идёт через chunked path; streaming/1M speedup не доказан. Локальный MLA decode кэширует up-projected K/V, поэтому latent KV-cache saving также не доказан (`reports/axiom-architect-wow-v3-20261221.md:75-85`). Отдельный вклад KDA/MLA/AttnRes/Recall/nGPT не изолирован, production quality не подтверждено (`:132-143`).

Следовательно:

- общее название **KDA/MLA** и даже отношение **3:1** — повод для controlled ablation, но не доказательство эквивалентности Kimi Linear и AXIOM;
- нельзя переносить 75% KV saving, 6× throughput, 1M context, 2× INT4 speedup или benchmark scores на AXIOM;
- масштаб 48B/3B active и 1T/32B active не сопоставим с 199M research model; рецепт переносится только после matched experiment.

### 6.2 Приоритет 1 — перенести данные и verifier loop, не frontier-веса

Это наиболее близко к текущему устройству AXIOM: ModelSlot, AgentLoop, RAG, fail-closed Guards и Flywheel уже выделены (`docs/plans/AXIOM-V0-SPEC.md:10-16`), tool calls имеют фиксированную JSON-схему и episode manifest (`:50-58`).

**Рекомендуемый research loop:**

1. Взять только allowlisted tools АрхСпайна; генерировать домены, варианты задач, tool sets и multi-turn episodes аналогично K2 synthesis.
2. Для каждого эпизода сохранять tool schema version, repo/index snapshot, prompt, raw generation, tool results, budget, verifier version и hashes.
3. Использовать `sim.verify`, `fitness_check`, `spine_lint`, `delta_guard`, `mode_status` и teeth/negative controls как источник машинной награды. LLM-judge может предложить кандидата или rubric, но не выдать финальный PASS.
4. Сначала сравнить **текущий SFT против rejection-sampled SFT** на одном checkpoint/data budget; on-policy RL начинать только после доказанного преимущества и чистого frozen holdout.
5. Разделить source/family-disjoint train/dev/test до синтеза, проверять semantic near-duplicates, а не только exact ID overlap. Опубликовать raw predictions и отдельный scoring.
6. Проверять reward hacking: выдуманные ID, пустой/угадываемый ответ, self-authored weak rubric, stale tool result, truncation/cap-hit, false abstain и ложный DENY.

Это соответствует k1.5 требованию accurate evaluability и K2 pipeline, но усиливает его банковским fail-closed контуром. **Self-critique не должен нарушать G4 «нет self-graded PASS»** (`AXIOM-V0-SPEC.md:40-48`).

### 6.3 Приоритет 2 — matched KDA/MLA и serving-parity эксперимент

Не менять архитектуру по одному сходству с Kimi Linear. Минимальный эксперимент:

| Ось | Обязательный протокол |
|---|---|
| Quality | Одинаковые tokenizer, data order/mix, tokens, compute/parameter budget и seeds; full-MLA baseline против KDA+MLA; отдельный source-disjoint test |
| Agent task | Tool-routing/arguments, evidence correctness, strict schema, guard violations и accepted-task cost, не только CE |
| Long context | Сначала уже заявленные AXIOM recall 8K/16K/32K (`AXIOM-V0-SPEC.md:60-69`); 128K/1M только после успешного базового gate |
| Runtime | TTFT, TPOT, p50/p99, peak memory, KV/state bytes, concurrency на целевом hardware; cold/warm runs раздельно |
| Parity | Chunked training/proof path против recurrent streaming decode на одинаковых входах; явный state reset/carry и граница episode |
| Determinism | Batch-invariance и MoE routing по ADR-010 D5; token dropping/capacity factor не переносить молча (`ADR-010:29`) |

Только наблюдаемый paired выигрыш при неухудшенном качестве и guards позволяет говорить о переносе. До этого выражение «AXIOM повторяет преимущества Kimi Linear» — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 6.4 Приоритет 3 — MuonClip как малая обратимая абляция

1. Зафиксировать текущий optimizer/config как baseline; не подменять его незаметно.
2. На 20–50M, затем при положительном результате на 199M сравнить baseline и Muon/MuonClip при одинаковых tokens/data order/seeds.
3. Логировать max attention logits по слоям, QK-Clip scale/срабатывания, loss spikes, grad/update norms, CE и downstream tool/decision quality.
4. Отдельно проверить retention, batch-invariance и совместимость QK-Clip именно с локальной реализацией MLA/KDA. Отсутствие spike само по себе не является достаточным acceptance.
5. Рецепт переносить через данные/config/числа, не через JAX→PyTorch weight conversion: это прямо соответствует ADR-010 D1–D3 (`ADR-010:21-33`).

Пороги качества нельзя заимствовать из K2; их нужно установить до run и связать с существующими AXIOM M1–M3/NFR, а не post-hoc подогнать.

### 6.5 Агентный inference: взять чередование, сохранить жёсткий бюджет

Текущий AXIOM ограничивает задачу **20 шагами и 10 минутами CPU tool-time**, запрещает повтор одинакового вызова и требует журнал каждого шага (`AXIOM-V0-SPEC.md:34`). Поэтому:

- interleaved `thought/action/observation` полезен как формат, но **200–300 calls не рекомендуются как цель**; превышение бюджета должно завершаться явным partial result;
- нельзя копировать Thinking eval-стратегию «hide all previous tool outputs»: для АрхСпайна нужен versioned summary с сохранением evidence IDs/quotes/hashes и возможностью восстановить исходный observation;
- Heavy Mode с 8 rollouts допустим только как отдельный эксперимент с метрикой cost per accepted task и тем же verifier; не делать его default и не сравнивать с single-rollout baseline без compute accounting;
- partial rollouts из k1.5 применимы лишь при pinned environment/model/data snapshot; stale observations нельзя выдавать за свежие;
- v0 остаётся read-only, `web_*` запрещён (`AXIOM-V0-SPEC.md:16,20-34`). Синтетические browsing/deployment сценарии Kimi не расширяют права AXIOM.

### 6.6 QAT INT4 — после quality/serving baseline

QAT K2 Thinking мотивирует отдельный эксперимент, но не доказывает выигрыш на AXIOM. Нужны одинаковые prompts/checkpoint и сравнение BF16/FP8/INT4 по:

- task success, strict tool JSON, id/evidence accuracy, ECE/Brier и abstention для decision-контура;
- TTFT/TPOT/p99, память, energy и accepted-task cost на целевом ARM64/GPU;
- отрицательным контролям и длинным эпизодам, где квантизационная ошибка может накапливаться.

Поддержка конкретного compressed-tensors формата локальным serving и результат «примерно 2×» — **[ТРЕБУЕТ ПРОВЕРКИ]**.

### 6.7 ModelSlot, веса, лицензия и безопасность

- **Не рекомендуется сейчас:** прямая замена 199M/7B/14B ModelSlot на K2/K2 Thinking или Kimi Linear, конвертация весов между JAX/PyTorch и production claim по публичным benchmark scores.
- **Возможный отдельный эксперимент:** внешний teacher для генерации кандидатов либо изолированный ModelSlot baseline. Для v0 external web/API запрещён, поэтому это требует нового решения владельца, data-egress/masking review и отдельного ADR, а не скрытого обхода.
- Для self-host нужно доказать hardware capacity, ARM64 portability, engine/parser parity, TTFT/p99/concurrency/TCO и воспроизводимость. Сейчас все эти свойства для AXIOM — **[ТРЕБУЕТ ПРОВЕРКИ]**.
- K2 использует **Modified MIT**: при commercial product/service >100M MAU или >20M USD monthly revenue лицензия требует prominently display «Kimi K2» [K2-LIC]. Это не юридическое заключение и не лицензия Kimi Linear/k1.5/K2 Thinking; каждую карточку и зависимости проверять отдельно.
- `trust_remote_code`, custom KDA kernels и новые inference engines требуют pinned commit/SHA, source review, sandbox и supply-chain approval. «Open weights» не означает банковскую готовность.

## 7. Приоритизированный план проверок (без изменения принятых ADR)

| Приоритет | Эксперимент | Зачем | Gate продолжения |
|---|---|---|---|
| P0 | Agentic trajectory synthesis + rejection SFT против текущего SFT | Самый прямой перенос K2/k1.5 на существующий AgentLoop/Flywheel | Fresh family/source-disjoint paired eval, независимый verifier, нет guard regressions, полные raw/hashes |
| P0 | Исправить/измерить KDA streaming↔chunk parity и state lifecycle | Без этого efficiency Kimi Linear непроверяема в AXIOM | Numerical parity + explicit reset/carry + long-context recall + batch invariance |
| P1 | Matched KDA+MLA против full MLA | Изолировать вклад архитектуры | Quality не хуже при заранее заданном ресурсном выигрыше; воспроизведение на seeds |
| P1 | Muon/MuonClip small-scale ablation | Проверить стабильность и token efficiency локально | Нет скрытого quality/retention regression; результат повторяется |
| P1 | Verifier-gated RLVR; partial rollouts только со snapshot | Проверить, даёт ли RL прирост сверх rejection SFT | Парный fresh A/B, reward-hacking controls, budget/cost accepted task |
| P2 | INT4/QAT и bounded multi-rollout aggregation | Снизить стоимость лишь после доказанного качества | Нет metric/guard degradation; измеренный положительный TCO |
| Отдельный ADR | External teacher или full Kimi ModelSlot | Сравнить с сильным внешним baseline | Владелец, ИБ/legal, egress, ARM64/serving parity, NFR/TCO и fresh ArchSpine eval |

## 8. Явно неподтверждённое — [ТРЕБУЕТ ПРОВЕРКИ]

- Самая новая на дату чтения версия Kimi и свойства любых нерассмотренных K2.x/K3.x.
- Точная топология/parameter count k1.5; полные data mix и release hyperparameters для каждой названной модели.
- Детальный Thinking post-training recipe, а также воспроизводимость заявленных 200–300 tool calls вне авторского scaffold.
- Перенос 75% KV saving, 6× decoding, 1M context, 2× INT4 speedup и benchmark quality на AXIOM.
- Совместимость K2/K2 Thinking/Kimi Linear с локальным ARM64, выбранным serving, лимитами памяти и банковскими NFR.
- Лицензии и dependency licenses всех артефактов, кроме процитированной Modified MIT конкретного K2 repo/card.
- Любой прирост AXIOM от MuonClip, KDA ratio, self-critique, long2short, QAT или multi-rollout до локального fresh paired experiment.

## 9. Итоговая рекомендация

**Использовать Kimi как методический ориентир: сначала verifiable agentic data/rejection SFT, затем matched KDA/MLA и MuonClip ablations, затем ограниченный RLVR; веса и production-claims не переносить.** Для AXIOM конкурентное преимущество остаётся не в копировании frontier scale, а в связке малой модели, source-disjoint доказательств, детерминированных инструментов, fail-closed guards и стоимости успешно принятой задачи. Все внешние коэффициенты остаются гипотезами до воспроизведения на локальном checkpoint, serving и независимом наборе задач.
