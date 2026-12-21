# GLM-5.4: проверка по первоисточникам и применимость к AXIOM

Дата проверки: **2026-12-21**. Задача: Board `offer-43` / `frontier-glm54-research`.
`swarm_board_claim(from="glm54-researcher", task="frontier-glm54-research")` отклонён: `агент 'glm54-researcher' не зарегистрирован в profiles.yaml`. Исследование выполнено read-only, кроме этого отчёта.

## Итог

GLM-5.4 **существует в официальных материалах Z.ai**: это API-модель `glm-5.4`, анонсированная как первая флагманская Loop Transformer-модель компании. Наиболее ценная для AXIOM часть — не маркетинг «Generalized Coding», а конкретный рецепт: **взять уже предобученную базу, повторить блок с общими весами два раза, стабилизировать межпроходное обновление отдельными per-token gates и дообучить**. При этом перенос результата на AXIOM не доказан: собственные замеры AXIOM пока дают лишь неопределённый сигнал для `k=2` и ухудшение для `k=4`.

## Первоисточники

- **[S1] Официальная статья Z.ai**, *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*, дата из метаданных официального JS-бандла — 2026-11-23: https://z.ai/blog/glm-5.4
- **[S2] Официальная документация Z.ai**, *GLM-5.4*: https://docs.z.ai/guides/llm/glm-5.4 (машинно читанный первоисточник: https://docs.z.ai/guides/llm/glm-5.4.md).
- **[S3] Официальная китайская документация Zhipu**, *GLM-5.4*: https://docs.bigmodel.cn/cn/guide/models/glm-5.4 — подтверждает те же три архитектурных приёма; это не независимая репликация.
- **[S4] Официальный JS-asset статьи** (дата и текст страницы): https://z.ai/blog/assets/glm-5.4-BMkt6-kI.js
- **[S5] GitHub API, поиск официального репозитория в `zai-org`**, 2026-12-21: `total_count=0`: https://api.github.com/search/repositories?q=%22GLM-5.4%22%20org%3Azai-org
- **[S6] Hugging Face API, `author=zai-org`**, 2026-12-21: пустой список: https://huggingface.co/api/models?search=GLM-5.4&author=zai-org&limit=20

Ограничение проверки: S1–S4 — материалы самого вендора; независимое воспроизведение качества и производительности здесь не выполнялось.

## 1. Архитектура

Подтверждено S1/S2:

1. **Масштаб и повтор.** Вендор описывает работу на `750B scale`: **28 слоёв базовой GLM-5 исполняются в две итерации с общими весами**. Это увеличивает вычислительную глубину без добавления нового большого набора весов. Точные total/active parameters и прирост параметров от gates не раскрыты — **[ТРЕБУЕТ ПРОВЕРКИ]**.
2. **Gated Progressive Updates.** Для каждой итерации введены независимые **per-token gates**, пропорционально записывающие кандидатное изменение в residual stream. Мотивация — прямое перезаписывание hidden states раздувает activation norms и уводит распределение от знакомого downstream-слоям. После обучения первый проход пишет консервативно и строит контекст, второй — полнее обновляет представление; gate зависит от сложности token. Формула, инициализация и реализация не опубликованы — **[ТРЕБУЕТ ПРОВЕРКИ]**.
3. **Hybrid KV Cache.** Второй проход переиспользует sparse KV, выбранные первым, и добавляет собственные KV только в sliding window. Потоки могут перекрываться по позициям. По утверждению вендора, дополнительный проход требует KV одного окна, а не полного контекста.
4. **Sparse Attention Index Reuse.** Второй проход повторно использует индексы первого indexer-прохода; вендор заявляет нулевой дополнительный indexing overhead и почти равное качество пересчёту. Численные данные этого сравнения в тексте не приведены.
5. **Systems co-design.** Дополнительно заявлены fused kernels для сокращения промежуточных чтений/записей памяти. Сервисная скорость — до 200 tok/s вне пиков и 70–80 tok/s в пике; это **не гарантия self-hosting**.
6. **Контракт API.** Вход: video/image/text/file; выход: text; context 1M tokens; maximum output 128K; model code `glm-5.4`.
7. **Ограничение.** Вендор признаёт склонность к чрезмерно длинным «marathon thinking» loops. Adaptive compute по сложности token назван **будущим исследованием**, а не готовой возможностью GLM-5.4.

Утверждение «интеллект уровня 2T–3T» — позиционирование вендора, не независимо установленный эквивалент — **[ТРЕБУЕТ ПРОВЕРКИ]**.

## 2. Обучение и доказательная сила

Подтверждено S1/S2:

- Loop-модель **не обучалась с нуля**: уже предобученную базу преобразовали в Loop Transformer через continued training. Вендор объясняет выбор тем, что обученные с нуля looped models при равном pre-training compute отставали от unshared models.
- Масштабирование проверяли последовательно на базах **1B → 4B → 30B → 750B**.
- Контрольная абляция на **30B**: одинаковая архитектура с 750B base, одинаковое число параметров, примерно **+10% total training compute** у looped-варианта. График приведён после **200K long-context SFT** с thinking; текстовых таблиц с числами нет.
- Вендор сообщает наибольший выигрыш на math, scientific reasoning и long-context; на GPQA-Diamond/MMLU-Pro средняя длина вывода сократилась на **10–14%**, в основном за счёт более короткой цепочки рассуждений. Это результат конкретной абляции вендора, не универсальный закон.
- Объём continued-training tokens, данные, смешивание доменов, optimizer/LR, число шагов, полный post-training/RL recipe и вычислительный бюджет flagship не раскрыты — **[ТРЕБУЕТ ПРОВЕРКИ]**.
- Открытые веса, лицензия и официальный репозиторий GLM-5.4 по S5/S6 не обнаружены. Это не доказывает их отсутствие навсегда; текущая доступность — **[ТРЕБУЕТ ПРОВЕРКИ]**. Сторонние HF-результаты не принимались за веса Z.ai.

## 3. Агентные техники

**Факты API (S2):** function calling, JSON structured output, streaming, context caching и thinking. Рекомендованы `temperature=1`, `top_p=0.95`, `reasoning_effort=max`, `thinking.type=enabled`, `thinking.clear_thinking=false`; для streaming — `stream=true` и `tool_stream=true`. Сохранение thinking между шагами важно учитывать при построении agent loop, но само по себе не является методом обучения агента.

**Заявленные сценарии (S1/S2):** код как универсальный интерфейс для генерации/редактирования видео, игр, 3D/GLSL и CAD/FreeCAD (включая 6-axis robotic arm); упомянуты Agentic Engineering, Long-Horizon Tasks и Cybersecurity. Это демонстрации возможностей, а не раскрытый agent-training алгоритм.

**Не подтверждено:** environment construction, reward design, verifier/RLVR, async rollout RL, multi-agent decomposition и специальный agentic post-training GLM-5.4 — **[ТРЕБУЕТ ПРОВЕРКИ]**. Нельзя приписывать модели техники из предыдущих версий без отдельного источника.

## 4. Применимость к AXIOM

### Что уже есть локально

- AXIOM slice: **199 464 819 total / 42 789 356 active**, 8 слоёв (6 KDA + 2 MLA): `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:5-7,79-87`.
- Уже реализован loop `[2 input, 4 recurrent, 2 output]`, train loops `{1,2,3,4}`, TBPTL-1: там же `:107-128`. Looped-нога стартовала с plain checkpoint при проверенном `k=1` parity: `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-to-archspine.md:9-12`. То есть идея continued training уже применяется.
- На одном post-loop checkpoint `k=2` дал ΔCE `-0.01419`, но 95% CI `[-0.02925; +0.00052]` включает ноль; `k=4` ухудшил CE на `+0.07120`; CPU time `k2/k1=1.51`, `k4/k1=2.50`: `reports/wow-ab-architecture-20261221.json:63-76`. На pre-loop checkpoint `k=2/4` ухудшали CE: там же `:78-87`. Независимого holdout и подтверждённого role-quality выигрыша нет: там же `:40-51,99-101`.
- Нормы промежуточных проходов растут: overall `||s||/||x||≈3.06`, для `k=2` со второго прохода `3.15`: `reports/boundary-norm-measure-20261221.json:9-10,19-31`. ADR-091 уже предусматривает Recall/cross-loop AttnRes и отдельную `boundary_norm` абляцию: `.arch-harness/worktrees/axiom-r5-hardening/docs/adr/ADR-091-eksperiment-looped-axiom-recall-i-mezhprohodnyy.md:16-21,27`.

### Рекомендации по приоритету

1. **P0 — добавить gated progressive update как отдельную исследовательскую альтернативу, не как принятое решение.** Связь с наблюдаемым ростом норм прямая, но точный GLM-механизм не раскрыт. Не смешивать первый эксперимент с Recall, cross-loop AttnRes и `boundary_norm`: иначе вклад gates неотделим. Сначала `k=2`, сохранить `k=1` parity, логировать gate distribution по проходам и norm ratio.
2. **P0 — сохранить честный iso-parameter протокол.** Один base checkpoint и tokenizer; plain, простой loop и gated-loop; одинаковое число параметров, кроме явно учтённых gates; отдельно equal-compute и equal-wall-clock контроли; source-disjoint fresh holdout. Primary — ролевое качество/рассуждения и output tokens, а не только CE. Текущие результаты не оправдывают переход на `k=4`.
3. **P1 — не переносить KV-выигрыш механически.** Экспериментальный AXIOM decoder использует full forward без кэша и отдельные KDA states; MLA pool ведёт себя иначе, чем GLM sparse-KV sharing (ADR-091:19). Текущий slice имеет `attn_dense_reference=true` (`docs/looped-leg-config.json:65,102`), поэтому заявлять экономию sparse index/KV нельзя. Сначала profiling, затем отдельная serving-абляция.
4. **P1 — измерять цену reasoning.** Добавить latency/GB10-hours, peak memory, output-token count и долю чрезмерно длинных ответов. Адаптивное число проходов считать гипотезой: у самой Z.ai оно в Looking Ahead.
5. **P2 — агентные возможности развивать данными и verifier-контуром, а не одним looping.** Function calling/JSON/сохранение контекста полезны как требования к ролевому интерфейсу AXIOM. GLM-5.4 API можно рассматривать только как внешний baseline/teacher после отдельной проверки доступа, лицензии, стоимости и политики данных; самостоятельное воспроизведение его весов сейчас не подтверждено.

**Решение по исследованию:** релевантность высокая, особенно для gated stabilization и методики continued training; **adoption — HOLD**. GLM-5.4 усиливает гипотезу AXIOM Loop, но не отменяет локальные отрицательные/неопределённые A/B и не даёт готового кода или полного training recipe.
