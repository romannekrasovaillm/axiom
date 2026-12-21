# WOW v3 — senior architecture review пакета v2

**Статус:** `auditor_draft`, adversarial read-only review; это не независимый аудит качества обучения и не production approval. Дата проверки: 2026-12-21. Новых training/JAX inference не было. Независимо повторён лёгкий validator сохранённых примеров: `PYTHONDONTWRITEBYTECODE=1 python3 reports/validate_wow_strong_examples_20261221.py reports/wow-strong-examples-20261221.jsonl` → **6/6 PASS, rc=0**.

**Область:** `reports/axiom-architect-wow-v2-20261221.md`, первичные eval JSON, сохранённые generations/manifest, cascade protocol/results, implementation config/code и loadtest summary. Проверен `axiom-r5` HEAD `563c5879…`, совпадающий с commit prefix в `reports/wow-ab-architecture-20261221.json:6-16`. [ДОПУЩЕНИЕ] Сохранённые артефакты приняты как evidence указанных исторических прогонов; это не fresh reproduction.

## Вердикт

**Сильный research/demo-пакет: да. Доказанная общая архитектурная эффективность KDA/MLA/AttnRes или production-готовность: нет.** Защитимое ядро — парный historical SFT-сигнал, машинно проверяемые контракты, осмысленный **rule+model cascade** и честно измеренный resource/negative control для variable-k. Нельзя склеивать их в историю одного текущего looped-чекпойнта.

Обязательные четыре дорожки на слайдах:

| Track | Checkpoint / протокол | Что доказывает |
|---|---|---|
| Historical SFT | `deep1665-soup3-1463-tokDS`; сохранённые greedy answers 2026-12-18, reverify 2026-12-21 | Сигнал на development/selection fixture, не качество текущего looped |
| Cascade | Три soup3 seeds, отдельный `prefill-thinkeval`, тот же carve-out | Полезность маршрутизации на этом fixture, не свежую генерализацию |
| Looping | post-loop step1880, CPU fp32, 32×128; GB10 training loadtest отдельно | Variable-k execution, CE/resource trade-off, не role quality |
| Implementation | `axiom-r5` `563c5879…`, `looped-leg-config-from-spark.json` | Фактическую топологию и границы путей, не вклад механизмов |

## Сильные факты

### S1. Парный historical SFT-эффект велик и проверяем построчно

На одних и тех же 131 задаче candidate после think-strip даёт **129/131 = 98,47%**, internal SFT baseline — **101/131 = 77,10%**; candidate-only **28**, baseline-only **0**. Raw exact без косметики — **114/131 = 87,02%** против **92/131 = 70,23%**, discordant 31:9 (`reports/wow-role-eval-20261221-paired.json:2-18`). Это exact task verification, а не LLM-judge. Номинальный McNemar `p=7,45e-9` сам источник помечает exploratory: дубли нарушают независимость строк (`reports/wow-role-eval-20261221.json:26-29`).

**Почему сильно:** сравнение парное, есть raw predictions и отдельный raw-result; эффект не зависит только от think-strip. **Граница:** selected seed, development fixture и internal baseline — см. L1.

### S2. Cascade использует модель как компонент, а не замену детерминированному контуру

По трём seeds model-only **0,9542**, hybrid v2 **0,9873**; paired Δ **+3,31 п.п., 95% bootstrap CI [+1,53; +5,09]**. Из 131 задачи правила отвечают на 62, abstain — 18, модель вызывается только **51/131 = 38,93%** (`training/results/hybrid_router_v2_soup3_3seed.md:27-44`; machine-readable overall object — `training/results/hybrid_router_v2_soup3_3seed.json:18920`). Роутинг использует `match_type`, а не gold `ok/expect`; это архитектурно корректное разделение «правила решают покрытое, модель — остаток» (`training/results/hybrid_router_v2_soup3_3seed.md:15-25`).

**Почему сильно:** измерены rules-only/model-only/hybrid, harm/gain и доля model calls. **Граница:** результат и политика проверены на том же carve-out; усиление неоднородно по seeds — см. L5.

### S3. Variable-k действительно исполняется, а отрицательный результат и цена не спрятаны

Один post1880 checkpoint прогнан с k=1/2/4 на общих окнах. k=2: ΔCE **−0,01419**, CI **[−0,02925; +0,00052]** — улучшение не доказано; k=4: **+0,07120**, CI **[+0,04501; +0,09826]** — ухудшение на этом срезе (`reports/wow-ab-architecture-20261221/post1880-plain-l128-n32.json:2-28`, `reports/wow-ab-architecture-20261221.json:64-76`). Warm CPU time k2/k1 **1,51×**, k4/k1 **2,50×**.

В отдельном GB10 **training** loadtest (TBPTL-1, seq8192, micro_batch=1) k1→k4: `peak_bytes_in_use` 8 537 354 240→8 604 624 640 (**+0,79%**), step time 25,095→31,442 с (**+25,3%**); источник прямо называет данные random tokens (`reports/wow-ab-architecture-20261221.json:89-97`). **Почему сильно:** пакет фальсифицируемо показывает и ресурсную цену, и отсутствие quality gain, а не продаёт «бесплатную глубину».

### S4. Контракты исполняются машинно; моя повторная проверка подтвердила 6/6

Validator побайтово сверяет prompt/raw/expected с первичными dataset/generation, требует strict JSON и вызывает исходный `sim.verify`; сохранённый `machine_check` обязан совпасть с пересчётом (`reports/validate_wow_strong_examples_20261221.py:103-125`, `:140-151`). Мой независимый запуск дал шесть individual PASS и финальный `PASS: 6 examples`, rc=0. Это подтверждает **scoring и происхождение сохранённых ответов**, не fresh generation. Шесть примеров deliberately selected positive, не выборочная оценка среднего качества (`reports/validate_wow_strong_examples_20261221.py:21-27`, `:75-93`).

## Технический разбор: что именно построено

### Геометрия и параметры

Фактический eval config: **8 физических слоёв = 6 KDA + 2 MLA**, AttnRes `2 blocks × 4 layers`; 199 464 819 total parameters и 42 789 356 active backbone parameters/token. Active исключает tied embedding lookup, ViT и training-only MTP (`/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:5-7`, `:31-32`, `:79-81`). Это **не 199M active** и не доказанное ускорение 199/42,8 = 4,66×: active parameter count не является замером FLOPs/latency.

### KDA — recurrent state есть, но текущий proof идёт через chunked

Kimi Delta Attention несёт per-head состояние `S ∈ R^(dk×dv)` и ShortConv q/k/v buffers. Реализованы recurrent, chunked, WY-UT и chunked_cc: recurrent streaming имеет O(1) память по длине контекста, тогда как chunked materialises token transitions и назван memory-bound (`.arch-harness/worktrees/axiom-r5-hardening/net/kda.py:1-15`, `:54-60`). Но eval config задаёт **`kda_impl="chunked"`** (`/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:55-57`). Поэтому из наличия recurrent state нельзя выводить ни доказанный streaming latency, ни «бесконечный контекст», ни линейную стоимость всего inference.

### MLA — latent compression ≠ доказанный маленький decode KV-cache

Multi-head Latent Attention сжимает K/V в latent `c_t=W_c x_t`, затем делает up-projections; реализация также содержит full-rank output gate и NoPE. Принципиальны две границы:

1. `attn_dense_reference=true`: обе MLA-ноги используют **dense oracle**, sparse top-k/window path не входит в proof (`/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:61-65`, `:102`; `.arch-harness/worktrees/axiom-r5-hardening/net/mla.py:14-30`).
2. Streaming decode кэширует **up-projected K/V**, а не только latent: это устраняет per-step rebuild, но не доказывает экономию KV memory от latent compression (`.arch-harness/worktrees/axiom-r5-hardening/net/mla.py:4-10`, `:592-627`).

Следовательно, claims про sparse/1M context/KV-cache win для этого wow-пакета не подтверждены.

### AttnRes — depth attention, но вклад не изолирован

Attention Residuals использует learned pseudo-query `w_l`, RMSNorm и softmax по embedding и предыдущим residual deltas. Интеграция аддитивна: `h_l=h_(l−1)+f_l+r_l`; full form имеет O(L²d) стоимость (`.arch-harness/worktrees/axiom-r5-hardening/net/attnres.py:1-15`, `:37-46`). В wow-срезе standard AttnRes присутствует в двух блоках, но **standard contribution не изолирован A/B, cross-loop выключен, Recall alpha=0, nGPT выключен** (`reports/wow-ab-architecture-20261221.json:99-101`). Наличие механизма — факт реализации; его качественный или экономический эффект — нет.

### Looping и TBPTL-1 — повторяются четыре shared core-слоя, не вся сеть

Топология: **2 input + 4 shared recurrent + 2 output**. Input/output исполняются один раз; четыре core-слоя повторно вызываются с общими весами и без adapters. Проход использует anchor-reinjection `u_t=N(s_(t−1)+x)`, `s_t=F(u_t)` (`/home/roman/axiom-r5/net/model.py:677-704`; config `/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:107-113`). Корректная формулировка — «8 физических слоёв, 4 из них повторяются», а не «8 looped-слоёв».

Config обучения задаёт `train_loops=[1,2,3,4]` с равными весами 0,25 и 10% слотов с принудительным k=1; declared `inference_loops=2` (`/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json:114-127`). Выбор k детерминирован BLAKE2b от `seed:step:microbatch:salt`, а rotating override не зависит от replica (`.arch-harness/worktrees/axiom-r5-hardening/net/loop_sampler.py:28-33`, `:57-75`, `:78-94`). Это воспроизводимый scheduling, не доказательство adaptive «размышления».

**TBPTL-1 = Truncated Backpropagation Through Loops, depth 1.** Ранние проходы отрезаны `stop_gradient`; градиент идёт через последний core-pass и input/output (`/home/roman/axiom-r5/net/model.py:697-704`, `:928-942`). Этим объясняется почти плоская activation memory именно в measured training loadtest, но FLOPs/time продолжают расти.

Важная граница фактического HEAD: cross-loop AttnRes всегда требует full BPTT; Recall по умолчанию тоже, если только явный `recall_tbptl` не разрешает усечение (`/home/roman/axiom-r5/net/model.py:794-806`). Поэтому TBPTL-memory результат стандартного wow-среза нельзя автоматически переносить на Recall/cross-loop. И поскольку k=2 не показал качественного выигрыша, `inference_loops=2` должен быть помечен экспериментальным; для demo/production candidate разумный default — k=1 до отдельного quality gate.

### Rule+model cascade — точная семантика маршрута

| `match_type` / роль | Решение | Model call |
|---|---|---:|
| `abstain` | Детерминированный отказ `null` | Нет |
| `exact_template` | Ответ правила | Нет |
| `r4_findings`, `r9_contract` | Специализированное правило | Нет |
| `inferred`, `no_match` | Остаток передаётся модели | Да |

Политика и отсутствие gold labels в switch signal зафиксированы в `training/results/hybrid_router_v2_soup3_3seed.json:46-70`. Итоговое распределение 62 rule / 18 abstain / 51 model подтверждает, что это не cosmetic wrapper: у компонентов разные decision rights. Внешний verifier остаётся отдельным контролем результата; «модель всегда права» не является инвариантом.

Однако 51/131 — **снижение доли model calls на этом fixture**, а не доказанная экономия 61,1% стоимости или latency. Rules, prefill, verifier, rejected generations и serving overhead не включены в такую арифметику.

## Ограничения

### L1. 98,47% — development/selection result, не fresh holdout

В наборе 90 уникальных normalized prompts и 119 уникальных ID на 131 строку; exact overlap с clean train равен нулю, но near-duplicates остались. Набор использовался для выбора модели; seed1337 — лучший из трёх (0,9847 против 0,9237 и 0,9542). Внешнего matched baseline нет, а новый inference 2026-12-21 не запускался (`reports/wow-role-eval-20261221.json:77-83`). Поэтому 28:0 — сильный historical recipe signal, но не оценка fresh/OOD качества. Всегда показывать рядом raw 87,02%, selected seed и internal baseline.

### L2. SFT и текущий looped checkpoint — разные evidence tracks

Historical soup3 качество нельзя приписывать post-loop step1880. В architecture A/B прямо указано `role_quality=NOT_MEASURED`: обученных ролевых A/A+/B и их оценки нет (`reports/wow-ab-architecture-20261221.json:34-38`, `:99`). Отсутствует доказательство, что looping сохранил или улучшил 129/131; смешение SFT accuracy и looped resource graph в один победный слайд недопустимо.

### L3. Looping пока не даёт качества, а eval slice не независим

12-gram overlap с pretrain составляет 0,978–0,996 по streams; источник разрешает только relative regression/negative control (`reports/wow-ab-architecture-20261221.json:40-51`). k=2 статистически не отделён от нуля, k=4 хуже и дороже; pre-loop k=2/k=4 также хуже k=1 (`reports/wow-ab-architecture-20261221.json:78-87`). Никаких «дольше думает — лучше отвечает» или «elastic intelligence».

### L4. Акронимный стек не имеет component-level ablations

Standard AttnRes не изолирован; Recall/cross-loop AttnRes/nGPT не измерены; sparse MLA не входит в config proof; KDA streaming efficiency не измерена (`reports/wow-ab-architecture-20261221.json:60-61`, `:99-101`). Нельзя приписать SFT-эффект KDA/MLA/AttnRes. Нужны отдельно обученные matched arms с одинаковыми data/recipe/compute и, для gradient-path сравнений, matched full-BPTT control.

### L5. Выигрыш cascade чувствителен к политике и неоднороден по seeds

Пooled +3,31 п.п. — не uniform per-seed effect: для seed1337 hybrid 0,9924 против model 0,9847, Δ только +0,76 п.п., exact McNemar p=1,0; seed2027: +6,87 п.п., p=0,00390625; seed31337: +2,29 п.п., p=0,25 (overall objects `training/results/hybrid_router_v2_soup3_3seed.json:2000`, `:7679`, `:13358`). Кроме того, старая v1 policy (`raw=="null"`) даёт 0,875 против model 0,954 на pooled срезе (`training/results/hybrid_router_v2_soup3_3seed.md:17`, `:44`). Значит, главный актив — тщательно настроенный router; его надо заморозить и проверить на новых источниках, а не переносить pooled CI на любой prompt mix. Bootstrap по задачам также не заменяет cluster-paired статистику по исходным prompt groups.

### L6. Воспроизведены scoring и узкие repeats, не fresh generation или training

Validator подтверждает неизменные сохранённые артефакты. Manifest сам называет область: не fresh generation, development selection, train overlap (`reports/wow-reproducibility-20261221.json:64-90`). Более того, опубликованные identity fields содержат **8-hex prefix + `***`**, а не полные 64 hex (`reports/wow-reproducibility-20261221.json:18-61`; model manifest `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json:3-18`). Это не опровержение проведённой сверки, но сторонний проверяющий не может восстановить полную identity из самого manifest. Нужны полные hashes для weights/config/tokenizer/data/code/environment и fresh decode с явными tolerances.

### L7. Нет serving NFR и экономики accepted task

CPU fp32 forward и GB10 training loadtest не измеряют serving TTFT/p50/p99, tokens/s, concurrency, decode memory или стоимость. `long_context` лишь PARTIAL, role quality NOT_MEASURED (`reports/wow-ab-architecture-20261221.json:99-100`). Нет полного train/eval GPU-hours, failed-run cost, тарифа/амортизации и $/accepted task. Следовательно, resource multipliers нельзя переименовывать в TCO, production readiness или преимущество над внешними LLM.

## Какие формулировки использовать

| Недопустимо без новых данных | Защитимая формулировка |
|---|---|
| «199M-модель доказала 98,47%» | «Historical SFT soup3: 98,47% think-stripped / 87,02% raw на development fixture, selected seed, internal baseline» |
| «Looped-глубина улучшает ответы» | «Один checkpoint исполняет k=1/2/4; качественный выигрыш k>1 не показан» |
| «KDA+MLA+AttnRes дали эффект» | «Механизмы реализованы в указанной геометрии; component contribution не изолирован» |
| «Latent MLA уменьшает serving KV-cache» | «Config использует dense MLA oracle; streaming кэширует up-projected K/V» |
| «TBPTL делает четыре прохода почти бесплатными» | «В одном GB10 training loadtest peak bytes +0,79%, step time +25,3%» |
| «Cascade экономит 61% стоимости» | «51/131 задач доходят до модели; end-to-end cost не измерен» |
| «Полностью воспроизводимо/детерминировано» | «Повторены scoring, validator и ограниченные numerical repeats; fresh generation не воспроизведена» |
| «Production-ready / SOTA / 1M context» | Удалить: соответствующих измерений нет |

## Рекомендуемый следующий гейт

1. **Frozen source-disjoint evaluation:** predictions текущего named checkpoint, fresh matched internal/external baselines, полный model/data/code manifest; статистика по document/prompt clusters, не только по transformed rows.
2. **Looping quality gate:** pre-loop и no-loop matched SFT, k=1/2/4 на том же fresh suite; k=1 default до убедительного выигрыша. Отдельные trained AttnRes-off, Recall и cross-loop arms с gradient-matched controls.
3. **Frozen cascade gate:** зафиксировать v2 policy до новых данных; опубликовать per-seed/per-cluster harm/gain, rule coverage, abstain calibration и model-call rate. Не настраивать router на test.
4. **Serving/economics:** TTFT, p50/p99, throughput, concurrency, KV/state memory, GB10-hours train/eval и $/accepted task. Отдельно сравнить model-only и cascade end-to-end.
5. **Evidence package:** полные 64-hex hashes и fresh same-stack decode; scoring repeatability, numerical determinism и cross-device equivalence публиковать как разные утверждения.

**Итоговый тезис:** AXIOM убедителен как проверяемый research-контур «правила → модель → verifier» с сильным historical SFT-сигналом и честными negative controls. Его архитектурная зрелость проявляется не в количестве акронимов, а в разделении decision rights, per-row evidence и явных границ доверия. До fresh source-disjoint quality, component ablations и serving/TCO это не production claim.

## Board publication

`published=true`, topic=`announce`, timestamp=`2026-12-21T13:48:08.693572845+03:00`, from=`architecture-reviewer`, `evidence=file:reports/wow-v3-architect-review.md`. Board API вернул `announced=true`. Claim offer-33 был предварительно отклонён, поскольку agent `architecture-reviewer` отсутствует в `profiles.yaml`; это ограничение claim, не отмена успешной публикации итога.
