# AXIOM wow v2 — независимое архитектурное ревью

**Статус:** `auditor_draft`, read-only review; новых обучения и model inference не было. Прочитаны основной разбор, deep-dive, демо, skeptic review, первичные JSON и implementation snapshot. Валидатор шести примеров запущен дважды: оба раза 6/6 PASS, stdout совпал. Это проверка сохранённых ответов, не fresh generation.

## Вердикт

**Сильный инженерный рассказ есть, но текущий текст к показу senior-архитекторам лучше не выпускать без правки evidence-идентичности.** Защитимое ядро — машинно проверяемые задачи, per-row predictions, честный negative control и реальный training/runtime. Главные дефекты — смешение historical SFT с текущим looped-checkpoint, слишком широкие слова «воспроизводимость/детерминизм/стоимость» и фактически неверное «полные SHA-256»: в JSON записаны prefix + `***`, например `reports/wow-reproducibility-20261221.json:18` и `reports/wow-reproducibility-20261221.json:45`.

## Что вызовет уважение архитекторов

- **Не chat-оценка, а исполняемый контракт.** Есть exact verifier, strict JSON, исходные prompt/raw и проверка маршрута, полей, finding quote и decision contract. Валидатор специально сверяет байтовое происхождение ответов и вызывает исходный `sim.verify`, а не LLM-судью (`reports/validate_wow_strong_examples_20261221.py:103`, `reports/validate_wow_strong_examples_20261221.py:140`).
- **Парный эффект на тех же строках.** Historical SFT: 129/131 против 101/131 после think-strip и 114/131 против 92/131 raw; candidate исправил 28 строк, baseline — 0 (`reports/wow-role-eval-20261221-paired.json:2`, `reports/wow-role-eval-20261221-paired.json:12`). Это значительно сильнее красивой одиночной генерации.
- **Solution architecture важнее одиночной модели.** В отдельном prefill-thinkeval протоколе rules+model cascade на трёх seeds даёт 0,987 против 0,954 model-only, отправляя в модель 51/131 задачу; paired Δ к лучшему из rules/model +3,3 п.п., 95% CI [+1,5; +5,1] (`training/results/hybrid_router_v2_soup3_3seed.md:17`, `training/results/hybrid_router_v2_soup3_3seed.md:44`). Именно каскад детерминированных правил и верифицируемой модели стоит вынести в главный сюжет.
- **Отрицательный результат не спрятан.** Для post1880 сохранены per-window CE, CI, время и предупреждение о train overlap; k=4 хуже, k=2 не доказал улучшение (`reports/wow-ab-architecture-20261221.json:48`, `reports/wow-ab-architecture-20261221.json:64`). Это признак зрелого экспериментального контура.
- **Runtime доведён до эксплуатационных деталей.** Есть длительная GB10-нога, около 480M tokens, численно здоровые метрики и штатный resume с пересчётом незакоммиченных шагов (`reports/r5-training-status.md:20`, `reports/r5-training-resumed-20261221.md:19`). Это доказывает operational feasibility, не downstream-качество.

## Что будет выглядеть маркетингом

- **Акронимный салат без размеров и абляций.** «KDA+MLA+AttnRes» само по себе не объясняет ни качество, ни экономику. Standard AttnRes присутствует, но не изолирован; Recall/cross-loop AttnRes/nGPT не измерены (`reports/wow-ab-architecture-20261221.json:101`).
- **98,47% как заголовок без прилагательных.** Это think-stripped exact на development/selection fixture с лучшим выбранным seed, не fresh holdout; raw exact — 87,02% (`reports/wow-role-eval-20261221.json:77`, `reports/wow-role-eval-20261221.json:81`).
- **Сумма правдивых результатов как будто от одной модели.** SFT soup3, post-loop step1880, pre-loop step1730 и full-scale parity относятся к разным checkpoint/code/протоколам. Это смешение прямо отмечено скептиком (`reports/wow-skeptic-review-20261221.md:59`).
- **«Измеренная стоимость» без денег и serving.** Сейчас измерены relative time/memory на CPU eval и GB10 training loadtest, но не TTFT/p99, throughput при concurrency, GB10-hours всего обучения, $/1M tokens или $/accepted task. Нельзя превращать resource multiplier в TCO.
- **«Полные hashes», «воспроизводимо», «детерминировано» без области действия.** Повтор verifier и совпадение CE до шести знаков не доказывают побитовую fresh generation, resume equivalence или cross-device determinism (`reports/wow-reproducibility-20261221.json:64`, `reports/wow-role-eval-20261221.json:80`).
- **«Эластичная глубина» как обещание интеллекта.** Доказано variable-k execution, но не «дольше думает — лучше отвечает». При `inference_loops=2` и отсутствии доказанного выигрыша k=2 production default должен быть k=1 либо явно назван экспериментальным.

## Какие технические детали добавить

### KDA / MLA / AttnRes — механика и границы

- **KDA = Kimi Delta Attention.** Это не обычный attention с другим названием: per-head state `S ∈ R^(dk×dv)` и ShortConv buffers переносятся между токенами; recurrent streaming имеет O(1) память по длине контекста, но ненулевой state, зависящий от heads×dk×dv. В коде есть recurrent/chunked/WY-UT/chunked_cc формы; для 199M config объявлен `kda_impl="chunked"` (`.arch-harness/worktrees/axiom-r5-hardening/net/kda.py:1`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:55`). Не обещать по этому факту «бесконечный контекст» или линейную стоимость всего inference.
- **MLA = Multi-head Latent Attention.** K/V сжимаются в latent `c_t`, есть full-rank output gate и NoPE; но streaming decode в этой реализации кэширует up-projected K/V, а не только latent (`.arch-harness/worktrees/axiom-r5-hardening/net/mla.py:1`). Важнейшая оговорка: 199M config имеет `attn_dense_reference=true`, то есть две MLA-ноги используют dense oracle; sparse top-k/window path не входит в доказанный срез (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:65`, `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:102`). Убрать любые claims про доказанный 1M/sparse/KV-cache win.
- **AttnRes = Attention Residuals.** Learned pseudo-query делает softmax по embedding и предыдущим residual deltas; реализация аддитивна: `h_l=h_(l−1)+f_l+r_l`, full form имеет O(L²d) стоимость (`.arch-harness/worktrees/axiom-r5-hardening/net/attnres.py:1`). Добавить «2 блока × 4 слоя, standard on; contribution not isolated; cross-loop off/not measured», а не приписывать AttnRes выигрыш SFT.
- **199M — total, не active.** Config фиксирует 199 464 819 total и 42 789 356 active backbone parameters/token; active исключает tied embedding lookup, ViT и training-only MTP (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:79`). Это хорошая техническая строка, но не доказательство ускорения в 4,66×. Exact eval-config SHA должен быть на том же слайде.

### Looping и TBPTL — что именно повторяется

- Физическая топология — **2 input + 4 shared recurrent + 2 output layers**. Повторяются только четыре core-слоя; input/output исполняются один раз. Проход использует anchor-reinjection `u_t=N(s_(t−1)+x)` и общие веса без adapters (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:693`). Слово «8 looped-слоёв» заменить на «8 физических слоёв, 4 из них повторяются».
- **TBPTL-1 = Truncated Backpropagation Through Loops, depth 1.** Ранние проходы отрезаны через `stop_gradient`; градиент идёт через последний core-pass и input/output blocks (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:699`, `.arch-harness/worktrees/axiom-r5-hardening/net/model.py:931`). Это объясняет почти плоскую activation memory, но не бесплатные FLOPs и не качество.
- `train_loops=[1,2,3,4]` имеет равные веса 0,25; 10% слотов принудительно получают k=1. Выбор k детерминирован BLAKE2b от `seed:step:microbatch`, а не случайно меняется между replica (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:114`, `.arch-harness/worktrees/axiom-r5-hardening/net/loop_sampler.py:1`).
- Recall и cross-loop AttnRes **форсируют full BPTT**, поэтому TBPTL-memory результат нельзя автоматически переносить на эти расширения (`.arch-harness/worktrees/axiom-r5-hardening/net/model.py:754`). Для них нужен matched full-BPTT control, иначе абляция смешивает механизм и градиентный путь (`reports/r5-training-status.md:56`).

### Стоимость — показывать ресурсный trade-off, не выдуманный TCO

| Срез | Что реально измерено | Какой вывод допустим |
|---|---|---|
| post1880, CPU fp32, 32×128 | warm forward: k1/k2/k4 = 5,21/7,87/13,03 с на окно; k2=1,51×, k4=2,50× (`reports/wow-ab-architecture-20261221.json:71`) | Variable-k имеет измеримую цену; это не serving benchmark |
| GB10 training, seq8192, micro_batch=1 | k1→k4: peak 8,537→8,605 GB (+0,79%), 25,095→31,442 с/step (+25,3%) (`reports/wow-ab-architecture-20261221.json:89`) | TBPTL-1 ограничивает рост training activation memory в этом loadtest; не inference memory и не quality |
| Деньги | В wow-пакете нет полного учёта GPU-hours, failed/eval runs, тарифа/амортизации, energy и serving cost | Убрать неуточнённое «измеренная стоимость»; написать «измерены resource multipliers» |

Для v2 добавить одну таблицу **train GB10-hours → eval GB10-hours → $ (по явному тарифу)** и отдельно **TTFT / p50 / p99 / tokens/s / concurrency / $ per accepted task**. Нельзя оценивать экономию cascade только по доле 51/131 model calls: правила, verifier, prefill и отклонённые генерации тоже имеют стоимость. CPU fp32 numbers нельзя показывать как GB10 serving latency; это прямо оговорено в демо (`reports/axiom-architect-demo-20261221.md:132`).

### Детерминизм — четыре разных утверждения, не одно слово

- **Scoring reproducibility:** сохранённые raw generations перепроверены исходным verifier; fresh generation 2026-12-21 не запускалась (`reports/wow-role-eval-20261221.json:80`). Писать именно так.
- **Protocol determinism:** historical eval заявляет greedy temperature=0, fp32 `matmul_precision=highest`; это условия протокола, не доказательство побитового повтора на другом JAX/GPU (`reports/wow-role-eval-20261221.json:81`).
- **Validator repeatability:** два процесса дают одинаковый stdout 6/6 PASS; подтверждается повторяемость проверки неизменных артефактов (`reports/wow-reproducibility-20261221.json:64`).
- **Numerical repeat:** post1880 совпало лишь первое одинаковое окно до 6 decimal places; pre-loop — 24 значения (`reports/wow-reproducibility-20261221.json:72`). Не расширять это до всего training, resume или fresh decode.

Для сильного determinism-claim нужны полные SHA-256 weights/config/tokenizer/data/code/environment, seed и window IDs, fresh run на том же stack, затем отдельный cross-device tolerance report. Пока правильная формула — **«воспроизведены scoring и ограниченные numerical repeats»**.

## Какие claims убрать или заменить

| Сейчас / соблазнительный вариант | Решение для v2 |
|---|---|
| «Фиксирует полные SHA-256» | **Убрать как фактически неверное:** сейчас prefix + `***`; либо выпустить полный manifest |
| «199M на KDA+MLA+AttnRes после SFT…» как один текущий результат | Разделить historical SFT soup3 и current looped step1880; не приписывать эффект архитектурным механизмам без ablation |
| «98,47% exact» | Всегда рядом: think-stripped, development/selection fixture, selected seed, raw 87,02%, internal baseline only |
| «Воспроизводимость модели/детерминизм» | Ограничить scoring/validator/narrow CE repeat; fresh generation не воспроизведена |
| «Эластичная глубина», «подумать дольше», «бесплатные повторы» | Заменить на variable-k execution; k>1 — research dial без доказанного quality gain |
| «Память почти плоская» | Только GB10 training loadtest, TBPTL-1, seq8192, micro_batch=1, random tokens; рядом +25,3% step time |
| «Готовые Recall/cross-loop AttnRes/nGPT» | «Implemented code paths, not evaluated»; Recall/cross-loop требуют full BPTT |
| «6/6 PASS» как оценка качества | «Шесть deliberately selected positive examples»; частоту показывать только по полному fixture |
| «Понимает архитектуру», «production-ready», «побеждает большие LLM/SOTA», «доказанный 1M context» | **Убрать полностью:** соответствующих измерений нет |

## Обязательная evidence matrix на один слайд

| Доказательство | Checkpoint / протокол | Что доказывает |
|---|---|---|
| SFT soup3 | `deep1665-soup3-1463-tokDS`; сохранённые generations 2026-12-18, reverify 2026-12-21 | Historical recipe signal на development fixture, не current looped quality (`reports/wow-role-eval-20261221.json:85`) |
| Hybrid v2 | Три soup3 seeds, отдельный prefill-thinkeval, тот же carve-out | Архитектурный rule+model signal; не смешивать проценты с основным SFT protocol (`training/results/hybrid_router_v2_soup3_3seed.json:14`, `training/results/hybrid_router_v2_soup3_3seed.json:46`) |
| Elastic-k | post-loop step1880, CPU fp32, 32×128; eval slice имеет pretrain overlap | Same-checkpoint regression/negative control, не generalization (`reports/wow-ab-architecture-20261221.json:26`, `reports/wow-ab-architecture-20261221.json:40`) |
| Full-scale parity | step1730, code `574855dd***`, `actual_loops=1` | Старый engineering parity; не quality, не production и не текущий HEAD (`artifacts/axiom-dory-production/full-scale-parity.json:3`, `artifacts/axiom-dory-production/full-scale-parity.json:43`) |

## Рекомендация финального тезиса

> **«AXIOM — это 199M research-контур, где маленькая модель встроена в детерминированные правила и машинный verifier. Historical SFT recipe показал большой парный эффект на development fixture, а rule+model cascade в отдельном протоколе усилил её как компонент АрхСпайна. Текущий looped-checkpoint действительно исполняет k=1/2/4, но дополнительные проходы качества пока не улучшили. Мы показываем сырые ответы, per-row checks, ресурсы и ограничения; fresh source-disjoint holdout, matched baselines и serving TCO — следующий гейт, а не уже достигнутый результат».**

Это сильнее заявления «мы собрали необычную архитектуру»: ценность смещена с новизны acronym stack на **проверяемый системный контур и измеримые границы доверия**.

## Три «аплодисментных» факта с источниками

1. **28 исправлений и 0 проигранных строк в парном historical SFT-сравнении.** 129/131 против 101/131 после think-strip; без косметики raw exact 114/131 против 92/131. База до SFT — 0/131. Это машинный verifier, не human vibe и не LLM-judge (`reports/wow-role-eval-20261221-paired.json:2`, `reports/wow-role-eval-20261221.json:46`). Обязательная подпись на экране: development/selection fixture, selected seed, internal baseline.
2. **Каскад правил и модели сильнее модели одной: 95,4% → 98,7%, модель нужна лишь в 51/131 задаче.** Три seeds, paired Δ к лучшему из rules/model +3,3 п.п., 95% CI [+1,5; +5,1] (`training/results/hybrid_router_v2_soup3_3seed.md:27`, `training/results/hybrid_router_v2_soup3_3seed.md:44`). Это самый «solution-architect» факт пакета; держать рядом caveat о другом prefill-протоколе и том же development fixture.
3. **Четыре прохода core почти не увеличили peak training memory, но честно стоят +25,3% времени.** При TBPTL-1, seq8192 и micro_batch=1 peak 8,537→8,605 GB (+0,79%), step 25,095→31,442 с (`reports/wow-ab-architecture-20261221.json:89`). Аплодировать здесь следует не «бесплатной глубине», а воспроизводимому инженерному trade-off; random-token loadtest не доказывает качество или serving.

## Минимальный гейт перед публикацией wow v2

- Заменить hash prefixes полными manifests либо исправить формулировки.
- На каждом слайде печатать checkpoint / exact code SHA / dataset SHA / protocol / k / train-overlap status.
- Historical SFT, hybrid и current looped не объединять в один accuracy chart.
- Fresh frozen source-disjoint predictions для текущего checkpoint и matched external/internal baselines; cluster-paired statistics по исходным record groups, не по transformed rows.
- Отдельные AttnRes-off и matched full-BPTT Recall/cross-loop controls; k=1 default до доказанного выигрыша k>1.
- Serving profile и полная стоимость accepted task; до этого никаких production/TCO claims.
