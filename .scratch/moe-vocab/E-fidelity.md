# ЛИНЗА E — верность базе K3 и защитимость пропорции

Прочитано целиком: `docs/FIDELITY-TO-K3.md`, `docs/research/k3-tech-report-extract.md`, `net/kda-formulas.md` (194 стр.), `net/config.json`,
`docs/specs/MODEL-L3-SKELETON.md`, `docs/adr/ADR-009/011/019/042/046/048`, `model/AD-5`, `model/AD-11`, `net/tests/test_01_param_count.py`.
`:421–424` у `net/kda-formulas.md:136` — строки извлечения PDF, не строки локального файла.

## 1. Пропорции базы vs скелет (арифметика + допущения)
База (Table 1: `k3-tech-report-extract.md:11,14–19`): 2,78T total / 104,2B active, 93 слоя (92 MoE), hidden 7168, latent 3584, expert hidden 3072,
896 routed (16 active + 2 shared), vocab 160K. Скелет: `net/config.json:2,83,88` — 1 009 632 913 total / 502 399 236 active, hidden 1536, latent 768,
expert 384, 12 routed (top-2 + 2 shared).

| Пропорция | K3 | скелет | откл. |
|---|---|---|---|
| routed/active | 896/16 = **56** | 12/2 = **6** | 9,3× уже |
| total/active | 2,78e12/104,2e9 = **26,7** | 1,0096e9/502,4e6 = **2,01** | 13,3× |
| latent/hidden | 3584/7168 = **0,500** | 768/1536 = **0,500** | **точно** |
| expert_hidden/hidden | 3072/7168 = **0,429** | 384/1536 = **0,250** | 0,58× |
| expert_hidden/latent | 3072/3584 = **0,857** | 384/768 = **0,500** | 0,58× |
| shared, доля веса активного MoE | 132,1M/660,6M = **20%** | 3,54M/7,67M = **46%** | 2,3× |
| embedding / total | 1,147B/2,78T = **0,041%** | 245,76M/1,0096B = **24,3%** | 590× |

Обратная реконструкция K3 (проверка допущений): эксперт = 3 матрицы 3584×3072 = 33,03M; routed-слой 896·33,03M = 29,60B; 92 слоя = **2,723T**;
shared полноширотный 7168·(3·3072) = 66,1M ×2 = 132,1M/слой → **12,16B**; активная часть routed+shared/слой = 16·33,03M+2·66,1M = 660,6M → 60,8B,
значит внимание ≈ 43,4B (41,7% активных, ~472M/слой при 96 головах ×128 — правдоподобно). Итог: 2,723T+12,16B+43,4B+1,147B = **2,780T** против
заявленных 2,78T (residual 0,1%; при untied-голове +1,15B residual меньше). Допущения, не подтверждаемые источником: shared intermediate = 3072
(не раскрыт — это фиксирует сам `net/config.json:110`), латентные ↓/↑ не входят в пер-слойное умножение routed, MTP учтён отдельно.
## 2. Наше total/active ≈ 2,0: величина и документация
- Счётчики `net/config.json:83` (1 009 632 913) и `:88` (502 399 236), бюджет `:84-87` [0,9;1,2]B; определение active — `net/config.json:89`,
  код `net/model.py:1336` (param_count), `:1369` (active_param_count).
- Задокументировано как **следствие пола внимания**, не как решение: `net/config.json:109` — «active_params_per_token (~0.47B) exceeds the
  ~0.25-0.35B orientation… attention alone is ~277M and the frozen design fixes the dense layer-0 MLP (~19M), so the band is unreachable without
  changing attention or the full-width shared path»; `MODEL-L3-SKELETON.md:17` (v1.3, «MoE-экономика 2,1× к dense сохранена»). Про разрыв
  **total/active против базы 26,7 в deviations нет ни строки**; ближайшее — `net/config.json:106` («only the qualitative proportions carry over»).
- Арифметика недостижимости 26,7: всегда-активный пол = внимание 277M + dense 18,9M + 23×(латент ↓/↑ 2,36M + 2 shared 3,54M = 5,90M) = 135,7M ⇒
  ≈ **0,43B**. При бюджете 1,2B максимум total/active ≈ **2,4–2,7** при любом числе routed-экспертов. Причины: 24 слоя вместо 92 (разреженность живёт
  в слоях, их вчетверо меньше) и плотное внимание = 28% бюджета.
- 24% эмбеддинга **завышают** total, в active его нет: с 32K словарём total = 813,9M, active тот же ⇒ total/active = **1,62**. Часть «2,0» — lookup, не ёмкость.
## 3. Что допустимо по ADR-009/AD-5-классу и что нужно для «масштабирование, а не слом»
- Норма базы — `model/AD-5` Rule: «KDA, AttnRes, LatentMoE, SiTU-GLU как база; отклонения — только новым ADR с оценкой стоимости проверки;
  нераскрытые детали помечаются gap». Прочтение владельца — `FIDELITY-TO-K3.md:45` (верность рецепта, пробелы = «наши»), критерий формы — `:19`
  («**Точная** … при меньшем масштабе **сохраняем пропорции, размеры масштабируем**»).
- Прецедент: ADR-009 `:25`,`:44` считает смену 69:24 → 3:1→2:2 отклонением «сразу по двум осям» ⇒ **доля слоёв внимания трактуется как качественная
  пропорция**; ADR-019 `:40`,`:51` запрещает проверять пропорции на скелете («скелет остаётся базе-верным (AD-5)»), альтернативы — только L1 через A/B
  при равном бюджете (`:31`: 30B total / 3B active).
- Фактическая классификация — `MODEL-L3-SKELETON.md:21` («**качественная пропорция базы** (sparse routing + shared); количественные отношения
  (число/размер экспертов) — **наши**»), повтор в `net/kda-formulas.md:193`. Защитимое деление: **качественное** — latent = 0,5·hidden, routed в латенте +
  shared полноширотный, top_k ≪ N, 1 dense из 24, KDA:MLA = 3:1, NoPE, QB, SiTU-GLU; **наше** — N routed, k, expert_hidden, hidden, число слоёв, **vocab**.
- Чтобы рост routed и смена словаря были масштабированием: (а) ADR фиксирует инвариантные отношения и **полосы** подвижных (latent/hidden = 0,5 точно;
  expert_hidden/hidden ∈ [0,35;0,50]; routed/active ∈ [6;56]; shared-доля ∈ [15%;30%]; embedding ≤ 10% на скелете, ≤ 2% на L1); (б) N routed **выводится**
  из `param_budget` замороженным счётчиком (`net/model.py:1336`), а не назначается; (в) претензия на качество закрывается A/B по оси победы
  (шаблон ADR-009 D4 / ADR-019 п.2), иначе — гипотеза; (г) перепиннинг стражей назван поимённо — vocab 160K держат `test_01_param_count.py:30` и `:80-81`
  (embedding > 200M), `test_09_tokenizer.py:46`, `test_24_grad_checkpoint.py:206`, `test_28_dense_standard.py:149`, `MODEL-L3-SKELETON.md:68`,`:76`.
- **Дефект контроля (ADR-011-класс).** Заявленная качественная пропорция latent/hidden = 0,5 не проверяется ничем: в конфиге абсолют
  (`moe_latent_dim: 768`), grep по `net/tests/*.py` не даёт ни одного ассерта на `moe_latent_dim`/`moe_expert_intermediate`; наоборот, «наше» число
  (vocab 160K) держат 4 теста + `test_embedding_is_dominant_and_tied` (`test_01_param_count.py:76-81`). Управление инвертировано. По ADR-011 п.2-3
  (`:39`,`:40`) инвариант обязан иметь behavioural-стража или `[PENDING-EVIDENCE]`; AD-5 прямо отнесён к машинно невыразимым (ADR-011 Alternatives) —
  механизируемая часть одна: скрипт, пересчитывающий отношения из config.json и сверяющий с полосами (`command_succeeds`).
## 4. «У базы 160K» — не аргумент для 160K на скелете
- База: 160 000 × 7168 = **1 146 880 000** = 0,041% от 2,78T (tied; untied 0,082%) — шум. Скелет: 160 000 × 1536 = **245 760 000** = **24,34%** от 1 009 632 913.
- Масштабно-инвариантная форма: чтобы удержать долю базы при hidden 1536 и total 1,01B, нужен vocab = 0,000413·1,0096e9/1536 ≈ **271 токен**. Значит база
  «имеет 160K» не как решение, а как следствие total 2,78T; пропорциональный аргумент — единственный, выживающий при масштабировании (`FIDELITY:19`), —
  направлен **против** 160K на скелете.
- Цена в ёмкости: 245,76M ≈ **всем routed-экспертам скелета** (23 × 12 × 0,885M = 244,19M; отношение 0,99). 32K словарь освобождает 196,5M = **+222 эксперта**
  при той же цене претрейна (доля 5,0% против 24,3%); 50K → 7,6%, 64K → 10,0%, 100K → 15,2%.
- Где вопрос исчезает: на L1-классе ADR-019 (30B/3B, `:31`) при hidden 3072–4096 160K = 0,49–0,66B = **1,6–2,2%**. Т.е. 160K — дефект *масштаба скелета*,
  а не решение о словаре; ADR обязан развести «размер словаря (свойство данных)» и «долю эмбеддинга (свойство бюджета)».
- Смежное: 160000×1536 — крупнейшая матрица модели; ADR-048 `:39-40` (с поправкой `:81-83` по jaxpr) выводит её из Muon не из-за мнимых 51 ГиБ, а потому
  что Muon для эмбеддингов/tied-головы непригоден — оптимизационная цена 160K уже задокументирована. `net/config.json:117` признаёт лишь «padded with
  reserved tokens»; доля 24% и её следствия не названы нигде.
## 5. Черновик deviations для будущего ADR (4 пункта)
1. **Vocabulary is a data decision, not a base proportion.** «The base's 160K x 7168 embedding is 1.147B = 0.041% of 2.78T; at hidden 1536 the same 160K is 245.8M = 24.3% of 1.01B and equals the whole routed-expert pool (23 x 12 x 0.885M = 244.2M). FIDELITY section 1 requires proportions, not sizes, to survive scaling, so keeping the number 160K breaks the proportion. Vocab is set by corpus coverage and a declared embedding-share ceiling (<=10% on the skeleton) and measured in chars/token per ADR-042, never by fidelity to the base's number.»
2. **total/active = 2.0 vs the base's 26.7 is structural, not a choice.** «The always-active floor (attention ~277M + dense layer-0 18.9M + latent projections and shared experts in 23 MoE layers ~136M) is ~0.43B, so total/active cannot exceed ~2.4-2.7 inside 0.9-1.2B at 24 layers. Base sparsity is carried by routed/active = 6 vs 56 and by latent/hidden = 0.5 (exact), not by total/active; the capacity ratio excluding the tied lookup is 1.62.»
3. **expert_hidden/hidden = 0.25 vs 0.43 (expert/latent 0.50 vs 0.86) is our number**: it keeps the MoE-layer total/active economy at 2.15 inside the budget. Which of the two ratios is load-bearing for quality is unknown and unmeasured.
4. **Shared experts: Ns = 2 preserved, weight share not.** «The base's shared experts are full-width *and* 3072-wide (20% of the active MoE path); ours are full-width but 384-wide (46%). The skeleton's 'sparse' layer is therefore a wide shared MLP with a light top-2, which can weaken exactly what the layer exists to prove (LatentMoE).»
## 6. Нельзя утверждать без замера
- 24% эмбеддинга безвредны (или вредны) для качества — есть только доля параметров, ни одной метрики.
- 160K нужен для RU/агентного покрытия — замер есть лишь для другого канона (4,64 vs 2,26 симв/токен, `ADR-042:25-40`); для 160K vs 32K/64K нет. Смена словаря = перепозначение данных и отдельное решение владельца (`ADR-042:53`).
- Разреженность routed/active = 6 эквивалентна 56 — нужен A/B на одном чекпойнте, бюджете, сиде (ADR-009 D4 / spine AD-3).
- 46% shared не меняет поведение MoE и 12 routed не вырождаются — QB-замер (`MODEL-L3-SKELETON.md`, критерий 12) + сравнение с плотным путём.
- 0,25 expert/hidden «правильнее» 0,43 — источник даёт только 0,43.
- Ток/с, MFU, память, «влезает в 128 ГБ» для другого словаря — только на GB10 со строкой «требуется прогон на GB10» (ADR-046 п.2, `:30`); локальный SKIP — не успех. 1M-контекст на скелете запрещён (`MODEL-L3-SKELETON.md` §9.4, spine AD-9).
## Режим
Route `Fast` (`significance_score` = 0). `skill_search`/`skill_load`/`adr_new`/`adr_registry`/`spine_lint`/гейт не выполнялись: поручение — read-only линза, ADR по пропорциям пишет родитель, запись вне `.scratch/moe-vocab/` запрещена. Отчёт — auditor_draft (self-graded).
