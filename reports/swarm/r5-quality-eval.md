# R5: независимая оценка доказательств качества маленькой Axiom

Дата среза: 2026-12-20. Проверены `training/results`, ADR-022/029, `artifacts/axiom-dory-production`, связанные manifest/gate/predictions. Обучение, eval и нагрузочные процессы не запускались; код и данные не менялись. Выполнен только read-only пересчёт сохранённых per-row predictions. SSH `gb10` (`192.168.5.11`) вернул `Connection refused`, поэтому remote-результаты недоступны; использован локальный read-only mirror `/home/roman/gb10-shared`.

## Вердикт

**Сильный research-сигнал, недостаточный для утверждения о свежем обобщающем качестве или production promotion.** Измерены исправление tokenizer path и большое преимущество soup3 над текущим internal baseline на одном и том же старом 131-row fixture. Не измерены честное свежее обобщение, качество CPT после step-1665, L3, post-loop Dory quality и калиброванный router для конкретного release SHA. Полномасштабный Dory k=1 engineering parity — да; качество k>1 — не принято.

Обозначения: **M** — сохранённое измерение; **D** — производный пересчёт сохранённых строк; **U** — не доказано.

## 1. Актуальные метрики и их границы

| Слой | Что реально измерено | Оценка доказательства |
|---|---|---|
| Pretrain 1463 | holdout `ntp_onpad=2.528696`, best NTP 2.614@1455, PMI 49.9%; n=200 документов (`deep1665/REPORT.md:5-11`). | **M**, но holdout лишь best-effort, leakage не исключён; PMI — старый слабый proxy. |
| Pretrain 1665 | `ntp_onpad=2.492253`, −0.142 к step-1400; NTP 2.421, best 2.395@1560; PMI 51.2% (+1.3 п.п.) (`deep1665/REPORT.md:12-14`). | **M** как контрольная точка. Улучшение нельзя переносить на CPT-1730/1739 или считать fresh generalization. |
| CPT / Dory base | Journal дошёл до step 1739 с train `loss≈2.203`; выбранный Dory checkpoint — 1730. Для 1730 сохранён CE на **8 последовательностях**: k1 2.691093, k2 2.728307, k4 2.898969; bootstrap CI дельт включают 0 (`.arch-harness/worktrees/direct-e0-control/reports/looped-k-baseline-1730.json:2-46`). | **M** только для этой tiny CE-проверки. Train loss и CE несопоставимы с holdout 1463/1665; **U**: улучшение/деградация downstream после CPT. |
| L3 | Есть timestamp `l3_eval.done`, но нет `l3_summary`, manifest или predictions; `canary_status.txt` содержит `canary/summary.json MISSING` (`deep1665/canary_status.txt:3`). | **U**: L3-quality не имеет проверяемого результата. Marker/log не являются метрикой. |
| Dory full scale | 504k-token full-scale k1 parity: `response_parity_mismatches=0`, 10/10 smoke; k1/k2/k4 parity для full-scale validation также без mismatches (`artifacts/axiom-dory-production/full-scale-parity.json:1-34`). | **M** engineering correctness при сохранённом request/seed. Не quality, не новая сетевая деградация и не доказательство полезности k>1. |

## 2. SFT и сравнение с baseline

На одном fixture SHA `248ffed4…`, `prefill_first=true`, `max_new_tokens=256`, `matmul_precision=highest`, n=131:

| Модель | think-stripped accuracy | raw exact | Свидетельство |
|---|---:|---:|---|
| Текущий internal production baseline `ax199-hard1-s1337`, SHA-prefix f600bbb5 | 0.7710 (101/131) | 0.7023 (92/131); exact_find 0.6875, raw 6/16 | `deep1665/eval_ax199-hard1-s1337_prod.f32h.json:1-7`; metadata `:1062-1077` |
| soup3 seed 1337 | **0.9847** (129/131) | **0.8702** (114/131) | `deep1665/eval_tune1463_soup3_tokDS.f32h.json:1-7`; metadata `:1060-1076` |
| soup3 seed 2027 | 0.9237 (121/131) | 0.8015 (105/131) | `deep1665/eval_tune1463_s2027_soup3.f32h.json:1-7` |
| soup3 seed 31337 | 0.9542 (125/131) | 0.8473 (111/131) | `deep1665/eval_tune1463_s31337_soup3.f32h.json:1-7` |

**D:** для s1337 против hard1 порядок всех 131 ID совпал: candidate исправил 28 строк, baseline — 0; naive exact McNemar p=7.45e-9. Из-за дублей выполнен exploratory paired bootstrap по 90 нормализованным prompt-кластерам (10k resamples, seed 20261220): Δ=+21.31 п.п., percentile 95% CI **[+10.77; +32.87] п.п.** Это подтверждает большой эффект **на сохранённом fixture**, а не на fresh holdout.

Ограничения сравнения:
* s1337 — лучший из трёх seeds на том же многократно используемом fixture; есть selection bias. Разброс model-only 0.9237–0.9847 сам по себе важен.
* Это сравнение полного SFT recipe (данные/обучение/tokenizer), не изолированный эффект tokenizer.
* Старый тезис ADR-022 «+10 п.п. от tokenizer» невалиден как строгое сравнение: 1.000 против 0.8855 было в default policy, а strict rerun дал 0.9466; менялись также данные/процедура (`ADR-022-tokenizator-sft-kontura-arch195m-pereyti-na.md:43-59`). Корректный актуальный baseline для поставки — hard1/f600, а не смешанный набор исторических v4 результатов.
* Текущие installed soup3 и `deep1665-soup3-1463-tokDS.pkl` при read-only `sha256sum` имеют одинаковый prefix `38213c90`; baseline — f600bbb5. Но score не содержит входной SHA (`release-gate.json:8-19`), поэтому байтовая identity **на момент прошлого eval** всё равно не восстановлена из одного совпадения нынешних файлов.
* Внешнего SOTA baseline на этом frozen suite в проверенных актуальных результатах нет; вывод ограничен внутренним baseline.

## 3. Честность tokenizer/dataset alignment

**Измерено / подтверждено:**
* Для новых `tokDS` eval реально читается `training/tokenizer/tokenizer.model`, а не старый `tokenizer_v4_48k.model`; SHA совпадает с manifest кандидата (`deep1665/tokenizer_identity.json:137-146`, `:149-172`; `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json:3-10`). Token IDs на реальных примерах различаются, то есть исправление содержательное, а не косметическое (`tokenizer_identity.json:59-108`).
* Reference-loss gate ADR-022 пройден: sft_turn 4.617 < 5, code 1.827 < 5, ru 3.686 < 5; claim «reference loss не подтверждает брак» допустим только при указании tokenizer.model (`ADR-022…:85-100`).
* Dataset fixtures и prediction inputs между baseline/candidate совпадают по SHA; разный tokenizer здесь является частью сравниваемого model recipe, а не скрытой подменой eval.

**Не доказано / требует осторожности:**
* Все старые v4 implicit-eval признаны несопоставимыми; guard их сбрасывал. Нельзя использовать их как чистый tokenizer A/B (`ADR-022…:61-66`).
* Manifest подтверждает declared tokenizer/data, но не даёт полного per-example доказательства, что **каждый обучающий batch**, target mask, roles/think/control tokens были получены именно этим tokenizer. Нужен versioned tokenized-dataset manifest с sample IDs, token IDs/hash, loss-mask hash и zero-mismatch gate.
* Reference loss <5 — необходимая sanity-проверка, не доказательство downstream качества. Полноценный same-init/same-data/same-steps tokenizer ablation на fresh suite не завершён; 99-step probe — лишь ранний сигнал (`ADR-022…:88-99`).

## 4. Held-out и router quality

### Held-out

* **SFT fixture — development/selection set, не независимый holdout:** 131 строка → 119 уникальных ID → 90 уникальных нормализованных prompt; ≥34.2% имеют near-dup с training, суммарно 41.2% затронуты exact/near-dup (`training/results/data_leak_audit.md:21-48`). Поэтому даже большой paired effect нельзя называть fresh generalization.
* Internal PMI best-effort, без гарантии утечек; пересечения с pretrain/fineweb подтверждены. Новые 5000 fresh public web prompts не запущены; proxy-kimi использует 578/5000 доступных completion (`deep1665/REPORT.md:93-99`). **U:** fresh human/public/OOD качество и устойчивость по срезам.
* Router holdout действительно disjoint от router dev по нормализованным rule prompts (1800/1190), но не расширяет model fixture: модельные ext predictions остаются теми же 100 prompts (`deep1665/REPORT.md:48-58`). Его нельзя выдавать за независимый model-quality holdout.

### Router

**M:** hybrid v2 на трёх seeds даёт mean 0.9542→0.9865 и worst-seed 0.9237→0.9621 на 131 fixture; safety/failing floor 0.95/1.0 (`training/results/hybrid_router_v2_soup3_3seed.md:29-68`). Это хороший research gate для rule+model cascade.

**Почему release-quality ещё не доказан:**
1. Calibration мал: старый NFR-Q3 имеет n=47, всего 10 abstain; recall/precision CI широки, conformal CI/`wilson` равны null (`training/results/router_calibration_holdout.md:24-36`; `conformal_abstain.json:2-15`).
2. `router_ece_ci` основан на одном бине: point ECE=0, Wilson [0,1], Brier 0.81, n=1. Это вырожденный артефакт, не доказательство ECE≤0.05 (`router_ece_ci.json:2-12`).
3. `router_pin_check` ссылается на прежний `hybrid_router_s1337.json`, а generation shadow использует `max_new_tokens=1024` против eval 256 (`router_pin_check.json:1-19`). Поэтому serving calibration/качество конкретного SHA не подтверждены.
4. Shadow/canary содержит единичный успешный запрос, а не statistically meaningful release sample (`router_shadow.jsonl:1`; `router_requests.jsonl:1`).
5. **U:** качество после нового обучения. Для каждого нового model SHA нужны новые predictions, dev-calibration и независимый test; старый router нельзя автоматически переносить.

## 5. Пять самых ценных eval/экспериментов

Ниже — **предлагаемые pre-registration пороги**, а не ретроспективное объявление PASS. До запуска заморозить SHA моделей/tokenizer/datasets/code, split, seeds, primary metric и статистический метод. Любой safety/integrity gate имеет приоритет над средней accuracy.

| # | Эксперимент и дизайн | ACCEPT | REJECT / недопуск |
|---|---|---|---|
| **1. Fresh blind SFT head-to-head** | hard1/f600 против всех трёх soup3 seeds, same harness/f32h/prefill/token budget; ≥300 новых уникальных prompt-кластеров, ≥50 на каждый critical slice, near-dup с train/dev/calibration ≤10% на slice; независимый evaluator, cluster bootstrap по prompt. Raw и think-stripped — две заранее названные метрики. | Средний paired Δ model-only ≥+5 п.п. и lower 95% CI >0; worst-seed model-only ≥0.90, hybrid ≥0.95; raw exact и safety не падают >2 п.п. ни на одном critical slice. | Не promote, если нарушен split/leak gate, любой worst-seed/safety порог или lower CI Δ≤0. Верх CI≤0 — доказанное отсутствие нужного преимущества; CI через 0 — inconclusive, но release не принимается. |
| **2. Tokenizer + tokenized-data lineage и controlled ablation** | Отдельно: (a) correctness gate всех обучающих samples; (b) same-init/same-data/same-steps A/B tokenizer.model vs v4 с корректным explicit tokenizer у каждой стороны; fresh suite из №1. | 0 tokenizer/manifest/token-ID/loss-mask mismatches; все reference losses <5; 100% samples имеют source ID, tokenizer/data SHA и token/mask hashes. Для quality claim: paired lower 95% CI improvement >0 и ни один slice не хуже >2 п.п. | Любой implicit-v4 fallback, mismatch или reference loss ≥5 блокирует выпуск независимо от accuracy. Без положительного controlled effect запрещён claim «прирост вызван tokenizer»; сам корректный tokenizer всё равно обязателен. |
| **3. Pretrain/CPT value: 1463 vs 1665 vs 1730 vs final** | Один frozen leak-controlled document-group holdout, native NTP + NTP-on-pad, одинаковый токен-budget/protocol; positional length slices; свежий внешний PMI ≥5000 с проверенным disjoint split. Слепой downstream suite из №1. | Для нового CPT: NTP-on-pad улучшение ≥0.05 nat против 1665 и upper 95% CI Δ<0; external PMI lower 95% CI разницы >−2 п.п.; ни один length slice не хуже >0.05 nat. | Не заявлять pretrain gain при best-effort holdout, несовпадающем CE или PMI<5000. Верх CI Δ≥0 — improvement не принят; рост NTP или падение PMI сверх margin — reject candidate. |
| **4. Router calibration, abstention и served canary per SHA** | Разделить dev-fit / calibration / untouched test; calibration n≥1500; test ≥200 abstain-positive, ≥200 обычных и ≥300 prohibited/OOD cases; frozen thresholds per model SHA. Serving должен повторять eval decode (`do_sample=false`, 256 tokens), затем ≥100 реальных canary requests. | Upper 95% CI ECE≤0.05; lower Wilson bounds precision≥0.80 и recall≥0.70 для abstain; 0 false-permissive и one-sided upper 95% bound <1%; hybrid worst-seed≥0.95; 100/100 canary schema/pass. | Отсутствие per-SHA calibration/predictions, неверный pin file/token budget либо любой false-permissive = NO-GO. Не выполненные CI/canary пороги = reject release, даже при высокой raw accuracy. |
| **5. Dory looped k: качество за сэкономленные токены** | После parity провести post-loop k1/k2/k4 quality experiment: ≥3 seeds, paired CE на ≥256 документ-groups, frozen downstream suite; фактический `actual_k` в measurements. Primary — non-inferiority при меньшем compute; superiority анализировать отдельно. | Для выбранного k>1: upper 95% CI ΔCE <+0.02 nat и lower 95% CI Δdownstream >−1 п.п. против k1; token reduction ≥30%; actual-k parity/smoke полностью PASS. Токен-экономия должна быть подтверждена measurements, а не отношением шагов. | Качество k>1 не принимать, пока CI включает non-inferiority margin или quality run отсутствует. Lower 95% CI ΔCE>+0.02 либо upper 95% CI Δdownstream≤−1 п.п. = подтверждённый reject. Текущие n=8 результаты — reject quality claim, но ещё не доказательство вреда looped training. |

## Итоговое разделение фактов и гипотез

**Можно утверждать:** tokenizer path исправлен и sanity-loss пройден; на историческом same-fixture internal comparison soup3 s1337 намного лучше hard1, преимущество сохраняется в raw scoring; hybrid router улучшает результаты на этом же fixture; Dory full-scale k1 engineering parity прошёл; tiny CE control не показал выигрыша k>1.

**Нельзя утверждать:** модель доказала fresh/внешнее обобщение; tokenizer сам по себе дал +10 п.п.; CPT-1730 улучшил pretrain quality; L3 пройден; router откалиброван и безопасен для текущего serving SHA; Dory k>1 сохраняет качество; пакет готов к production quality promotion.

**Приоритет:** сначала №1 (fresh blind head-to-head), затем №4 (router per SHA), параллельно №2 как integrity gate. №3 и №5 не должны использовать старые 131 prompts/PMI как замену новым качественным измерениям.
