# Исследование: что можно улучшить (2026-12-18)

Основание: глубокий тест чекпойнта `pretrain-199m-domain-48k-j2/step-00001665` (`training/results/deep1665/REPORT.md`), план `OWN-MODEL-PLAN-20261214.md`, результаты TUNE-6 (`training/results/ax199_abstain_s1337-t6.md`), leak-проверка этого исследования. Всё — по фактам из файлов, каждый рычаг — с ценой и способом проверки.

## 1. Где мы сейчас

| Что | Значение | Источник |
|---|---|---|
| M1-срез (carve-out, 131 non-DNS) | модель TUNE-6 (**ckpt 1463** + prefill): **119/131 = 0,908**; правила 83/131 = 0,634; Δ +27,5 п.п. [16,8; 37,4]; вред 10 / выгода 46 | `ax199_abstain_s1337-t6.md`, `runs/ax199-abstain-s1337-t6.json#/ckpt` |
| Финальный рецепт на 1658/1665 | **не запускался**: вся TUNE-серия t1–t6 — на ckpt 1400/1463; 1658/1665 с рецептом TUNE-6 не мерили | `runs/ax199-abstain-s1337-t{1..6}.json#/ckpt`; ADR-019/020 (план 3 сида на 1658) |
| Слайсы «модель хуже правил» | paraphrase_v1 21/26 vs 26/26 (−19 п.п.), r4 15/16 vs 16/16, r2_v1_other 4/5 vs 5/5 | там же |
| 12 ошибок TUNE-6 | 7× `raw=null` (fitness_check 4, spine_lint 2, mode_status 1); 4× подмена инструмента (abstain→mode_status, adr_registry→spine_lint, traj→spine_lint ×2); 1× r4-цитата | `runs/ax199-abstain-s1337-t6-prefill-thinkeval.json` |
| Порог M1 (план) | F ≥ 0,85; **ноль** ошибок «Critical→Fast»; D ≥ 0,75 | `OWN-MODEL-PLAN-20261214.md`, §1 |
| Претрейн | 436,5 млн токенов (0,67 эпохи датасета 654 млн); loss 2,89; holdout 2,49; PMI-v3 = 0,24 при шансе 0,25 (знания — шум); MoE/контекст — норма | `deep1665/REPORT.md` |
| Токенизатор | SFT-контур был на v4-json → старт шага-1 лосс 8,2 (TUNE-6) / 10,7 (ctrl); на `tokenizer.model` — 2,73 (1665), 99-шаговая проба 0,41 против 0,24 | `tokenizer_identity.json`, ADR-022 |
| Данные | J-поток в претрейне с PII: потреблено ~52 из 78 млн токенов; пересборка из masked-источника — контрольная дата 2026-12-21 | `PII-WARNING-tokens-J.md`, `inventory.json` |
| Утечка eval | **DNS-слайс carve-out (15 из 15) — 72 % 12-грамм в J**; r2 0 %, r4 5,5 %, r9 1,4 %, traj 3,4 % (только шаблонный каталог инструментов); `sft_train_clean` vs J — 2,3 % | `leak_carveout_detail.json`, `leak_report.json` |
| Нет запоминания carve-out | loss базы 1665: carve-out 3,16 (медиана 3,30) vs J 2,83, S 3,00, D 2,22 — утечка n-грамм не даёт «заученности» | `leak_loss.log` |
| Процесс | 7 холостых шагов (lr=0 после 1658 из-за сброса расписания на resume); decay 83 шага = 5 % прогона (21,8 млн токенов); eval-loss в `metrics.jsonl` не пишется; журнал готового прогона перезаписывает `run_after_1658.sh`; оценка — одна seed, n=131 (SE ±2,5 п.п.) | `dynamics.json`, `metrics.jsonl` |

> **Уточнение по свежему состоянию (ADR-021 принят 2026-12-17, hybrid включён; проверено `router_gate_3seed.json` → passed=1):**
> прод-роутер (правила + модель, политика v2: `prohibited` → отказ, `explicit`/r4/r9 → правила, `inferred`/`no_match` → модель):
> overall 131 = **0,9771** [0,9542; 0,9924] (rules 0,6336, model 0,8193); вред **0,667** (≤2); abstain (35) 0,9238; abstain_ext (17) **0,8431**; 14/14 срезов v2 ≥ max(rules, model) в CI95;
> 3 сида от ckpt1658≡1665: две руки `hard1` (hard replay 822 строки, 2 эп, lr 5e-5), одна `extfix4` (base+ext 5070 строк, 1 эп, lr 1e-4);
> калибровка: noul ECE **0,0522**, confidence ECE **0,0510** при цели NFR-Q2 ≤ 0,05 (не достигнута); латентность: модель p50 640 мс / p95 716 мс (≤3000), правила p95 5,6 мс (≤50).
> Все три прод-артефакта обучены ДО ADR-022 — т.е. на v4-json токенизаторе. DNS-слайс в гейт не входит (гейт: carve-out 131 non-dns + abstain-ext 17), утечка DNS касается только справочного слайса в старых отчётах.

## 2. Рычаги улучшения

| # | Рычаг | Факт → ожидаемый эффект | Цена | Как проверить (порог) |
|---|---|---|---|---|
| L1 | **Токенизатор SFT-контура** (сделано: ADR-022) | старт SFT 8,2 → 2,7; 99-шаговая проба 0,24 → 0,41 (+17 п.п.) | сделано; **P0 запущен 2026-12-18**: TUNE-6-рецепт с `tokenizer.model` на 1665 (рука A) и 1463 (рука B), `results/deep1665/tune_tok_chain.sh` | перезапуск рецепта TUNE-6 с `tokenizer.model`: acc ≥ 0,908, вред ≤ 10; ~60 мин/рука PC |
| L2 | **Вред и abstain** | в проде вред 0,667 (≤2) — закрыт; узкое место теперь **abstain_ext 0,8431** (17: missing_data/out_of_catalog/contradictory) и abstain 0,9238 (35) при пороге 0,80; в старых TUNE-6 — 7 из 12 ошибок не распарсенный вывод | (a) порог θ_noul по logprob (D5 readout) — калибровка уже есть (ECE 0,05), тюнинг порога на dev; (b) больше abstain_ext-данных (уже 972 строки v2); (c) гибридный роутер по слайсам — сделано политикой v2 (14/14 срезов) | abstain_ext ≥ 0,90 без падения overall 0,9771; вред ≤ 0,5 |
| L13 | **Калибровка** | noul ECE 0,0522, confidence ECE 0,0510 при цели ≤ 0,05 (NFR-Q2) — недобор 0,001–0,002 | temperature scaling / перекалибровка θ на dev-срезе (n=39, `router_calibration.json`) — 0 обучения | ECE ≤ 0,05 на том же dev и на holdout-срезе; 0,5 дня |
| L14 | **Прод-сиды на правильном токенизаторе** | все 3 прод-артефакта обучены на v4-json (старт 8–10,7); с tokenizer.model старт 2,7–3,5 — при равном бюджете 99-шаговая проба дала 0,41 против 0,24 | перезапуск 3-сидового рецепта (hard1/extfix4) с tokenizer.model и прогон `router_gate_3seed.py` | гейт passed=1 и overall ≥ 0,9771, вред ≤ 0,667; иначе откат на текущие артефакты (флаг `router.mode`) |
| L3 | **Расширить оценку** | n=131 → SE ±2,5 п.п.; решения о «лучше/хуже» на грани шума; одна seed | полдня: +150–200 задач (по 50 на слайс) и 2–3 seed | SE ≤ ±1,5 п.п.; стабильность вердикта по слайсам между seed |
| L4 | **DNS-слайс carve-out** | 72 % 12-грамм DNS-документов в J → DNS-оценка невалидна (вывод «dns 0,333/0,533» читать нельзя) | 1 ч: исключить DNS из отчёта или пересобрать из сессий вне J (`j-r5-session-exclusions.json`) + `check_eval_leak.py` в гейт | leak-report: 0 док. с > 20 % n-грамм в претрейне |
| L5 | **Докончить эпоху + нормальный decay** | 0,67 эпохи; decay 5 % (обычно 10–20 %); наблюдаемая скорость −0,15 nats / 140 млн токенов → +218 млн токенов и decay 10 % дают ≈ −0,2…−0,3 nats; 99-шаговая проба даёт ≈ +0,05…0,1 acc на 0,5 nat | 24–48 ч Spark (218 млн токенов) | holdout (60 окон, `holdout.json`) ≤ 2,30; SFT при равном бюджете: acc ≥ TUNE-6 |
| L6 | **Микс данных** | J 12 % (план 5–8 %), R 24 % (наибольший лосс 4,0, к роутингу относится косвенно), S 33 %, D 25 %, K 20 % | смена миксинга — 0 кода, только конфиг | тот же SFT-бюджет: acc по слайсам paraphrase/distractor/abstain; holdout по потокам |
| L7 | **PII в J** | 52 млн токенов J с PII уже в претрейне; пересборка J из masked-источника запланирована (контроль 2026-12-21) | 1–2 дня: пересборка датасета + версия + PII-гейт до претрейна | PII-скан = 0 на новом датасете; новая версия в `inventory.json` |
| L8 | **Механика претрейна** | (a) resume сбрасывает расписание (7 шагов lr=0); (b) нет eval-loss в `metrics.jsonl` → holdout считали руками; (c) журнал перезаписывается циклом; (d) микробатч 32→16→8→32 за 18 шагов | (a) 2 строки: total_steps из конфига/состояния, а не из CLI; (b) 20 строк: eval-loss каждые 50 шагов на 60 замороженных окнах (~5 с); (c) append-only журнал + `status: stopped`; (d) фиксировать кэш | тест: resume на шаге X → lr(X) = lr кривой; в `metrics.jsonl` есть `eval_loss`; `journal.json` не меняет историю после STOP |
| L9 | **Архитектура** | 2 MLA-слоя из 8; `router_b` = 0 во всех чекпойнтах (QB-bias не действует или не сохраняется); MTP-голова не используется; MoE и контекст здоровы | требует A/B на 40M-модели (есть контур) | тот же holdout + PMI-v3 на 40M: эффект ≥ шума (SE) |
| L10 | **SFT-данные** | 197 clean + augs (3872 строки в TUNE-6); план — 8–15 млн токенов; ошибки — конфузные пары инструментов (fitness_check/spine_lint/adr_registry/mode_status) и r4-структура | 1–3 дня: пары-контрасты + r4-разметка; затем DPO/предпочтения на abstain | carve-out: вред ≤ 2, r4 ≥ 15/16, paraphrase_v1 ≥ 26/26 |
| L11 | **Метрики отчёта** | в отчёте TUNE-6 нет «0 Critical→Fast» явно, нет хеша набора, нет парных CI между рецептами | 0,5 дня | отчёт всегда содержит 3 порога M1, хеш carve-out, McNemar к базе |
| L12 | **Spark-операционка** | малый SFT ≥ 8 с/шаг; XLA преаллокация 91 ГБ/процесс → earlyoom; tmux из ssh умирает; нет optax | записано в память; для 1B-прогона — `systemd-run`, fraction ≤ 0,35 | повторный запуск: без earlyoom-убийств, шаг ≤ 1,1 с |

## 3. Порядок работ

**P0 — часы, без обучения:**
1. L14/L1 — перезапуск TUNE-6-рецепта с правильным токенизатором: **запущено 2026-12-18** — 1665 и 1463, логи `results/deep1665/tune_*_tokDS.log`, eval `eval_tune*.json` (≈2 ч на две руки). Следующий шаг — 3 прод-сида (hard1/extfix4) на tokenizer.model + гейт D7.
2. L13 — перекалибровка ECE (0,052 → ≤0,05), 0,5 дня.
3. L2a — порог θ_noul по logprob как гейт abstain (офлайн, без переобучения).
4. L4 — DNS-слайс не входит в гейт; пометить в старых отчётах и добавить `check_eval_leak.py` в гейт eval.
5. L8a-b — расписание на resume + eval-loss в `metrics.jsonl`.

**P1 — неделя:**
6. L3 — расширить carve-out + 3 seed.
7. L5 + L6 — докончить эпоху с decay 10 % и скорректированным миксом; SFT при равном бюджете.
8. L7 — J masked → новая версия датасета.
9. L2b/L10 — данные на конфузные пары и abstain; вторая итерация TUNE.
10. L8c-d, L11.

**P2 — месяц, решением владельца:**
11. 1 млрд токенов претрейна (план: 168 ч Spark).
12. L9 — A/B архитектуры на 40M.
13. Дальше 1B — модель/данные под M2/M3 (извлечение, суждения), не под M1.

## 4. Решения владельца

1. **1B токенов**: делать ли следующий этап претрейна (168 ч Spark) и когда — сейчас это единственный путь к внешним знаниям выше шанса.
2. **PII**: сроки пересборки J и судьба уже потраченных 52 млн токенов J (переобучить без J или оставить).
3. **Целевая метрика M1**: `acc` (уже 0,908) или `вред = 0` (сейчас 10) — от этого зависит, куда идут P0-усилия (L2 против L5).
4. **ADR-022**: подписать «SFT-контур на tokenizer.model» или выбрать перепретрейн на v4-json.
5. **Цикл `run_after_1658.sh`**: удалить/переименовать (сейчас перезаписывает журнал завершённого прогона).

## 5. Что измерено в этом исследовании (артефакты)

- `training/results/deep1665/leak_report.json` (Spark, `check_eval_leak.py`: carve-out vs 5 потоков) и `leak_carveout_detail.json` (по-документные 12-граммы, разбивка по слайсам).
- `training/results/deep1665/leak_loss.{py,log}` — loss базы на carve-out против J/S/D.
- `training/results/deep1665/leak_carveout_detail.py` — скрипт точной проверки утечки.
- Разбор 12 ошибок TUNE-6 — из `runs/ax199-abstain-s1337-t6-prefill-thinkeval.json` (в тексте выше).
- Траектория loss / lr / decay — из `metrics.jsonl` (числа в §1).

## 6. Сделано 2026-12-18 (ход 2): гигиена оценки вне обучения

Все меры CPU-only, пока GPU занят P0-экспериментом (L1/L14 — перезапуск TUNE-6 на `tokenizer.model`,
`tune_1665_tokDS.log` идёт). Решение — `docs/adr/ADR-023` (Proposed).

| Рычаг | Что сделано | Артефакт / подтверждение |
|---|---|---|
| L11 (частично) | `mcnemar_exact` в `score_items`: в каждом срезе поле `significance` — двусторонний точный McNemar (парный) для hybrid↔rules, model↔rules, hybrid↔model; определён для бинарных исходов одного сида, иначе `available: false` + причина | `training/hybrid_router_score.py`; на hard1-s1337 v2: r2_call hybrid↔rules b=0,c=47 → p=1.4e-14; model↔rules b=14,c=47 → p=2.7e-5; hybrid↔model b=0,c=14 → p=1.2e-4 |
| L11 | `inputs_sha256` в JSON скоринга: правила, файлы предсказаний (и ext), `training/data/sft_carveout.jsonl`, `evals/archspine-sim/v1.1/tasks/train.jsonl` | там же; тесты `training/test_hybrid_router_score.py` 14/14 |
| L4 | `training/check_eval_leak.py` (k=12 токен-грамм, потоки J,S,D,K,R, порог 0.20, `--exclude-roles decide_next_step`) + вердикт в `router_gate_3seed.py` как `checks["leak_hygiene"]`; отсутствие файла = FAIL | `training/results/eval_leak_gate.json`: PASS, 0 задетых из 131 вне DNS (DNS 15/15, hit_frac 0.72 — вне гейта D7); `router_gate_3seed.json` regenerated, passed=1, `leak_hygiene.value=0` |
| L13 | `training/router_temperature_scale.py`: `p_T = sigmoid(logit(p)/T)`, T по NLL только на dev, holdout — контроль; для noul и confidence | `training/results/router_temperature.json`: T_noul=3.61, T_conf=3.68 (модель переуверена ~3,6×); holdout confidence: NLL 1.3456→0.2855, ECE 0.1144→0.0625; holdout noul: NLL 0.2691→0.2095, ECE 0.1042→0.1006; dev noul ECE 0.1046→0.1086 (T выбран по NLL, n=39 — шум) |
| — | ADR-023 (+ допущения AS-1…AS-3) | `docs/adr/ADR-023-gigiena-ocenki-routera-tochnyy-mcnemar-i-sha256.md` |

**Не достигнуто:** ECE ≤ 0,05 (NFR-Q2) — после температурной калибровки holdout confidence 0.0625
(было 0.1144), до цели не хватает; нужен dev ≥ 200 или пересборка калибровки на расширенном срезе (L3).
**Осталось из P0:** L2a (θ_noul по logprob), L8a-b (расписание на resume + eval-loss в AXIOM), L14-результаты (идут).

## 7. Сделано 2026-12-18 (ход 3): стенд оценки исказил P0-эксперимент — исправлено

Рука A (ckpt 1665 + `tokenizer.model`, полный TUNE-6) дала acc 0,8473 с r4 0/16. Разбор показал, что
**эталон carve-out сам не проходил `verify_r4`**: fixtures симулятора живут в `/tmp/archspine-sim-v1`
и исчезли после перезагрузки, а верификатор молча подставлял `content=""` → `quotes=False` каждой находке.
Решение — `docs/adr/ADR-024`.

| Что | Результат |
|---|---|
| `evals/archspine-sim/v1/restore_fixtures.py` — пересборка только fixtures (без MCP, tasks не тронуты), sha дерева в `fixtures.sha256`, gold-check (эталон каждого r4 проходит `verify_r4`) | 537 файлов за 0,1 с; gold-check OK |
| `sim.verify_r4` — fail-closed: нет каталога fixture → `RuntimeError` с командой (а не молчаливое `quotes=False`) | `tests/test_sim_fixture_fail_closed.py` 3/3 |
| `ax_eval.py` — preflight перед генерацией + `fixtures_sha256` в eval-JSON; `--reverify` пересчитывает ok по сохранённым raw без GPU | `training/test_ax_eval_preflight.py` 2/2 |
| Пересчёт старых eval (`*.reverify.json`) | рука A 0,8473 → **0,8931** (r4 6/16); пробы 99 шагов: 1665+DS 0,4122→0,4351, 1463+DS 0,3206→0,3359, 1665+V4 0,2443→0,3130 — качественный вывод L1/L14 не меняется |
| Рука A в thinking-режиме (`prefill '<think>\n'`) | 0,9160: r2 98/100, r4 7/16, r9 15/15 |
| CPU-проба `training/probe_lint.py` (тот же pkl, тот же промпт r4/train/022/lint) | **верная находка на CPU**, тогда как на GPU — `[]` для всех 10 lint_lean; «аллергии» на AD-901 нет |

**Новая находка — чувствительность к точности матмульта.** На GPU jax по умолчанию считает fp32 через TF32;
у модели на lint-промптах почти ничья между `[]` и `[{`, и она развязывается по-разному на GPU и CPU.
Мера: `ax_eval.py` теперь ставит `jax_default_matmul_precision=highest` (IEEE fp32, откат `AX_EVAL_MATMUL_PRECISION=""`)
и пишет `matmul_precision` в JSON. До этого пром-числа (hard1 0,8855, t6 0,9084) получены на дефолтной точности —
для сопоставления их нужно переснять на `highest`. Это же объясняет «хрупкость» r4 у SFT на правильном токенизаторе:
модель недообучена на lint- находках (signal слабый), решает на грани.

**Не сделано:** рука B (1463 + `tokenizer.model`, fp32 без `AX_SFT_CAST_BF16` — в CPU-venv нет `jax.bfloat16`, исправлено на `jax.numpy.bfloat16`) идёт с 16:18 (~1 ч) + eval на `highest`; после неё — рука A на `highest` (`post_1463_chain.sh`). Пересъём пром-pkl на `highest` не запускался.

### 7.1. Итог P0-эксперимента L1/L14 на честном стенде (fixtures восстановлены, IEEE fp32, 2026-12-18 ~17:45)

| Модель | токенизатор SFT | r2_call | r4 | r9 | **acc carve-out (131)** | abstain-ext (17) |
|---|---|---|---|---|---|---|
| прод hard1-s1337 (3 стадии), переснято на `highest` | v4 (переставленные эмбеддинги) | 85/100 | 16/16 | 15/15 | 0,7710 | 16/17 (default) |
| прод t6 (TUNE-6, 1 стадия), `highest` | v4 | 89/100 | 14/16 | 15/15 | 0,8855 | — |
| рука A: 1665 + TUNE-6, 1 стадия, `highest` | **tokenizer.model** | 98/100 | 16/16 | 15/15 | **0,9847** | 4/17 |
| рука B: 1463 + TUNE-6, 1 стадия, `highest` | **tokenizer.model** | 100/100 | 16/16 | 15/15 | **1,0000** | 6/17 |

Выводы: (1) ADR-022 подтверждён — правильный токенизатор даёт +10…+21 п.п. к carve-out уже на первой стадии
(главный выигрыш — r2_call: 98–100 против 85–89); (2) IEEE fp32 обязателен: та же рука A на дефолтной точности GPU
давала r4 6/16, рука B на дефолте — 12/16 (ADR-025, гипотеза TF32 подтверждена); (3) abstain-ext остаётся слабым
местом первой стадии (у TUNE-6 прод-сидов было 0,0–0,18) — лечится стадиями 2–3 (extfix4 → hard1: у прода 16/17);
конвейер стадий 2–3 запущен на руке B (`stage23_1463_chain.sh`), результат — `eval_tune1463_{extfix,hard1}_tokDS.f32h.json`.
Рука B выбрана базой: 131/131 против 129/131.

### 7.2. Стадии 2–3 прод-конвейера на руке B (18:18): abstain-ext лечится, r2_call забывается

| Стадия (рука B, 1463 + `tokenizer.model`) | r2_call | r4 | r9 | acc carve-out | abstain-ext |
|---|---|---|---|---|---|
| 1: TUNE-6 | 100/100 | 16/16 | 15/15 | 1,0000 | 6/17 |
| 2: extfix4-стиль (1 эп., lr 1e-4, только abstain/r4/ext-данные, без реплея базы) | **76/100** | 16/16 | 15/15 | 0,8168 | 16/17 |
| 3: hard1-стиль (2 эп., lr 5e-5, abstain_hard_replay) | **71/100** | 16/16 | 15/15 | 0,7786 | **17/17** |

На старом токенизаторе прод терял на этих стадиях 89 → 85 → 85 по r2; на правильном — 100 → 76 → 71: навык r2_call
у модели с сохранённым претрейн-приором хрупче к abstain-тяжёлым стадиям без реплея (забывание). Мера (best practice —
rehearsal): те же стадии с `--base-data sft_train_clean.jsonl` (реплей базы) — `stage23r_1463_chain.sh`, запущен 18:19.

### 7.3. Реплей + soup (19:05): кандидат лучше прода по всем срезам

| Стадия (рука B: 1463 + `tokenizer.model`, IEEE fp32) | r2_call | r4 | acc carve-out | abstain-ext |
|---|---|---|---|---|
| 2 extfixR — с реплеем `sft_train_clean` | 96/100 | 12/16 | 0,9389 | 16/17 |
| 3 hard1R — с реплеем | 90/100 | 16/16 | 0,9237 | 17/17 |
| **soup(1, 2R, 3R)** равными весами | **98/100** | **16/16** | **0,9847** | **17/17** |
| прод hard1-s1337 (переснято на `highest`) | 85/100 | 16/16 | 0,7710 | 16/17 |

Гибрид v2 на кандидате (`results/hybrid_router_v2_ax199-soup3-1463-tokDS.json`): carve-out hybrid 0,9924, вред 0,
abstain-ext 1,0, abstain 1,0, каждый срез ≥ max(rules, model); McNemar hybrid↔rules p=1,4e-14, model↔rules p=2,7e-5.
Артефакт: `runs/ax199-soup3-1463-tokDS.pkl` (+manifest с sha весов/токенизатора/данных). Решение — `ADR-026`.
3-сидовая проверка (2027, 31337) идёт: `results/deep1665/seeds_driver.sh` → `pipeline_seed.sh <seed>` (~2 ч/сид),
результаты — `eval_tune1463_s<seed>_stage1.f32h.json`, `eval_tune1463_s<seed>_soup3.f32h.json`, `eval_ext_tune1463_s<seed>_soup3.f32h.json`.

## 8. Библиотека Ариадны (plugins) → что применили (2026-12-18, вечер)

Библиотека: `/home/roman/experiments/agents/0710-ariadna/plugins/<plugin>/skills/<skill>/SKILL.md`
(235 плагинов; индекс — `~/ariadna-deep-reading-2026/sources/skills_by_plugin.json`). Отобраны скиллы под нашу задачу
(small LLM SFT/post-train на GB10):

| Скилл | Что взяли | Где применено |
|---|---|---|
| `gb10/gb10-cpt-sft-recipe` | WSD-закон LR (`lr*(N,D)` по Laguna), BF16 обязателен на Blackwell, SFT: заморозка на warmup (только emb+head), атомарные чекпойнты | рецепт для будущих CPT-сегментов на Spark; ADR-026 (soup/реплей) совместим |
| `llm-pretrain/small-llm-posttrain` | смешивать pretrein-данные в SFT (~40 % токенов) и загружать optimizer state pretrein-а против забывания; LR SFT 1e-5…8e-5; DPO chosen = собственный ответ модели (иначе ложные отказы и забывание) | объясняет найденное забывание r2 (100→71) в abstain-стадиях; наш реплей — тот же механизм; следующий эксперимент: подмешивать pretrein-токены + LR 8e-5 |
| `postrain/tokenizer-vocab-health` | Sparse Token Forgetting: аудит покрытия словаря таргетами (<5 = starving), дрейф lm_head | аудит: таргеты стадии 1 трогают 722 токена из 48 000 (1,5 %), abstain-only стадия 3 — 112 токенов (0,23 %), с реплеем — 430; **дрейф embedding (tied head) ничтожен** (mean cos 0,9956…0,9959, худшие 0,92) → механизм «drift head» у нас НЕ подтверждён, забывание — в слоях; лечится реплеем |
| `gb10-mfu-campaign/gb10-jax-numerics-parity` | чек-лист паритета CPU→GPU→детерминизм | совпадает с ADR-025 (IEEE fp32 eval); взято как обоснование «детерминизм на разных устройствах» |
| `spark-vs-spot/spark-vs-spot-router` | правила маршрутизации (Spark: один прогон ≤ 1 дня, серия ≤ 7 дней; калибровка throughput до решения) | GB10 использован для margin-диагностики (16 r4-промптов × 4 модели) и калибровки SFT bs 2 vs 8 |
| `gb10/gb10-parallel-gpu-oom` | `XLA_PYTHON_CLIENT_MEM_FRACTION ≤ 0,35` на процесс, сумма ≤ 0,85, earlyoom | оба задания на Spark запущены с 0,35 |

Инструменты по мотивам скиллов: `training/vocab_coverage_audit.py` (обёртка над `audit_token_coverage.py`),
`training/embed_drift.py` (tied-head дрейф), `training/probe_lint.py --all-r4 --margin` (хрупкость lint по слайсу).
Результаты: `results/deep1665/vocab_coverage.json`, `embed_drift.json`, `probe_lint_r4_*.json` (GB10).

### 8.1. GB10 (DGX Spark): margin-диагностика lint по стадиям и калибровка SFT

Margin = зазор logprob(top1−top2) после `\n` prefill (решение «находка `[`» vs «пусто `[]`»), 16 r4-промптов carve-out,
`probe_lint.py --all-r4 --margin --pad-to 256` (правый паддинг обязателен: без него XLA перекомпилирует forward
на каждую длину промпта — первый запуск на GB10 «завис» на 1 промпте за 15 мин). Прогоны: `systemd-run --user`,
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.35` (скилл gb10-parallel-gpu-oom).

| Модель (линия 1463 + tokenizer.model) | min gap, nats | чтение |
|---|---|---|
| стадия 1 TUNE-6 (tune1463) | 2,14 | конкуренции с `[]` на первом решении нет |
| стадия 2 extfixR | 2,52 | рост |
| стадия 3 hard1R | 2,64 | рост |
| soup(1,2R,3R) | 2,60 (макс 8,0) | держит |

Для сравнения: рука A (линия **1665**, стадия 1) на CPU имела после `\n` зазор всего 0,86 nats (`[` −0,56 против `[]` −1,42)
— хрупкость lint специфична для базы 1665 и объясняет её r4 6/16 на GPU `default` (ADR-025). Логи/JSON:
`results/deep1665/probe_lint_r4_{soup3-1463,tune1463,extfixR,hard1R}.{log,json}` (GB10).

### 8.2. Итоги вечера: сид 2027, калибровка GB10, маршрутизация

| Сид (1463 + tokenizer.model, IEEE fp32) | стадия 1 carve-out | soup3 carve-out | soup3 abstain-ext |
|---|---|---|---|
| 1337 | 1,0000 | 0,9847 (98/16/15) | 17/17 |
| 2027 | 0,9313 (93/14/15) | 0,9237 (92/14/15) | 17/17 |
| 31337 | идёт (стадия 1 с 20:50) | — | — |

Разброс по сидам ~6 п.п. на carve-out; abstain-ext стабилен (17/17 у обоих). После сида 31337 `finalize_seeds.sh`
сам поставит кандидатов, прогонит 3-сидовый скоринг v2 и гейт D7 (`results/hybrid_router_v2_soup3_3seed.json`,
`router_gate_soup3_3seed.json`).

**Калибровка SFT на GB10** (`jev-slm-sync/sft_bench2.sh`, bs 2 и 8, 40 строк = 1 эпоха): оба прогона по 13–15 мин
вышли без строк шагов (компиляция XLA + конкуренция с margin-заданием; вывод в pipe буферизуется до EOF — дефект
скрипта, не модели). Числа по шагам не получены; по предыдущему замеру (2026-12-18, bs 2) GB10 ≥ 8 с/шаг против 0,9 с/шаг
на PC. **Маршрутизация (spark-vs-spot-router):** SFT этого размера — на PC; GB10 — батчевые инференсы (margin 16×4
за ~10 мин с паддингом) и претрейн. Ловушки, найденные на GB10: (1) без правого паддинга промптов XLA перекомпилирует
forward на каждую длину; (2) `--base-data` в ax_sft ожидает имя относительно `data/` (иначе `data/data/...`).

### 8.3. Забывание измерено: SFT удваивает loss на претрейн-распределении (GB10, `stream_loss_sft.py`)

NTP-loss на хвостах потоков претрейна (6 окон × 8192 на поток, J,S,D,K,R), IEEE fp32, GB10:

| Модель (линия 1463) | J | S | D | K | R | **mean** | Δ к базе |
|---|---|---|---|---|---|---|---|
| base ckpt1463 | 2,80 | 3,29 | 2,20 | 2,79 | 1,88 | **2,586** | — |
| стадия 1 TUNE-6 (tune1463) | 5,72 | 6,08 | 4,46 | 5,02 | 5,16 | **5,289** | +2,70 |
| стадия 2 extfixR (реплей) | 5,91 | 6,20 | 4,72 | 5,07 | 5,33 | **5,446** | +2,86 |
| стадия 3 hard1R (реплей) | 6,00 | 6,27 | 4,77 | 5,12 | 5,54 | **5,539** | +2,95 |
| soup(1,2R,3R) | 5,86 | 6,10 | 4,67 | 4,96 | 5,31 | **5,381** | +2,80 |

Реплей базы и soup удерживают r2 на carve-out, но почти не сохраняют общий LM-навык (−0,05…−0,16 nats): SFT-таргеты
трогают 1,5 % словаря, и распределение модели схлопывается в формат роутера. Это количественное обоснование рецепта
`small-llm-posttrain` (смешивать pretrein-токены в SFT). Реализовано: `ax_sft.py --pretrain-frac F` — доля примеров
батча заменяется окнами из **голов** потоков (хвосты свободны под holdout-метрику; loss на всех токенах окна,
искусственные EOS/pad не обучаются; в manifest пишется `pretrain_frac`/`pretrain_examples_used`).
Эксперимент A/B (сид 1337, тот же ckpt/эпохи/lr, F=0,4 против tune1463) поставлен в очередь после сидов:
`results/deep1665/mix40_chain.sh` → carve-out + abstain-ext на PC, stream loss на GB10
(`eval_tune1463_mix40.f32h.json`, `eval_ext_tune1463_mix40.f32h.json`, `stream_loss_mix40.json`).
Успех: carve-out ≥ 0,90 и abstain-ext ≥ 6/17 при stream loss ≤ 3,5 (иначе рецепт не помогает и снимается с повестки).

### 8.4. CPT-нога на GB10 — подготовлена, заблокирована гейтом host-health (ADR-027)

Замер темпа претрейна по `metrics.jsonl` j2: медиана **1232 токена/с** (213 с/шаг) → 830 шагов (436→654M, докончить
эпоху) ≈ **49 ч**, худший случай ~104 ч (троттлинг). Решение: новый run-dir `pretrain-199m-domain-48k-cpt` с копией
чекпойнта 1665 и курсора, косинус от абсолютного шага с peak 1.2e-3 (вход ≈ 3,0e-4 = 25 % peak, 3 % исходного), тот же
микс D/R/K/S/J, decay-шард Q в последних 5 %, смета 120 ч (approved: владелец, «го» 2026-12-18). Смоук отказал:
`host-xid: xid_count=12` — это 12 строк `NVRM Out of memory` от утреннего инцидента earlyoom (не аппаратный Xid);
гейт без обхода, журнал до перезагрузки. Ждёт перезагрузки GB10 владельцем (после ~00:30, когда PC-цепочки
отпустят `~/gb10-shared`). Скрипты и порядок запуска — в ADR-027.

## 9. Второй проход по библиотеке Ариадны (21:30): что ещё применили

Прошлый проход отобрал 6 скиллов по именам; второй — по содержимому (235 плагинов, поиск по health|xid|oom|warm|pack|throughput|lr|replay|…):

| Скилл | Что дали | Что сделано |
|---|---|---|
| `cuda-kernels/gb10-nvrm-storm{,-cure}`, `nvrm-storm-dgx-spark` | NVRM storm = фрагментация unified memory при 2–3 процессах с преаллокацией; диагностика по `/proc/buddyinfo` order-9; cure — слои: ядро (нужен root), mem-guardian, app-level | диагноз блокера CPT: 12 × `NV_ERR_NO_MEMORY` = утренний storm (3 × 91 ГБ), сейчас order-9 = 1543; `gb10_preflight.sh` (order-9 ≥ 100, MemAvailable ≥ 24 ГБ, нет GPU-процесса с MEM_FRACTION > 0,35) внедрён и проверен; root-слои описаны владельцу в ADR-027 |
| `midtraining/midtraining-lr-and-scaling` | отжиг 10–20 % токенов на высококачественных данных; WSD внутри midtrain; пере-прогрев из decayed-чекпойнта — по литературе ок с тёплым стартом | Q-шард ноги поднят с 5 % до **15 %** (`--decay-ratio 0.15`); косинусный вход 3,0e-4 оставлен (тренажёр не умеет leg-relative warmup) |
| `training-tools/finetune-gates` | «пилот всегда (50 шагов, сетка lr); пробы до/после стадии; replay ≈10 % в каждой стадии» | пилот 20 шагов встроен в автостарт (лосс ≤ 2× базы — иначе повтор); пробы: teacher-forced NTP-loss таргетов carve-out добавлен в `stream_loss_sft.py` (`_probe_router_rows_nll`) как «сколько база уже знает формат» |
| `gb10-mfu-campaign/gb10-jax-step-attribution` | атрибуция шага по фазам | `AX_SFT_PHASE_TIMERS=1` в ax_sft: data/gpu на окно 20 шагов + время шага 1 (компиляция); **находка**: лог ax_sft синхронизируется только на шагах 1/20/40… → «8 с/шаг» на GB10 включал компиляцию |
| `gb10/gb10-longrun-stability` | чекпойнты не чаще ~200 шагов; `Restart=on-failure` + resume; heartbeat-зависания на 7–8 ч | `cpt-unit.service` с Restart=on-failure; watchdog убивает юнит при heartbeat > 40 мин → resume |
| `vastai-infra/vastai-sequence-packing`, `arcee/trinity-data-packing` | пакинг с `cu_seqlens`/position_ids reset | **неприменимо**: AXIOM `net/model.py` без `cu_seqlens`/`segment_ids` — пакинг дал бы сквозное внимание; GB10 для SFT — только большим батчем |

Калибровки `sft_bench3/4` (bs 2/8/32, 20 и 60 шагов, атрибуция) идут на GB10; результат решит, можно ли новые
рецепты (mix40) гонять на GB10 параллельно с PC (репликация сидов — только PC: нужен тот же bs).

## 10. Третий проход по библиотеке (совет соседней сессии DSH, 21:55): что сделано

| Пункт совета | Что сделано | Результат |
|---|---|---|
| JEV: confidence — вторая ось; «noul без confidence»; у нас два порога = одна ось | измерена настоящая вторая ось на GB10: `router_margin_probe.py`, кандидаты = все инструменты промпта + null, 86 строк, soup3 | 83/86 верны; AUC(ok): confidence 0,767 ≈ margin_tools 0,759 > 1−noul 0,643; 3 ошибки уверенно неверные (нет `name`, не тот инструмент, «:::::::») → зона confirm по margin бесполезна (18 верных / 0 ошибок < 0,9); abstain: 1−noul AUC 1,0. Вывод в ADR-021: структурные escalate (schema-valid, дегенерат) вместо вероятностей |
| jev-pilot-harness: spec_hash/state_hash, метрики (agreement, p50/p95, cost, ECE, доля низкоуверенных) | частично: `inputs_sha256`/`fixtures_sha256`/`matmul_precision` уже в JSON; latency p50/p95 — в margin-probe (`latency_ms`) | в план: agreement/cost-каскад — при 3-сидовом сравнении |
| five-seed-analysis: mean/std/CI/min/max, не объявлять победителя при пересечении CI, stability до прогона | `training/seed_stability.py` (+тест): t-CI по сидам, вердикты к rules, стабильность (std ≤ 0,05, min carve-out ≥ 0,90, ext ≥ 0,82 — ADR-026 AS-1/2); watcher после `finalize_seeds` | на старом 3-сидовом проде: hybrid carve-out 0,9771 ± 0,0153 (CI не пересекаются с rules 0,6336); сиды нового конвейера: 1337 0,9847, 2027 0,9237, 31337 стадия 1 0,9542 (идёт) |
| mai-nll-eval-harness: NLL несравним между токенизаторами | учтено: stream loss сравниваем только внутри tokenizer.model; сравнение v4-прода с DS-кандидатом — по carve-out acc (не зависит от токенизатора) | записано |
| vocab-coverage-sft-data: повторялки — страховка | согласовано с нашим замером (дрейф embedding 0,996; коллапс распределения +2,7 nats) — лечение: pretrain-mix (в очереди) | — |
| eval-hygiene §3: случайный базлайн рядом | r2_call: 4 инструмента + null → 20 %; в seed_stability/hybrid-отчётах — добавить колонку chance (в плане L3) | — |
| holdout-eval-designer: не генерировать eval теми же шаблонами | подтверждено пробой: `aug2x/r4/lint/1` ≈ `r4/train/022/lint` (ближайший дубль) — r4-слайс переоценён | L3: пересобрать carve-out lint/registry на других шаблонах + ~1500 калибровочных строк |
| Артефакт DSH `router_ece_ci.py` | проверен (5/5), прогнан | ECE ≤ 0,05 на n ≤ 50 не решается; noul после T — FAIL; ADR-023 дополнен |

GB10-калибровка SFT (steady-state, `AX_SFT_PHASE_TIMERS`): **bs 2 → 2,93 с/шаг, bs 8 → 11,64 с/шаг** (1,45–1,46 с на
пример: линейно, без выигрыша от батча) против 0,9 с/шаг на PC → SFT этого размера на GB10 в 3,3× медленнее при любом bs;
прежние «≥ 8 с/шаг» — компиляция/до-eval в окне. Маршрутизация окончательная: SFT/сиды — PC; GB10 — батчевые инференсы
(margin/stream-loss/пробы) и претрейн. Ловушка: ax_sft всегда делает eval до (без `--skip-before`) и после обучения —
131 генерация на GB10 в пробах съела больше времени, чем сами шаги.

### Остановлено до утра (2026-12-18 21:56, по указанию владельца)
PC: убиты сид 31337 стадия 2 (потеряно ~6 мин прогресса стадии; стадия 1 сохранена — `runs/deep1665-s31337-tune-tokDS.pkl`,
internal 0,9542), драйвер сидов, watcher'ы finalize/stability/mix40; GPU свободна (790 МиБ). GB10: остановлены bench4,
probe-after-bench, autostart CPT; `ARMED` снят (юнит `cpt-autostart.service` остался enabled — без ARMED сразу выходит).
Утром, одним запуском: `cd training/results/deep1665 && setsid nohup ./morning_resume.sh > morning_resume.log 2>&1 < /dev/null &`
(31337: стадии 2–3 → soup → evals → 3-сидовый гейт → stability → mix40). CPT: перезагрузить GB10 →
`touch ~/gb10-shared/runs/pretrain-199m-domain-48k-cpt/ARMED && systemctl --user start cpt-autostart.service`.

## 11. Утро 2026-12-19: библиотека → конкретные факты о коде и железе

| Источник (библиотека) | Факт | Где проверено |
|---|---|---|
| `motif-technologies/motif3-moe-stabilization` (auxiliary-loss-free expert bias, QB) | **`router_b ≡ 0` — это мёртвый код, а не свойство обучения.** В AXIOM `net/moe.py::qb_update_bias` (Eq. 14 QB-статьи) реализован, но **нигде не вызывается** (grep по train_loop/model/tools — 0 вызовов): dispatch bias не обновляется правилом, баланс держит только вспомогательный QB-loss (`qb_weight`). Качеству это пока не вредит (энтропия 0,90, мёртвых экспертов 0), но это расхождение «проект vs как построено» для Axiom и готовый A/B на 40M-прокси: включить `qb_update_bias` (скорость 1e-4 претрейн / 1e-5 SFT по скиллу) против aux-loss | `/home/roman/axiom/net/moe.py:317`, grep |
| `gb10/gb10-longrun-stability` §4 | GB10 под претрейном: Founders Edition сбрасывает частоты раньше vapor-chamber; +5–7 °C в комнате сдвигает точку; деградация >10–15 % ток/с за час = тепловой стационар | замер v0: GPU 88 °C, 56–59 Вт, throttle 0x20 (SW thermal) в первом шаге, SoC acpitz 98 °C → **связано охлаждением, не мощностью** |
| `sm121-profiling` / тренажёр | `AXIOM_MLA_DENSE_FLASH=1` несовместим с `AXIOM_MLA_PERSIST=1` («incompatible flags») → вариант v3 снят, заменён на v3b (dense flash + неперсистентное MLA-ядро) | `…-cpt-ladder/v3_dense_flash.log` |
| Гейты тренажёра (H4, AD-8, host-gpu-churn) | `decay_ratio` запиннен в курсоре (0.05); смета считает унаследованные 208,5 GPU-ч из курсора j2; один GPU-прогон на загрузку → лестница через reboot | `autostart.log`, `ladder.log` |
| Первые шаги ноги (все варианты) | loss 2,74–2,95 при lr 3,0e-4 — **вход без всплеска** (пилот-критерий ≤ 2× базы выполняется с запасом) | metrics v0/v1/v4 |

PC с 08:56: `morning_resume.sh` (сид 31337 стадии 2–3 → soup → 3-сидовый гейт → stability → mix40).
GB10: лестница v0/v1/v2/v3b/v4 (по варианту за загрузку) → пилот 20 шагов → юнит; `watchdog_telemetry.csv` в ноге.

## 12. Библиотека → проверка целостности eval (R4, 2026-12-19 09:40): carve-out и abstain-ext — частично «похожие на обучение»

`training/conformal_abstain.py` (библиотека: Conformal Prediction Under Calibration Data Leakage): метрика — доля 5-грамм
**текста задачи** (без общего каталога инструментов, который даёт ~90 % общих n-грамм у любых промптов), near-dup = ≥ 0,5:

| набор | near-dup к SFT-данным | с каким файлом | вывод |
|---|---|---|---|
| калибровка dev (39) | 3 % | sft_train_clean: 1 строка | чисто |
| калибровка holdout (47) | 4 % | sft_train_clean: 2 | чисто |
| **abstain-ext (17)** | **41 %** | abstain_ext_train_v2: 7/17, abstain_ext_train 5/17, hard_replay 3/17 | метрика прод-гейта частично «обучена на похожем»: скачок 0,18 → 0,82 → 0,94 у extfix объясняется и этим |
| **carve-out (146)** | **34 %** | sft_train_clean: 50/146, r4_extra_clean 10/146 | насыщение 0,92–1,0 — частично шаблонная мемоизация; L3 обязателен |

Conformal-порог abstain (fit dev n=7 abstain, eval holdout n=10): α=0,1/0,2 → t=0,84/0,78, покрытие 0,40 (гарантия
сломана — dev-abstain «легче» holdout-abstain); α=0,3 → t=0,26 ≡ текущий θ_noul 0,25: покрытие 0,70, FPR 0,054.
Вывод: θ_noul=0,25 — удачная точка, не гарантия; для conformal нужно ~1500 строк и стратификация abstain по подтипам.
id-пересечения carve-out∩SFT (r2/train/NNN/tool) — не дефект: id не уникален по вариантам формулировок, тексты разные (exact dup 0).

Требование к L3 (заморожено): near-dup ≥ 0,5 к любому обучающему файлу ≤ 10 % на каждый срез; abstain-ext — новый
генератор; в гейт D7-v2 — как проверка `near_dup_le_10pct`.

## 13. Утро 2026-12-19: кандидат ADR-026 прошёл гейт D7 на 3 сидах

hybrid overall **0,9873 ± 0,009**, вред 0,667, abstain-ext 17/17 на всех сидах, hard +97 п.п. к rules, 14/14 срезов
«не хуже max(rules, model)», leak 0, стенд IEEE fp32. Стабильность: std 0,031, min carve-out 0,92, ext 1,0 (AS-1/AS-2
ADR-026 выполнены). Против старого прода: model-only 0,954 против 0,819, abstain-ext 1,0 против 0,84.
Скрипты-цепочки: `finalize_seeds.sh` → `stability_after_finalize.sh` отработали без рук. Дальше по плану: mix40 (идёт),
R1 (selective reversion), R3 (self-replay) — сравнения с этой же базой 1463; L3-набор — для строгого вердикта.

## 14. Canary в тени и L3-набор (2026-12-19 10:15, по команде «сделай»)

- **Shadow в политике** (ADR-028): раздел `shadow:` в `configs/router.yaml` (fail-fast валидация: loopback http, sample_rate,
  timeout), после решения модели — асинхронный запрос теневой модели (1 воркер, drop при занятости), лог
  `training/results/router_shadow.jsonl`; тесты `tests/test_policy_shadow.py` 3/3, остальные router-тесты зелёные.
  Теневой сервер: `configs/router-shadow.yaml` (soup3-s1337 + tokenizer.model, mode rules), юниты
  `archspine-router-model{,-shadow}.service` (8793 прод hard1-s1337 / 8794 тень) — старт после цепочек (`after_chains.sh`).
- **L3-набор** `evals/archspine-sim/l3/`: 129 задач на **новых формулировках** (spine_lint 24, adr_registry 24, fitness_check 24,
  mode_status 24, abstain 24, distractor 12, two_step 4), тот же контракт промпта (измеряем выбор инструмента, не формат);
  gold-check верификатором пройден; near-dup к SFT = 0,0 на всех группах (правило ≤ 10 %). Оценка прода (v4) и кандидата
  (3 сида, tokenizer.model) — в очереди `after_chains.sh` → `l3_summary.json`.
- Открыто: реальных пар из сессий harness мало (112 вызовов каталога на 40 сессий, перекос на model_query/mode_*);
  расширение L3 — парафраз через шлюз (нужен ключ владельца) и новые fixtures для spine_lint/fitness_check с exec.
