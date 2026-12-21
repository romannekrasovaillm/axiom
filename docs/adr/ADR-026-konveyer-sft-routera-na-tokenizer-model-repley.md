# ADR-026. Конвейер SFT роутера на tokenizer.model: реплей базового SFT в стадиях extfix/hard1 и равный soup трёх стадий

- Date: 2026-12-18
- Status: Proposed
- Модель-автор: solution-architect
- Связи: ADR-019/020 (TUNE-рецепты, abstain-ext), ADR-021 (гибридный роутер в проде), ADR-022 (tokenizer.model), ADR-024 (fixtures), ADR-025 (IEEE fp32 eval)

## Context

После перехода SFT-контура на `tokenizer.model` (ADR-022) первая стадия TUNE-6 на ckpt 1463 даёт carve-out
131/131, но abstain-ext 6/17. Прод-конвейер лечит abstain-ext стадиями extfix4 (1 эп., lr 1e-4, только
abstain/r4/ext-данные) → hard1 (2 эп., lr 5e-5, abstain_hard_replay). Повтор этих стадий «как есть» на руке B
(2026-12-18, IEEE fp32 eval):

| Стадия | r2_call | r4 | acc carve-out | abstain-ext |
|---|---|---|---|---|
| 1 TUNE-6 | 100/100 | 16/16 | 1,0000 | 6/17 |
| 2 extfix без реплея | 76/100 | 16/16 | 0,8168 | 16/17 |
| 3 hard1 без реплея | 71/100 | 16/16 | 0,7786 | 17/17 |
| 2 extfixR (реплей `sft_train_clean`) | 96/100 | 12/16 | 0,9389 | 16/17 |
| 3 hard1R (реплей) | 90/100 | 16/16 | 0,9237 | 17/17 |
| **soup(1, 2R, 3R), равные веса** | **98/100** | **16/16** | **0,9847** | **17/17** |

Без реплея abstain-тяжёлые стадии стирают навык r2_call (100 → 71; на старом токенизаторе прод терял лишь
89 → 85 — у модели с переставленными эмбеддингами навык был «заучен», у модели с сохранённым претрейн-приором он
хрупче). Реплей возвращает r2, но r4 остаётся хрупким (12/16 у extfixR — почти ничья `[]`/`[{`, ADR-025).
Равный soup трёх стадий одной линии инициализации снимает оба эффекта: r2 98, r4 16, abstain-ext 17.

Гибрид v2 на кандидате (один сид 1337): carve-out hybrid 0,9924 (model 0,9847), вред 0, abstain-ext 1,0
(`training/results/hybrid_router_v2_ax199-soup3-1463-tokDS.json`, McNemar hybrid↔rules p=1,4e-14).

## Decision

[ДОПУЩЕНИЕ 2026-12-18, режим «Автомат», ждёт подписи владельца — A3; 3-сидовая проверка идёт]

1. Стадии extfix и hard1 **обязательно** включают реплей базового SFT (`--base-data sft_train_clean.jsonl`)
   вместе с их extra-данными; рецептуры без реплея считаются устаревшими.
2. Финальный артефакт конвейера — **равный soup** трёх стадий (TUNE-6 → extfixR → hard1R) одной линии
   инициализации (`training/soup.py`, веса 1:1:1); выбор по soup, не по последней стадии.
3. Все eval-снимки — IEEE fp32 (`highest`), fixtures восстановлены (`restore_fixtures.py`), abstain-ext —
   `router_eval_dataset.py` с `tokenizer.model` и thinking-off prefill.
4. Кандидат в прод — после 3 сидов (1337, 2027, 31337) и гейта D7 (`router_gate_3seed.py` с `leak_hygiene`).

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| A. Сделано: реплей + soup(1,2R,3R) | Лучший баланс r2/r4/abstain-ext на одном сиде; дёшево (soup — усреднение весов); известная практика (model soup, rehearsal) | +2 обучения на реплей (данные базы в каждой стадии); soup требует общей линии инициализации; 3-сидовая проверка не завершена |
| B. Прод-рецепт без реплея (статус-кво) | Так делался прод | r2_call 100 → 71 на правильном токенизаторе: неприемлемо |
| C. Только стадия 1 (TUNE-6) | carve-out 131/131, просто | abstain-ext 6/17 — не проходит NFR |
| D. Greedy soup по carve-out (добавлять стадии, если улучшает) | Автоматический выбор | На n=131 легко переобучиться выбором; равный soup проще и уже даёт 0,9847/17-17 |
| E. EMA весов внутри обучения | Сглаживает траекторию | Требует правки train loop; soup трёх стадий даёт то же без правок |

## Consequences

### Positive
- Abstain-ext 6/17 → 17/17 при сохранении r2 98/100 и r4 16/16; вред гибрида 0.
- Артефакт воспроизводим: `training/results/deep1665/pipeline_seed.sh <seed>` (3 стадии + soup + 2 eval).
- Soup не требует GPU-обучения и обратим (любая стадия остаётся доступной как pkl).

### Negative
- Время конвейера на сид растёт (~1,9 ч на PC: 65 + 22 + 25 мин + eval) из-за реплея базы.
- Хрупкость r4 (почти ничья логитов) остаётся свойством моделей линии — контролируется только IEEE fp32
  eval (ADR-025); нужен мониторинг margin (probe_lint --margin) при смене данных.
- Пока один сид: разброс по сидам неизвестен (сид-лотерея abstain из ADR-019 может вернуться).

## Статус прежних рецептов

Рецепты стадий extfix4/hard1 **без реплея** из ADR-019/020 (и соответствующие `runs/ax199-extfix*/hard1*`)
считаются устаревшими для нового токенизатора (частичный Superseded: только пункты рецептов стадий 2–3;
остальное содержание ADR-019/020 действует).

## Reversibility

reversible: рецепт — параметры CLI; soup — отдельный pkl; откат на прод hard1-s1337 (`configs/router.yaml`);
проверка отката снята 2026-12-18: `ax_tok_wrap.py eval v4` на `runs/ax199-hard1-s1337.pkl` → 0,7710 на `highest`
(`training/results/deep1665/eval_ax199-hard1-s1337_prod.f32h.json`) — прод-артефакт воспроизводим и готов к возврату.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "На трёх сидах (1337/2027/31337) soup(1,2R,3R) держит carve-out >= 0,90 на каждом сиде"
    kind: measurable
    source: training/results/deep1665/eval_tune1463_s*_soup3.f32h.json
    threshold: { op: ">=", value: 0.90 }
    review_by: 2026-12-20
  - id: AS-2
    statement: "На трёх сидах abstain-ext у soup(1,2R,3R) >= 14/17 (доля >= 0.82) на каждом сиде"
    kind: measurable
    source: training/results/deep1665/eval_ext_tune1463_s*_soup3.f32h.json
    threshold: { op: ">=", value: 0.82 }
    review_by: 2026-12-20
  - id: AS-3
    statement: "Модель lines инициализации: все три стадии стартуют от ckpt1463 + tokenizer.model (иначе soup нелегален)"
    kind: qualitative
    evidence: "runs/ax199-soup3-1463-tokDS.pkl.manifest.json#/run/pipeline (все стадии от ckpt pretrain-199m-domain-48k-j2/step-00001463, tokenizer.model 03277bf1…)"
    review_by: 2027-03-01
```

## References
- `training/results/deep1665/stage23_1463_chain.sh`, `stage23r_1463_chain.sh`, `pipeline_seed.sh`, `seeds_driver.sh`,
  `finalize_seeds.sh` (ждёт сиды → `training/install_candidate.py` → 3-сидовый скоринг → гейт D7).
- `training/results/deep1665/eval_tune1463_{extfix,hard1,extfixR,hard1R,soup3}_tokDS.f32h.json`,
  `eval_ext_tune1463_{extfix,hard1,extfixR,hard1R,soup3}_tokDS.f32h.json`.
- `training/runs/ax199-soup3-1463-tokDS.pkl` (+manifest), `training/results/hybrid_router_v2_ax199-soup3-1463-tokDS.{json,md}`.

## Проверка на 3 сидах — гейт D7 пройден (2026-12-19 09:48 МСК)

| Сид | стадия 1 carve-out | soup3 carve-out (r2/r4/r9) | soup3 abstain-ext |
|---|---|---|---|
| 1337 | 1,0000 | 0,9847 (98/16/15) | 17/17 |
| 2027 | 0,9313 (93/14/15) | 0,9237 (92/14/15) | 17/17 |
| 31337 | 0,9542 (94/16/15) | 0,9542 (94/16/15) | 17/17 |

`training/results/router_gate_soup3_3seed.json`: **passed = 1**, 14/14 проверок: hybrid overall **0,9873** (std 0,009),
вред 0,667 (≤ 2), abstain 17/17 и abstain-ext 17/17 на каждом сиде, hard +96,97 п.п. к rules (CI95 [91,9; 100]),
v2 «не хуже max(rules, model)» на 14/14 срезах, `leak_hygiene` = 0, `eval_stand_hygiene` OK (IEEE fp32, fixtures).
Стабильность (`seed_stability_soup3_3seed.json`): model carve-out 0,98 / 0,92 / 0,94 → std 0,031 (порог ≤ 0,05),
min 0,92 (≥ 0,90), ext min 1,0 — **AS-1 и AS-2 выполнены**. Сравнение со старым продом (hard1-s1337, 3 сида на default):
hybrid 0,9771 ± 0,015 / model 0,819 / abstain-ext 0,84 → новый кандидат лучше по model-only (+13,5 п.п.), hybrid
(+1,0 п.п.) и abstain-ext (+16 п.п.).

Артефакты: `training/runs/ax199-soup3-s{1337,2027,31337}-tokDS.pkl` (+manifest: sha весов/токенизатора/данных),
`hybrid_router_v2_soup3_3seed.{json,md}`, `router_gate_soup3_3seed.json`, `seed_stability_soup3_3seed.{json,md}`.
Осталось владельцу: подпись ADR (A3) и переключение `configs/router.yaml` (прод-модель — решение владельца).
Оговорка к числам: abstain-ext на 41 % near-dup к `abstain_ext_train_v2`, carve-out на 34 % к `sft_train_clean`
(§12 исследования) — вердикт L3-набора может быть строже; конвейер воспроизводим для L3 без изменений.
