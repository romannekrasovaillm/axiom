# AXIOM: глубокий разбор для убедительного демо — 2026-12-21

Статус: **измеренные факты и отобранные примеры, не рекламный текст**.
По результатам четырёх независимых заданий роя (`reports/wow-deep-swarm-20261221.md`).

## 1. Что можно честно назвать сильным результатом

### 199M SFT решает машинно проверяемые задачи АрхСпайна

Модель `deep1665-soup3-1463-tokDS`, 131 задача из
`training/data/sft_carveout.jsonl`, greedy decode, exact verifier:

| Метрика | AXIOM soup3 | Внутренний SFT baseline |
|---|---:|---:|
| Exact после снятия think | **129/131 = 98,47 %** | 101/131 = 77,10 % |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % |
| r2 — вызов инструмента | **98/100** | 70/100 |
| r4 — findings | **16/16** | 16/16 |
| r9 — decision contract | **15/15** | 15/15 |
| Abstain-ext | **17/17** | 16/17 |

База до SFT на этом наборе: **0/131**. Источник и повторные проверки:
`reports/wow-role-eval-20261221.json`.

Это уже не «претрейн продолжает текст»: модель выдаёт **валидные вызовы
инструментов, точные findings и decision-contract JSON**, которые проверяются
кодом, а не впечатлением человека.

### Шесть конкретных примеров для экрана демо

`reports/wow-strong-examples-20261221.jsonl`:

1. `mode_status` с правильным `path="."` на перефразированный запрос;
2. `spine_lint` с правильным `path="ARCHITECTURE-SPINE.md"`;
3. `adr_registry` на запрос с distractor-инструментами;
4. `fitness_check(no_exec=true)` — точный маршрут и булев аргумент;
5. Finding: правильные `ARCHITECTURE-SPINE.md:6`, `severity="error"`,
   цитата `- Rule: \n- [ADOPTED]`;
6. Decision contract: `assumptions=["AS-1"]`, `open_questions=["Q-1"]`,
   `status="partial"`, `conflicts_with_prior_decisions=["ADR-777"]`.

Проверка воспроизводима:

```bash
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
# PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

**Идея показа:** дать коллегам не сочинённый ответ, а живой JSON модели рядом с
результатом `sim.verify`: маршрут/поля/quote сверены машиной.

## 2. Что не доказано — и нельзя обещать

- **Looped/elastic-k пока не даёт выигрыша.** На step1880 (32 окна ×128):
  k=2 ΔCE = −0,01419, CI включает ноль; k=4 ΔCE = +0,07120 — значимое
  ухудшение. Стоимость: 1,51× и 2,50× времени. Источник:
  `reports/wow-ab-architecture-20261221.json`.
- **Pre-loop step1730 также хуже при k>1:** k=2 +0,03050 CE, k=4 +0,16604 CE.
- **Роли, Recall, cross-loop AttnRes и nGPT в looped-ноге не оценены:**
  обученных A/A+/B и nGPT-чекпойнтов нет.
- **SFT-набор не независимый holdout:** есть near-duplicates и selection bias;
  сохранённые генерации 2026-12-18 перепроверены verifier’ом 2026-12-21, но это
  не fresh inference на новом наборе.
- **Шесть примеров — отобранные положительные случаи**, а не средняя точность
  и не доказательство свободных ответов по ADR.
- **Eval slice для looped A/B утекает в pretrain:** 12-gram overlap
  0,978–0,996, поэтому он годится как regression, не как доказательство
  обобщения.

Отдельное инженерное доказательство, не quality: повторные процессы дают
идентичные CE на общих окнах; GB10 loadtest — peak memory k=4 лишь +0,79 %,
но step time +25,3 %.

## 3. Как строить демо, чтобы оно было убедительным

1. **Начать с рабочей ценности:** показать маршрут `fitness_check` и finding
   с точной строкой — это непосредственно полезно в АрхСпайне.
2. **Показать verifier рядом с выводом:** не «модель кажется умной», а
   «проверка 6/6 PASS; по полному набору 129/131».
3. **Сравнить с базой:** 0/131 до SFT и 77,10 % у внутреннего baseline против
   98,47 % у выбранной SFT.
4. **Отдельно показать research-честность:** elastic-k измерен, k=4 не
   включён как default, потому что выигрыш не доказан.
5. **Не смешивать чекпойнты:** SFT soup3, pretrain step1850/1880 и parity
   step1730 — разные артефакты, разные даты и наборы.

Формулировка для коллег:

> «199M-модель, обученная с нуля, уже выдаёт машинно проверяемые маршруты,
> findings и контракты АрхСпайна. На текущем внутреннем наборе — 98,47 % exact
> после снятия think против 77,10 % у SFT baseline. Мы также измерили
> дополнительные проходы looped-ядра: выигрыш пока не подтверждён, поэтому
> не продаём его как улучшение».

## 4. Следующий измерительный гейт

- Свежий frozen source-disjoint holdout, без near-duplicates и train overlap.
- Одинаковые длины/окна и одинаковый протокол для pre-loop и post-loop.
- Отдельные обученные Recall, cross-loop AttnRes и nGPT arms; matched baseline.
- Ролевой generation/eval на новом наборе с paired cluster statistics и
  полными checkpoint/code/dataset hashes.
- Только после этого — выводы о выигрыше looped/nGPT и production-обещания.

Артефакты: `wow-role-eval-20261221.json`, `wow-ab-architecture-20261221.json`,
`wow-strong-examples-20261221.jsonl`, `wow-skeptic-review-20261221.md`,
`wow-deep-swarm-20261221.md`.
