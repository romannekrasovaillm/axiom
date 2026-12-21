# ADR-023. Гигиена оценки роутера: точный McNemar и sha256 входов в скоринге, leak-гейт L4, температурная калибровка L13

- Date: 2026-12-18
- Status: Proposed
- Модель-автор: solution-architect
- Связи: ADR-015 (предрегистрация порогов), ADR-017 (утечка prompt train→carve-out), ADR-021 (гибридный роутер в проде), ADR-022 (токенизатор SFT-контура); `docs/plans/IMPROVEMENT-STUDY-20261218.md` (рычаги L4, L11, L13)

## Context

Исследование улучшений (2026-12-18) зафиксировало четыре пробела в доказательной базе оценки, не
затрагивающих качество самой модели:

1. Парные сравнения стратегий (hybrid против rules-only, model-only против rules-only) опирались
   только на bootstrap-CI дельты; классического парного теста (McNemar) не было, а входы скоринга
   (файлы предсказаний, правила, датасет) не пиннились хешем — отчёт нельзя было привязать к
   конкретному снимку данных.
2. Утечка eval→претрейн была измерена разово на Spark (J, carve-out), но не входила в гейт D7:
   сам гейт мог пройти на срезе, чьи 12-граммы уже были в претрейне.
3. Калибровка вероятностей (noul ECE 0,1046 dev / 0,1042 holdout; confidence ECE 0,0949 / 0,1144)
   не проходила цель NFR-Q2 ≤ 0,05, при этом модель систематически переуверена (NLL confidence
   до 1,35 на holdout). Инструмент `fit_temperature` в пакете есть, к роутеру не применялся.
4. В отчётах не было явного перечня порогов M1 (что считается успехом), хотя ADR-015 требует
   предрегистрации.

Ограничения: калибровочные срезы малы (dev n=39, holdout n=47); GPU занят P0-экспериментом
(перезапуск SFT-рецепта на `tokenizer.model`, L1/L14) — все меры ниже должны быть CPU-only.

## Decision

[ДОПУЩЕНИЕ 2026-12-18, режим «Автомат», ожидает подписи владельца — A3]

1. **Парная значимость в скоринге.** `training/hybrid_router_score.py::score_items` добавляет в
   каждый срез поле `significance`: двусторонний точный тест Мак-Немара по числу расходящихся пар
   (`b` = база права, кандидат ошибся; `c` = база ошибся, кандидат прав) для пар
   hybrid↔rules, model↔rules, hybrid↔model. Тест определён только для бинарных исходов (один сид);
   для объединённых по сидам (дробных) исходов — `available: false` с причиной, опора на уже
   существующий парный bootstrap-CI.
2. **Пиннинг входов.** В верхний уровень JSON-отчёта скоринга добавляется `inputs_sha256`
   (правила, файлы предсказаний моделей и их ext-аналоги, `training/data/sft_carveout.jsonl`,
   `evals/archspine-sim/v1.1/tasks/train.jsonl`). Отсутствующий файл даёт `null`, хеш не выдумывается.
3. **Leak-гейт L4.** Новый `training/check_eval_leak.py`: k=12 токен-грамм, потоки J,S,D,K,R
   (`~/gb10-shared/datasets/axiom-pretrain-domain-48k/tokens`), документ считается задетым при
   `hit_frac > 0.20`; срез `decide_next_step` (DNS-слайс, 15 документов, 72 % 12-грамм в J —
   известная особенность, в гейт D7 не входит) исключён флагом `--exclude-roles`. Вердикт: 0
   задетых документов в гейтируемых срезах. `training/router_gate_3seed.py` включает вердикт в
   `checks["leak_hygiene"]`; отсутствие `eval_leak_gate.json` = проверка не пройдена (гейт не молчит).
4. **Температурная калибровка L13.** Новый `training/router_temperature_scale.py`: `p_T =
   sigmoid(logit(p)/T)`, T подбирается по минимуму NLL **только на dev** отдельно для
   `noul_probability` и `confidence`, holdout — контроль; результат пишется в
   `training/results/router_temperature.json`. T не меняет порядок вероятностей (argmax не страдает).

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---------|-------|--------|
| A. Сделано: McNemar + sha256 + leak-гейт + temperature scaling | CPU-only; закрывает пробелы 1–4; ничего не ломает (все проверки аддитивны) | McNemar не определён на объединённых 3-сидовых срезах; temperature scaling не доводит ECE до ≤0,05 при n≤50 |
| B. Только bootstrap-CI (статус-кво) | ноль работы | нет парного p-value, отчёт не привязан к снимку данных, утечка вне гейта, калибровка не измерена как рычаг |
| C. Калибровать изотонической регрессией на dev (n=39) | может дать меньший ECE на dev | переобучение на 39 точках, неустойчивость, ломает монотонность/интерпретируемость; для прода нужен больший dev |
| D. Пересобрать калибровочный dev (300+) и только потом меры | статистически честнее | недели; пробелы 1–2 (тест, хеш, гейт) не зависят от размера dev и закрываются сейчас |

Выбор изменился бы на C/D, если бы NFR-Q2 (ECE ≤ 0,05) был жёстким релизным блокером: тогда с
temperature scaling (holdout confidence ECE 0,1144 → 0,0625) нужно расширять dev до n≥200 и
повторять подбор T. Сейчас NFR-Q2 — целевой, не блокирующий.

## Consequences

### Positive

- У каждого среза с бинарными исходами есть точное p-value (McNemar) вдобавок к CI; отчёт
  воспроизводим по `inputs_sha256`.
- Гейт D7 получил гигиеническую проверку утечки: `leak_hygiene` = PASS (0 задетых из 131 вне DNS;
  DNS 15/15 задет, 0,72 — остаётся вне гейта, как и было в ADR-021).
- Калибровка измерена: T ≈ 3,61 (noul) / 3,68 (confidence) — модель переуверена в ~3,6 раза;
  NLL confidence на holdout 1,3456 → 0,2855, ECE 0,1144 → 0,0625; noul NLL 0,2691 → 0,2095,
  ECE 0,1042 → 0,1006 (dev noul ECE 0,1046 → 0,1086 — шум малой выборки: T выбран по NLL, не по ECE).
- Все три инструмента покрыты юнит-тестами (`test_check_eval_leak.py`,
  `test_router_temperature_scale.py`), скоринг — существующим `test_hybrid_router_score.py` (14/14).

### Negative

- T обучена на 39 строках dev — точечная оценка без доверительных границ; при смене прод-модели
  (после L1/L14) T нужно переподобрать (`training/results/router_temperature.json` помечен warning).
- `leak_hygiene` читает внешний JSON: если `check_eval_leak.py` не прогнан после обновления eval-сета,
  гейт будет FAIL с подсказкой — это сознательно (не молчать).
- McNemar не считается для объединённых по сидам срезов — для них остаётся bootstrap-CI; при
  необходимости p-value берётся из посевных срезов.
- Прогон `check_eval_leak.py` требует numpy+tokenizers (venv `venv-axiom-0112cpu-py312`, ~1,5 мин на
  пяти потоках, ~2,5 ГБ потока).

## Reversibility

reversible: изменения аддитивны — новые поля JSON и новый ключ проверки; откат = `git revert`.
Порог `--leak-threshold 0.20` и `--exclude-roles decide_next_step` — параметры CLI, меняются без кода.
Стоимость ошибки: один прогон гейта (~секунды) и ~2 мин на leak-скрипт.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Eval-срез (131 non-DNS + 17 abstain-ext) не пересекается с претрейном по 12-граммам (>20% документа)"
    kind: measurable
    source: training/results/eval_leak_gate.json#/summary/slices
    threshold: { op: "<=", value: 0 }
    review_by: 2027-03-01
  - id: AS-2
    statement: "Dev (n=39) и holdout (n=47) калибровки представляют прод-распределение уверенности роутера"
    kind: qualitative
    evidence: "router_calibration.json / router_calibration_holdout.json (ADR-021), калибровка ax1"
    review_by: 2027-03-01
  - id: AS-3
    statement: "Прод-модель роутера не менялась с момента снятия калибровки (иначе T и ECE недействительны)"
    kind: qualitative
    evidence: "configs/router.yaml -> ax199-hard1-s1337.pkl sha f600bbb5…; калибровка ax199-hard1-s1337-calib-v1-f600bbb5"
    review_by: 2027-01-15
```

## References

- `docs/plans/IMPROVEMENT-STUDY-20261218.md` — рычаги L4, L11, L13, очередь P0/P1.
- `training/hybrid_router_score.py` (significance, inputs_sha256), `training/check_eval_leak.py`,
  `training/router_temperature_scale.py`, `training/router_gate_3seed.py` (leak_hygiene).
- Результаты: `training/results/eval_leak_gate.json`, `training/results/router_temperature.json`,
  `training/results/router_gate_3seed.json`.


## Уточнение 2026-12-18: доверительные интервалы ECE (артефакт соседней сессии DSH: `training/router_ece_ci.py`)

Bootstrap 95 % CI (dev n=39, holdout n=47), после температурной калибровки T:
holdout confidence ECE = 0,0625, CI95 [0,026; 0,148] против цели 0,05 → **не решается** (UNDECIDED);
holdout noul ECE = 0,1006, CI95 [0,064; 0,178] → уверенно **не достигнута**; dev noul ECE = 0,1086, CI95 [0,058; 0,198] → не достигнута.
Для полуширины CI 0,01 нужно n ≈ 1500–3200 (масштаб 1/√n) → L3 планировать на ~1500 калибровочных строк,
а не на +150–200. Формулировка решения 4 (L13) смягчена: T улучшает NLL (holdout confidence 1,3456 → 0,2855),
но «ECE ≤ 0,05 достигнута/не достигнута» на n ≤ 50 недоказуема; по noul после T — хуже цели.
Проверка: `python3 training/test_router_ece_ci.py` (5/5), `python3 training/router_ece_ci.py`.
