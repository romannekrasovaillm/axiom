# Рой по глубокой проверке AXIOM — 2026-12-21

Статус: **4 независимых задания запущены и завершены** через `subagent_run`.
Это отчёт координатора; выводы агентов — `auditor_draft`, проверенные артефакты
и повторные машинные проверки перечислены ниже.

## Задания и отчёты

| Задача | Исполнитель | Статус | Артефакт |
|---|---|---|---|
| Ролевая/SFT оценка и baseline | `sa-20261221-124515-00-4064337-2` | done | `reports/wow-role-eval-20261221.json` + reverify/paired JSON |
| A/B архитектуры и ресурсы | `sa-20261221-124515-01-4064337-2` | done | `reports/wow-ab-architecture-20261221.json` + raw logs/json |
| Поиск сильных примеров | `sa-20261221-124515-02-4064337-2` | done | `reports/wow-strong-examples-20261221.jsonl` + валидатор |
| Независимая скептическая ревизия | `sa-20261221-124515-03-4064337-2` | done | `reports/wow-skeptic-review-20261221.md` |

## Что реально найдено

### 1. Сильный SFT-сигнал на задачах АрхСпайна

`deep1665-soup3-1463-tokDS` на `training/data/sft_carveout.jsonl` (131 задача,
greedy, exact verifier): **129/131 = 98,47 %** после снятия think,
**114/131 = 87,02 %** в raw exact. Внутренний SFT baseline:
101/131 = 77,10 % stripped и 92/131 = 70,23 % raw. База без SFT: 0/131.
По ролям: r2 98/100, r4 16/16, r9 15/15; abstain-ext 17/17.

Это сильный результат, но **не свежий независимый holdout и не looped A/B**:
набор использовался для разработки/выбора, есть near-duplicates; оценка —
сохранённые генерации 2026-12-18, перепроверенные verifier’ом 2026-12-21.

### 2. Шесть примеров, которые можно показать как работающие форматы

`reports/wow-strong-examples-20261221.jsonl`: маршруты `mode_status`,
`spine_lint`, `adr_registry`, `fitness_check(no_exec=true)`, finding с точной
строкой/severity/quote и decision-contract JSON. Все шесть проходят строгий JSON,
побайтовую сверку prompt/raw с первичными артефактами и исходный `sim.verify`.

Проверка координатором:

```bash
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
# PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Это **отобранные положительные случаи**, а не средняя оценка и не свободные
ответы по ADR.

### 3. Looped/elastic-k: положительный эффект не доказан

Новый CPU A/B на step1880, 32 общих окна ×128 tokens:

- k=2: ΔCE = **−0,01419**, 95 % CI **[−0,02925; +0,00052]** — незначимо;
- k=4: ΔCE = **+0,07120**, 95 % CI **[+0,04501; +0,09826]** — ухудшение;
- стоимость warm forward: k=2 **1,51×**, k=4 **2,50×** от k=1.

Pre-loop step1730, 32×1024: k=2 и k=4 также хуже k=1. GB10 training loadtest:
k=4 — peak memory лишь +0,79 %, но step time +25,3 %. Детерминизм повторов
подтверждён. Eval slice имеет 12-gram overlap 0,978–0,996 с pretrain, поэтому
это regression/negative control, не независимый holdout.

### 4. Независимый скептик

`reports/wow-skeptic-review-20261221.md`: защитимый рассказ — работающий 199M
research-контур, сильный исторический SFT-сигнал и честный negative control
elastic-k. Нельзя смешивать step1850/1880, historical SFT и parity step1730 без
маркировки; нужны полные hashes, frozen source-disjoint predictions и paired
cluster statistics.

## Итог роя

Самое сильное доказательство для коллег — **не «looping улучшил модель»**, а
**199M SFT уже решает машинно проверяемые задачи маршрутизации, findings и
контрактов АрхСпайна с высокой точностью на имеющемся наборе**, при этом
research-контур честно измеряет стоимость и отсутствие выигрыша k>1.

Следующий гейт: свежий source-disjoint holdout, одинаковые длины и протокол для
pre/post-loop, отдельные обученные Recall/AttnRes/nGPT arms, внешний baseline и
полные artifact hashes.
