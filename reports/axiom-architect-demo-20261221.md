# Демо AXIOM для архитекторов — 5 минут (2026-12-21)

Цель: показать не «ещё одну LLM», а **199M-модель, обученную с нуля и уже
выполняющую машинно проверяемую работу АрхСпайна** — с честной границей между
измеренным результатом и исследованием.

## 0:00–0:30 — тезис

> «Мы подняли 199M-модель на гибриде KDA+MLA+AttnRes и добились от неё рабочего
> поведения: маршрут инструмента, finding с точным файлом/строкой и decision
> contract. Ниже — сырой вывод и verifier, а не красивая презентация».

На экране: `reports/axiom-architect-wow-20261221.md`, раздел архитектуры.

## 0:30–1:30 — архитектура и стоимость

Показать:

- 199 464 819 параметров; KDA+MLA, `2+4+2` looped-слоя, 2 блока AttnRes;
- одна группа весов может исполняться с k=1/2/4;
- `train_loops=[1,2,3,4]`, TBPTL-1;
- GB10 loadtest: peak memory k=4 лишь **+0,79 %**, step time **+25,3 %**.

Сказать: «Память почти плоская, время растёт. Это исследуемая ручка вычисления,
не доказанный бесплатный выигрыш».

## 1:30–2:45 — сильный SFT-результат

Команда:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-role-eval-20261221.json'))
print(json.dumps({'metrics':r['metrics'],'baseline':r['baseline']},ensure_ascii=False,indent=2))
PY
```

Ожидаемый вывод (ключевые числа):

- soup3: **129/131 = 98,47 %** exact после снятия think;
- baseline: **101/131 = 77,10 %**;
- raw exact: **114/131 = 87,02 %** против **92/131 = 70,23 %**;
- r2: **98/100** против **70/100**; r4: **16/16**; r9: **15/15**;
- база без SFT: **0/131**.

Фраза: «Это не чат-оценка на глаз: каждый ответ принят или отклонён исходным
verifier’ом».

## 2:45–3:45 — живой формат + машинная проверка

Показать 2–3 строки из `reports/wow-strong-examples-20261221.jsonl`:

1. `fitness_check(no_exec=true)` — правильный маршрут и булев аргумент;
2. finding: `ARCHITECTURE-SPINE.md:6`, `severity=error`, точная цитата;
3. contract: `assumptions=["AS-1"]`, `open_questions=["Q-1"]`,
   `status="partial"`, `conflicts_with_prior_decisions=["ADR-777"]`.

Запустить:

```bash
cd /home/roman/jev-slm
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаемый финальный вывод:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Сказать: «Сырые prompt/raw побайтово сверены с первичными eval-артефактами;
ожидания не написаны под ответ».

## 3:45–4:30 — честный negative control

Команда:

```bash
python3 - <<'PY'
import json
ab=json.load(open('/home/roman/jev-slm/reports/wow-ab-architecture-20261221.json'))
print(json.dumps(ab['metrics']['post1880_l128_n32'],ensure_ascii=False,indent=2))
PY
```

Показать:

- k=2: ΔCE = −0,01419, CI включает ноль;
- k=4: ΔCE = +0,07120 — ухудшение;
- k=2/4: 1,51×/2,50× времени.

Фраза: «Мы не включаем k=4 как default. Архитектура — это не только положительный
результат, но и способность его опровергнуть своим же A/B».

## 4:30–5:00 — воспроизводимость и финал

Показать `reports/wow-reproducibility-20261221.json`: полные SHA-256 весов,
датасета и eval-артефактов, коммиты кода, повторные проверки.

Финальная фраза:

> «Сильное доказательство — не «модель кажется умной», а то, что вы можете
> взять эти веса, этот код и этот verifier и проверить меня. SFT-результат есть;
> выигрыш looping ещё не доказан — и мы это явно показываем».

## Неудобные вопросы и короткие ответы

**«Это независимый holdout?»**  
Нет. SFT-набор использовался при разработке/выборе, есть near-duplicates и
selection bias. Это development fixture, а не production-оценка. Свежий
source-disjoint holdout — следующий гейт.

**«Почему нет внешнего SOTA baseline?»**  
Есть только внутренний SFT baseline и zero-shot база 0/131. Поэтому сравниваем
собственные ветки, не заявляем победу над внешними моделями.

**«Шесть примеров — вы выбрали удачные?»**  
Да, это отобранные положительные случаи. Для частоты смотрите полный набор:
129/131, 114/131 и baseline. Примеры показывают формат работы, не среднюю оценку.

**«Looped лучше?»**  
Пока не доказано. k=2 статистически неотличим на текущем малом срезе, k=4 хуже
и дороже. Отдельные обученные Recall/AttnRes/nGPT arms ещё не оценены.

**«Это свежая генерация?»**  
Для SFT-чисел использованы сохранённые генерации 2026-12-18, перепроверенные
verifier’ом 2026-12-21. Это воспроизведение scoring, не fresh-generation claim.

**«Можно показать production-латентность?»**  
Нет, представлены CPU eval и GB10 training loadtest, не TTFT/p99 serving.

## Материалы

- `reports/axiom-architect-wow-20261221.md` — полный технический разбор;
- `reports/wow-role-eval-20261221.json` — SFT-метрики и baseline;
- `reports/wow-strong-examples-20261221.jsonl` — сырой вывод;
- `reports/validate_wow_strong_examples_20261221.py` — проверка;
- `reports/wow-ab-architecture-20261221.json` — A/B и стоимость;
- `reports/wow-reproducibility-20261221.json` — hashes и повторы.
