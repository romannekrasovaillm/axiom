# AXIOM wow v2 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой запуск verifier**. Не fresh
inference и не production. Три правила показа: сначала наблюдаемый результат,
рядом всегда checkpoint/набор/протокол, raw и think-stripped не смешивать.

## Тезис на экране с первой секунды

> **199M research-контур: модель, обученная с нуля, встроена в правила и
> машинный verifier АрхСпайна. Historical SFT и rule+model cascade показывают
> сильный внутренний сигнал. Looping — отдельный variable-k эксперимент,
> а не источник этих процентов.**

Мелко: `development fixture · saved generations 2026-12-18 · scoring recheck 2026-12-21`.

## 0:00–0:20 — обещание демо

На экране: `маршрут → finding → contract`.

Говорим: «Сначала покажу три машинно проверяемых действия, потом полный
результат, архитектуру и то, что пока не доказано».

## 0:20–0:45 — 1. Маршрут: `fitness_check`

Показать сырой ответ из `reports/wow-strong-examples-20261221.jsonl`:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Модель выбрала быструю статическую проверку и вернула строгий JSON с
булевым `no_exec=true`. Это маршрут, а не запуск проверки самой моделью».

Почему первый: это роль с наибольшим практическим разрывом к baseline —
r2 **98/100 против 70/100**.

## 0:45–1:15 — 2. Finding: файл, строка, цитата, severity

На экране fixture `ARCHITECTURE-SPINE.md` строки 5–7 и ответ:

```json
[{"file":"ARCHITECTURE-SPINE.md","line":6,
  "quote":"- Rule: \n- [ADOPTED]","severity":"error",
  "finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

Говорим: «Verifier сравнивает не стиль, а множество findings, точные quote,
ids, comments и severity. Вход — синтетическая fixture, не свободный разбор ADR».

## 1:15–1:40 — 3. Decision contract

```json
{"assumptions":["AS-1"],"open_questions":["Q-1"],
 "status":"partial","conflicts_with_prior_decisions":["ADR-777"]}
```

Говорим: «Третий формат — извлечение допущений, вопросов, статуса и конфликта
в машинный контракт. Это тоже синтетический вход с явными маркерами».

## 1:40–2:05 — живой verifier

Выполнить один раз:

```bash
cd /home/roman/jev-slm
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаемый финал:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Говорим: «Валидатор не запускает модель. Он побайтово сверяет сохранённые
prompt/raw с первичными eval-артефактами и повторно применяет исходный
`sim.verify`. Примеры deliberately selected positive — не средняя частота».

## 2:05–2:45 — масштаб результата

Две колонки: **soup3 / internal SFT baseline**.

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-role-eval-20261221.json'))
p=json.load(open('reports/wow-role-eval-20261221-paired.json'))
print('think-stripped:',r['metrics']['correct_think_stripped'],'/131 vs',
      r['baseline']['correct_think_stripped'],'/131')
print('raw:',r['metrics']['correct_raw'],'/131 vs',r['baseline']['correct_raw'],'/131')
print('paired:',p['ok']['candidate_only'],':',p['ok']['baseline_only'])
print('r2:',r['metrics']['by_role']['r2_call'],'baseline',r['baseline']['by_role'])
PY
```

Ожидаемые ключевые строки:

```text
think-stripped: 129 /131 vs 101 /131
raw: 114 /131 vs 92 /131
paired: 28 : 0
r2: {'correct': 98, 'n': 100, 'accuracy': 0.98} baseline {... r2_call: '70/100' ...}
```

Говорим: «Это development/selection fixture, не независимый holdout. Эффект
локализован прежде всего в tool-routing; raw и think-stripped показываем вместе».

## 2:45–3:20 — главный архитектурный результат: правила + модель

Показать одну схему:

```text
запрос → rules_baseline
           ├─ exact/template/r4/r9 → детерминированный ответ
           ├─ abstain              → управляемый отказ
           └─ inferred/no_match    → AXIOM → verifier
```

Факты из `training/results/hybrid_router_v2_soup3_3seed.md`:

- model-only **0,954** → cascade v2 **0,987**;
- paired Δ **+3,3 п.п., CI [+1,5; +5,1]**;
- модель нужна только в **51/131 задач (38,9 %)**.

Говорим: «Вот почему это архитектура, а не просто LLM: модель занимает только
свой слот, остальное решают правила и отказ».

## 3:20–3:50 — как устроена 199M-модель

Одна схема, без «акронимного салата»:

- **199 464 819 total params**; KDA+MLA;
- физически **2 input + 4 shared recurrent + 2 output**;
- повторяются только 4 core-слоя; k=1/2/4 на общих весах;
- 2 блока AttnRes; вклад компонента отдельно не изолирован;
- TBPTL-1 отсекает градиент ранних проходов.

Говорим: «Наличие механизмов доказано конфигом и прогонами, их отдельный вклад —
ещё нет. Recall/cross-loop AttnRes/nGPT пока implemented, not evaluated».

## 3:50–4:25 — negative control: looping не продаём как магию

Показать `post1880`, 32 окна ×128 tokens, CPU fp32:

| k | ΔCE к k=1 | Время |
|---|---:|---:|
| 2 | −0,01419, CI включает ноль | 1,51× |
| 4 | +0,07120, CI выше нуля | 2,50× |

Говорим: «k=2 не доказал улучшение, k=4 хуже и дороже. Это CE на pretrain-срезе,
не SFT role accuracy. k=4 не default».

Отдельная строка: GB10 training loadtest, TBPTL-1 — **memory +0,79 %**, но
**step time +25,3 %**. Это ресурсный trade-off, не TCO и не serving.

## 4:25–4:50 — воспроизводимость и следующий гейт

Показать `reports/wow-reproducibility-20261221.json` и
`reports/wow-v2-repro-audit.md`:

- 9/9 путей, полные SHA-256 и размеры совпали;
- validator дважды 6/6 PASS, negative controls `rc=1`;
- post1880 3/3 CE repeat, pre1730 24/24 CE repeat.

Формулируем точно: «Воспроизведены артефакты и scoring, а не fresh generation
или полный training rerun».

Следующий гейт на экране:

```text
486 source-disjoint pairs / audit PASS
→ нужны frozen predictions
→ matched baselines
→ cluster paired statistics
→ serving TTFT/p99 и стоимость accepted task
```

Уточнение: test пока только 40 пар из 8 records/4 groups.

## 4:50–5:00 — финал

> «Сильный результат — не что 199M «понимает архитектуру», а что она уже
> занимает проверяемый слот в архитектурном контуре. SFT и cascade показывают
> сигнал; looping честно остаётся исследованием. Дальше — независимый holdout,
> а не ещё один отбор красивых ответов».

Пауза. Новых чисел не добавлять.

## 10 жёстких вопросов

**1. «98,47 % — независимый holdout?»**  
Нет. Development/selection fixture, 131 строка, near-duplicates и selection
bias. Raw exact — 87,02 %; обе метрики показаны.

**2. «Где внешний SOTA baseline?»**  
Его нет на этом suite. Сравнение только с internal SFT baseline и базой 0/131;
победу над внешними моделями не заявляем.

**3. «Примеры подобраны?»**  
Да, шесть положительных. Но prompt/raw и ожидания сверяются с первичными
артефактами, а повреждение raw/PASS ломает validator (`rc=1`).

**4. «Это свежая генерация?»**  
Нет. Генерации сохранены 2026-12-18; 2026-12-21 повторно проверен scoring.
Validator inference не запускает.

**5. «Почему think-stripped лучше raw?»**  
Это отдельный протокол удаления `<think>…</think>`: 27 ответов содержат think.
Поэтому raw 114/131 показан обязательно рядом со stripped 129/131.

**6. «Looped дал эти проценты?»**  
Нет. Historical SFT soup3 и post-loop step1880 — разные evidence tracks;
для post1880 role quality `NOT_MEASURED`.

**7. «Что доказано про KDA/MLA/AttnRes/nGPT?»**  
Исполнимость конфигурации и общие прогоны. Отдельный вклад — нет: нужны
обученные ablations. Standard AttnRes не изолирован; Recall/cross-loop требуют
full BPTT.

**8. «Почему cascade лучше model-only?»**  
Правила покрывают точные шаблоны и abstain; модель вызывается только в
inferred/no_match. На 131 задаче это дало 0,954→0,987 с CI [+1,5;+5,1] п.п.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный
TCO, concurrency и $/accepted task отдельно не измерены.

**10. «Почему вам можно верить?»**  
Не верьте — проверяйте: веса, сырой вывод, verifier, коммиты и SHA-256 в
`wow-reproducibility-20261221.json`; независимый аудит подтвердил 9/9 paths и
hashes, а повторные проверки дали 6/6 и совпадающие CE.

## Материалы

- `reports/axiom-architect-wow-v2-20261221.md` — полный разбор;
- `reports/axiom-wow-swarm-v2-20261221.md` — кто и что улучшил;
- `reports/wow-role-eval-20261221.json` + `-paired.json` — SFT;
- `training/results/hybrid_router_v2_soup3_3seed.md` — cascade;
- `reports/wow-ab-architecture-20261221.json` — elastic-k;
- `reports/wow-v2-repro-audit.md` — независимый аудит воспроизводимости.
