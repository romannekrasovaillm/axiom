# AXIOM wow v7 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой verifier + завершённый article-inspired A/B на DGX Spark / CUDA**.
Это не production. Полный разбор: `reports/axiom-architect-wow-v7-20261221.md`.
Анализ эффекта статей: `reports/wow-v7-research-improvement-20261221.md`.

Главная новизна v7: **48 новые source-disjoint задачи**, раздельные уровни
`json_parseable / schema_valid / semantic L1 / executed L2`, per-task elastic
depth на реальном looped-чекпойнте и честный negative control.

## 0:00–0:20 — тезис

> **AXIOM — 199M research-контур: модель встроена в правила и машинный verifier.
> Historical SFT и cascade сильны на development fixture. Свежий A/B на 48 задачах
> показал 0/48 semantic L1 у article-inspired elastic cascade и 0/48 у single-pass.
> Статьи помогли не получить вау, а измерить границу дополнительных вычислений:
> 3× токенов и 4× wall time при нулевом выигрыше.**

Говорим: «Сначала форматы, затем свежий A/B и negative control. Никаких
production/SOTA-обещаний».

## 0:20–0:45 — 1. Маршрут: `fitness_check`

Показать сохранённый raw `route-distractor-fitness-check`:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Это строгий маршрут к инструменту с булевым `no_exec=true`, а не
выполнение проверки моделью. Historical r2: 98/100 против 70/100 у baseline».

## 0:45–1:10 — 2. Finding: файл, строка, цитата, severity

Показать fixture `ARCHITECTURE-SPINE.md:6–7` и raw `finding-missing-spine-rule`:

```json
[{"file":"ARCHITECTURE-SPINE.md","line":6,
  "quote":"- Rule: \n- [ADOPTED]","severity":"error",
  "finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

Говорим: «Verifier проверяет file/line/quote, severity, ids и comment. Вход —
синтетическая fixture, не свободный аудит настоящего ADR».

## 1:10–1:30 — 3. Decision contract

Показать raw `contract-id-lists`:

```json
{"assumptions":["AS-1"],"open_questions":["Q-1"],
 "status":"partial","conflicts_with_prior_decisions":["ADR-777"]}
```

Говорим: «Модель превращает решение в типизированный контракт, который проверяется
кодом. Это тоже синтетический вход с явными маркерами».

## 1:30–1:50 — живой validator

```bash
cd /home/roman/jev-slm
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаемый итог:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Говорим: «Это не inference. Prompt/raw/expected сверяются с первичными
артефактами, затем вызывается исходный `sim.verify`. Примеры selected positive,
не средняя частота. Validator требует ровно 6 уникальных канонических примеров».

## 1:50–2:35 — главный новый блок: свежий A/B на DGX Spark

Показать `reports/wow-v7-research-cascade-20261221.json`, `status=complete`.

Протокол:

- 48 новые задачи: 16 route, 16 findings, 16 contracts;
- exact overlap по ID/source/fixture/normalized prompt/fixture payload с 16 622
  старыми строками = 0;
- gold `sim.verify` 48/48;
- fresh greedy `net.infer.generate_fast`, **DGX Spark / CUDA**, по 48/48 генерации
  на модель, полные raw/expected/verify/attempts.

Таблица на экране:

| Уровень | Candidate elastic k=1→2→4 | Baseline single-pass k=1 |
|---|---:|---:|
| `json_parseable` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `schema_valid` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `semantic_l1` | **0/48 = 0,00 %** | **0/48 = 0,00 %** |
| `executed_l2` | **NOT_MEASURED (48)** | **NOT_MEASURED (48)** |

Paired: `both_pass=0`, `candidate_only_pass=0`, `baseline_only_pass=0`,
`both_fail=48`.

Стоимость:

| Метрика | Candidate | Baseline |
|---|---:|---:|
| Токены всех попыток | **46 080** | **15 360** |
| Wall time | **1485,63 с** | **370,29 с** |
| Cap-hits | **48** | **48** |

Говорим: «Вот почему это честная оценка: исторические 98,47 % не перенеслись.
Elastic depth стоит 3× токенов и 4× wall time, но semantic одинаково нулевой.
k=1 остаётся default для demo».

Команда для чтения метрик:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-v7-research-cascade-20261221.json'))
print('status:',r['status'],'tasks:',r['dataset']['n'])
for model in ('candidate','baseline'):
 print(model,r['metrics'][model]['level_metrics'])
print('paired:',r['metrics']['paired'])
PY
```

## 2:35–3:05 — historical SFT и cascade: область силы

Отдельно, **не смешивая с fresh**:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired |
|---|---:|---:|---:|
| Think-stripped | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Говорим: «Это development/selection fixture, сохранённые генерации 2026-12-18 с
повторным scoring 2026-12-21. Эффект прежде всего в tool-routing. Нельзя переносить
его на post-loop step1880 или на fresh-набор».

Cascade (`training/results/hybrid_router_v2_soup3_3seed.md`):

- model-only **0,9542** → cascade **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Говорим: «Модель нужна только в 38,9 % задач. Это offline-оценка сохранённых
предсказаний, не deployed online-verifier и не доказанный TCO».

## 3:05–3:35 — negative control: looping

Post-loop step1880, 32 окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | включает ноль | 1,51× |
| 4 | +0,07120 | выше нуля | 2,50× |

Говорим: «k=2 не доказал улучшение, k=4 хуже и дороже. Это CE regression, не role
quality; k=4 не default. GB10 training loadtest: memory +0,79 %, step time
+25,3 % — не serving и не TCO».

## 3:35–4:05 — статьи и их реальная применимость

Показать `reports/frontier-research-glm-kimi-20261221.md`:

- **GLM-5.4:** 28 слоёв исполняются в две итерации на 750B scale, per-token gated
  progressive updates. Для AXIOM — только research-кандидат `k=2` gated-update
  абляция с `k=1` parity; sparse KV/index не переносить.
- **Kimi Linear:** 20 KDA + 7 full-attention/MLA слоёв, примерно 3:1 — ближе всего
  к гибриду AXIOM. Нужны matched KDA+MLA/full-MLA абляции.
- **K2 Thinking Heavy Mode:** 8 траекторий + агрегация и дополнительная стоимость.
  Мы вместо этого сделали depths 1/2/4 с полной стоимостью попыток.

Говорим: «Идеи статей — research-программа, не готовый выигрыш. Мы не копируем
vendor speedups и не выдаём self-judge за PASS».

## 4:05–4:30 — provenance и независимый eval-review

Показать `reports/frontier-eval-review.md`:

- найдены дефекты premature stop, repetitive selection, cross-checkpoint baseline,
  заниженная стоимость и stale resume;
- все исправлены в `run_research_cascade.py`;
- подтверждено: gold-flow в selection нет, L2 = `NOT_MEASURED`, не ложный pass.

Говорим: «Воспроизведены артефакты и scoring, а не fresh generation на другом
стенде или полный training rerun».

## 4:30–5:00 — следующий гейт и финал

Следующий гейт:

```text
Семантическая база перед compute: allowlist ID, quote-at-line, allowlist маршрутов
→ matched k=2 gated-update абляция с k=1 parity
→ KDA streaming↔chunk parity, state reset/carry и batch-invariance
→ verifiable trajectory synthesis + rejection SFT перед RLVR
→ только после quality baseline: serving TTFT/p50/p99 и $/accepted task
```

Финальная фраза:

> «Сильный результат — не «модель понимает архитектуру», а то, что 199M-модель
> занимает проверяемый слот в контуре. Historical SFT и cascade дают сигнал,
> но fresh A/B показал его границу. Дальше — независимые данные и исправление
> семантических ошибок, а не ещё один отбор красивых ответов».

## 10 жёстких вопросов

**1. «98,47 % — независимый holdout?»**  
Нет. Development/selection fixture. Fresh source-disjoint A/B — отдельный блок,
и там 0/48 у обеих конфигураций.

**2. «Где внешний SOTA baseline?»**  
Его нет. Есть internal SFT baseline и база 0/131; победу над внешними моделями
не заявляем.

**3. «Шесть примеров cherry-picked?»**  
Да. Но prompt/raw/expected сверены с первичными источниками, validator strict и
защищён exact-set/uniqueness. Для частоты есть полные наборы 131 и fresh 48.

**4. «Это свежая генерация?»**  
Для historical SFT — нет, сохранённые ответы с повторным scoring. Для v7 fresh —
да, fresh greedy на DGX Spark / CUDA по 48 задачам на модель.

**5. «Почему strict JSON высок, а verify низок?»**  
JSON проверяет форму, `sim.verify` — семантику: имя инструмента, аргументы,
findings, ids, статус и списки. Contracts: schema 87,50 %, semantic 0/16.

**6. «Candidate лучше baseline?»**  
На development fixture — да, 129/131 против 101/131 и paired 28:0. На fresh 48 —
нет: semantic 0/48 у обеих, both_fail=48.

**7. «Looping дал эти проценты?»**  
Нет. Historical soup3 и post-loop step1880 — разные evidence tracks. Для post1880
role quality `NOT_MEASURED`.

**8. «Cascade — это честное сравнение?»**  
Это offline-оценка сохранённых предсказаний на том же carve-out, три seeds.
Правила и модель измерены раздельно и вместе; перенос на новые источники ещё нужен.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный TCO,
concurrency и $/accepted task не измерены.

**10. «Что реально нового в v7?»**  
48 новые source-disjoint задачи, article-inspired elastic-depth cascade на DGX
Spark / CUDA, полные raw/metrics/hashes и честный отрицательный результат:
0/48 semantic L1 при 3× токенов и 4× wall time.

## Материалы

- `reports/axiom-architect-wow-v7-20261221.md` — полный разбор;
- `reports/axiom-frontier-swarm-20261221.md` — Board-рой и Plaza;
- `reports/frontier-research-glm-kimi-20261221.md` — GLM/Kimi по первоисточникам;
- `reports/wow-v7-research-improvement-20261221.md` — анализ эффекта статей;
- `reports/wow-v7-research-cascade-20261221.json` + raw dirs — свежая оценка;
- `reports/frontier-eval-review.md` — независимая проверка cascade.
