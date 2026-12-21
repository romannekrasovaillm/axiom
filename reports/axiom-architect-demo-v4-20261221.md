# AXIOM wow v4 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой verifier + завершённый fresh A/B**.
Это не production. Полный разбор: `reports/axiom-architect-wow-v4-20261221.md`.
Протокол роя: `reports/axiom-wow-swarm-v4-20261221.md`.

Главная новизна v4: есть **12 новых source-disjoint задач и по 12/12 реальных
генераций у кандидата и baseline**. Их результат показываем честно, даже если он
не подтверждает исторические проценты.

## 0:00–0:20 — тезис

На экране:

> **AXIOM — 199M research-контур: модель встроена в правила и машинный verifier.
> Historical SFT и cascade дают сильный сигнал на development fixture. Свежая
> оценка на новых задачах — 1/12 exact verify у кандидата и baseline. Поэтому
> переносимость пока не доказана, а следующий гейт — независимые данные.**

Говорим: «Сначала покажу форматы работы, затем свежий A/B и negative control.
Никаких production/SOTA-обещаний».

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
не средняя частота. Теперь validator также требует ровно 6 уникальных канонических
примеров — truncated и duplicate отклоняются».

## 1:50–2:35 — главный новый блок: свежий A/B

Показать `reports/wow-v4-fresh-eval-20261221.json`, `status=complete`.

Протокол:

- 12 новых задач: 4 route, 4 findings, 4 contracts;
- exact ID/source/fixture/normalized-prompt overlap с 16 586 старыми строками = 0;
- gold `sim.verify` 12/12;
- fresh greedy CPU, по 12/12 генераций на модель, полные raw/expected/verify.

Таблица на экране:

| Модель | Route | Findings | Contracts | Verify total | Strict JSON |
|---|---:|---:|---:|---:|---:|
| Candidate soup3 | 1/4 | 0/4 | 0/4 | **1/12 = 8,33 %** | 10/12 |
| Baseline ax199-hard1 | 0/4 | 1/4 | 0/4 | **1/12 = 8,33 %** | 11/12 |

Paired: `both_pass=0`, `candidate_only=1`, `baseline_only=1`, `both_fail=10`.

Говорим: «Вот почему это честная оценка, а не презентация победы: исторические
98,47 % не перенеслись. На малом свежем наборе кандидат не лучше baseline.
Strict JSON высок, но exact semantic verify низок — значит, проблема в содержимом,
а не только в формате».

Команда для чтения метрик:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-v4-fresh-eval-20261221.json'))
print('status:',r['status'],'tasks:',r['dataset']['n'])
for model in ('candidate','baseline'):
 m=r['metrics'][model]
 print(model,'verify',m['original_sim_verify'],'/12',
       'strict_json',m['strict_json'],'/12')
print('paired:',r['metrics']['paired'])
PY
```

## 2:35–3:05 — historical SFT и его область

Показать отдельно, **не смешивая с fresh**:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired |
|---|---:|---:|---:|
| Think-stripped | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Говорим: «Это development/selection fixture, сохранённые генерации 2026-12-18 с
повторным scoring 2026-12-21. Эффект прежде всего в tool-routing. Нельзя переносить
его на post-loop step1880 или на fresh-набор».

## 3:05–3:35 — главный архитектурный результат: cascade

Схема:

```text
запрос → rules_baseline
           ├─ exact/template/r4/r9 → детерминированный ответ
           ├─ abstain              → управляемый отказ
           └─ inferred/no_match    → AXIOM → verifier
```

Факты из `training/results/hybrid_router_v2_soup3_3seed.md`:

- model-only **0,9542** → cascade **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Говорим: «Модель нужна только в 38,9 % задач. Это offline-оценка сохранённых
предсказаний на carve-out, не deployed online-verifier и не доказанный TCO».

## 3:35–4:00 — negative control: looping

Post-loop step1880, 32 окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | включает ноль | 1,51× |
| 4 | +0,07120 | выше нуля | 2,50× |

Говорим: «k=2 не доказал улучшение, k=4 хуже и дороже. Это CE regression, не role
quality; k=4 не default. Отдельно GB10 training loadtest: memory +0,79 %, step
time +25,3 % — не serving и не TCO».

## 4:00–4:30 — provenance и рой

Показать `reports/wow-v4-repro-hardening.json`:

- полные SHA-256 sim.py, validator, grammar, model manifest, dataset;
- fixture tree: 537 файлов, tree hash совпал, gold-check OK;
- validator дважды: 6/6 PASS, stdout одинаков;
- negative controls `truncated/duplicate/raw/expected/stale`: все `rc=1`.

Показать `reports/axiom-wow-swarm-v4-20261221.md`:

- Board offers `offer-36…39`, 4 роли, все исполнители done;
- findings `70…74`; `finding-74` — финальный fresh A/B.

Говорим: «Воспроизведены артефакты и scoring, а не fresh generation на другом
стенде или полный training rerun».

## 4:30–5:00 — следующий гейт и финал

Следующий гейт:

```text
Увеличить fresh source-disjoint набор + cluster paired statistics
→ разобрать contracts 0/4 у обеих моделей и candidate findings 0/4
→ matched component ablations и frozen router на новых источниках
→ serving TTFT/p50/p99, concurrency и $/accepted task
```

Финальная фраза:

> «Сильный результат — не «модель понимает архитектуру», а то, что 199M-модель
> занимает проверяемый слот в контуре. Historical SFT и cascade дают сигнал,
> но fresh A/B показал его границу. Дальше — независимые данные и исправление
> семантических ошибок, а не ещё один отбор красивых ответов».

## 10 жёстких вопросов

**1. «98,47 % — независимый holdout?»**  
Нет. Development/selection fixture. Fresh source-disjoint A/B — отдельный блок,
и там 1/12 у обеих моделей.

**2. «Где внешний SOTA baseline?»**  
Его нет. Есть internal SFT baseline и база 0/131; победу над внешними моделями
не заявляем.

**3. «Шесть примеров cherry-picked?»**  
Да. Но prompt/raw/expected сверены с первичными источниками, validator strict и
защищён exact-set/uniqueness. Для частоты есть полные наборы 131 и fresh 12.

**4. «Это свежая генерация?»**  
Для historical SFT — нет, сохранённые ответы с повторным scoring. Для v4 fresh —
да, fresh greedy CPU по 12 задачам на модель.

**5. «Почему strict JSON высок, а verify низок?»**  
JSON проверяет форму, `sim.verify` — семантику: имя инструмента, аргументы,
findings, ids, статус и списки. Это разные метрики, их нельзя заменять друг другом.

**6. «Кандидат лучше baseline?»**  
На development fixture — да, 129/131 против 101/131 и paired 28:0. На fresh 12 —
нет: 1/12 у обеих, both_fail=10. Разные области, не одна победная история.

**7. «Looping дал эти проценты?»**  
Нет. Historical soup3 и post-loop step1880 — разные evidence tracks. Для post1880
role quality `NOT_MEASURED`.

**8. «Cascade — просто ещё один benchmark?»**  
Это offline-оценка сохранённых предсказаний на том же carve-out, три seeds.
Правила и модель разделены: 62/18/51. Нужен fresh frozen-policy holdout.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный TCO,
concurrency и $/accepted task не измерены.

**10. «Что реально нового в v4?»**  
Полный fresh A/B на новых задачах, полные raw/verify обеих моделей и provenance
с 537-файловым fixture tree и пятью negative controls. Это усиление доказательности,
включая честный отрицательный результат.

## Материалы

- `reports/axiom-architect-wow-v4-20261221.md` — полный разбор;
- `reports/axiom-wow-swarm-v4-20261221.md` — Board-рой;
- `reports/wow-v4-fresh-eval-20261221.json` + raw dirs — свежая оценка;
- `reports/wow-v4-repro-hardening.json` — hashes и negative controls;
- `reports/wow-v4-architect-review.md` — независимый разбор;
- `reports/wow-v4-demo-director.md` — режиссёрская версия.
