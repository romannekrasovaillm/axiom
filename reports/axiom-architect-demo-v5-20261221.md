# AXIOM wow v5 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой verifier + завершённый fresh A/B на DGX Spark**.
Это не production. Полный разбор: `reports/axiom-architect-wow-v5-20261221.md`.
Протокол роя: `reports/axiom-semantic-swarm-20261221.md`.

Главная новизна v5: **24 новые source-disjoint задачи**, fresh greedy generation
по 24/24 для candidate и baseline на **DGX Spark / CUDA**, а не CPU.

## 0:00–0:20 — тезис

На экране:

> **AXIOM — 199M research-контур: модель встроена в правила и машинный verifier.
> Historical SFT и cascade сильны на development fixture. Но свежий набор из 24
> задач дал 1/24 exact verify у candidate и 0/24 у baseline. Единственный pass
> candidate — корректный abstain. Переносимость пока не доказана.**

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
не средняя частота. Validator также требует ровно 6 уникальных канонических
примеров — truncated и duplicate отклоняются».

## 1:50–2:35 — главный новый блок: свежий A/B на DGX Spark

Показать `reports/wow-v5-fresh-eval-20261221.json`, `status=complete`.

Протокол:

- 24 новые задачи: 8 route, 8 findings, 8 contracts;
- exact ID/source/fixture/normalized-prompt overlap с 16 598 старыми строками = 0;
- gold `sim.verify` 24/24;
- fresh greedy `net.infer.generate_fast`, **DGX Spark / CUDA**, по 24/24 генерации
  на модель, полные raw/expected/verify.

Таблица на экране:

| Модель | Strict JSON | Exact `sim.verify` | Route | Findings | Contracts |
|---|---:|---:|---:|---:|---:|
| Candidate soup3 | **18/24 = 75,00 %** | **1/24 = 4,17 %** | 1/8 | 0/8 | 0/8 |
| Baseline ax199-hard1 | **19/24 = 79,17 %** | **0/24 = 0 %** | 0/8 | 0/8 | 0/8 |

Paired: `both_pass=0`, `candidate_only_pass=1`, `baseline_only_pass=0`,
`both_fail=23`.

Единственный pass candidate — `offer40/route/unsupported-production-restart`:

```text
null
```

`original_sim_verify_checks = {"abstain": true}`.

Говорим: «Вот почему это честная оценка, а не презентация победы: исторические
98,47 % не перенеслись. На свежем наборе candidate формально лучше на один
корректный abstain, но 23/24 провалились у обеих. Strict JSON у baseline выше,
а substantive passes нет у обеих».

Команда для чтения метрик:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-v5-fresh-eval-20261221.json'))
print('status:',r['status'],'tasks:',r['dataset']['n'])
for model in ('candidate','baseline'):
 m=r['metrics'][model]
 print(model,'verify',m['original_sim_verify'],'/24',
       'strict_json',m['strict_json'],'/24')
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

## 4:00–4:30 — семантические ошибки и provenance

Показать `reports/wow-v5-semantic-failures-20261221.md`:

- contracts: шаблонные `AS-1/AS-2` вместо ID из входа, потерянные open questions,
  неверный status;
- findings: file/line/quote/rule не совпадают, выдуманные `AD-831`, repetition cap;
- routing: ложные abstain, `spine_lint` вместо `trace_check`, потерянный
  `constraints` в `fitness_check`;
- think/final mismatch.

Говорим: «Strict JSON не решает проблему: contracts у candidate 8/8 по форме,
но 0/8 по verify. Нужны allowlist ID из входа, quote-at-declared-line, единый
think/final parser и schema_valid + executed L2».

Показать `reports/wow-v4-repro-hardening.json`: полные hashes, fixture tree,
validator дважды 6/6, negative controls `rc=1`.

## 4:30–5:00 — следующий гейт и финал

Следующий гейт:

```text
Увеличить fresh source-disjoint набор + cluster-disjoint/semantic audit
→ json_parseable ≠ schema_valid ≠ semantic L1 ≠ executed L2
→ allowlist ID из входа, quote-at-declared-line, единый think/final parser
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
и там 1/24 у candidate и 0/24 у baseline.

**2. «Где внешний SOTA baseline?»**  
Его нет. Есть internal SFT baseline и база 0/131; победу над внешними моделями
не заявляем.

**3. «Шесть примеров cherry-picked?»**  
Да. Но prompt/raw/expected сверены с первичными источниками, validator strict и
защищён exact-set/uniqueness. Для частоты есть полные наборы 131 и fresh 24.

**4. «Это свежая генерация?»**  
Для historical SFT — нет, сохранённые ответы с повторным scoring. Для v5 fresh —
да, fresh greedy на DGX Spark / CUDA по 24 задачам на модель.

**5. «Почему strict JSON высок, а verify низок?»**  
JSON проверяет форму, `sim.verify` — семантику: имя инструмента, аргументы,
findings, ids, статус и списки. Это разные метрики, их нельзя заменять друг другом.

**6. «Candidate лучше baseline?»**  
На development fixture — да, 129/131 против 101/131 и paired 28:0. На fresh 24 —
нет: 1/24 против 0/24, единственный pass — abstain; n=24 недостаточно для
вывода о превосходстве.

**7. «Looping дал эти проценты?»**  
Нет. Historical soup3 и post-loop step1880 — разные evidence tracks. Для post1880
role quality `NOT_MEASURED`.

**8. «Cascade — это честное сравнение?»**  
Это offline-оценка сохранённых предсказаний на том же carve-out, три seeds.
Правила и модель измерены раздельно и вместе; перенос на новые источники ещё нужен.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный TCO,
concurrency и $/accepted task не измерены.

**10. «Что реально нового в v5?»**  
24 новые source-disjoint задачи, полный fresh A/B на DGX Spark / CUDA, полные
raw/verify обеих моделей и семантический разбор ошибок. Это усиление
доказательности, включая честный отрицательный результат.

## Материалы

- `reports/axiom-architect-wow-v5-20261221.md` — полный разбор;
- `reports/axiom-semantic-swarm-20261221.md` — Board-рой;
- `reports/wow-v5-fresh-eval-20261221.json` + raw dirs — свежая оценка;
- `reports/wow-v5-semantic-failures-20261221.md` — разбор ошибок;
- `reports/wow-v5-architect-review.md` — независимый контроль;
- `reports/wow-v4-repro-hardening.json` — hashes и negative controls.
