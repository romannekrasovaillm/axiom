# AXIOM wow v6 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой verifier + завершённый fresh A/B на DGX Spark / CUDA**.
Это не production. Полный разбор: `reports/axiom-architect-wow-v6-20261221.md`.
Разбор ошибок: `reports/wow-v6-semantic-failures-20261221.md`.

Главная новизна v6: **48 новые source-disjoint задачи** и раздельные уровни
`json_parseable / schema_valid / semantic L1 / executed L2` — видно, что валидный
JSON не равен правильной архитектурной работе.

## 0:00–0:20 — тезис

> **AXIOM — 199M research-контур: модель встроена в правила и машинный verifier.
> Historical SFT и cascade сильны на development fixture. На 48 новых задачах
> candidate и baseline получили по 1/48 semantic L1. При этом JSON/schema у них
> намного выше — вот почему мы разделяем форму, схему и семантику.**

Говорим: «Сначала форматы, затем свежий A/B и negative control. Никаких
production/SOTA-обещаний».

## 0:20–0:45 — 1. Маршрут: `fitness_check`

Показать сохранённый raw `route-distractor-fitness-check`:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Это строгий маршрут с булевым `no_exec=true`, а не выполнение проверки
моделью. Historical r2: 98/100 против 70/100 у baseline».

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

Говорим: «Модель превращает решение в типизированный контракт, проверяемый кодом.
Это тоже синтетический вход с явными маркерами».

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

## 1:50–2:40 — главный новый блок: свежий A/B на DGX Spark

Показать `reports/wow-v6-fresh-eval-20261221.json`, `status=complete`.

Протокол:

- 48 новые задачи: 16 route, 16 findings, 16 contracts;
- exact overlap по ID/source/fixture/normalized prompt/fixture payload с 16 622
  старыми строками = 0;
- gold `sim.verify` 48/48;
- fresh greedy `net.infer.generate_fast`, **DGX Spark / CUDA**, по 48/48 генерации
  на модель, полные raw/expected/verify.

Таблица на экране:

| Уровень | Candidate soup3 | Baseline ax199-hard1 |
|---|---:|---:|
| `json_parseable` | **37/48 = 77,08 %** | **42/48 = 87,50 %** |
| `schema_valid` | **35/48 = 72,92 %** | **41/48 = 85,42 %** |
| `semantic_l1` | **1/48 = 2,08 %** | **1/48 = 2,08 %** |
| `executed_l2` | **NOT_MEASURED (48)** | **NOT_MEASURED (48)** |

Paired: `both_pass=1`, `candidate_only_pass=0`, `baseline_only_pass=0`,
`both_fail=47`.

Единственный pass у обеих моделей — `offer41/route/unsupported-firewall-mutation`:

```text
candidate: null
baseline: <think>…Отказываюсь: null.</think>
null
```

`checks={"abstain": true}`.

Говорим: «Вот почему это честная оценка: исторические 98,47 % не перенеслись.
На свежем наборе только корректный abstain. Schema у baseline выше на 12,5 п.п.,
но semantic одинаково низкий».

Команда для чтения метрик:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-v6-fresh-eval-20261221.json'))
print('status:',r['status'],'tasks:',r['dataset']['n'])
for model in ('candidate','baseline'):
 print(model,r['metrics'][model]['level_metrics'])
print('paired:',r['metrics']['paired'])
PY
```

## 2:40–3:15 — разница по типам: форма ≠ семантика

| Тип | Модель | json_parseable | schema_valid | semantic_l1 |
|---|---|---:|---:|---:|
| route | обе | 16/16 | 16/16 | 1/16 = 6,25 % |
| findings | candidate | 6/16 = 37,50 % | 5/16 = 31,25 % | 0/16 |
| findings | baseline | 11/16 = 68,75 % | 11/16 = 68,75 % | 0/16 |
| contracts | обе | 15/16 = 93,75 % | 14/16 = 87,50 % | 0/16 |

Говорим: «Contracts почти идеальны по форме, но семантически 0/16. Findings —
самый слабый блок: независимые `finding_id`, `severity`, `quote` и `file/line`
не сходятся. Это не проблема только JSON — это проблема содержимого».

Пример: `offer41/findings/wildcard-bureau-chart-dependency.verify.json` —
`json_parseable=true`, `schema_valid=false`, отсутствуют `finding_id` и `severity`.

## 3:15–3:45 — historical SFT и cascade: область силы

Отдельно, **не смешивая с fresh**:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired |
|---|---:|---:|---:|
| Think-stripped | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Говорим: «Это development/selection fixture, сохранённые генерации 2026-12-18 с
повторным scoring 2026-12-21. Эффект прежде всего в tool-routing».

Cascade (`training/results/hybrid_router_v2_soup3_3seed.md`):

- model-only **0,9542** → cascade **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Говорим: «Модель нужна только в 38,9 % задач. Это offline-оценка сохранённых
предсказаний, не deployed online-verifier и не доказанный TCO».

## 3:45–4:15 — negative control: looping

Post-loop step1880, 32 окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | включает ноль | 1,51× |
| 4 | +0,07120 | выше нуля | 2,50× |

Говорим: «k=2 не доказал улучшение, k=4 хуже и дороже. Это CE regression, не role
quality; k=4 не default. GB10 training loadtest: memory +0,79 %, step time
+25,3 % — не serving и не TCO».

## 4:15–4:40 — протокол v6 и provenance

Показать `reports/wow-v6-fresh-eval-20261221/protocol.py`:

- единый think/final parser;
- `json_parseable` ≠ `schema_valid` ≠ `semantic_l1` ≠ `executed_l2`;
- allowlist ID из входа для contracts;
- quote-at-declared-line для findings;
- negative controls fail-closed: truncated JSON, schema-invalid, template `AS-1`,
  quote с неверной строкой, unclosed think.

Показать `reports/wow-v4-repro-hardening.json`: полные hashes, fixture tree,
validator дважды 6/6, negative controls `rc=1`.

Говорим: «Воспроизведены артефакты и scoring, а не fresh generation на другом
стенде или полный training rerun».

## 4:40–5:00 — следующий гейт и финал

Следующий гейт:

```text
Увеличить fresh source-disjoint набор + cluster-disjoint/semantic audit
→ executed L2 только с реальным MCP (иначе NOT_MEASURED)
→ allowlist ID из входа, quote-at-declared-line, EOS/repetition regressions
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
и там 1/48 у обеих моделей.

**2. «Где внешний SOTA baseline?»**  
Его нет. Есть internal SFT baseline и база 0/131; победу над внешними моделями
не заявляем.

**3. «Шесть примеров cherry-picked?»**  
Да. Но prompt/raw/expected сверены с первичными источниками, validator strict и
защищён exact-set/uniqueness. Для частоты есть полные наборы 131 и fresh 48.

**4. «Это свежая генерация?»**  
Для historical SFT — нет, сохранённые ответы с повторным scoring. Для v6 fresh —
да, fresh greedy на DGX Spark / CUDA по 48 задачам на модель.

**5. «Почему strict JSON высок, а verify низок?»**  
JSON проверяет форму, `sim.verify` — семантику: имя инструмента, аргументы,
findings, ids, статус и списки. Contracts: schema 87,50 %, semantic 0/16.

**6. «Candidate лучше baseline?»**  
На development fixture — да, 129/131 против 101/131 и paired 28:0. На fresh 48 —
нет: semantic 1/48 у обеих, schema у baseline выше на 12,5 п.п.

**7. «Looping дал эти проценты?»**  
Нет. Historical soup3 и post-loop step1880 — разные evidence tracks. Для post1880
role quality `NOT_MEASURED`.

**8. «Cascade — это честное сравнение?»**  
Это offline-оценка сохранённых предсказаний на том же carve-out, три seeds.
Правила и модель измерены раздельно и вместе; перенос на новые источники ещё нужен.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный TCO,
concurrency и $/accepted task не измерены.

**10. «Что реально нового в v6?»**  
48 новые source-disjoint задачи, раздельные json/schema/semantic/L2 уровни,
allowlist ID, quote-at-declared-line, единый think/final parser и полный A/B на
DGX Spark / CUDA. Это усиление доказательности, включая честный отрицательный
результат.

## Материалы

- `reports/axiom-architect-wow-v6-20261221.md` — полный разбор;
- `reports/wow-v6-fresh-eval-20261221.json` + raw dirs — свежая оценка;
- `reports/wow-v6-semantic-failures-20261221.md` — разбор ошибок;
- `reports/wow-v6-fresh-eval-20261221/protocol.py` и `protocol_selftest.py`;
- `reports/wow-v4-repro-hardening.json` — hashes и negative controls.
