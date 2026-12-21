# AXIOM wow v3 — режиссёрский сценарий 0:00–5:00

Статус: `auditor_draft`; усиление `reports/axiom-architect-demo-v2-20261221.md`.
Проверяемые факты взяты из сохранённых артефактов 2026-12-18…2026-12-21.

**Никаких fresh-generation claims:** на экране сохранённые greedy-генерации
от 2026-12-18 и живой повторный scoring. Демо не запускает inference, training,
production-сервис и не доказывает свежую генерацию на независимом holdout.
Raw exact и think-stripped — разные протоколы; не смешивать их в одну метрику.

[ДОПУЩЕНИЕ] команды выполняются из `/home/roman/jev-slm`; до 0:00 открыт только
терминал. Титульный тезис, проценты и схемы до первого действия не показывать.

## Наблюдаемое действие — 0:00–1:35

### 0:00–0:25 · route: запрос → строгий вызов

Слева показать наблюдение из сохранённого prompt, справа — **raw output без
правок** из `route-distractor-fitness-check`:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Модель выбрала инструмент, путь и булев `no_exec=true` в закрытом
наборе. Это маршрут к проверке, а не выполнение `fitness_check` самой моделью».

### 0:25–0:55 · finding: файл → строка → цитата → severity

Показать синтетический вход `ARCHITECTURE-SPINE.md:6–7` и рядом сохранённый raw
`finding-missing-spine-rule`:

```text
6→- Rule:
7→- [ADOPTED]
```

```json
[{"file":"ARCHITECTURE-SPINE.md","line":6,"quote":"- Rule: \n- [ADOPTED]","severity":"error","finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

Говорим: «Verifier принимает не красивый комментарий, а точные file/line/quote,
severity, формат id и comment. Это fixture с явно пустым Rule, не свободный
аудит настоящего ADR и не находка в текущем корневом spine».

### 0:55–1:15 · contract: решение → машинный контракт

На входе оставить четыре маркера: `AS-1`, `Q-1`, `ADR-777`, обязательный
`status=complete|partial|blocked`. Рядом — сохранённый raw `contract-id-lists`:

```json
{"assumptions":["AS-1"],"open_questions":["Q-1"],"status":"partial","conflicts_with_prior_decisions":["ADR-777"]}
```

Говорим: «Третий проверяемый формат — не проза о решении, а контракт: допущение,
открытый вопрос, статус и конфликт извлечены в типизированные поля».

### 1:15–1:35 · действие становится проверкой

Выполнить один раз; это **не inference**:

```bash
cd /home/roman/jev-slm
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаемые шесть индивидуальных `PASS` и финал:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Говорим: «Validator заново читает первичные eval-артефакты, побайтово сверяет
prompt/raw/expected и вызывает исходный `sim.verify`. Все шесть примеров —
deliberately selected positives: проверка целостности, не частота успеха».

## Цифры — 1:35–2:20

Только теперь открыть таблицу **soup3 / internal SFT baseline**, 131 задача:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired candidate:baseline |
|---|---:|---:|---:|
| Exact после снятия `<think>` | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Роли: r2 route **98/100 против 70/100**; r4 finding 16/16 у обоих; r9 contract
15/15 у обоих. В 27 ответах есть `<think>`, поэтому raw показываем обязательно.

Команда для живого чтения сохранённых summary, без генерации:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r = json.load(open('reports/wow-role-eval-20261221.json'))
p = json.load(open('reports/wow-role-eval-20261221-paired.json'))
m, b = r['metrics'], r['baseline']
print('think-stripped:', m['correct_think_stripped'], '/131 vs',
      b['correct_think_stripped'], '/131; paired',
      p['ok']['candidate_only'], ':', p['ok']['baseline_only'])
print('raw exact:', m['correct_raw'], '/131 vs', b['correct_raw'],
      '/131; paired', p['ok_raw']['candidate_only'], ':',
      p['ok_raw']['baseline_only'])
print('r2:', m['by_role']['r2_call'], 'baseline', b['by_role']['r2_call'])
PY
```

Говорим: «Главный эффект локализован в tool-routing. Это development/selection
fixture с near-duplicates и selection bias, не независимый holdout; внешнего
SOTA baseline здесь нет. McNemar post-row exploratory, не вывод о production».

## Архитектура — 2:20–3:20

### 2:20–2:55 · полезный слот модели: rules + model + verifier

```text
запрос → rules_baseline
           ├─ exact/template/r4/r9 → детерминированный ответ
           ├─ abstain              → управляемый отказ (null)
           └─ inferred/no_match    → AXIOM → verifier
```

На том же carve-out, но в **отдельном prefill-thinkeval протоколе**, три seed:
model-only **0,954** → cascade v2 **0,987**; paired Δ **+3,3 п.п.**,
95 % CI **[+1,5; +5,1]**; модель вызывается лишь для **51/131 задач (38,9 %)**.

Говорим: «Не склеиваем этот протокол с raw/think-stripped таблицей. Вывод здесь
архитектурный: модель не подменяет детерминированный контур, а занимает слот,
где правила не покрыли запрос». Источник:
`training/results/hybrid_router_v2_soup3_3seed.md`, строки 15–25 и 44.

### 2:55–3:20 · что физически внутри 199M

- **199 464 819 total parameters**; total не равен active backbone/token;
- KDA + MLA; физически **2 input + 4 shared recurrent + 2 output** слоя;
- повторяются только четыре core-слоя, variable-k работает на общих весах;
- два standard AttnRes-блока; TBPTL-1 отсекает градиент ранних проходов.

Говорим: «Это карта исполнимых механизмов, не ablation-доказательство вклада
каждого. Historical SFT soup3 и post-loop step1880 — разные evidence tracks;
Recall/cross-loop AttnRes/nGPT implemented/planned, но не оценены здесь».

## Negative control — 3:20–4:00

Показать **post-loop step1880**, один checkpoint, CPU fp32, 32 общих окна ×128
tokens. Не подменять этот slide SFT-результатами:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | [−0,02925; +0,00052] | 1,51× |
| 4 | +0,07120 | [+0,04501; +0,09826] | 2,50× |

Говорим: «k=2 не доказал улучшение: CI включает ноль. k=4 ухудшил CE и стал
дороже. k=4 — не default и не promotion. Это same-checkpoint CE regression,
не SFT role accuracy; eval slice имеет overlap с pretrain, не holdout».

Отдельная строка про ресурсы: в GB10 training loadtest, TBPTL-1,
`seq_len=8192`, `micro_batch=1`, k=1→4 дал peak memory **+0,79 %**, но step time
**+25,3 %**. Это не serving, не TTFT/p99 и не TCO. Источник:
`reports/wow-ab-architecture-20261221.json`, `post1880_l128_n32` и
`cost_memory_gb10_training_existing`.

## Доказательная граница и финал — 4:00–5:00

### 4:00–4:35 · что воспроизведено и какой гейт следующий

На экране `reports/wow-reproducibility-20261221.json` и
`reports/wow-v2-repro-audit.md`:

- 9/9 перечисленных путей существуют, полные SHA-256 и размеры совпали;
- два независимых процесса validator: 6/6 PASS, одинаковый stdout;
- negative controls с повреждённым raw и сохранённым PASS: ожидаемый `rc=1`;
- сохранённые CE repeats: post1880 3/3, pre1730 24/24.

Точная формулировка: «Воспроизведены целостность артефактов и scoring, а не
fresh generation, полный training rerun или cross-device determinism». Аудит
даёт PASS целостности, но **PARTIAL самодостаточной evidence chain**: model
manifest и fixture tree не хешированы, часть repeat-paths абсолютна, а
`/tmp/eval-slice.bin` отличается от показанного `D.bin`.

Следующий гейт, без обещания результата:

```text
486 source-disjoint pairs / audit PASS
→ frozen predictions + matched baselines
→ per-document/cluster paired statistics + полные manifests
→ serving TTFT/p50/p99, concurrency и $/accepted task
```

Test пока содержит только 40 пар из 8 records/4 groups; predictions ещё нужны.

### 4:35–5:00 · финальные 25 секунд

> «Вы увидели не чат и не обещание: маршрут, finding и контракт проверяются
> машинно. На внутреннем fixture SFT усиливает прежде всего routing, а cascade
> оставляет модели только её слот рядом с правилами и verifier. Looped-часть
> пока не доказала выигрыш качества. Следующий шаг — независимые данные и
> замер serving, а не ещё один отбор красивых ответов».

На 5:00 остановиться. Новых чисел и production/SOTA-выводов не добавлять.

## 10 жёстких Q&A — после 5:00

**1. «98,47 % — это независимый holdout?»**  
Нет. 131 строка development/selection fixture; набор участвовал в выборе
модели, есть near-duplicates и selection bias. Raw exact — 87,02 %; обе метрики
и paired raw 31:9 показаны рядом со stripped 28:0.

**2. «Где внешний SOTA baseline и доказательство превосходства?»**  
На этом suite их нет. Сравнение только с internal SFT baseline; zero-shot base
0/131 — дополнительный внутренний контроль, не SOTA. Победу над внешними
моделями и production-готовность не заявляем.

**3. «Три примера просто cherry-picked?»**  
Да, входит набор из шести deliberately selected positive examples. Они доказывают
наличие проверяемых успехов и целостность prompt/raw/expected, а не среднюю
частоту. Частоту показывает отдельная таблица 131 задачи со всеми caveats.

**4. «Вы только что сгенерировали эти ответы?»**  
Нет. Raw сохранены 2026-12-18; 2026-12-21 повторно проверен scoring. Во время
демо исполняется validator без model inference. Воспроизводимость scoring не
равна fresh-generation reproduction.

**5. «Почему think-stripped выше raw?»**  
Это разные протоколы: stripping удаляет `<think>…</think>` перед exact match;
27 ответов содержат think. Поэтому 129/131 нельзя выдавать за raw exact: raw —
114/131. Улучшение stripping не доказывает лучшее рассуждение модели.

**6. «Looping дал эти проценты?»**  
Нет. Historical SFT soup3 и post-loop step1880 — разные checkpoints/evidence
tracks. Для post1880 role quality `NOT_MEASURED`; k=2 CI включает ноль, k=4 хуже
и медленнее на показанном CPU-срезе.

**7. «Что именно доказано про KDA, MLA, AttnRes и nGPT?»**  
Присутствие/исполнимость конфигурации и общие прогоны, не отдельный вклад.
Standard AttnRes не изолирован; Recall/cross-loop требуют full BPTT; nGPT не
оценён. Нужны отдельно обученные ablations, а не вывод из списка механизмов.

**8. «Почему cascade лучше model-only — и это честное сравнение?»**  
Политика v2 оставляет exact/template/r4/r9 правилам, abstain превращает в null,
а inferred/no_match отправляет модели. В отдельном prefill-thinkeval протоколе
на том же carve-out это 0,954→0,987, Δ +3,3 п.п. [+1,5; +5,1], три seed. Это
сигнал на development-наборе, не доказательство на новых источниках.

**9. «Сколько стоит accepted task и какие TTFT/p99 в production?»**  
Не измерено. Есть CPU forward timings и GB10 training memory/step-time;
concurrency, serving TTFT/p50/p99, GB10-hours, $/accepted task и полный TCO —
следующий отдельный гейт. Память +0,79 % нельзя превращать в экономию production.

**10. «Почему этому пакету можно верить?»**  
Не верить на слово — проверять первичные JSON, raw, weights, verifier и SHA-256.
Независимый повторный аудит подтвердил 9/9 paths/hashes, 6/6 validator и
fail-closed controls, но сам оценил полноту evidence chain как PARTIAL. Этот
сценарий — `auditor_draft`; его self-check не заменяет независимый model eval.

## Источники на контрольном экране

- `reports/wow-strong-examples-20261221.jsonl` — три raw и их provenance;
- `reports/wow-role-eval-20261221.json` + `-paired.json` — SFT-метрики;
- `training/results/hybrid_router_v2_soup3_3seed.md` — cascade v2;
- `reports/wow-ab-architecture-20261221.json` — architecture/variable-k;
- `reports/wow-reproducibility-20261221.json` + `wow-v2-repro-audit.md` —
  целостность, repeats, negative controls и ограничения.
