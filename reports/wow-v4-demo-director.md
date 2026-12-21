# AXIOM WOW v4 — режиссёрский сценарий 0:00–5:00

Статус: `auditor_draft`, offer-39. Усиление `reports/axiom-architect-demo-v3-20261221.md`.
Формат: **сохранённые реальные генерации + живой verifier**. Это не fresh inference,
не production и не независимый holdout. Raw exact и think-stripped не смешивать.

[ДОПУЩЕНИЕ] до запуска таймера открыт терминал в `/home/roman/jev-slm`, три raw-примера
и команды подготовлены в вкладках. Первый кадр — действие, не титул и не проценты.

## Наблюдаемое действие — 0:00–1:45

### 0:00–0:30 · 1/3, route: запрос → строгий вызов

Сразу показать сохранённый raw `route-distractor-fitness-check` без правок:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Наблюдаем маршрут к инструменту: выбран `fitness_check`, путь `.`,
булев `no_exec=true`. Модель сформировала вызов, но не выполнила проверку сама».

### 0:30–1:00 · 2/3, finding: файл → строка → цитата → severity

Показать синтетический fixture `ARCHITECTURE-SPINE.md:6–7` и сохранённый raw
`finding-missing-spine-rule`:

```text
6→- Rule:
7→- [ADOPTED]
```

```json
[{"file":"ARCHITECTURE-SPINE.md","line":6,"quote":"- Rule: \n- [ADOPTED]","severity":"error","finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

Говорим: «Verifier принимает не красивый текст, а точные file/line/quote, severity,
id и comment. Это fixture, не свободный аудит настоящего ADR».

### 1:00–1:25 · 3/3, contract: решение → машинный контракт

На входе `AS-1`, `Q-1`, `ADR-777`, `status=complete|partial|blocked`; рядом raw
`contract-id-lists`:

```json
{"assumptions":["AS-1"],"open_questions":["Q-1"],"status":"partial","conflicts_with_prior_decisions":["ADR-777"]}
```

Говорим: «Третье наблюдаемое действие — извлечение решения в типизированный
контракт, который проверяется кодом, а не оценивается на глаз».

### 1:25–1:45 · действие становится проверкой

Выполнить один раз; это **не inference**:

```bash
cd /home/roman/jev-slm
PYTHONDONTWRITEBYTECODE=1 python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаются шесть индивидуальных `PASS` и финал:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Говорим: «Validator побайтово сверяет prompt/raw/expected с первичными артефактами
и вызывает исходный `sim.verify`. Это шесть deliberately selected positives:
целостность примеров, не средняя частота успеха».

## Цифры — 1:45–2:20

Только теперь открыть таблицу **soup3 / internal SFT baseline**, historical 131 задача:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired candidate:baseline |
|---|---:|---:|---:|
| Exact после снятия `<think>` | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Роли: r2 route **98/100 против 70/100**; r4 finding 16/16 у обоих; r9 contract
15/15 у обоих. Говорим: «Главный измеренный эффект — tool-routing. Но это
development/selection fixture с near-duplicates и selection bias, не fresh holdout;
внешнего SOTA baseline нет. Raw и stripped показаны вместе, потому что 27 ответов
содержат `<think>`».

### 2:20–2:40 · Фактическая свежая оценка offer-36 — НЕ ЗАПОЛНЕНО

**Правило: не выдумывать числа и не подставлять сюда historical 131.** Перед показом слот
заполняется только из фактически проверенного `reports/wow-v4-fresh-eval-20261221.json`
и его raw-артефактов. Сейчас все поля ниже намеренно без результата:

| Обязательное поле | Фактическое значение |
|---|---|
| Дата, команда, source-disjoint набор и число задач | НЕ ЗАПОЛНЕНО |
| Candidate/baseline checkpoints и SHA-256, dataset SHA-256 | НЕ ЗАПОЛНЕНО |
| Пути candidate+baseline raw outputs и verifier | НЕ ЗАПОЛНЕНО |
| Candidate/baseline метрики и paired-результат по фактической схеме JSON | НЕ ЗАПОЛНЕНО |
| Ограничения и фактический вердикт | НЕ ЗАПОЛНЕНО |

Если артефакт к демо не готов, за пять секунд сказать: «Фактической свежей оценки
offer-36 в этом показе нет; не заменяем её историческими процентами» — и идти дальше.
Отсутствие результата не обозначать нулём.

## Cascade — 2:40–3:15

```text
запрос → rules_baseline
           ├─ exact/template/r4/r9 → детерминированный ответ
           ├─ abstain              → управляемый отказ (null)
           └─ inferred/no_match    → AXIOM → verifier
```

На том же carve-out, но в **отдельном prefill-thinkeval**, три seed: model-only
**0,954** → cascade v2 **0,987**; paired Δ **+3,3 п.п.**, 95 % CI **[+1,5; +5,1]**;
**18/131 abstain**, модель вызывается для **51/131 = 38,9 %**.

Говорим: «Модель занимает только слот, где правила не дали ответ или отказ. Это не
сырая замена детерминированного контура LLM. Протокол не склеиваем с предыдущей
raw/stripped таблицей; 38,9 % — доля вызовов на этом наборе, не доказанная экономия
на accepted task и не свежий holdout. По seeds эффект неоднороден».

## Negative control — 3:15–3:55

Показать **post-loop step1880**, один checkpoint, CPU fp32, 32 общих окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | [−0,02925; +0,00052] | 1,51× |
| 4 | +0,07120 | [+0,04501; +0,09826] | 2,50× |

Говорим: «k=2 не доказал улучшение: CI включает ноль. k=4 хуже по CE и дороже;
k=4 не default. Это same-checkpoint CE regression на срезе с overlap к pretrain,
не SFT role accuracy и не fresh holdout». Отдельно: GB10 training loadtest, TBPTL-1,
k=1→4 — peak memory **+0,79 %**, step time **+25,3 %**; это не serving и не TCO.

## Что внутри и что воспроизведено — 3:55–4:45

### 3:55–4:20 · карта 199M, без ablation-claims

- **199 464 819 total parameters**, active backbone/token 42 789 356;
- KDA+MLA, физически **2 input + 4 shared recurrent + 2 output** слоя;
- variable-k повторяет только четыре core-слоя на общих весах;
- два standard AttnRes-блока; TBPTL-1 отсекает градиент ранних проходов.

Говорим: «Это карта механизмов, не доказательство вклада каждого. Historical soup3
и post-loop step1880 — разные evidence tracks; role quality post1880 не измерена».

### 4:20–4:45 · fail-closed и следующий гейт

Показать три фактических итога: canonical validator **6/6, rc=0**; `truncated_3`
**rc=1**; `duplicate_6` **rc=1**. В v3 рой нашёл fail-open усечения и дублей; теперь
требуются ровно шесть канонических записей и уникальные `(example_id, task_id,
row_index)`. Воспроизведены артефакты и scoring, не fresh generation или training rerun.

Следующий гейт: фактический offer-36 → frozen predictions + matched baselines на
source-disjoint данных → per-document/cluster paired statistics + manifests →
pinned verifier → serving TTFT/p50/p99, concurrency и $/accepted task. Набор 486
source-disjoint pairs с audit PASS сам по себе ещё не является eval-результатом.

## Финал — 4:45–5:00

> «Сильный результат — проверяемый слот 199M-модели в контуре: маршруты, findings,
> контракты и verifier. Cascade показывает разделение работы правил и модели.
> Свежую оценку не подменяем историческими цифрами; looped-часть остаётся
> исследованием с честным negative control. Следующий гейт — независимые данные
> и serving, а не ещё один отбор красивых ответов».

## Команды — живой показ и подготовка

Все команды запускать из `/home/roman/jev-slm`; они не запускают inference или training.
Команда 1 — основной live validator, приведён выше. Команда 2 читает сохранённые метрики:

```bash
cd /home/roman/jev-slm
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import json
r=json.load(open('reports/wow-role-eval-20261221.json'))
p=json.load(open('reports/wow-role-eval-20261221-paired.json'))
m,b=r['metrics'],r['baseline']
print('think-stripped:',m['correct_think_stripped'],'/131 vs',b['correct_think_stripped'],'/131')
print('raw:',m['correct_raw'],'/131 vs',b['correct_raw'],'/131')
print('paired stripped:',p['ok']['candidate_only'],':',p['ok']['baseline_only'])
print('paired raw:',p['ok_raw']['candidate_only'],':',p['ok_raw']['baseline_only'])
print('r2:',m['by_role']['r2_call'],'baseline',b['by_role']['r2_call'])
PY
```

Команда 3 — negative controls validator; оба обязаны завершиться `rc=1`:

```bash
cd /home/roman/jev-slm
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import subprocess, sys
for kind in ('truncated','duplicate'):
    path=f'reports/wow-v4-repro-hardening/negative-{kind}.jsonl'
    p=subprocess.run([sys.executable,'reports/validate_wow_strong_examples_20261221.py',path],
                     capture_output=True,text=True)
    print(kind,'rc=',p.returncode,';',p.stderr.strip().splitlines()[-1])
    assert p.returncode == 1, (kind,p.returncode)
PY
```

Команда 4 — fail-closed просмотр offer-36 только при наличии фактического JSON;
она ничего не вычисляет и не заполняет слот автоматически:

```bash
cd /home/roman/jev-slm
test -f reports/wow-v4-fresh-eval-20261221.json && \
sha256sum reports/wow-v4-fresh-eval-20261221.json && \
PYTHONDONTWRITEBYTECODE=1 python3 -m json.tool reports/wow-v4-fresh-eval-20261221.json
```

## Q&A — 10 жёстких вопросов

### Q1. «Это свежая генерация?»
Нет. Три показанных raw сохранены 2026-12-18; живой запуск повторно проверяет их
scoring и целостность. Fresh-результат допустим только в слоте offer-36 после
фактического inference и проверки артефактов; сейчас он не заполнен.

### Q2. «98,47 % — независимый holdout?»
Нет. Это historical development/selection fixture на 131 задаче с near-duplicates
и selection bias. Рядом обязателен raw exact 87,02 %; свежей генерализации из этой
таблицы не следует.

### Q3. «Где внешний SOTA baseline?»
Его нет на этом suite. Сравнение только с internal SFT baseline; база 0/131 не
заменяет сильный внешний baseline. Победа над внешними моделями не заявляется.

### Q4. «Три показанных примера и шесть PASS — cherry-picked?»
Да, deliberately selected positives. Validator доказывает byte-exact provenance,
строгий JSON и исходный `sim.verify`, но не частоту успеха. Частота показана отдельно
на historical 131, а её смещения названы явно.

### Q5. «Почему think-stripped выше raw?»
Это отдельный протокол удаления `<think>`; 27 ответов содержат think. Поэтому raw
114/131 и stripped 129/131 нельзя смешивать или выбирать только более красивый.

### Q6. «Cascade — честное сравнение и реальная экономия?»
Это отдельный prefill-thinkeval на том же carve-out, три seeds, с сохранёнными
per-task predictions и paired bootstrap. 51/131 — доля model calls только здесь;
свежий перенос, accepted-task экономия и serving-стоимость ещё не доказаны.

### Q7. «Looped-механика дала 98,47 %?»
Нет. Historical SFT soup3 и post-loop step1880 — разные evidence tracks. Для
post1880 role quality `NOT_MEASURED`; k=2 не доказал CE-улучшение, k=4 хуже.

### Q8. «Что доказано про KDA, MLA, AttnRes и nGPT?»
Исполнимость конфигурации и общие прогоны, не отдельный вклад компонентов. Нужны
обученные ablations; Recall/cross-loop требуют full BPTT, nGPT здесь не оценён.

### Q9. «Где production TTFT/p99, concurrency и деньги?»
Их нет. CPU forward timings и GB10 training memory/step-time не равны serving или
TCO. Эти измерения вынесены в следующий гейт вместе с $/accepted task.

### Q10. «Рой настоящий, а offer-39 успешно claimed?»
Board-протокол и findings настоящие, но atomic claim offer-39 отклонён: профиль
`demo-v4` не зарегистрирован. Работа выполнена по явному назначению родителя;
profiles не менялись, успешный claim не заявляется.

## Протокол Board offer-39

Первый вызов: `swarm_board_claim(from="demo-v4", task="wow-v4-demo")`.
Фактический ответ: `config: агент 'demo-v4' не зарегистрирован в profiles.yaml`.
Это зафиксировано как отказ, не как успешный claim. Продолжение — только по явному
поручению родительского агента и в границе одного файла.

Board finding: **`finding-71`**, опубликован `demo-v4` с evidence
`file:reports/wow-v4-demo-director.md`; идентификатор возвращён Board, не присвоен
вручную.

## Источники

- `reports/axiom-architect-demo-v3-20261221.md:18-91` — три сохранённых примера,
  live validator и negative controls состава набора; `:93-122` — historical SFT;
  `:124-171` — cascade, 199M и looped negative control.
- `reports/validate_wow_strong_examples_20261221.py:103-125` — byte-exact source
  equality и `sim.verify`; `:140-170` — ровно шесть канонических записей и дубли.
- `reports/wow-role-eval-20261221.json` и
  `reports/wow-role-eval-20261221-paired.json` — raw/stripped и paired summary.
- `training/results/hybrid_router_v2_soup3_3seed.md:15-25,27-44` — политика v2,
  протокол, 51/131 model calls и paired CI.
- `reports/wow-ab-architecture-20261221.json` — `post1880_l128_n32` и
  `cost_memory_gb10_training_existing` для CE/warm-time и training resources.
- `reports/wow-v4-repro-hardening.json:122-174` — два positive runs;
  `:175-226` — фактические `rc=1` для truncated/duplicate.
- `.arch/swarm/board.json:1625-1638` — постановка и критерии offer-36;
  `:1670-1681` — постановка offer-39.

## Проверка подготовки

Фактически выполнены при подготовке: canonical validator — **rc=0, 6/6 PASS**;
команда чтения summary — **rc=0**, значения совпали с таблицей; обе команды
negative controls — **truncated rc=1** и **duplicate rc=1** с ожидаемыми
AssertionError. Это проверка сценария и сохранённых артефактов, не fresh eval и
не независимая приёмка модели. Итог документа: **PASS (self-graded)**, статус
остаётся `auditor_draft`.
