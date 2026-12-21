# AXIOM wow v3 — 5-минутное демо для архитекторов (2026-12-21)

Формат: **сохранённые реальные генерации + живой verifier + Board-рой**.
Это не fresh inference и не production. Полный разбор:
`reports/axiom-architect-wow-v3-20261221.md`; протокол роя:
`reports/axiom-wow-real-swarm-20261221.md`.

На каждом слайде отмечать: `checkpoint / dataset / protocol / generation date`.
Raw exact и think-stripped не смешивать.

## 0:00–0:20 — что будет показано

На экране: `route → finding → contract → verifier`.

Говорим: «Сначала три наблюдаемых действия и их машинная проверка, затем цифры,
архитектура и negative control. Не будет fresh-generation или production-claims».

## 0:20–0:45 — 1. Маршрут: `fitness_check`

Показать сырой сохранённый ответ `route-distractor-fitness-check`:

```text
Записки docs потом; быстрая статическая проверка правил репозитория.
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

Говорим: «Модель выбрала быструю статическую проверку, путь и булев
`no_exec=true`. Это маршрут к инструменту, а не выполнение проверки моделью».

Почему важно: роль tool-routing — главный измеренный эффект SFT:
**98/100 против 70/100** у baseline.

## 0:45–1:10 — 2. Finding: файл, строка, цитата, severity

На экране fixture `ARCHITECTURE-SPINE.md:6–7` и сохранённый raw:

```text
6→- Rule:
7→- [ADOPTED]
```

```json
[{"file":"ARCHITECTURE-SPINE.md","line":6,
  "quote":"- Rule: \n- [ADOPTED]","severity":"error",
  "finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

Говорим: «Verifier проверяет не красоту текста, а множество findings, точные
file/line/quote, severity, формат id и comment. Это синтетическая fixture,
не свободный аудит настоящего ADR».

## 1:10–1:30 — 3. Decision contract

На входе маркеры `AS-1`, `Q-1`, `ADR-777`, `status=complete|partial|blocked`.
Сохранённый raw `contract-id-lists`:

```json
{"assumptions":["AS-1"],"open_questions":["Q-1"],
 "status":"partial","conflicts_with_prior_decisions":["ADR-777"]}
```

Говорим: «Модель извлекает решение в типизированный контракт, который можно
проверить кодом, а не оценивать на глаз».

## 1:30–1:50 — живой verifier

Выполнить:

```bash
cd /home/roman/jev-slm
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Ожидаемый итог:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Говорим: «Это не inference. Validator сверяет prompt/raw/expected с первичными
артефактами и вызывает исходный `sim.verify`. Примеры deliberately selected
positive — не средняя частота».

**Новое в v3:** рой нашёл fail-open — раньше усечение и дубли проходили. Теперь
требуется точный канонический набор из 6 примеров и уникальность ключей:

```text
truncated_3 → rc=1: expected exactly 6 examples, got 3
duplicate_6 → rc=1: duplicate examples ... must be unique
```

## 1:50–2:30 — масштаб historical SFT-результата

На экране таблица **soup3 / internal SFT baseline**, 131 задача:

| Протокол | AXIOM soup3 | Baseline | Paired |
|---|---:|---:|---:|
| Exact после снятия `<think>` | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

Команда для чтения сохранённых метрик:

```bash
cd /home/roman/jev-slm
python3 - <<'PY'
import json
r=json.load(open('reports/wow-role-eval-20261221.json'))
p=json.load(open('reports/wow-role-eval-20261221-paired.json'))
m,b=r['metrics'],r['baseline']
print('think-stripped:',m['correct_think_stripped'],'/131 vs',
      b['correct_think_stripped'],'/131')
print('raw:',m['correct_raw'],'/131 vs',b['correct_raw'],'/131')
print('paired stripped:',p['ok']['candidate_only'],':',p['ok']['baseline_only'])
print('paired raw:',p['ok_raw']['candidate_only'],':',p['ok_raw']['baseline_only'])
print('r2:',m['by_role']['r2_call'],'baseline',b['by_role']['r2_call'])
PY
```

Говорим: «Это development/selection fixture с near-duplicates и selection
bias, не независимый holdout. Прирост прежде всего в tool-routing; raw и
think-stripped показываем вместе. Внешнего SOTA baseline нет».

## 2:30–3:05 — главный архитектурный результат: cascade

На экране схема:

```text
запрос → rules_baseline
           ├─ exact/template/r4/r9 → детерминированный ответ
           ├─ abstain              → управляемый отказ
           └─ inferred/no_match    → AXIOM → verifier
```

Факты из `training/results/hybrid_router_v2_soup3_3seed.md`, отдельный
prefill-thinkeval, три seeds:

- model-only **0,9542** → cascade v2 **0,9873**;
- paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
- **62 rules / 18 abstain / 51 model calls**.

Говорим: «Вот почему это архитектура, а не просто LLM: модель нужна только в
38,9 % задач. Это не доказанная экономия accepted task и не fresh holdout;
по seeds эффект неоднороден».

## 3:05–3:35 — что физически внутри 199M

- **199 464 819 total params**, active backbone/token 42 789 356;
- KDA+MLA, **2 input + 4 shared recurrent + 2 output**;
- повторяются только 4 core-слоя, k=1/2/4 на общих весах;
- 2 standard AttnRes-блока; TBPTL-1 отсекает градиент ранних проходов.

Говорим: «KDA proof идёт через chunked path; MLA здесь dense oracle и кэширует
up-projected K/V. AttnRes additive, O(L²d), вклад не изолирован. Это карта
механизмов, не ablation-доказательство. Historical soup3 и post-loop step1880 —
разные evidence tracks».

## 3:35–4:05 — negative control: looping не продаём как магию

Post-loop step1880, один checkpoint, CPU fp32, 32 окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | [−0,02925; +0,00052] | 1,51× |
| 4 | +0,07120 | [+0,04501; +0,09826] | 2,50× |

Говорим: «k=2 не доказал улучшение, k=4 хуже и дороже. Это CE regression на
pretrain-срезе, не SFT role accuracy; k=4 не default».

Отдельная строка: GB10 training loadtest, TBPTL-1 — **memory +0,79 %**, но
**step time +25,3 %**. Это не serving и не TCO.

## 4:05–4:35 — воспроизводимость и настоящий рой

Показать `reports/axiom-wow-real-swarm-20261221.md` и
`reports/wow-v3-repro-audit.md`:

- 4 Board offers `offer-32…35`, 4 независимых исполнителя, все done;
- Board findings `finding-67/68/69` и architecture announce;
- 9/9 перечисленных артефактов: полные SHA-256 и размеры совпали;
- validator дважды 6/6 PASS; negative controls raw/PASS `rc=1`;
- **дополнительно исправлены fail-open truncated/duplicate**.

Честная оговорка: Board отклонила atomic claims — исполнителей нет в
`profiles.yaml`. Offers остаются `open`; работа назначена координатором,
результаты опубликованы на Board. Успешный claim не заявляем.

Формулировка: «Воспроизведены артефакты и scoring, а не fresh generation или
полный training rerun».

## 4:35–4:55 — следующий гейт

```text
486 source-disjoint pairs / audit PASS
→ frozen predictions + matched baselines
→ per-document/cluster paired statistics + полные manifests
→ pinned verifier в detached worktree
→ serving TTFT/p50/p99, concurrency и $/accepted task
```

Уточнение: test пока только 40 пар из 8 records/4 groups; predictions ещё нужны.

## 4:55–5:00 — финал

> «Сильный результат — не «модель понимает архитектуру», а проверяемый слот
> 199M-модели в контуре: маршруты, findings, контракты. Cascade показывает,
> как правила и модель делят работу. Looped-часть честно остаётся исследованием.
> Следующий шаг — независимые данные и serving, а не ещё один отбор красивых
> ответов».

## 10 жёстких вопросов

**1. «98,47 % — независимый holdout?»**  
Нет. Development/selection fixture, 131 строка, near-duplicates и selection
bias. Raw exact — 87,02 %; обе метрики показаны.

**2. «Где внешний SOTA baseline?»**  
Его нет на этом suite. Только internal SFT baseline и база 0/131; победу над
внешними моделями не заявляем.

**3. «Шесть примеров cherry-picked?»**  
Да. Но prompt/raw/expected сверены с первичными источниками, validator strict;
частоту показывает отдельная таблица 131 задачи.

**4. «Это свежая генерация?»**  
Нет. Raw сохранены 2026-12-18; 2026-12-21 повторно проверен scoring. Validator
inference не запускает.

**5. «Почему think-stripped выше raw?»**  
Это отдельный протокол удаления `<think>`; 27 ответов содержат think. Поэтому
raw 114/131 всегда рядом со stripped 129/131.

**6. «Looping дал эти проценты?»**  
Нет. Historical soup3 и post-loop step1880 — разные evidence tracks; для
post1880 role quality `NOT_MEASURED`.

**7. «Что доказано про KDA/MLA/AttnRes/nGPT?»**  
Исполнимость конфигурации и общие прогоны, не отдельный вклад. Нужны обученные
ablations. Recall/cross-loop требуют full BPTT; nGPT не оценён.

**8. «Cascade — это честное сравнение?»**  
Это отдельный prefill-thinkeval на том же carve-out, три seeds. Правила и
модель измерены раздельно и вместе; перенос на новые источники ещё нужен.

**9. «Где production TTFT/p99 и деньги?»**  
Их нет. Есть CPU forward timings и GB10 training memory/step-time. Полный TCO,
concurrency и $/accepted task отдельно не измерены.

**10. «Рой настоящий или просто название?»**  
Настоящий Board-протокол: offers `offer-32…35`, назначенные роли, 4 фоновых
исполнителя, Board findings `67/68/69` и architecture announce. Claims были
отклонены из-за отсутствующих profiles — это тоже записано, не скрыто.

## Материалы

- `reports/axiom-architect-wow-v3-20261221.md` — полный разбор;
- `reports/axiom-wow-real-swarm-20261221.md` — Board и исполнители;
- `reports/wow-v3-architect-review.md` — независимый architecture review;
- `reports/wow-v3-repro-audit.md` — аудит воспроизводимости;
- `reports/wow-v3-thesis-editor.md`, `reports/wow-v3-demo-director.md`.
