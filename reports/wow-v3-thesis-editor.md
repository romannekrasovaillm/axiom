# AXIOM wow v3 — тезис для архитекторов, редакторская версия

**Статус:** `auditor_draft`, adversarial thesis editing по `offer-32`.
Источник композиции — `reports/axiom-architect-wow-v2-20261221.md` и связанные
wow-отчёты. Новые обучение, model inference и production-замеры не выполнялись.
Редактор дважды запустил существующий validator сохранённых примеров: оба
процесса завершились `rc=0`, каждый дал `6/6 PASS`.

**[ДОПУЩЕНИЕ] граница слова «доказано»:** ниже оно означает «подтверждено
указанным артефактом в его явно названной области», а не независимую приёмку,
fresh generalization или готовность к эксплуатации. Разные evidence tracks не
склеиваются в результат одной модели.

## Редакторская позиция

**Рекомендуемый заголовок:**
**«AXIOM: проверяемый каскад правил и 199M-модели; historical SFT-сигнал есть,
польза looped compute и свежая генерализация ещё не доказаны».**

> Сильная сторона AXIOM — не список новых слоёв, а solution-контур, в котором
> детерминированные правила, модель и машинный verifier имеют разные роли.
> Historical SFT показывает большой парный сигнал на development fixture,
> cascade в отдельном протоколе улучшает тот же carve-out, а variable-k честно
> пока остаётся измеренным negative control. Следующий качественный результат
> должен быть получен на frozen source-disjoint predictions, а не на новом отборе
> удачных примеров или усилении риторики.

## Evidence tracks, которые нельзя смешивать

| Track | Объект и протокол | Допустимый вывод |
|---|---|---|
| **E1. Historical SFT** | `deep1665-soup3-1463-tokDS`; 131 development/selection task; greedy generations 2026-12-18, reverify 2026-12-21 | Внутренний recipe/verifier signal; не качество текущего looped R5 и не fresh holdout (`reports/wow-role-eval-20261221.json:77-97`) |
| **E2. Hybrid cascade** | Три soup3 seeds, отдельный `prefill-thinkeval`, тот же carve-out, сохранённые per-task predictions | Системный сигнал rules+model; проценты не смешивать с основным SFT protocol (`training/results/hybrid_router_v2_soup3_3seed.md:5-25`) |
| **E3. Selected examples / repro** | Шесть deliberately selected positives, повторный `sim.verify`; локальный аудит девяти артефактов | Целостность сохранённых ответов и повторяемость проверки; не средняя вероятность успеха и не fresh generation (`reports/validate_wow_strong_examples_20261221.py:90-99`, `reports/wow-v2-repro-audit.md:10-16`) |
| **E4. Elastic-k** | Post-loop step1880, CPU fp32, 32 общих окна ×128; отдельно pre-loop step1730 | Same-checkpoint regression/negative control; eval slice имеет train overlap (`reports/wow-ab-architecture-20261221.json:18-51`) |
| **E5. GB10 loadtest** | Training, TBPTL-1, random tokens, `seq_len=8192`, `micro_batch=1` | Resource trade-off в конкретном loadtest; не inference memory, serving latency или TCO (`reports/wow-ab-architecture-20261221.json:89-97`) |
| **E6. Architecture config** | 199M config: KDA/MLA, AttnRes, `2+4+2`, TBPTL-1 | Карта реализованных механизмов; не изолированный вклад компонентов (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:79-85`, `:107-128`) |
| **E7. Source-disjoint asset** | 486 pairs, audit PASS; dev=446, test=40 из 8 records/4 groups | Подготовленный eval asset; не результат, пока нет frozen predictions (`reports/r5-source-split-audit.json:7-24`, `reports/r5-source-split-build.json:1-13`) |

## Формулировки для архитекторов

1. **Главный результат — архитектура размещения модели, а не одиночный accuracy.**
   > «В отдельном prefill-thinkeval протоколе на 131 задаче rules+model cascade
   > повысил mean accuracy с 0,954 у model-only до 0,987; парная разница к
   > лучшему из rules/model — +3,3 п.п., 95% CI [+1,5; +5,1]. Модель вызывалась
   > лишь для 51/131 задачи (38,9%): правила и управляемый abstain не заменялись
   > генерацией. Это сильный системный сигнал на том же carve-out, а ещё не
   > доказательство стоимости accepted task или работы на свежих источниках».
   
   Свидетельства: три seeds и paired bootstrap по задачам —
   `training/results/hybrid_router_v2_soup3_3seed.md:5-25`; сводная строка —
   `training/results/hybrid_router_v2_soup3_3seed.md:44`. Доля вызовов модели
   сама по себе не является экономией: стоимость правил, verifier и rejected
   generations отдельно не измерена (`reports/wow-v2-architect-review.md:48-50`).

2. **Historical SFT-сигнал надо показывать как парный эффект и сразу называть его предел.**
   > «На historical development/selection fixture soup3 принят verifier’ом в
   > 129/131 ответов после think-strip против 101/131 у внутреннего SFT baseline;
   > парный исход — 28 исправлений кандидатом и 0 baseline-only. Без косметики
   > raw exact — 114/131 против 92/131, discordant 31:9. Основной разрыв
   > локализован в tool-routing: 98/100 против 70/100; findings и contracts у
   > обеих веток уже 16/16 и 15/15. Это сигнал обучаемости машинно проверяемым
   > контрактам, не универсальное “понимание архитектуры” и не fresh-holdout».
   
   Свидетельства: `reports/wow-role-eval-20261221-paired.json:2-18`,
   `reports/wow-role-eval-20261221.json:5-21`, `:31-52`. Обязательные оговорки:
   90 уникальных normalized prompts, near-duplicates, selection bias, выбранный
   лучший seed и только внутренний baseline (`reports/wow-role-eval-20261221.json:77-83`).

3. **Проверяемость здесь сильнее витрины, но только если не называть её fresh generation.**
   > «Шесть отобранных положительных примеров связывают prompt/raw/expected с
   > первичными eval-строками и повторно проходят исходный `sim.verify`: 6/6 PASS
   > в обоих запусках редактора. Независимый аудит также подтвердил целостность
   > 9/9 перечисленных локальных артефактов и fail-closed negative controls.
   > Это доказательство целостности и повторяемости проверки неизменных данных,
   > а не частота успеха, не свежий inference и не самодостаточный reproduction
   > bundle».
   
   Validator действительно проверяет byte equality, strict JSON после
   think-strip и исходный verifier (`reports/validate_wow_strong_examples_20261221.py:103-125`,
   `:140-151`). Аудит: `reports/wow-v2-repro-audit.md:12-16`, `:32-40`.
   При этом основной manifest содержит masked SHA-prefixes, а model manifest,
   fixture tree и первичные repeat-inputs не закрыты полной цепочкой —
   `reports/wow-reproducibility-20261221.json:5-23`,
   `reports/wow-v2-repro-audit.md:95-124`.

4. **Variable-k доказан как исполняемый механизм; дополнительные проходы пока не доказали пользу.**
   > «На post-loop step1880, 32 общих CPU-окна ×128 tokens, k=2 дал
   > ΔCE=-0,01419 с 95% CI [-0,02925; +0,00052], то есть улучшение не установлено;
   > k=4 ухудшил CE на +0,07120 [+0,04501; +0,09826] и стоил 2,50× warm time.
   > k=4 не promotion/default candidate. Это same-checkpoint regression на срезе
   > с 12-gram train overlap 0,978–0,996, а не ролевое качество или holdout».
   
   Свидетельства: checkpoint identity и статус intermediate —
   `reports/wow-ab-architecture-20261221.json:26-32`; данные и overlap — `:40-51`;
   CE/CI/time — `:64-76`; R5 role quality `NOT_MEASURED` — `:99`.

5. **Почти плоская training memory — инженерный trade-off, а не “бесплатная глубина”.**
   > «В сохранённом GB10 training loadtest с TBPTL-1, seq_len=8192 и
   > micro_batch=1 переход k=1→k=4 изменил peak memory с 8,537 до 8,605 GB
   > (+0,79%), но step time — с 25,095 до 31,442 с (+25,3%). Это полезный
   > resource measurement именно для training; он ничего не доказывает о
   > качестве, CPU/serving memory, TTFT/p99 или полной стоимости».
   
   Первичные величины и random-tokens caveat:
   `reports/wow-ab-architecture-20261221.json:89-97`. Нельзя переносить RSS всего
   процесса на per-arm memory; serving и деньги требуют отдельного протокола
   (`reports/wow-v2-architect-review.md:42-59`).

6. **199M и acronym stack — проверяемая конфигурация, но ещё не архитектурный эффект.**
   > «Config фиксирует 199 464 819 total parameters и 42 789 356 active backbone
   > parameters/token по собственному определению; физически это 8 слоёв
   > `2 input + 4 shared recurrent + 2 output`, 6 KDA + 2 MLA и два AttnRes-блока.
   > Повторяются только четыре core-слоя. MLA использует `attn_dense_reference=true`,
   > поэтому sparse/window serving win сюда не входит. Standard AttnRes не изолирован,
   > Recall/cross-loop AttnRes/nGPT не измерены: это карта гипотез для trained
   > ablations, а не объяснение SFT-прироста».
   
   Свидетельства: размеры и состав —
   `.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:5-7`,
   `:31-32`, `:79-85`; dense reference — `:65`, `:99-102`; loop/TBPTL — `:107-128`;
   статусы измерений — `reports/wow-ab-architecture-20261221.json:60-61`, `:99-101`.

7. **Следующий wow — не новый слоган, а заранее замороженный независимый результат.**
   > «Source-disjoint asset уже подготовлен: 486 pairs, zero overlap по
   > normalized text/source family/source file/record id и audit PASS. Но это ещё
   > не качественный результат: в рассмотренном пакете нет frozen predictions,
   > а test содержит 40 transformed pairs лишь из 8 исходных records/4 groups.
   > Следующий гейт — predictions текущего checkpoint и matched baselines,
   > заранее зафиксированный scorer и per-document/cluster statistics; для
   > confirmatory-вывода нужно больше независимых test groups либо явный
   > exploratory-статус».
   
   Свидетельства: `reports/r5-source-split-audit.json:7-24`,
   `reports/r5-source-split-build.json:1-13`, `:54-78`; тот же пробел отмечен в
   `reports/wow-skeptic-review-20261221.md:67-82`.

## Доказано / не доказано / следующий гейт

| Тезис | Доказано | Не доказано | Следующий гейт |
|---|---|---|---|
| **1. Rules+model cascade** | На том же 131-row carve-out в отдельном prefill-thinkeval: 0,954→0,987; Δ=+3,3 п.п. [+1,5; +5,1]; 51/131 model calls; три seeds (`training/results/hybrid_router_v2_soup3_3seed.md:27-44`). | Fresh/OOD generalization, внешнее преимущество, latency и $/accepted task; проценты нельзя переносить в основной SFT protocol. | Frozen source-disjoint predictions всеми strategies; matched rules/model/hybrid на одних строках; cluster-paired CI; полный serving/cost profile. |
| **2. Historical SFT и routing** | 129/131 против 101/131 после think-strip, paired 28:0; raw 114/131 против 92/131, paired 31:9; r2 98/100 против 70/100 (`reports/wow-role-eval-20261221-paired.json:2-18`). | Fresh generation, независимый holdout, OOD, внешний baseline, перенос на looped R5, общее «понимание архитектуры». Near-duplicates и selection bias не сняты (`reports/wow-role-eval-20261221.json:77-83`). | Текущий checkpoint и matched baselines на новых source-disjoint задачах по ролям; raw и think-stripped отдельно; scorer и decoding заморозить заранее. |
| **3. Verifier и воспроизводимость** | Два запуска редактора дали 6/6 PASS; аудит подтвердил 9/9 локальных paths/hashes/sizes, два одинаковых validator stdout и fail-closed controls (`reports/wow-v2-repro-audit.md:12-16`, `:32-40`). | Средняя вероятность успеха, fresh inference, полный train/eval rerun, cross-device determinism, переносимый self-contained bundle. | Закрыть model manifest, fixture tree и repeat-inputs полными SHA/bytes/relative paths; сохранить полные logs/commands; fresh rerun на зафиксированном пакете (`reports/wow-v2-repro-audit.md:95-124`). |
| **4. Variable-k / elastic-k** | Post1880 исполняет k=1/2/4 на общих окнах; k=2 CI включает ноль; k=4 хуже CE и 2,50× warm time; pre1730 — отдельный track (`reports/wow-ab-architecture-20261221.json:53-87`). | Полезность k>1, ролевое качество, generalization, serving; нельзя сравнивать CE разных checkpoint/length как эффект looped-обучения. | Matched pre/post и no-loops arms на clean frozen document-held-out окнах, одинаковые lengths/protocol, per-document CI и generation/role metrics; k=4 не продвигать без выигрыша. |
| **5. Training memory/time** | GB10/TBPTL-1/seq8192/micro_batch1: k=1→4 peak +0,79%, step time +25,3% (`reports/wow-ab-architecture-20261221.json:89-97`). | Качество, retrieval/long-context, per-arm inference memory, TTFT/p99, throughput, GB10-hours всей программы и TCO. | Отдельный процесс на arm, randomized interleave; затем serving TTFT/p50/p99, tokens/s, concurrency и $/accepted task при явном тарифе. |
| **6. KDA/MLA/AttnRes/looping** | Config фиксирует total/active sizes, 6 KDA+2 MLA, два AttnRes-блока, `2+4+2`, TBPTL-1; variable-k исполняется (`.arch-harness/worktrees/axiom-r5-hardening/docs/looped-leg-config.json:79-85`, `:107-128`). | Изолированный вклад механизмов, sparse/1M/KV-cache win, качество Recall/cross-loop/nGPT; dense reference не доказывает sparse serving (`:99-102`). | Отдельные обученные AttnRes-off/no-loops/Recall/cross-loop/nGPT arms при matched data/compute/eval; для full-BPTT extensions свой matched memory control. |
| **7. Source-disjoint evidence** | Asset: 486 pairs, zero-overlap audit PASS; dev=446, test=40 (`reports/r5-source-split-audit.json:7-24`). | Любая accuracy на asset: predictions не представлены; 40 test pairs не равны 40 независимым наблюдениям — только 8 records/4 groups (`reports/r5-source-split-build.json:54-78`). | Заморозить manifest/scorer, получить predictions текущей модели и matched baselines, считать по source clusters; расширить test groups для confirmatory gate либо маркировать exploratory. |

## Что усиливать нельзя без новых доказательств

- Не писать «production-ready», «побеждает внешние LLM/SOTA», «понимает
  архитектуру», «доказанный 1M/sparse/KV-cache win», «бесплатная глубина»,
  «детерминированная модель» или «измеренный TCO». Соответствующих гейтов в
  рассмотренном пакете нет; внутренние baseline и resource multipliers этим не
  заменяются (`reports/axiom-architect-wow-v2-20261221.md:110-148`).
- Не объединять historical soup3, hybrid cascade, pre1730 и post1880 в одну
  accuracy-диаграмму или фразу «одна модель доказала». На каждом экране нужны
  `checkpoint / generation date / code+data IDs / protocol / k / overlap status`.
- Не использовать шесть selected positives как оценку среднего качества и не
  называть запуск validator «живой генерацией». Рядом с каждым PASS показывать
  полный fixture или заранее выбранную выборку и failures.
- Не смешивать step1850 из раннего skeptic review с post1880 из v2 A/B. Для
  основного v3-тезиса выше использованы только явно маркированные post1880
  величины (`reports/wow-skeptic-review-20261221.md:59-65`).

## Фактическая проверка редактора и протокол Board

Команда выполнена дважды из корня репозитория с `PYTHONDONTWRITEBYTECODE=1`:

```bash
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Оба результата: `rc=0`, шесть индивидуальных PASS и финальная строка
`PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify`.
Negative controls в этой работе не повторялись; их результат cited только из
`reports/wow-v2-repro-audit.md:32-40`. Новые generation/training не запускались.

Первым действием был вызван
`swarm_board_claim(from="thesis-editor", task="wow-v3-thesis")`; Board отклонил
claim: `агент 'thesis-editor' не зарегистрирован в profiles.yaml`. Работа
выполнена по прямому поручению родителя в границах единственного разрешённого
файла; `profiles.yaml` не изменялся, успешный claim не заявляется. Описание и
acceptance offer-32 — `.arch/swarm/board.json:1519-1530`.
Итог опубликован на Board как `finding-68` с
`evidence=file:reports/wow-v3-thesis-editor.md`.

## Прочитанная связанная редакционная база

- Основной v2: `reports/axiom-architect-wow-v2-20261221.md`.
- Связанные v2: `reports/axiom-wow-swarm-v2-20261221.md`,
  `reports/wow-v2-thesis-editor.md`, `reports/wow-v2-architect-review.md`,
  `reports/wow-v2-repro-audit.md`, `reports/wow-v2-demo-director.md`,
  `reports/wow-skeptic-review-20261221.md`.
- Параллельный сценарий v3: `reports/wow-v3-demo-director.md`; числовые claims
  выше сверены не с ним, а с первичными JSON/MD, перечисленными у каждого тезиса.

**Итог:** публиковать сильный, но узкий системный тезис: проверяемый каскад и
historical paired SFT-сигнал уже есть; looped quality, fresh source-disjoint
результат, вклад отдельных механизмов и эксплуатационная экономика остаются
следующими гейтами, а не достигнутыми результатами.
