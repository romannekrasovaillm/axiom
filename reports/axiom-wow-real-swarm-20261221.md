# Настоящий рой AXIOM wow v3 — Board и исполнители (2026-12-21)

Статус: `auditor_draft` координатора. Запущен **реальный рой через общую Board**:
4 независимых task-offer опубликованы, роли назначены, 4 фоновых исполнителя
запущены через `subagent_run`, все завершились `done`, находки опубликованы на
Board. Новые training/inference не запускались.

## 1. Board: опубликованные задачи и роли

| Offer | Роль | Назначение | Исполнитель | Статус |
|---|---|---|---|---|
| `offer-32` / `wow-v3-thesis` | adversarial | Усилить тезис и матрицу доказано/не доказано | `sa-20261221-134434-08-4064337-2` (`thesis-editor`) | done |
| `offer-33` / `wow-v3-architecture` | adversarial | Senior architecture review | `sa-20261221-134434-09-4064337-2` (`architecture-reviewer`) | done |
| `offer-34` / `wow-v3-repro` | verification | Аудит hashes и повторных проверок | `sa-20261221-134434-10-4064337-2` (`repro-auditor`) | done |
| `offer-35` / `wow-v3-demo` | implementation | Режиссура 5-минутного демо | `sa-20261221-134434-11-4064337-2` (`demo-director`) | done |

Источник Board: `.arch/swarm/board.json`, записи offers `offer-32`…`offer-35`.
Исполнители работали независимо, каждому выделен отдельный файл в `allow_paths`.

**Честная оговорка по claim:** атомарные `swarm_board_claim` были вызваны первым
шагом, но Board отклонила их — исполнители не зарегистрированы в
`.arch/swarm/profiles.yaml`. Профили не менялись. Поэтому offers остаются
`open`; успешный claim не заявляется. Работа выполнена по прямому поручению
координатора, а результаты опубликованы на Board.

## 2. Полученные отчёты и Board-находки

| Роль | Отчёт | Публикация на Board | Ключевой результат |
|---|---|---|---|
| Тезис | `reports/wow-v3-thesis-editor.md` | `finding-68`, evidence `file:reports/wow-v3-thesis-editor.md` | 7 усиленных формулировок, 7 evidence tracks, матрица доказано/не доказано/гейт |
| Архитектура | `reports/wow-v3-architect-review.md` | `announce` от `architecture-reviewer`, evidence `file:reports/wow-v3-architect-review.md` | 4 сильных факта, 7 ограничений, технический разбор KDA/MLA/AttnRes/looping/TBPTL |
| Воспроизводимость | `reports/wow-v3-repro-audit.md` | `finding-69`, evidence `file:reports/wow-v3-repro-audit.md` | 9/9 paths/hashes OK, 2× validator 6/6, найдены 2 fail-open negative controls |
| Демо | `reports/wow-v3-demo-director.md` | `finding-67`, evidence `file:reports/wow-v3-demo-director.md` | Непрерывный тайминг 0:00–5:00, route/finding/contract до метрик, 10 Q&A |

## 3. Что рой добавил нового по существу

### 3.1. Главный системный результат — cascade, а не одиночная модель

`training/results/hybrid_router_v2_soup3_3seed.md`: model-only **0,9542** →
rules+model cascade **0,9873**; paired Δ **+3,31 п.п.**, CI **[+1,53;+5,09]**;
модель вызывается лишь для **51/131** задач. Правила: 62, abstain: 18.

Это не доказанная экономия accepted task и не fresh holdout; по seeds эффект
неоднороден. Но архитектурно это самый сильный рассказ: **модель занимает слот
внутри детерминированного контура, а не заменяет его**.

### 3.2. Historical SFT и routing

`reports/wow-role-eval-20261221-paired.json`: **129/131 против 101/131** после
think-strip, paired **28:0**; raw **114/131 против 92/131**, paired **31:9**.
Прирост локализован прежде всего в r2 tool-routing: **98/100 против 70/100**.
Historical soup3 нельзя приписывать post-loop step1880: role quality там
`NOT_MEASURED`.

### 3.3. Найден реальный дефект доказательной цепочки

`finding-69`: прежний validator проверял только `len(records) >= 3`, поэтому
`truncated_3` и `duplicate_6` (пять уникальных + дубль) ошибочно принимались
с `rc=0`. Подмены raw/expected/prompt/stale machine_check уже отклонялись.

Координатор исправил `reports/validate_wow_strong_examples_20261221.py`:
теперь требуется **ровно 6 канонических примеров**, уникальность и точное
совпадение ключей `(example_id, task_id, row_index)` с `SPECS`.

Повторная проверка координатором:

- оригинальный набор: `rc=0`, **6/6 PASS**;
- `truncated_3`: `rc=1` — `expected exactly 6 examples, got 3`;
- `duplicate_6`: `rc=1` — `duplicate examples ... must be unique`.

Это улучшение сделано именно по находке роя, а не косметика тезиса.

### 3.4. Технические уточнения архитектора

- **KDA:** recurrent state существует, но текущий proof идёт через chunked path;
  streaming/1M-выигрыш этим пакетом не доказан.
- **MLA:** dense reference/oracle; decode кэширует up-projected K/V, не только
  latent — нельзя заявлять доказанную экономию KV-cache.
- **AttnRes:** additive, O(L²d) full form; вклад не изолирован ablation.
- **Looping:** физически `2 input + 4 shared recurrent + 2 output`; повторяются
  только 4 core-слоя, не вся сеть.
- **TBPTL-1:** ранние проходы отрезаны `stop_gradient`; Recall/cross-loop
  AttnRes требуют full BPTT, поэтому memory-result TBPTL на них не переносится.

## 4. Negative control остаётся в пакете

Post1880, 32 окна ×128 tokens:

- k=2: ΔCE = −0,01419, CI включает ноль;
- k=4: ΔCE = +0,07120, CI выше нуля, warm time 2,50×.

k=4 не default. Отдельный GB10 training loadtest: memory +0,79 %, step time
+25,3 %. Это не serving и не TCO.

## 5. Итоговые артефакты v3

- `reports/axiom-architect-wow-v3-20261221.md` — усиленный разбор;
- `reports/axiom-architect-demo-v3-20261221.md` — 5-минутное демо;
- `reports/wow-v3-thesis-editor.md` — редактор тезиса;
- `reports/wow-v3-architect-review.md` — независимый architecture review;
- `reports/wow-v3-repro-audit.md` — аудит воспроизводимости;
- `reports/wow-v3-demo-director.md` — режиссёрский сценарий.

Следующий гейт: frozen predictions на 486 source-disjoint pairs, matched
baselines, cluster statistics и полные manifests. Пока test содержит только 40
пар из 8 records/4 groups, predictions отсутствуют.
