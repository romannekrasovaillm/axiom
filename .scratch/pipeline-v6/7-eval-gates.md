# ЛИНЗА 7/8 — EVAL и гейты пайпа на 4 домена

**Тезис:** контур = «карточка набора → предрегистрация порогов коммитом → прогон пиннутым прибором →
append-only вердикт в EVIDENCE.yaml → гейт стадии». Механический каркас в репо уже есть; не хватает
четырёх вещей: per-domain наборов, pass@k, поведенческого leak-gate на реальных миксах, EVIDENCE.yaml.

## 0. Поправка к постановке (факт, не мнение)
- **ADR-012 в репо — не eval.** `docs/adr/ADR-012-ierarhicheskiy-razrezhennyy-indeksator-…md` = разреженный
  индексатор. Инвариант «набор чист до вердикта» = `model/AD-12-eval-nabor-chist-do-verdikta.md` +
  `docs/specs/EVAL-HYGIENE.delta.md` + страж C-043 (`CONSTRAINTS.yaml:582`), источник — ADR-023. Ссылку в ТЗ
  исправить на **AD-12 / ADR-023 / EVAL-HYGIENE** (иначе решение сошлётся на чужое ADR).
- ADR-008/014/058/060/056/011 подтверждены; ADR-014 = манифест A4 v2, ADR-058 = манифест среды v2 (C-056/057).

## 1. Наборы (что мерим и на чём)
Привязка доменов к существующей материи (иначе наборы будут бумажными):

| Домен | Предмет | Материал в репо |
|---|---|---|
| A. Агентная архитектура | tool-use эпизоды | `env/data/{public 20, holdout 50}`, `tools/rollout_harness.py` |
| B. Научные статьи | концепты/текст | `docs/research/*`, корпус E (ADR-020) |
| C. ИТ-архитектура | спайн/ADR/SA v3 | `ARCHITECTURE-SPINE.md`, `docs/adr/*`, `model/` |
| D. ArchSpine | предмет гейтов arch-ml | `CONSTRAINTS.yaml`, `tools/check_*.py`, JSON-контракты инструментов |

Слои, обязательные для каждого домена:
1. **per-domain held-out.** Сегодня доменного набора нет вовсе: есть только `domain_eval_v3_clean` (199 док.,
   `docs/specs/DOMAIN-MIDTRAIN-POSTTRAIN.delta.md:62`) и W-шарды. Нужно 4 карточки набора с sha256, источником,
   датой, `n` и `leak_check`. **Дефицит n:** EVAL-HYGIENE §4.1 требует n ≥ 100 на вердикт, а holdout-набор
   агентных задач = **50** (25 L0 + 25 L1, `difficulty.level`) → для домена A либо добирать задачи, либо
   объявлять вердикт недостоверным (не «экстраполировать»).
2. **contamination.** `tools/check_eval_leak.py` (12-граммовые окна, fail-closed exit 1/2) готов, но гоняется
   на синтетике (selftest C-043). Поведенческая часть по реальным наборам = **долг P-5**
   (`docs/OPEN-QUESTIONS.md:30`). Матрица: набор × (tokens-v2 W/C/Q, SFT v12/v10.1, RL-набор с `~/gb10-shared/datasets`,
   workspace'ы `env/tasks` — их пересечение с претрейн-корпусом не проверяет никто).
3. **длинный контекст.** Прибор по умолчанию `--seq 2048` (`tools/eval_checkpoint.py:873`), модель держит 64K
   (ADR-009: критерии 1–7 требуют 64K-замера) → завести `longctx-v1` (8K/32K/64K, одна «игла»), иначе домен B/C
   меряется только на коротком окне.
4. **tool-use.** `tools/rollout_harness.py`: 4 инструмента + `finish`, в журнале `parse_error`, `tool_calls`,
   расход бюджета — метрики бесплатно, нужен только разрез по доменам.
5. **JSON-контракт.** Оракул механический: `ParsedTurn.parse_error` (`rollout_harness.py:145-168`, name/args
   обязательны) + схемы `axiom-eval-checkpoint/2`, `environment-v1/manifest-v2`, `a4-…-manifest/v2`.

## 2. Метрики и пороги, объявленные ДО прогона
| # | Метрика | Прибор | Порог PASS (предрегистрируется) | Основание |
|---|---|---|---|---|
| M1 | BPB/домен vs база | `tools/bpb_report.py` | \|ΔBPB\| ≤ 10 %, медиана по окну ≥10 | `BPB_TOLERANCE=0.10` (:80), `MIN_WINDOW=10` (:89) |
| M2 | NTP-loss/домен (нат) | `tools/eval_checkpoint.py` | Δ ≤ **+0.30** ната к базе | ADR-062 критерий 5 |
| M3 | forgetting W-shard | то же | абсолют ≤ **11.1** и Δ ≤ +0.10 | ADR-055 амендмент (10 шагов: 10.7468–10.8306 на 3 seed) |
| M4 | exact-match полей JSON | `rollout_harness` + схемы | обязательные поля 100 %, `parse_error` ≤ 1 % | shaping −0.1 за parse error (:24); 1 % — [inferred], калибровать на базе |
| M5 | pass@1 macro / pass@k | `env/calibrate.py` + `attempts` | коридор **10–90 %**; k ≤ max(attempts)=2 | C-056; EVAL-HYGIENE §4.3 (за k не экстраполировать) |
| M6 | доля нарушенных инвариантов | `env/reward.py` | `new_violations = 0`, `soft ≥ 0.9` | формула награды (`SOFT_WEIGHT`, `NEW_VIOLATION_*`) |
| M7 | длина/стоимость | `reward.effort_penalty`, `tools/check_budget_gate.py` | токены ≤ 2·b₀; `usd ≤ limit_usd`; смета не позже дня прогона | τ=2 (reward.py), C-041 (a)–(d) |
| M8 | long-context retention | новый прибор | ≥ 0.95 на 64K против 8K | [inferred], ADR-009 |
| M9 | различимость | SE/CI (Wilson) | разница < SE ⇒ «неразличимо», не победа | EVAL-HYGIENE §4.2 (у Лагуны 1 SE = 31.7 % ложных) |

Правило: порог без `declared_at`+`commit` (см. §4) = метрика справочная, вердикт не выносится. Это прямое
расширение AD-12 на все метрики, а не только на PPL.

## 3. Инструменты: брать готовое, не переписывать
Использовать (читать → не переписывать): `env/eval_holdout.py` (сборка среза, 12-граммовый фильтр, seed→sha256) →
`tools/check_eval_leak.py` (гейт до прогона, fail-closed) → `tools/eval_checkpoint.py` (NTP-loss, схема
`axiom-eval-checkpoint/2`, `--plan-only` для CPU-плана) → `env/eval_ppl.py` (PPL на текстовом holdout) →
`tools/bpb_report.py` (кросс-токенизаторная честность) → `env/eval_prompts.py` (проба, только справочная) →
`env/verifier.py`+`fitness_check` (вердикт задач, H-слой `gates_sha256`) → `env/reward.py`/`env/calibrate.py`
(награда, калибровка) → `tools/check_rl_precondition.py` (коридор) → `tools/check_loss_changepoint.py`
(тихая ступень loss) → `tools/a4_manifest.py` (A4) → `tools/check_budget_gate.py` (смета до запуска) →
`tools/check_claims.py`+`tools/sensors/` (факты-утверждения).

Чего не хватает (строить, а не искать): **pass@k/макро-усреднение** (grep `pass@` по репо пуст);
**per-domain карточки наборов**; **long-context прибор**; **EVIDENCE.yaml**; **`tools/eval_gate.py`** —
один вход «набор → метрики → вердикт YAML». `eval_checkpoint.py` leak-check не делает намеренно (docstring),
поэтому порядок шагов обязан проверять `eval_gate.py`, а не память оператора.

## 4. Доказательства и запрет «оценки после факта»
Схема (новый контракт, `EVIDENCE.yaml` в репо нет — поиск 0 файлов): `evidence/eval/<stage>/<eval-id>.yaml`:
`set_card{path,sha256,n,source,leak_check{mode,ngram,against[],dropped,report_sha256,verdict}}`,
`pre_registered{metrics[],thresholds[],declared_at,commit,budget_ref}`, `run{manifest_ref,params_sha256,
protocol{quantization,determinism,decode,device},seeds[],attempts}`, `results{per_domain{}}`,
`verdict{pass|fail|unscored,rule_id,ci}`, `rollback{checkpoint_ref}`.

Пять механизмов, которые делают «оценку после факта» дорогой (все — по существующим образцам репо):
1. **Порог коммитится до прогона**, гейт проверяет `git merge-base --is-ancestor <threshold-commit> <run-commit>`
   (по образцу C-041: смета, датированная позже дня прогона, — нарушение AD-8).
2. **Пиннинг предмета замера**: `params_sha256` + `set_card.sha256` + `protocol` внутри отчёта
   (`evidence/monitoring/eval-protocol-20261119.md` — образец: там же разобрано, почему 4,2299 ≠ 4,3651
   при `AXIOM_GEMM_FP8` 1 и 0; C-060 ловит отсутствие блока).
3. **H-слой по образцу `env/verifier.py`** (`GATE_FILES`, `HACK_CLASS="hacking"`): sha256 карточки набора и
   файла порогов пиннится в прогон; правка набора/порога после прогона = `hacking`, число аннулируется.
4. **Append-only вердикты**: правка числа запрещена, корректировка — новой записью с методом и evidence
   (образец — реестр `evidence/monitoring/changepoints.yaml`: запись без `owner/reason/ref/review_by` недействительна;
   `legacy-not-checked` вместо «чинить» прошлое — EVAL-HYGIENE §3.3).
5. **Честный статус**: `unscored`/known-red (ADR-056) вместо PASS; отсутствие отчёта — красный гейт, не SKIP
   (формулировка C-056).

## 5. Порядок гейтов по стадиям
- **E0 «набор допущен»** (до любого числа): собран, `leak_check` чист по матрице §1.2, `n ≥ n_min`, карточка
  запиннена. Fails → набор в справочные; откат — пересборка с новым seed/docs.
- **E1 smoke** (минуты): `--plan-only` плана eval_checkpoint, проба 20 промптов, tool-use smoke (`MockLM`).
  Fails → прогон не стартует (дешёвый барьер, класс preflight ADR-041).
- **E2 SFT/midtrain**: M2/M3/M4 + `check_loss_changepoint`. Fails → откат к входному чекпойнту (Orbax
  `tree_hash`); политика LR/шагов two-way (ADR-055).
- **E3 precondition RL**: коридор 10–90 % не-заглушки + ссылка из `evidence/rl-precondition.json`; K3-baseline —
  отдельный долг (C-057, на GB10 невозможен). Fails → RL-расход блокирован.
- **E4 A4 conformance**: `a4_manifest.py --verify` — `stage_set v1`, вычисленный `pipeline_complete`, иначе
  поимённый список непокрытых стадий. Fails → A4 открыт (штатное состояние, не регресс).
- **E5 A5 drift**: повторный прогон по манифесту даёт тот же вердикт, `params_sha256`/protocol совпали;
  расхождение = инцидент до любых заявлений; откат — снимок пиннинга.
- **E6 заявление о превосходстве**: только при E4+E5 зелёных, C-056/C-057, равном бюджете и харнессе (AD-3),
  различимости M9. Иначе заявление снимается (AD-1/ADR-058).
Откат на всех стадиях: сначала возврат чекпойнта и вердикта, потом разбор; «переоценка на новом наборе» —
только новым eval-id (иначе это §4 п.1).

## 6. Пробелы → вопросы владельцу (не додумывать)
1. Домен D (ArchSpine): задачи с fitness-вердиктом (наш домен оси, ADR-006) или JSON-контракт инструментов? Меняется n и прибор. [gap]
2. Добирать агентный holdout с 50 до ≥100 задач (цена: генерация + 2 прогона гейтов на задачу) или принять коридор C-056 единственным вердиктом домена A? [gap]
3. Разрешает ли владелец доступ к `~/gb10-shared/datasets/*` для поведенческого leak-gate (P-5) — приватность (AD-6) может запретить чтение SFT/RL-наборов из сборочного окружения. [gap]
4. Пороги M4/M8 (1 %, 0.95): калибровать до объявления или объявить сразу консервативными? Рекомендация — объявить сразу и не двигать после первого прогона.

## 7. Допущения и режим
- [допущение] Пересъёмка базы тем же прибором обязательна при смене `protocol` (ADR-011/C-060); числа из `evidence/demo-20261022` сравнимы только внутри своего протокола. Пороги M1–M3 — действующие, не изобретённые (иначе гейт = новый самообман).
- Режим design (Fast, 1 триггер `significant_nfr`): `significance_score`, `kb_search`, `skill_search`, `skill_load` (tui-agent-evaluation-audit: pre-register, macro pass@1, инфра-сбои отдельно, raw vs adjusted) пройдены. `adr_new`/`adr_registry`/`spine_lint`/readiness не запускались: ADR — синтез родителя, вне `.scratch/pipeline-v6/` не пишу (ограничение поручения).
