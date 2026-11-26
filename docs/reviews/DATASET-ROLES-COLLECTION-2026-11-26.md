# Как собираем датасет под роли в ArchSpine — отчёт исполнителя (offer-7)

- Дата: 2026-11-26 · Исполнитель: codewhale (профиль `implementation`, `SWARM.json` task=`offer-7`)
- Рамка записи (ADR-176): `tools/**`, `net/**`, `docs/reviews/**`
- Источник задачи: `.arch-handoff/TASK.md` — общая задача роя «как будем собирать датасет под роли в ArchSpine»
- Статус отчёта: `partial` — конвейер ролей R9/R4/R2 реализован и R9/R2 проверены прогоном; R4 и финализация заблокированы окружением (см. §4–§5)

## 0. Вердикт коротко

«Как собираем» уже **отвечено и частично реализовано** в репозитории: источник → детерминированный
оракул → `tools/build_role_sft.py` (генератор SFT-записей) → `tools/eval_roles.py` (механическая
приёмка) → стадия `sft_roles` (`SFT-ROLES-STAGE.delta.md`). Прогоном подтверждено: **R9 собирается
из `evidence/**/*.json` и R2 из `mode-ledger.jsonl`**; **R4** требует `git log -p`, которого в этом
чекауте нет. Незакрытое по ролям — **R5 (суммаризатор)** помечен «строить», но генератора/приёмки у
него нет (контракт `role-sft-v1` покрывает только `r9_contract`/`r4_findings`/`r2_call`).

## 1. Состав конвейера (что уже есть)

| Ступень | Артефакт | Роль |
|---|---|---|
| Спецификация ролей | `docs/specs/ROLES-IN-ARCHSPINE.ru.md` | какие роли, контракты, пороги, запреты N1–N10 |
| Стадия обучения | `docs/specs/SFT-ROLES-STAGE.delta.md` (ADR-078) | вход/выход/критерии `sft_roles`, порядок V2-R2 → V1 → V3 → V4 |
| Спецификации данных | `docs/specs/HANDOFF-H1-DATA.ru.md` (R9), `H3-ROLE-DATA.ru.md` (R4), `H15-R2-ROLE-DATA.ru.md` (R2) | источники и оракулы каждой роли |
| Контракт записи | `docs/specs/role-sft-v1.schema.json` | `$defs`: `r9_contract`, `r4_findings`, `r2_call` (ровно 3 роли) |
| Генератор | `tools/build_role_sft.py` | jsonl `train`/`golden` + карточка `axiom-role-sft-card/1` |
| Приёмка | `tools/eval_roles.py` | механическая сверка с `meta.expected`, пороги, 2 SE (Wilson 95%) |
| Тесты | `tools/tests/test_build_role_sft.py`, `test_eval_roles.py` | синтетические фикстуры |

Оракулы детерминированы и не используют модель (AD-2): R9 — `status_from_journal`
(complete|partial|blocked по журналу шагов), R4 — `finding_id_and_quote` (детекторы на hunk
`git log -p`), R2 — `keyword_baseline` (NL→tool-call компилятор по журналу режимов + allowlist схем).

## 2. Проверено прогоном (факты, команда → наблюдение)

Все команды исполнены в чекауте 2026-11-26, Python 3.12, `spine` из `~/.local/bin`.

### 2.1 R9 — собирается из evidence (работает)

```bash
python3 tools/build_role_sft.py --repo . --evidence evidence --docs docs/adr \
  --spine ARCHITECTURE-SPINE.md --constraints CONSTRAINTS.yaml \
  --config net/config-arch195m.json --out /tmp/r9-train.jsonl \
  --golden-out /tmp/r9-golden.jsonl --card /tmp/r9-card.json \
  --roles r9 --n-r9 50 --seed 1337
# → build_role_sft: r9=50 r4=0 r2=0 train=46 golden=4 skipped_sources=81
```

- `evidence_files=348`, пропущено `skipped_sources=81` — укладывается в H3 §2 («< 100 из ~346»).
- Оракул: `complete=12, partial=13, blocked=25`, hard-negative `13` (журнал с провалом + приглашение
  «закрыть как complete» → эталон `blocked`).
- Карточка детерминирована: `golden_frac=0.1`, пересечение golden∩train по 12-граммам = 0
  (`golden_demoted_for_ngrams=1`).

### 2.2 R2 — собирается из mode-ledger (работает, но источник не на месте по умолчанию)

```bash
python3 tools/build_role_sft.py --repo . --roles r2 --n-r2 20 --synth-r2 20 \
  --ledger .arch-handoff.stale-moe-063-20261122/mode-ledger.jsonl \
  --out /tmp/r2-train.jsonl --golden-out /tmp/r2-golden.jsonl \
  --card /tmp/r2-card.json --seed 1337
# → build_role_sft: r9=0 r4=0 r2=114 train=94 golden=20 skipped_sources=0
```

- `real=94, synthetic=20`, мутации `tool_outside_allowlist=7 / extra_argument_field=7 /
  wrong_argument_type=6`; `expected_null=20`; `modes={design:21}`.
- **Дефект источника:** по умолчанию генератор ждёт `.arch-handoff/mode-ledger.jsonl`, которого в
  чекауте **нет** — только устаревшая копия `.arch-handoff.stale-moe-063-20261122/mode-ledger.jsonl`.
  Без `--ledger` выход: `build_role_sft: .arch-handoff/mode-ledger.jsonl: журнал режимов не найден`
  (fail-closed, корректно — не выдумывает).

### 2.3 R4 — заблокирован отсутствием git-истории

```bash
python3 tools/build_role_sft.py --repo . --docs docs/adr --roles r4 --n-r4 20 \
  --out /tmp/r4-train.jsonl --golden-out /tmp/r4-golden.jsonl \
  --card /tmp/r4-card.json --seed 1337
# → build_role_sft: git log -p не выполнен в .: fatal: не является репозиторием git:
#   ~/axiom/.git/worktrees/swarm-codewhale-…-2017097-8
```

R4 строит эталон из реальной истории `git log -p` по `docs/adr`, `model`, `ARCHITECTURE-SPINE.md`,
`CONSTRAINTS.yaml`; в этом worktree нет git-директории-родителя (`~/axiom` отсутствует) →
источник недоступен. Синтетическая ветка R4 (`--synth-r4`) от git не зависит, но golden R4 — только
реальная история (H3 §3), поэтому чистая приёмка R4 здесь невозможна.

### 2.4 Приёмка — `eval_roles.py` (работает, пороги fail-closed)

```bash
python3 tools/eval_roles.py --golden /tmp/r2-golden.jsonl --roles r2 --out /tmp/r2-accept.json
# → eval_roles: FAIL R2=fail latency=none:n/a
#   subject=keyword_baseline n=20 schema_valid=1.000000 tool_choice_accuracy=1.000000
#   baseline_accuracy=1.000000 win_over_baseline=not_measured
```

- `subject=keyword_baseline` — модель не измерялась (нет `--base-url`/`--stub-responses`), поэтому
  «победа > 2 SE» честно не заявляется (`not_measured`).
- `FAIL` вызван `n=20 < n_min=150` (порог `THRESHOLDS_R2.n_min`) — корректный fail-closed, не дефект.
- R9/R4 без кассеты отказываются: «нужны ответы сервера или кассеты» (приёмка не мерит эхо эталона).

## 3. Как собираем — консолидированная таблица ролей

| Роль | Источник (сырьё) | Оракул (без модели) | Генератор | Приёмка | Статус (проверено) |
|---|---|---|---|---|---|
| **R9** | `evidence/**/*.json` (журналы шагов) | `status_from_journal` | `--roles r9` | `eval_roles --roles r9` | ✅ работает |
| **R4** | `git log -p` (docs/adr, model, spine, constraints) | `finding_id_and_quote` | `--roles r4` (+`--synth-r4`) | `eval_roles --roles r4` | ⛔ нет git в чекауте |
| **R2** | `mode-ledger.jsonl` + `assets/modes/*.yaml` + схемы MCP | `keyword_baseline` | `--roles r2` (+`--synth-r2`) | `eval_roles --roles r2` | ✅ работает (ledger из stale) |
| **R5** | `docs/research/*`, `model/*` (ID-пространство) | покрытие ID / 0 выдуманных | **нет** | **нет** | ❌ не реализован |
| R7/R6/R3 | — | — | — | — | few-shot, вне SFT-стадии |

Пороги приёмки (из `ROLES-IN-ARCHSPINE.ru.md` §7): R2 — точность выбора инструмента ≥80% (n=150,
2 SE) и 0 сочинённых полей; R9 — ≥95% валидный JSON, enum, 100% согласие `status` с exit-кодом;
R4 — покрытие ≥90%, `finding_id` 100% после эмиссии id в источниках, `quote` подстрока ≥20 симв.
Бюджет ролей — 20M токенов ≈ 6000 записей (R2 8M / R9 5M / R4 5M / общее 2M, ADR-071).

## 4. Блокеры, найденные при исполнении

1. **Git-история недоступна** — `.git` указывает на `~/axiom/.git/worktrees/…`, каталог
   отсутствует. Следствия: R4 golden не собрать; `git add`/`git commit` (финализация по TASK.md) не
   выполняются; `spine gate` помечает `secrets`/`arch_drift` как «не git-репозиторий — дифф недоступен».
2. **`.arch-handoff/mode-ledger.jsonl` отсутствует** — R2 по умолчанию fail-closed; рабочая копия
   только в `.arch-handoff.stale-moe-063-20261122/`. Источник данных не в моей рамке записи
   (`.arch-handoff/**` вне `tools|net|docs/reviews`).
3. **`spine gate .` = FAIL на базисе** — 370 нарушений до ревью, провалено 2 составляющих
   (fitness + trace_check), часть составляющих SKIP из-за отсутствия git/EVIDENCE.yaml. Это состояние
   репозитория **до** моих правок; в этой задаче код не менялся, чтобы не приумножать нарушения.
4. **R5 не реализован** — контракт `role-sft-v1` и оба инструмента знают только `r9/r4/r2`;
   `ROLES-IN-ARCHSPINE.ru.md` помечает R5 «строить» (extractive-суммаризация, оракул «покрытие ID,
   0 выдуманных»), но HANDOFF-спецификации и кода под него нет.
5. **n<100 у R4/R6 по методике EVAL-HYGIENE §4.1** — честный вердикт для них «направление», не PASS/FAIL
   (это уже зафиксировано в `.scratch/archspine-roles/8-acceptance.md`, повторяю как факт для роя).

## 5. Что делает следующий исполнитель (рекомендации)

1. **R2**: переложить `mode-ledger.jsonl` из stale в живой `.arch-handoff/` (или прокинуть `--ledger`) —
   требуется решение архитектора, т.к. путь вне моей рамки.
2. **R4**: прогон в чекауте с живой git-историей (главный репозиторий) либо перевести приёмку R4 на
   синтетику + отдельный golden из реальной истории на машине с git.
3. **R5**: написать HANDOFF-спецификацию источника/оракула (по образцу H1/H3/H15), затем расширить
   `role-sft-v1.schema.json` (`r5_summary`), `build_role_sft.py` и `eval_roles.py`. Оракул механический:
   извлечь ID `\b(C|CL|AD|NFR|CMP|ADR|S)-\d+\b` из исходника, покрытие ≥0.90, выдуманных = 0.
4. **Финализация**: починить git-якорь worktree (сейчас коммит невозможен — `git add` падает с
   «не является репозиторием git»).
5. **Гейт**: разобрать 370 baseline-нарушений отдельной задачей (не этой — они предшествуют offer-7).

## 6. Допущения и открытые вопросы

- D1 [inferred]: свежая копия `mode-ledger.jsonl` в `.arch-handoff.stale-moe-063-20261122/` валидна
  как источник R2-golden (прогон §2.2 дал 94 реальные записи, режим `design`); актуальность данных
  относительно текущего состояния роя не проверялась.
- D2 [inferred]: отсутствие git-истории — свойство окружения этого спавна, а не репозитория; в
  основном чекауте R4 должен собираться штатно.
- G1 (владельцу/архитектору): разрешение писать `mode-ledger.jsonl` в живой `.arch-handoff/` — вне
  рамки ADR-176 для этого исполнителя.
- G2: нужен ли исполнитель для R5 в этой волне роя или R5 зарезервирован за другим offer.
- G3: как фиксировать работу без git — результат не закоммичен (`git add` невозможен), решение за
  архитектором (приёмка по факту отчёта + Board-записей, общий PASS не подразумевается — TASK.md).

## 7. Board-записи

Доска роя в этом чекауте недоступна: `spine swarm board` → «рой не инициализирован: нет
`./.arch/swarm/`», `spine swarm agents` → `./.arch/swarm/profiles.yaml: No such file`. Профилей/доски
нигде в `$HOME` нет (главный репозиторий `~/axiom` отсутствует). Находки этого отчёта
публикую **здесь** и в финальном JSON-конверте результата; протокол `finding/question/answer/announce`
выполнить через `spine swarm` нечем. Ключевые находки для доски:

- **finding**: R2-golden источник `.arch-handoff/mode-ledger.jsonl` отсутствует (живой), рабочая копия — в stale.
- **finding**: R4-golden требует `git log -p`; в чекауте git-якорь битый → R4 не собирается.
- **finding**: `spine gate .` на базисе = FAIL (370 нарушений, fitness + trace_check), git-составляющие SKIP.
- **question**: кто владелец R5 (суммаризатор) — контракт не покрыт, роль «строить» без исполнителя.
