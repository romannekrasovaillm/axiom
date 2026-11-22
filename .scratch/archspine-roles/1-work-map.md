# Линза 1/8 — карта работы ArchSpine: что механика делает сама, где нужен язык

Дата: 2026-11-22. `generated_fact` (чтение артефактов) + `[inferred]` с метками. Режим `reverse_discovery` в кейсе уже пройден (4/4 native, `.arch-handoff/mode-ledger.jsonl`).
## 0. Источники (что реально прочитано)

- `/home/roman/axiom`: `ARCHITECTURE-SPINE.md` (AD-1…AD-13), `CONSTRAINTS.yaml` (60 правил), `.arch-handoff/{mode.json,mode-ledger.jsonl}`, `.arch-handoff.stale-*` (полный пакет), `docs/CASE-PASSPORT.ru.md:44-46` (гейты A3/A4/A5), `docs/specs/ENVIRONMENT-V1.md:102`, `env/`, `tools/check_reward_isolation.py`, `tools/check_handoff_ruleset.py`, `reports/{agentic,rubric,inbox,discovery}`.
- `/home/roman/spine-bank-private`: `docs/{modes,verdict,rule-strength,governance,tools,INVERSION,ARCHITECT-IN-HARNESS}.md`; `assets/modes/{design,audit,reverse_discovery,pr_review}.yaml`; `src/modes/{resolve,scope,provenance}.rs`, `src/gate/{readiness,semantic}.rs`, `src/rubric/judge_key.rs`, `src/control/rule_strength.rs`. `/home/roman/spine-bank` — тот же код (Cargo, `src/`, 0.7.x). В кейсе axiom бинарь называется `arch-ml` (AGENTS.md), в форке — `arch-be`/`spine`; контур идентичен.

## 1. Три исполнителя и главное правило разделения

| Исполнитель | Что ему можно | Чем ограничен |
|---|---|---|
| **Механика** (Rust-бинарь, файловые/командные сенсоры) | режим, цепочка, вердикт, гейт, fitness, происхождение, маршрут, хэши | не пишет прозу решений; не подписывает за человека |
| **Модель/агент** (LLM в хосте: Claude/Qwen/GigaCode/Kimi) | понимание задачи, текст ADR/допущений, досье→суждение по рубрике, гипотезы `[inferred]` | не ставит вердикт, не подписывает, «советует» — механика записывает и проверяет (`src/modes/scope.rs:13-14`) |
| **Человек** (архитектор/владелец) | масштаб и цена, спорные развилки, приёмка, подпись реестра, A3/A0 | подпись только из TTY (`src/modes/provenance.rs:35,293,448`) |

Три несущих инварианта кейса: AD-2 «вердикт механический, не модельный» (`ARCHITECTURE-SPINE.md:20-26`, страж C-039), AD-11 «вердикт не зависит от окружения», AD-12 «eval-набор чист до вердикта». Тезис механики: **«детерминированный исход главнее суждения»** (`docs/modes.md:740`).

## 2. Типовой прогон: шаг → исполнитель → вход → выход → LLM

Легенда LLM: **—** LLM нет вообще (детерминированный код); **хост** — вызов делает хост-модель, механика лишь собирает досье/считает вердикт; **человек**.
### 2.1 `design` (свой объект, ADR-105; `assets/modes/design.yaml`)

| # | Шаг | Исполнитель | Вход | Выход | LLM |
|---|---|---|---|---|---|
| 0 | `mode_resolve` → kickoff (масштаб) | механика | намерение + состояние репо | режим, маршрут, вопрос о масштабе (`mode_resolve`) | хост формулирует, решает человек |
| 1 | `significance_score` | механика | триггеры/дифф | Fast/Standard/Critical | — |
| 2 | `kb_search` / `skill_search` / `skill_load` | механика (BM25) → хост | тема | карточки знаний/методик | хост выбирает и применяет |
| 3 | `adr_new` | механика (номер+шаблон) | заголовок | файл ADR с секциями, «Допущения» YAML | **хост пишет текст** |
| 4 | `adr_registry` | механика | `docs/adr/*` | реестр, дубли/битые ссылки | — |
| 5 | `spine_lint` | механика | `ARCHITECTURE-SPINE.md` | Binds/Prevents/Rule | — |
| 6 | `readiness` = `gate . --route` | механика | репо целиком | PASS/FAIL/INCOMPLETE + аттестация | — |
| 7 | приёмка/подпись черновика | **человек** | отчёт | `owner_accepted` | человек |
Выход: `chain_complete`, `adr_has_assumptions`; провенанс по умолчанию `auditor_draft` → PASS печатается `PASS (self-graded)`.
### 2.2 `audit` (чужой объект, read-only; `assets/modes/audit.yaml`)

| # | Шаг | Исполнитель | Вход | Выход | LLM |
|---|---|---|---|---|---|
| 1 | `snapshot` | механика | путь | копия `<state_dir>/audit/<sha12>` + git-якорь | — |
| 2 | `significance_score` | механика | признаки репо | маршрут | — |
| 3 | `recover` | механика | git | граф «как построено» с `файл:строка` | — |
| 4 | `report --format check` | механика | репо | отчёт-чек | — |
| 5 | `reverse_survey` | механика (сканер) | копия | `survey.md` 9 секций | — |
| 6 | `constraints_harvest` | механика | копия | факты `[confirmed]` / `[gap]` | — |
| 7 | `rules_suggest` | механика | факты | черновик правил `.arch-audit/` | — |
| 8 | `fitness_check --no-exec` | механика | overlay CONSTRAINTS | PASS/FAIL по overlay | — |
| 9 | `architect_review` | механика | копия | сводный вердикт + находки | хост пишет прозу отчёта |
Требования: `chain_complete`, `findings_addressed`, `provenance_marked`; объект не меняется никогда.
### 2.3 `reverse_discovery` (свой legacy, ADR-100/R3)

| # | Шаг | Исполнитель | Вход | Выход | LLM |
|---|---|---|---|---|---|
| 1 | `reverse_survey` | механика | репо | `docs/reverse/survey.md` (`[confirmed]`/`[gap]`) | — |
| 2 | `constraints_harvest` | механика | репо | `reports/discovery/constraints.md` (в кейсе 130 фактов) | — |
| 3 | `recover` | механика | git | `reports/discovery/recover.md` | — |
| 4 | `gaps_to_inbox` | механика | `[gap]` | `reports/inbox/gaps.json` (4 вопроса владельцам) | — |
| вне | `survey-notes.md` | **хост** | карта | интерпретации `[inferred]` | хост |
Требования: `chain_complete`, `gaps_routed`; провенанс `generated_fact`.
### 2.4 `pr_review` (свой, событие `pr`, ADR-106)

| # | Шаг | Исполнитель | Вход | Выход | LLM |
|---|---|---|---|---|---|
| 1 | `significance_from_diff` | механика | `--base` | маршрут (пустой дифф → `route_from_empty_diff`) | — |
| 2 | `delta_guard` (fast_skip) | механика | база | правки спайна мимо дельты | — |
| 3 | `arch_diff` (fast_skip) | механика | база | рёбра/нарушения границ | — |
| 4 | `contract_diff` (fast_skip) | механика | старый/новый контракт | breaking/ok (OpenAPI/AsyncAPI/proto/Avro/DDL) | — |
| 5 | `rule_weakened` | механика | база | ослабление правил | — |
| 6 | `fitness_check --changed-since --no-exec` | механика | изменённые файлы | PASS/FAIL | — |
| 7 | `gate --base` | механика | репо+база | вердикт+аттестация | — |
| 8 | суждения F1/F2 (`boundary_fidelity`, `semantic_contract`) | механика собирает досье → **хост** судит → механика считает `decision`/`confidence` | дифф | `agentic-verdict/v1`, архив `reports/agentic/` | хост (только оценка по рубрике) |

## 3. Где сейчас LLM нет вообще

1. Выбор режима и цепочки — `src/modes/resolve.rs:1-9` («LLM не участвует, словарь триггеров + BM25, два прогона байт-в-байт»). Явно и в `assets/modes/audit.yaml:3` («LLM в выборе режима не участвует (AD-2)»).
2. Полнота цепочки, «пол» маршрута, пропуски — `src/modes/scope.rs:27-33` (`FLOOR_STEPS` = significance, significance_from_diff, fitness_check, gate, acceptance — не пропускает никто).
3. Вердикт гейта, три состояния, exit-код, аттестация SHA-256, `--verify-envelope` — `docs/verdict.md`, `src/gate/readiness.rs:10-18` («ни одного слова агента, ни одного вызова LLM»).
4. Исполнение `CONSTRAINTS.yaml` (60 правил: 30 documentary, 16 behavioural, 14 structural; 0 смысловых) — движок `fitness_check`/`control check`.
5. Оценка силы правил — `src/control/rule_strength.rs:16` («без LLM (AD-2/AD-20), вывод советующий»).
6. Смысловая составляющая `semantic_quality` — `src/gate/semantic.rs:30-36`: LLM в ядро не добавляется, гейт находит отчёт с тем же хэшем досье и читает его.
7. Допуск судьи — `src/rubric/judge_key.rs` (ключ из 5 хэшей: рубрика, промпт, контракт досье, инструменты, модель).
8. Происхождение и подпись — `src/modes/provenance.rs:35,448` (только TTY, `owner_accepted` без подписи понижается до `auditor_draft`).
9. Награда RL — `env/reward.py`/`env/verifier.py`, страж C-039 (`tools/check_reward_isolation.py`: импорт-замыкание контура награды без судьи/LLM/HTTP; только git-tracked).
10. Пиннинг/манифесты/хеши (`tools/a4_manifest.py --verify`, `check_manifest_v2.py`, `env/schemas.py`: `workspace_sha256`, `constraints_sha256`) и маршрут с запретом понижения (`significance_score`, `route_lowered`, ROUTE.lock).

## 4. Что нельзя отдавать модели (вердикты, гейты, fitness) — и почему

| # | Операция | Почему нельзя | Свидетельство |
|---|---|---|---|
| F1 | итог гейта / exit-код / `attestation` | reward hacking и невоспроизводимость: спор о результате станет неразрешим | AD-2 `ARCHITECTURE-SPINE.md:20-26`; `docs/verdict.md` |
| F2 | награда RL и вердикт задачи | судья в контуре награды = оптимизация судьи вместо задачи; в кейсе запрещён по построению | AD-2, C-039; `docs/specs/ENVIRONMENT-V1.md:102` |
| F3 | PASS/FAIL по `CONSTRAINTS.yaml` | правило — исполняемый сенсор; модель «объяснит» подмену формы | `docs/rule-strength.md:1-11` (`documentation_presence` — слабейшая категория) |
| F4 | выбор режима/маршрута и полнота цепочки | модель выбрала бы «удобный» режим короче; маршрут понижается без ADR | `resolve.rs:1-9`, `docs/modes.md` (ROUTE.lock, `route_lowered`) |
| F5 | пропуск шага «пола» (приёмка, гейт, значимость) | иначе контроль исчезает тихо | `scope.rs:27-33` |
| F6 | провенанс и подпись (`owner_accepted`) | агент не может подписать себя; подпись = норма объекта | `provenance.rs:35,293,448`; `docs/governance.md:24-33` |
| F7 | приёмка работы исполнителя (`orchestrate`) | без приёмки вердикт `INCOMPLETE`, а не «готово» | `docs/verdict.md` (`orchestrate_no_acceptance`) |
| F8 | допуск судьи (`rubric qualify`) | самокалибровка судьи = право судить без эталона | `judge_key.rs:1-15`; ADR-112 |
| F9 | `decision`/`confidence` агентного вердикта | уверенность механики в суждении, а не вероятность правоты | `docs/modes.md:778-780`; `reports/agentic/*.json` (`confidence_basis`) |
| F10 | манифесты/хэши/`pipeline_complete` | подделка хэшей и «зелёный при частичном прогоне» | AD-4; `docs/specs/A4-RUN.delta.md` |
| F11 | приватность корпуса (AD-6) и лимит стоимости (AD-8) | необратимые траты/утечка; решение человека | AD-6/AD-8; C-021, C-041 |
| F12 | эскалация «человеку» при низкой уверенности | судья-автор и разногласие судей — машинные триггеры, не самооценка | `reports/agentic/adr_quality--ADR-069…json`: `confidence 0.441` → `escalation.reasons` = «ниже 0.50», «судья — автор» → `decision: human` |

## 5. Где без языка не обойтись (механика не заменит)

1. **Старт проектирования**: вопросы о масштабе, что нового, риски, контракты; «не знаю» допустимо (`assets/modes/kickoff/design.yaml`, issue #244) — это язык, но маршрут после ответов считает механика.
2. **Текст решения**: ADR — Alternatives/Consequences/Reversibility + секция «Допущения» (C-001/C-002/C-003, `adr_has_assumptions`).
3. **Качественные допущения** (`kind: qualitative`) — суждение по досье `adr_assumption_drift`; путь пересмотра считает механика, исход `abstain` при молчании судьи.
4. **F1/F2** — «протекает ли внутреннее через границу» по диффу: досье детерминировано, оценка — модель, вердикт — механика.
5. **Интерпретации** `[inferred]` в `survey-notes.md`, гипотезы, `recommended_action`; **выбор владельца** — цена, класс масштаба, спор двух допустимых реализаций (линза «два добросовестных исполнителя», advisory).

## 6. Наблюдения по кейсу axiom (риски карты)

- Пакетного ruleset нет: `.arch-handoff/` содержит только `mode.json` + журнал; `python3 tools/check_handoff_ruleset.py` → `NOT-VERIFIED: пакетный ruleset … отсутствует — ложный PASS запрещён`. При этом `AGENTS.md` ссылается на `.arch-handoff/CONSTRAINTS.yaml` как источник проверки — расхождение `[confirmed]`.
- Полные пакеты лежат в `.arch-handoff.stale-moe-063-20261122/` (CONSTRAINTS.yaml, MANIFEST.json, mcp-calls.jsonl) и `.arch-handoff.stale-mosaic-20261012/` — устаревшие, но `constraints_harvest` цитирует их как факты (`reports/discovery/constraints.md:5-7`).
- Судья в кейсе не квалифицирован: `reports/agentic/*.json` → `qualified: false`, `qualification_factor 0.5`, `standing`: «отчёта квалификации модели 'deepseek-flash' нет — прогоните `spine rubric qualify`» → все вердикты уходят человеку. `[confirmed]`
- Гейты A0–A5 в кейсе: объявлены A3/A4/A5 (`docs/CASE-PASSPORT.ru.md:44-46`), A0–A2 восстановлены по смыслу (`.scratch/moe-vocab/D-guards.md:103-120`); подписи: владелец — A0 (бюджет/класс) и A3, архитектор — A1/A2, механика — A4/A5.

## 7. Допущения и границы

- `[ДОПУЩЕНИЕ]` `arch-ml` (axiom) = `arch-be`/`spine` (spine-bank, spine-bank-private) — один контур, разные имена бинаря (совпадают артефакты: `mode-ledger.jsonl`, `survey.md` «generator: spine survey», схема `spine/agentic-verdict/v1`); при расхождении версий вердикт — по более новой (0.7.x).
- Не проверялось: живые прогоны `arch-ml gate` (дорого, пишет артефакты), `docs/modes.md` целиком (811 строк, прочитаны ключевые секции), длинные прогоны `harness_run`.
