# Незакрытые отчёты агентов — срез 2026-12-21

Источник: `.arch/swarm/board.json` (снимок 2026-12-21), `reports/inbox/gaps.json`,
`reports/agentic/*.json`, `reports/swarm/*.md`. Срез живой — счётчики меняются по мере
работы агентов.

## 1. Доска роя (.arch/swarm/board.json)

- Задач всего: 90; **открыто 68** (`open` 67, `claimed` 1 — `fix-18`).
- По типу: verification 62, implementation 2, без роли 4.
- Задачи `fix-1…` — фиксы находок (`finding-1…`); часть помечена «нет профиля для правки всех файлов».
- **Вопросы к архитектору/владельцу: 20** (q-1…q-26, последний `q-26` от `boundary-review`,
  вердикт FAIL: правка карты границ на защищённых путях — `model/CMP-012-archspine-router.md:5,10`,
  status `proposed` и не заявлены `code_roots`, хотя код… — решает владелец).
- **Находки (findings) в payload: 20** (последние — `finding-47`, data-smith,
  `training/results/r4_lint_analysis.md:172`).
- Объявлений: 20.

## 2. Inbox

- `reports/inbox/gaps.json` — 1 запись (миграции SQL, см. файл).

## 3. Отчёты质量的 агентов (reports/agentic/*.json)

Последние решения (decision, confidence):
- `arch195m_production_frontier_plan_ru--…--20261220T062850530Z.json` — 0.331
- `arch195m_spine_production_candidate_readiness--…--20261220T062110464Z.json` — 0.441
- `handoff_quality--archspine-handoff-ad22d4eb--…--20261220T062803419Z.json` — 0.382
- `handoff_quality--archspine-handoff-ad22d4eb--…--20261220T062953434Z.json` — 0.5

Вердикты в decision — см. поле `decision` файлов.

## 4. Отчёты роя с открытыми вопросами (reports/swarm/*.md)

Упоминают открытые вопросы/незакрытое:
- `reports/swarm/gb10-speed-audit.md`
- `reports/swarm/prefill-audit.md`
- `reports/swarm/reeval-e1-adversarial.md`
- `reports/swarm/support-colleague-looped-axiom.md`
- `reports/swarm/turnkey-training-adversarial.md`

## 5. Что требуют решения владельца (не закрыто механикой)

1. q-26 (boundary-review, FAIL): правка карты границ CMP-012 (status/code_roots) — нужна дельта владельца.
2. `axiom-r5-watchdog` — P0-дефекты пакета R5, запуск R5-ноги — отдельное решение владельца
   (reports/r5-training-status.md, reports/r5-training-stopped.md).
3. Findings на доске (`fix-1…fix-18`, 67 open) — очередь verification-задач роя, не все
   имеют профиль правки.
