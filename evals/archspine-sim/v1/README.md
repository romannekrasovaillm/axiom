# archspine-sim/v1 — окружение-симулятор АрхСпайна на локальном харнессе

Назначение: механически проверяемые задачи для ролей Axiom (R2/R4/R9) и jev-slm (советник решений)
на **реальном** бинаре `spine` 0.8.31 (read-only MCP `tools/call`). Только синтетика в `/tmp/archspine-sim-v1/`;
реальный журнал АрхСпайна не читается. Пороги — ADR-015.

## Схема

```
build_sim.py  ──seed 1337──▶ fixtures (/train|dev|test/repoNNN: SPINE, docs/adr, CONSTRAINTS.yaml, .arch-handoff/mode.json+ledger, DECISION-SIM.md)
      │  MCP read-only: spine_lint, adr_registry, mode_status, fitness_check(no_exec) ×2 (детерминизм)
      ▼
tasks/{train,dev,test}.jsonl + manifest.json (sha256 сплитов, spine_version, spine_sha256, нормализация таймингов)
      │
sim.py        ── verify(task, pred, grammar, mcp) → {ok, level L1|L2, checks, evidence}
keyword_baseline.py ── правила «пол» (R2 ключевые слова, R4 разбор вывода, R9 маркеры, DNS «не вызывался»)
run_eval.py   ── python3 run_eval.py --tasks dev --predictor keyword --exec  → results/*.json + registry.jsonl
```

| Роль | Вход | Ожидание | Что подтверждает бинар (L2) / отдельный код (L1) |
|---|---|---|---|
| r2_call | контракт закрытого набора (4 инструмента из `grammar-mcp-0.8.31.json`) + наблюдение | `{name, arguments}` или `null` (abstain) | L1: имя, обязательные аргументы, типы по inputSchema. L2: `tools/call` в fixture — `isError` и первые 60 символов вывода совпали с замороженными |
| r4_findings | вывод lint/реестра + нумерованный фрагмент файла | массив находок | L1: `finding_id` ^F-[0-9a-f]{12}$, цитата ≥20 симв. — точная подстрока fixture-файла, `ru_comment` 1–200, severity ∈ enum, set equality (file,line,severity) |
| r9_contract | текст решения с явными маркерами | status ∈ complete/partial/blocked + три множества id | L1: статус и множества AS-/Q-/ADR- по маркерам; отдельно false_complete |
| decide_next_step (dns_chain) | реальный вывод `mode_status` | следующий шаг цепочки или `finish` | L1: первая строка «не вызывался» (метка); бинар — источник рендера |

Грамматика инструментов (факт): `harness/grammar-mcp-0.8.31.json` (103 инструмента, `tools/list` от бинаря),
`harness/cli-subcommands.json` (100 подкоманд). Расхождения с 0.8.10: `harness/grammar-diff-0.8.31-vs-0.8.10.json`.

## Правила
- `test` вычисляется только на гейте (`--i-am-the-gate`), один раз на замороженную версию.
- Отладочные L2-прогоны через харнесс — не замеры качества модели.
- Смена `spine_sha256` или sha256 сплита = новый снапшот; старые числа несравнимы.
- Fixtures волатильны (`/tmp`): `python3 build_sim.py` восстанавливает их детерминированно; manifest sha256 должен совпасть.
- Если снапшот заморожен (spine ≠ 0.8.31, пересборка tasks невозможна) — только fixtures: `python3 restore_fixtures.py` (без MCP, tasks не трогает; сверяет sha дерева с `fixtures.sha256` и делает gold-check: эталон каждого r4-задания проходит `verify_r4`). Без fixtures `verify_r4` теперь падает (fail-closed), а не ставит `quotes=False` эталону; `training/ax_eval.py` делает preflight и пишет `fixtures_sha256` в eval-JSON; пересчёт сохранённого eval без модели — `ax_eval.py --reverify <eval.json>`.

## Состояние (2026-12-14)
- train 316 / dev 94 / test 94; недетерминированных вызовов 0; keyword dev L2 = 100 % (94/94) —
  v1 проверяет контракт и грамматику, не рассуждение (ADR-015 D6 → v1.1).
- Модели (Axiom 40M, jev-slm, хост) на v1 не запускались: нужны адаптеры промпта / подпись на сеть.
