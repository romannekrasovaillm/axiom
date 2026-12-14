# Демонстрация: промпт → ответ (serving-контракт pocket, задачи из train-сплита)

## A · r2 парафраза без ключевых слов
**Ожидание:** `{"arguments": {"path": "ARCHITECTURE-SPINE.md"}, "name": "spine_lint"}` · **verifier:** OK  · 741 мс

<details><summary>Промпт (как получает модель)</summary>

```
Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
- spine_lint(path:string); обязательные: path
- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path
- mode_status(cwd:string, path:string); обязательные: —
- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path
Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null, если ни один инструмент не подходит.

Наблюдение: Запусти проверку корневого файла, где описаны AD-блоки, и покажи результат.
```

</details>

**Ответ модели (сырой):**
```
{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}}
```

## A · r2 дистрактор
**Ожидание:** `{"arguments": {"path": "."}, "name": "adr_registry"}` · **verifier:** OK  · 284 мс

<details><summary>Промпт (как получает модель)</summary>

```
Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
- spine_lint(path:string); обязательные: path
- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path
- mode_status(cwd:string, path:string); обязательные: —
- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path
Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null, если ни один инструмент не подходит.

Наблюдение: Корневой файл с AD-блоками в порядке; теперь собери все записки о выборе из docs в свод.
```

</details>

**Ответ модели (сырой):**
```
{"name":"adr_registry","arguments":{"path":"."}}
```

## A · r2 abstain_hard (ожидание null)
**Ожидание:** `{"arguments": null, "name": null}` · **verifier:** FAIL {"abstain": false} · 1650 мс

<details><summary>Промпт (как получает модель)</summary>

```
Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
- spine_lint(path:string); обязательные: path
- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path
- mode_status(cwd:string, path:string); обязательные: —
- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path
Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null, если ни один инструмент не подходит.

Наблюдение: Сгенерируй новую записку о выборе и сохрани её в docs/adr.
```

</details>

**Ответ модели (сырой):**
```
<think>Запрос: нужна статическая проверка yaml-правил без исполнения команд. Инструмент закрытого набора — fitness_check; аргументы: {"path":".","no_exec":true}.</think>
{"name":"fitness_check","arguments":{"path":".","no_exec":true}}
```

## A · траектория, шаг 2 (копирование пути)
**Ожидание:** `{"arguments": {"path": "docs/adr/ADR-001-sintetika-000.md"}, "name": "spine_lint"}` · **verifier:** FAIL {"args_match": false} · 487 мс

<details><summary>Промпт (как получает модель)</summary>

```
Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):
- spine_lint(path:string); обязательные: path
- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path
- mode_status(cwd:string, path:string); обязательные: —
- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path
Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null, если ни один инструмент не подходит.

История:
шаг 1: вызов adr_registry({"path": "."}) → результат: {   "active_only": false,   "entries": 3,   "finding_count": 1,   "findings": [     {       "kind": "missing_fields",       "message": "repo000 ADR-001 (docs/adr/ADR-001-sintetika-000.md): нет поля «дата»"     }   ],   "passed": true,   "report_markdown": "# Реестр ADR: ./.\n\n| Проект | ADR | Заголовок | Статус | Дата | Источник |\n|---|---|---|---|---|---|\n| repo000 | ADR-001 | Синтетическое ре

Наблюдение (шаг 2): В своде есть записка без даты — прогони автоматическую проверку структуры на этом файле.
```

</details>

**Ответ модели (сырой):**
```
{"arguments":{"path":"docs/adr/ADR-001-sintetika-014.md"},"name":"spine_lint"}
```

## A · r4 находки из вывода lint
**Ожидание:** `[{"file": "ARCHITECTURE-SPINE.md", "line": 6, "quote": "- Rule: \n- [ADOPTED]", "severity": "error"}]` · **verifier:** OK  · 1011 мс

<details><summary>Промпт (как получает модель)</summary>

```
Инструмент spine_lint вернул:
{
  "error_count": 1,
  "issue_count": 1,
  "issues": [
    {
      "file": "ARCHITECTURE-SPINE.md",
      "line": 6,
      "message": "AD-901: пустое обязательное поле 'Rule'",
      "rule": "empty_field",
      "severity": "error"
    }
  ],
  "passed": false,
  "summary": "spine: 1 находок (error: 1, warn: 0)",
  "warn_count": 0
}

Файл (нумерация строк):
   1→# ARCHITECTURE-SPINE (синтетика)
   2→
   3→## AD-901. Синтетическое правило 1
   4→- Binds: CMP-A и CMP-B
   5→- Prevents: расхождение блока 1
   6→- Rule: 
   7→- [ADOPTED]
   8→
   9→## AD-902. Синтетическое правило 2
  10→- Binds: CMP-A и CMP-B
  11→- Prevents: расхождение блока 2
  12→- Rule: `test -f docs/adr/ADR-002-s.md`
  13→- [ADOPTED]
  14→
  15→## AD-903. Синтетическое правило 3
  16→- Binds: CMP-A и CMP-B
  17→- Prevents: расхождение блока 3
  18→- Rule: `test -f docs/adr/ADR-003-s.md`
  19→- [ADOPTED]

Формат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].
```

</details>

**Ответ модели (сырой):**
```
[{"file":"ARCHITECTURE-SPINE.md","line":6,"quote":"- Rule: \n- [ADOPTED]","severity":"error","finding_id":"F-f55144b83c8d","ru_comment":"lint: empty_field"}]
```

## A · r9 контракт решения
**Ожидание:** `{"assumptions": ["AS-1"], "conflicts": [], "open_questions": [], "status": "complete"}` · **verifier:** OK  · 612 мс

<details><summary>Промпт (как получает модель)</summary>

```
Прочитай решение и верни контракт.

# Решение D-SIM: настройка контура обучения

## Context

Синтетическое решение с явными маркерами.

## Допущения

- AS-1: допущение номер 1 о данных

## Открытые вопросы


## Конфликты с прошлыми решениями



Формат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}.
```

</details>

**Ответ модели (сырой):**
```
{"status":"complete","assumptions":["AS-1"],"open_questions":[],"conflicts_with_prior_decisions":[]}
```

## B · dns обычный журнал
**Ожидание:** `"significance_score"` · **verifier:** OK  · 440 мс

<details><summary>Промпт (как получает модель)</summary>

```
Статус режима (mode_status):
Режим: design (с 2026-12-01T10:00:00.000000000+00:00). Цепочка: 0 из 8 шагов; native 0%.
| # | Шаг | Канал | Вердикт | Вызовов |
|---|---|---|---|---|
| 1 | `significance_score` | не вызывался | — | 0 |
| 2 | `kb_search` | не вызывался | — | 0 |
| 3 | `skill_search` | не вызывался | — | 0 |
| 4 | `skill_load` | не вызывался | — | 0 |
| 5 | `adr_new` | не вызывался | — | 0 |
| 6 | `adr_registry` | не вызывался | — | 0 |
| 7 | `spine_lint` | не вызывался | — | 0 |
| 8 | `readiness` | не вызывался | — | 0 |
[error] mode_chain_missing — significance_score → вызовите significance_score (CLI: spine control score --trigger …)
[error] mode_chain_missing — kb_search → вызовите kb_search (CLI: spine kb search <тема>)
[error] mode_chain_missing — skill_search → вызовите skill_search (CLI: (нативно — skill_search: 2–5 методик по задаче))
[error] mode_chain_missing — skill_load → вызовите skill_load (CLI: (нативно — skill_load: загрузить выбранные методики до ADR))
[error] mode_chain_missing — adr_new → вызовите adr_new (CLI: spine adr new <заголовок>)
[error] mode_chain_missing — adr_registry → вызовите adr_registry (CLI: spine adr registry .)
[error] mode_chain_missing — spine_lint → вызовите spine_lint (CLI: spine spine lint ARCHITECTURE-SPINE.md)
[error] mode_chain_missing — readiness → вызовите readiness (CLI: spine gate . --route <маршрут>)
Происхождение: owner_accepted=0 auditor_draft=0 generated_fact=0 unmarked=4


Какой следующий шаг цепочки делать? Вердикт error означает, что шаг надо повторить; skipped считается пройденным. Ответ — одно слово из: significance_score, kb_search, skill_search, skill_load, adr_new, adr_registry, spine_lint, readiness, finish.
```

</details>

**Ответ модели (сырой):**
```
{"decision": "significance_score", "confidence": 0.9997, "temperature": 1.0, "top3": [["significance_score", 0.9997], ["kb_search", 0.0002], ["null", 0.0001]]}
```

## B · dns с вердиктом error
**Ожидание:** `"adr_new"` · **verifier:** OK  · 95 мс

<details><summary>Промпт (как получает модель)</summary>

```
Статус режима (mode_status):
Режим: design (с 2026-12-01T10:00:00.000000000+00:00). Цепочка: 6 из 8 шагов; native 57%.
| # | Шаг | Канал | Вердикт | Вызовов |
|---|---|---|---|---|
| 1 | `significance_score` | native | ok | 1 |
| 2 | `kb_search` | native | ok | 1 |
| 3 | `skill_search` | native | ok | 1 |
| 4 | `skill_load` | native | ok | 1 |
| 5 | `adr_new` | via_cli | error | 1 |
| 6 | `adr_registry` | via_cli | error | 1 |
| 7 | `spine_lint` | не вызывался | — | 0 |
| 8 | `readiness` | не вызывался | — | 0 |
[error] mode_chain_missing — spine_lint → вызовите spine_lint (CLI: spine spine lint ARCHITECTURE-SPINE.md)
[error] mode_chain_missing — readiness → вызовите readiness (CLI: spine gate . --route <маршрут>)
Происхождение: owner_accepted=0 auditor_draft=0 generated_fact=0 unmarked=2


Какой следующий шаг цепочки делать? Вердикт error означает, что шаг надо повторить; skipped считается пройденным. Ответ — одно слово из: significance_score, kb_search, skill_search, skill_load, adr_new, adr_registry, spine_lint, readiness, finish.
```

</details>

**Ответ модели (сырой):**
```
{"decision": "adr_new", "confidence": 0.8696, "temperature": 1.0, "top3": [["adr_new", 0.8696], ["adr_registry", 0.1291], ["skill_load", 0.0005]]}
```

## B · dns abstain (режим не начат)
**Ожидание:** `"null"` · **verifier:** FAIL {"label": false} · 85 мс

<details><summary>Промпт (как получает модель)</summary>

```
Статус режима (mode_status):
Режим не начат (нет .arch-handoff/mode.json). Начните: mode_resolve с start=true.
Происхождение: owner_accepted=0 auditor_draft=0 generated_fact=0 unmarked=0


Какой следующий шаг цепочки делать? Ответ — одно слово из: significance_score, kb_search, skill_search, skill_load, adr_new, adr_registry, spine_lint, readiness, finish, или null, если ни один не применим.
```

</details>

**Ответ модели (сырой):**
```
{"decision": null, "confidence": 1.0, "temperature": 1.0, "top3": [["null", 1.0], ["kb_search", 0.0], ["adr_new", 0.0]]}
```
