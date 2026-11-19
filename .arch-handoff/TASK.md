# Задача для кодового харнесса

# Eval: закрыть пробелы AD-11 — объявлять режим квантизации, детерминизм и личность чекпоинта

## Контекст (измерено 19.11.2026)

`tools/eval_checkpoint.py` не записывает в отчёт режим квантизации и детерминизма.
Проверено на `step-00044100`, один и тот же W-срез:

| режим | окно 2048 | срез 256 |
|---|---:|---:|
| `AXIOM_GEMM_FP8=0` | 4,3651 | 4,3714 |
| `AXIOM_GEMM_FP8=1` | **4,2299** | **6,2992** |

Эффект FP8 зависит от длины окна и меняет loss на 0,13 (T=2048) и 1,93 (T=256).
Отчёт не позволяет узнать, в каком режиме получено число — вердикт зависит от
необъявленного окружения (нарушение **AD-11**). Кроме того, в отчёте нет личности
весов (только путь), хотя AD-4 требует пиннинга.

## Что сделать

### 1. Схема отчёта → `axiom-eval-checkpoint/2`

Добавить обязательный блок `protocol` (и в отчёт, и в план):

```json
"protocol": {
  "quantization": {
    "gemm_fp8": "<значение AXIOM_GEMM_FP8 или null>",
    "compute_dtype": "<AXIOM_COMPUTE_DTYPE или null>",
    "master_dtype": "<AXIOM_MASTER_DTYPE или null>",
    "master_comp": "<AXIOM_MASTER_COMP или null>",
    "ce_bf16": "<AXIOM_CE_BF16 или null>",
    "mla_persist": "<AXIOM_MLA_PERSIST или null>",
    "mla_dense_flash": "<AXIOM_MLA_DENSE_FLASH или null>",
    "kda_cc_impl": "<AXIOM_KDA_CC_IMPL или null>",
    "moe_bwd": "<AXIOM_MOE_BWD или null>"
  },
  "determinism": {
    "gate_profile": true,
    "xla_flags": "<XLA_FLAGS или null>"
  },
  "device": {
    "platform": "gpu",
    "kind": "NVIDIA GB10",
    "jax_version": "0.11.2"
  },
  "decode": {
    "chunk_size": 32,
    "ce_chunk_tokens": 2048
  }
}
```

Правила заполнения:
- значения читаются из фактического окружения процесса **на момент запуска**;
- чего нет — `null`, а не догадка (конвенция файла уже такая);
- `device` — из `jax.devices()[0]` после ленивого импорта jax; в `--plan-only`
  (jax не импортируется) — `{"platform": null, "kind": null, "jax_version": null}`;
- `gate_profile` — bool от `NET_GATE_PROFILE`.

### 2. Личность чекпоинта

В запись каждого чекпоинта отчёта добавить `params_sha256` — `net.checkpoint.tree_hash`
загруженного дерева параметров (64 hex). В `--plan-only` и при отсутствии `params/` —
`null`. Импорт `net.checkpoint` — строго внутри ленивой секции после импорта jax
(модульный уровень не должен тянуть jax: это проверяется тестом).

### 3. Режим документа

Добавить верхнеуровневое `"mode": "report"` в отчёт (`"plan"` в плане уже есть).
Схема — `/2` в обоих.

### 4. Тесты (`tools/tests/test_eval_checkpoint.py`)

- обновить ожидания схемы на `/2`;
- новый тест: в плане присутствует `protocol`, `device` — с null-полями,
  `params_sha256` у чекпоинтов — null;
- новый тест: `build_report` с синтетическим `protocol` сохраняет его без изменений
  и содержит `mode="report"`;
- новый тест: значения `protocol.quantization` берутся из окружения
  (`monkeypatch.setenv("AXIOM_GEMM_FP8", "1")` → `"1"`; не задано → `null`);
- сохранить существующий тест «модуль не импортирует jax на верхнем уровне».

### 5. Потребители

Обновить упоминание схемы `/1` в `ops/diag_45500_summary.py` (описание) и везде,
где найден литерал `axiom-eval-checkpoint/1` (поиск по репозиторию). Если потребитель
жёстко проверяет `/1` — он должен принимать `/2` (поля старые сохранены).

### 6. Fitness-правило (CONSTRAINTS.yaml)

Добавить правило `command_succeeds`: прогон `python3 -m pytest tools/tests/test_eval_checkpoint.py -q`
(имя — по конвенции файла, id следующим свободным C-0NN). Правило должно быть
зелёным сразу после дельты; если тесты требуют сети/GPU — правило не добавлять,
а сообщить.

## Инварианты

- `--plan-only` по-прежнему **не импортирует jax** (проверяется тестом).
- Коды возврата не меняются: 0 / 1 / 2.
- Существующие поля не удалять и не переименовывать (только добавление).
- `net/**` — read-only; `tools/check_eval_leak.py` — read-only.
- Сеть не использовать.

## Критерий готовности

- `pytest tools/tests/test_eval_checkpoint.py -q` — зелёный на CPU.
- `python3 tools/eval_checkpoint.py --plan-only ...` выдаёт `schema=/2`, `mode=plan`,
  `protocol` с null-полями, не импортируя jax.
- Финальный `git commit` с `ADR-061` и `AD-11` в сообщении.

## Границы (scope)

Машинный контракт границ — `MANIFEST.json.scope` (хэш `scope_hash`); изменение вне границ ловится гейтом, а не обсуждается постфактум.

- **Можно писать:** `tools/eval_checkpoint.py`, `tools/tests/test_eval_checkpoint.py`, `ops/diag_45500_summary.py`, `CONSTRAINTS.yaml`
- **Нельзя писать (сильнее allow):** `model/`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`
- **Можно запускать:** `python`, `python3`, `pytest`
- **Сеть:** сети нет (детерминированный узел)

## План отката

Откат: `git reset --hard 7fd6420b` (baseline — последний коммит до работы исполнителя; вся его работа приходит одним коммитом поверх).
Сигналы отката: провал fitness-гейта (`arch-ml control check`), непустой `conflicts_with_prior_decisions`, статус `blocked`.
Владелец решения об откате — solution-архитектор; исполнитель откат не выполняет и не маскирует проблему обходным редизайном.
Обратимость: полная — единая точка изменений, коммит исполнителя.

## Финализация (обязательно)

Результат забирается из git, поэтому перед финальным ответом зафиксируй работу коммитом:

```bash
git add -A -- . ':!.arch-handoff'
git commit -m "<кратко: что реализовано>"
git status --short   # пусто, кроме .arch-handoff/
```

- Коммитится код и тесты; служебный каталог `.arch-handoff/` в коммит не входит.
- Работа без коммита считается невыполненной: оркестратор увидит её только через git log.

### Самопроверка через MCP (маршрут Standard/Critical — обязательна)

Перед финальным коммитом вызови через MCP-сервер `arch-spine` (подключён per-run, `.arch-handoff/mcp.json`) ровно эти проверки и добейся `passed=true`:

- `fitness_check` — `{"repo": "<корень прогона>"}`;
- `scope_check` — `{"repo": "<корень прогона>"}`.

Их вызовы пишутся в MCP-журнал прогона (`.arch-handoff/mcp-journal.jsonl`) — это evidence «исполнитель проверял себя». Отсутствие записей = непроверенное, а не проверенное: на приёмке такой прогон не засчитывается (INCOMPLETE). `handoff_status` показывает обязательные проверки маршрута, `contract_validate` — пройдёт ли контракт результата.

## Контракт результата

Финальный ответ обязан завершаться JSON-объектом (после него — ни символа); тот же JSON запиши файлом `.arch-handoff/result.json` (файл переживает обрыв вывода):

Схема объекта: `{"status": "complete|partial|blocked", "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}`

- `status`: `complete` — выполнено полностью; `partial` — частично; `blocked` — заблокировано.
- `assumptions`: допущения, принятые при реализации.
- `open_questions`: вопросы к архитектору.
- `conflicts_with_prior_decisions`: расхождения с принятыми ранее решениями (ADR, spine).

Архитектурный контекст — `ARCHITECTURE.md`, ограничения — `CONSTRAINTS.yaml`, рубрика приёмки — `RUBRIC.yaml` (при наличии).

## Чеклист перед финальным ответом

- [ ] `SPEC.md` (контракты интерфейсов: входы/выходы, структуры данных, границы ошибок, критерии верификации) заполнен архитектором — сверь реализацию с ним; расхождения фиксируй в `conflicts_with_prior_decisions`, а не молчаливым отступлением.
