# ADR-024. Волатильные fixtures симулятора: fail-closed verify_r4, restore_fixtures с gold-check, preflight и reverify в ax_eval

- Date: 2026-12-18
- Status: Proposed
- Модель-автор: solution-architect
- Связи: ADR-021 (гибридный роутер в проде), ADR-023 (гигиена оценки), `evals/archspine-sim/v1/README.md`, `docs/plans/IMPROVEMENT-STUDY-20261218.md` (L1/L14)

## Context

Симулятор Arch Spine v1 хранит fixture-репозитории в `/tmp/archspine-sim-v1` (волатильно: очищается
при перезагрузке). `sim.verify_r4` проверяет цитаты находок по содержимому файла fixture-репозитория;
если файл недоступен, он молча подставлял `content = ""` → `quotes = False` для **каждой** находки,
включая эталонный ответ.

Последствия, обнаруженные 2026-12-18 при P0-эксперименте (рука A: ckpt 1665 + `tokenizer.model`):

| eval | acc до | acc после восстановления fixtures | r4 до → после |
|---|---|---|---|
| рука A, полный SFT, thinking off | 0,8473 | **0,8931** | 0/16 → 6/16 |
| 99-шаговая проба 1665+DS | 0,4122 | 0,4351 | 0/16 → 3/16 |
| 99-шаговая проба 1463+DS | 0,3206 | 0,3359 | 0/16 → 2/16 |
| 99-шаговая проба 1665+V4 | 0,2443 | 0,3130 | 0/16 → 9/16 |

Эталон carve-out сам не проходил `verify_r4` (проверено напрямую), то есть любое r4-число на стенде
без fixtures — артефакт. Пром-оценки 2026-12-14 (hard1-s1337 r4 16/16, t6 15/16) снимались при
живом `/tmp` и gold-check их подтверждает.

Ограничение: снапшот задач заморожен на spine 0.8.31 (manifest sha), а установленный spine — 0.8.37,
поэтому полная пересборка `build_sim.py` (с MCP-вызовами) невозможна без нового снапшота.

## Decision

[ДОПУЩЕНИЕ 2026-12-18, режим «Автомат», ждёт подписи владельца — A3]

1. **Fail-closed в `verify_r4`.** Если каталог fixture-репозитория задания отсутствует — `RuntimeError`
   с командой восстановления. Отсутствие цитаты в существующем файле — по-прежнему отказ модели
   (`quotes=False`), не исключение.
2. **`evals/archspine-sim/v1/restore_fixtures.py`** — детерминированная пересборка **только fixtures**
   (та же `gen_fixture`, seed `split:idx`, без MCP, `tasks/*.jsonl` не трогает); sha256 дерева
   пишется в `fixtures.sha256` (первая фиксация) и сверяется далее; **gold-check**: эталон каждого
   r4-задания train/dev/test/dev_contract12 должен проходить `verify_r4` (иначе код 3).
3. **Preflight в `training/ax_eval.py`**: перед генерацией проверяет наличие fixture-репозиториев
   всех заданий eval-среза (иначе `SystemExit` с командой) и пишет `fixtures_sha256` в eval-JSON.
4. **`ax_eval.py --reverify <eval.json>`** — пересчёт `ok` по сохранённым `raw` без модели и GPU;
   результат рядом (`*.reverify.json`) с `acc_before`/`by_role_before` для прозрачного «до/после».

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| A. Сделано: fail-closed + restore-only-fixtures + gold-check + preflight/reverify | Совместимо с замороженным снапшотом; быстро (<1 с); ошибка стенда видна сразу; старые eval пересчитываются без GPU | fixtures по-прежнему в /tmp — нужен шаг restore после каждой перезагрузки; sha дерева фиксируется впервые (нет исторического эталона до 2026-12-18) |
| B. Перенести fixtures в репозиторий (детерминированные, 537 файлов) | Ничего не теряется при перезагрузке | +537 synthetic-файлов в git; дублирование генератора; снапшот размножается |
| C. Полная пересборка `build_sim.py` под spine 0.8.37 | Всё актуально | Новый снапшот задач → все прод-метрики несравнимы; запрещено без решения владельца |
| D. Статус-кво (молчаливое quotes=False) | ноль работы | Любой eval после перезагрузки занижает r4; уже исказил руки A/B P0-эксперимента |

## Consequences

### Positive

- Сломанный стенд больше не выглядит как ошибка модели: eval падает до генерации (preflight) или на
  верификации (`verify_r4`), с командой восстановления.
- Пересчёт старых eval без GPU: исправлены 4 артефакта (рука A 0,8473 → 0,8931; пробы — в таблице).
- Gold-check гарантирует, что верификатор принимает эталон до запуска любой модели.
- `fixtures_sha256` в eval-JSON — доказательство состояния стенда для каждого числа.

### Negative

- После перезагрузки хоста каждый eval требует `restore_fixtures.py` (иначе отказ) — осознанная цена.
- `fixtures.sha256` зафиксирован по текущему `gen_fixture`; любое изменение генератора требует
  обновления файла и понимания, что старые eval сравнивались с другим деревом.
- Числа P0-эксперимента в `IMPROVEMENT-STUDY` до 2026-12-18 содержат r4-артефакт; исправленные —
  в `*.reverify.json`.

## Reversibility

reversible: один вызов `raise` в `verify_r4` и аддитивные поля JSON; откат — `git revert`.
Файл `fixtures.sha256` пересоздаётся удалением + запуском `restore_fixtures.py`.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "gen_fixture не менялся с момента заморозки снапшота (cbc7f85, 2026-12-14): восстановленные fixtures байт-в-байт те же, что видели MCP-вызовы"
    kind: qualitative
    evidence: "evals/archspine-sim/v1/fixtures.sha256 (первая фиксация 2026-12-18, 537 файлов); git log build_sim.py — без изменений после cbc7f85"
    review_by: 2027-03-01
  - id: AS-2
    statement: "Эталон каждого r4-задания проходит verify_r4 на восстановленных fixtures (иначе стенд сломан)"
    kind: measurable
    source: evals/archspine-sim/v1/restore_fixtures.py::gold_check
    threshold: { op: "<=", value: 0 }
    review_by: 2027-03-01
```

## References

- `evals/archspine-sim/v1/restore_fixtures.py`, `sim.py::verify_r4`, `fixtures.sha256`, `README.md`.
- `training/ax_eval.py` (preflight_fixtures, reverify), `tests/test_sim_fixture_fail_closed.py`.
- Исправленные оценки: `training/results/deep1665/eval_tune1665_tokDS.reverify.json`,
  `eval_sft*-tok*.reverify.json`.
