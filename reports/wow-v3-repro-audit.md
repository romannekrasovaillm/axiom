# WOW v3: аудит воспроизводимости (offer-34)

Дата проверки: 2026-12-21. Проверяемый манифест: `reports/wow-reproducibility-20261221.json` (SHA-256 `4fc4400a…`). Валидатор: `reports/validate_wow_strong_examples_20261221.py` (SHA-256 `f4123beb…`).

## Вердикт

**CONCERNS / частичное подтверждение.** Локальная целостность артефактов подтверждена: **9/9 путей существуют, 9/9 размеров и 9/9 полных SHA-256 совпали**. Для validator в обоих запусках код возврата — **0**, проверено **6/6 примеров**, stdout побайтово совпал. При этом наборная проверка не полностью fail-closed: negative controls показали приём усечённого набора и набора с дублем. Кроме того, текущий `sim.py` отличается от версии в закреплённом коммите `jev-slm`, поэтому повторный PASS подтверждает текущее рабочее дерево, а не точное исполнение на pinned code.

Это проверка артефактов и scoring, **не fresh generation и не независимый holdout**; ограничения самого манифеста (`reports/wow-reproducibility-20261221.json:86-90`) остаются в силе.

## 1. Пути, размеры и SHA-256

Метод: JSON разобран stdlib; каждый путь проверен как файл, размер сравнен с `bytes`, SHA-256 вычислен поточно и сравнен со всей 64-hex строкой из манифеста. Контрольный скрипт завершился с **кодом возврата 0**. Ниже хэши сокращены только для читаемости таблицы; сравнение было полным.

| Артефакт | Путь | bytes | SHA-256 (префикс) | Итог |
|---|---|---:|---|---|
| sft_checkpoint | `/home/roman/gb10-shared/jev-slm-sync/training/runs/deep1665-soup3-1463-tokDS.pkl` | 797872510 | `38213c90…` | OK |
| sft_baseline_checkpoint | `training/runs/ax199-hard1-s1337.pkl` | 398940351 | `f600bbb5…` | OK |
| role_dataset | `training/data/sft_carveout.jsonl` | 209891 | `230e2acf…` | OK |
| role_eval_raw | `training/results/deep1665/eval_tune1463_soup3_tokDS.f32h.json` | 34610 | `2e41d936…` | OK |
| role_baseline_eval_raw | `training/results/deep1665/eval_ax199-hard1-s1337_prod.f32h.json` | 45228 | `0f970343…` | OK |
| elastic_k_data | `/home/roman/gb10-shared/val-batches/D.bin` | 1048576 | `4b61a7a5…` | OK |
| strong_examples | `reports/wow-strong-examples-20261221.jsonl` | 17887 | `150a8508…` | OK |
| role_summary | `reports/wow-role-eval-20261221.json` | 8916 | `385a9331…` | OK |
| ab_summary | `reports/wow-ab-architecture-20261221.json` | 13497 | `fe2c5775…` | OK |

Все девять полей `sha256` имеют длину 64 и являются lowercase hex. После negative controls SHA-256 исходного `wow-strong-examples-20261221.jsonl` остался `150a8508…`, то есть совпадает с манифестом.

## 2. Git-пути и коммиты

| Репозиторий | Путь / ветка из манифеста | Проверка |
|---|---|---|
| `jev-slm` | `/home/roman/jev-slm`, `main`, commit `714f0874…` | Путь и полный 40-hex commit валидны; объект существует. Текущий HEAD `5c5d0c1b…` **не равен** pin. `git merge-base --is-ancestor 714f0874… HEAD` → **0**, ветка `main`. |
| `axiom-r5` | `/home/roman/axiom-r5`, `feat/looped-r5`, commit `563c5879…` | Путь валиден; полный commit существует и **равен HEAD**; ветка совпадает. Рабочее дерево не чистое: `M evidence/facts/S-033.jsonl`. |

Дополнительные факты по `jev-slm`:

* `evals/archspine-sim/v1/sim.py`: `git diff --quiet 714f0874 HEAD -- …` → **0**, но `git diff --quiet HEAD -- …` → **1**. В рабочем дереве добавлены 5 строк fail-closed обработки отсутствующего fixture. Следовательно, текущий verifier отличается от pinned tree.
* Сам validator и grammar `harness/grammar-mcp-0.8.31.json` совпадают с pin по Git blob; `sim.py` — нет.
* `training/runs/ax199-hard1-s1337.pkl`, оба raw eval из `training/results/deep1665/` и `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json` отсутствуют в pinned tree. Их наличие и хэши подтверждены локально, но одного Git commit для получения этих входов недостаточно.

## 3. Фактические запуски validator

Команда обоих независимых процессов:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

| Прогон | код возврата | stdout | stderr | Результат |
|---|---:|---:|---:|---|
| run1 | **0** | 439 bytes | 0 bytes | 6/6 PASS |
| run2 | **0** | 439 bytes | 0 bytes | 6/6 PASS |

`cmp -s run1.stdout run2.stdout` → **0**; stderr также идентичен (`cmp` → **0**). Финальная строка обоих прогонов: `PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify`. У исходного JSONL действительно 6 записей, 6 уникальных `example_id` и 6 уникальных `task_id`; все сохранённые `machine_check.passed=true` и `sim_verify.ok=true`.

Проверяемые механизмы видны в `reports/validate_wow_strong_examples_20261221.py:103-125,140-151`: byte-exact prompt/raw/expected, strict JSON после удаления `think`, вызов `sim.verify`, повторное вычисление и сравнение всего `machine_check`.

## 4. Negative controls

Все варианты созданы только в `/tmp/wow-v3-negative.5pcKO0`; исходники и первичный JSONL не изменялись. Для каждого случая запускался тот же validator с `PYTHONDONTWRITEBYTECODE=1`.

| Контроль | Изменение временной копии | Ожидание | Фактический код | Итог |
|---|---|---|---:|---|
| `raw_tampered` | добавлен текст в `raw_output` | reject | **1** | OK: `raw output was edited or source ordering changed` |
| `expected_tampered` | добавлен ключ в `expected` | reject | **1** | OK: `expected result differs from source task` |
| `prompt_tampered` | добавлен текст в `prompt` | reject | **1** | OK: `prompt was edited or source ordering changed` |
| `stale_machine_check` | изменён сохранённый `machine_check.passed` | reject | **1** | OK: `stale machine_check` |
| `truncated_3` | оставлены только первые 3 записи | reject неполного canonical-набора | **0** | **FAIL: принято**, stdout `PASS: 3 examples` |
| `duplicate_6` | запись 2 заменена дублем записи 1 | reject дубля/пропуска | **0** | **FAIL: принято**, `PASS: 6 examples`, но только 5 уникальных примеров |

Причина двух fail-open случаев — `reports/validate_wow_strong_examples_20261221.py:142-150`: проверяется лишь `len(records) >= 3`; нет проверки точного expected-set `example_id`/`task_id`/`row_index` и уникальности. Поэтому строка «6 examples» означает число прошедших записей, а не покрытие шести канонических `SPECS`.

## 5. Пробелы и рекомендации

1. **Закрыть состав набора:** требовать ровно шесть ожидаемых записей и равенство множества `(example_id, task_id, row_index)` каноническим `SPECS`; отдельно отклонять дубли. Затем повторить `truncated_3` и `duplicate_6` — оба должны дать ненулевой код.
2. **Зафиксировать verifier:** добавить в манифест SHA-256 `sim.py`, validator и grammar либо запускать в чистом detached worktree на pinned commit. Текущий PASS нельзя без оговорки называть повтором на идентичном коде из-за uncommitted-изменения `sim.py`.
3. **Отделить Git pin от поставки больших артефактов:** для fresh clone нужны внешние/untracked файлы из таблицы и их полные SHA-256; один commit не восстанавливает входной комплект.
4. **Не расширять утверждение:** выбранные положительные примеры не оценивают среднее качество; train overlap, selection bias и отсутствие fresh holdout прямо перечислены в исходном манифесте.

Процесс Board: `swarm_board_claim(from="repro-auditor", task="wow-v3-repro")` отклонён, поскольку профиль не зарегистрирован в `.arch/swarm/profiles.yaml`; работа выполнена по явному поручению родительского агента, без изменения profiles или Board вручную.
