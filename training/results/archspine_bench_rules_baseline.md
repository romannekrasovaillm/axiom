# ArchSpine bench — rules_baseline

Обновлено: 2026-12-16T03:09:15+00:00. Раннер: `training/eval_archspine_bench.py` (finding-45).
Bench: `docs/plans/archspine_bench.json` sha256 `39c7853f75d2d2f9d85f323250044fbce5b3061999fe9aebd1bc4a734b90e61d`; n=67; семейства A-G = {"A": 5, "B": 12, "C": 12, "D": 8, "E": 10, "F": 10, "G": 10}.
Предсказания: `None` sha256 `a8925d1f549df01b40d56af48a7bff9a4dce0632787eb75806d7a69826b81395`.
Скрипт sha256 `1826809b811fae869eab999ac46aa946634779e710f1df9e548528e8a6db7365`. Gold-selftest: **False**.

## Итог

**57/67 = 0.8507**

| Семейство | Группа | n | ok | acc |
|---|---|---:|---:|---:|
| gate_triage | A | 5 | 5 | 1.0000 |
| rule_explain | B | 12 | 12 | 1.0000 |
| model_show | C | 12 | 12 | 1.0000 |
| cli_pick | D | 8 | 8 | 1.0000 |
| impact | E | 10 | 0 | 0.0000 |
| significance | F | 10 | 10 | 1.0000 |
| code_locate | G | 10 | 10 | 1.0000 |

## Вехи (пороги OWN-MODEL-PLAN-20261214:12-22)

- **M1** PASS: F_acc=1.0000 (≥0.85), D_acc=1.0000 (≥0.75), Critical→Fast=0 (нуль)
- **M2** FAIL: id_accuracy(B,C,E,G)=0.7727 (≥0.80), выдуманных id=0.0143 (10/697, ≤0.03), E Jaccard=0.2206 (≥0.6)
- **M3 (измеренная часть)** PASS: A recall павших проверок=1.0000 (≥0.75); не измеримо в bench: правка, принимаемая гейтом на копии (≥0.50), структурная валидность ADR (1.00) — задач нет в bench

## Дефекты bench, учтённые раннером (изменения в docs/plans вне границ training/**)

- G-01..G-10: `expected.file` содержит префикс `docs/plans/` (артефакт запуска build из docs/plans); раннер нормализует ожидаемый путь, если без префикса файл существует.
- C-01..C-12: `min_match=2` при `|expected.related|=1` у 8 задач; раннер зажимает порог до `|expected|`.
- E-01..E-10: `expected.affected` обрезан до 15 (`build_archspine_bench.py: affected[:15]`), тогда как `spine model impact --json` возвращает 68 сущностей; чекер `min_jaccard=0.6` наказывает полный корректный ответ (J=15/68=0.221 — 0/10 у rules-baseline). Требуется решение по expected/чекеру (вне training/**).

## По задачам

| id | семейство | ok | деталь |
|---|---|---|---|
| A-01 | gate_triage | ✓ | matched=1/1 |
| A-02 | gate_triage | ✓ | matched=1/1 |
| A-03 | gate_triage | ✓ | matched=2/2 |
| A-04 | gate_triage | ✓ | matched=1/1 |
| A-05 | gate_triage | ✓ | matched=1/1 |
| B-01 | rule_explain | ✓ | mismatches=0 |
| B-02 | rule_explain | ✓ | mismatches=0 |
| B-03 | rule_explain | ✓ | mismatches=0 |
| B-04 | rule_explain | ✓ | mismatches=0 |
| B-05 | rule_explain | ✓ | mismatches=0 |
| B-06 | rule_explain | ✓ | mismatches=0 |
| B-07 | rule_explain | ✓ | mismatches=0 |
| B-08 | rule_explain | ✓ | mismatches=0 |
| B-09 | rule_explain | ✓ | mismatches=0 |
| B-10 | rule_explain | ✓ | mismatches=0 |
| B-11 | rule_explain | ✓ | mismatches=0 |
| B-12 | rule_explain | ✓ | mismatches=0 |
| C-01 | model_show | ✓ | mismatches=0 |
| C-02 | model_show | ✓ | mismatches=0 |
| C-03 | model_show | ✓ | mismatches=0 |
| C-04 | model_show | ✓ | mismatches=0 |
| C-05 | model_show | ✓ | mismatches=0 |
| C-06 | model_show | ✓ | mismatches=0 |
| C-07 | model_show | ✓ | mismatches=0 |
| C-08 | model_show | ✓ | mismatches=0 |
| C-09 | model_show | ✓ | mismatches=0 |
| C-10 | model_show | ✓ | mismatches=0 |
| C-11 | model_show | ✓ | mismatches=0 |
| C-12 | model_show | ✓ | mismatches=0 |
| D-01 | cli_pick | ✓ | prefix_ok |
| D-02 | cli_pick | ✓ | prefix_ok |
| D-03 | cli_pick | ✓ | prefix_ok |
| D-04 | cli_pick | ✓ | prefix_ok |
| D-05 | cli_pick | ✓ | prefix_ok |
| D-06 | cli_pick | ✓ | prefix_ok |
| D-07 | cli_pick | ✓ | prefix_ok |
| D-08 | cli_pick | ✓ | prefix_ok |
| E-01 | impact | ✗ | J=0.2206 |
| E-02 | impact | ✗ | J=0.2206 |
| E-03 | impact | ✗ | J=0.2206 |
| E-04 | impact | ✗ | J=0.2206 |
| E-05 | impact | ✗ | J=0.2206 |
| E-06 | impact | ✗ | J=0.2206 |
| E-07 | impact | ✗ | J=0.2206 |
| E-08 | impact | ✗ | J=0.2206 |
| E-09 | impact | ✗ | J=0.2206 |
| E-10 | impact | ✗ | J=0.2206 |
| F-01 | significance | ✓ | got=Fast |
| F-02 | significance | ✓ | got=Standard |
| F-03 | significance | ✓ | got=Critical |
| F-04 | significance | ✓ | got=Critical |
| F-05 | significance | ✓ | got=Critical |
| F-06 | significance | ✓ | got=Standard |
| F-07 | significance | ✓ | got=Fast |
| F-08 | significance | ✓ | got=Standard |
| F-09 | significance | ✓ | got=Standard |
| F-10 | significance | ✓ | got=Critical |
| G-01 | code_locate | ✓ | packages/eval/src/eval/reports.py:44 |
| G-02 | code_locate | ✓ | packages/eval/src/eval/reports.py:48 |
| G-03 | code_locate | ✓ | packages/eval/src/eval/reports.py:54 |
| G-04 | code_locate | ✓ | packages/eval/src/eval/reports.py:69 |
| G-05 | code_locate | ✓ | packages/eval/src/eval/reports.py:100 |
| G-06 | code_locate | ✓ | packages/eval/src/eval/reports.py:111 |
| G-07 | code_locate | ✓ | packages/eval/src/eval/reports.py:122 |
| G-08 | code_locate | ✓ | packages/eval/src/eval/reports.py:141 |
| G-09 | code_locate | ✓ | packages/eval/src/eval/reports.py:168 |
| G-10 | code_locate | ✓ | packages/eval/src/eval/metrics.py:10 |
