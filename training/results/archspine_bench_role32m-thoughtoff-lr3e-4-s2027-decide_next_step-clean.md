# ArchSpine bench — role32m-thoughtoff-lr3e-4-s2027-decide_next_step-clean

Обновлено: 2026-12-16T05:58:14+00:00. Раннер: `training/eval_archspine_bench.py` (finding-45).
Bench: `docs/plans/archspine_bench.json` sha256 `39c7853f75d2d2f9d85f323250044fbce5b3061999fe9aebd1bc4a734b90e61d`; n=67; семейства A-G = {"A": 5, "B": 12, "C": 12, "D": 8, "E": 10, "F": 10, "G": 10}.
Предсказания: `http://127.0.0.1:18999/v1/chat/completions` sha256 `3e3c9924ee047bbb6e606918c2c37ec32d0dd2b5a4de0e25592cb9f8bd6886e4`.
Скрипт sha256 `1826809b811fae869eab999ac46aa946634779e710f1df9e548528e8a6db7365`. Gold-selftest: **False**.

## Итог

**0/67 = 0.0000**

| Семейство | Группа | n | ok | acc |
|---|---|---:|---:|---:|
| gate_triage | A | 5 | 0 | 0.0000 |
| rule_explain | B | 12 | 0 | 0.0000 |
| model_show | C | 12 | 0 | 0.0000 |
| cli_pick | D | 8 | 0 | 0.0000 |
| impact | E | 10 | 0 | 0.0000 |
| significance | F | 10 | 0 | 0.0000 |
| code_locate | G | 10 | 0 | 0.0000 |

## Вехи (пороги OWN-MODEL-PLAN-20261214:12-22)

- **M1** FAIL: F_acc=0.0000 (≥0.85), D_acc=0.0000 (≥0.75), Critical→Fast=0 (нуль)
- **M2** FAIL: id_accuracy(B,C,E,G)=0.0000 (≥0.80), выдуманных id=0.0000 (0/0, ≤0.03), E Jaccard=0.0000 (≥0.6)
- **M3 (измеренная часть)** FAIL: A recall павших проверок=0.0000 (≥0.75); не измеримо в bench: правка, принимаемая гейтом на копии (≥0.50), структурная валидность ADR (1.00) — задач нет в bench

## Дефекты bench, учтённые раннером (изменения в docs/plans вне границ training/**)

- G-01..G-10: `expected.file` содержит префикс `docs/plans/` (артефакт запуска build из docs/plans); раннер нормализует ожидаемый путь, если без префикса файл существует.
- C-01..C-12: `min_match=2` при `|expected.related|=1` у 8 задач; раннер зажимает порог до `|expected|`.
- E-01..E-10: `expected.affected` обрезан до 15 (`build_archspine_bench.py: affected[:15]`), тогда как `spine model impact --json` возвращает 68 сущностей; чекер `min_jaccard=0.6` наказывает полный корректный ответ (J=15/68=0.221 — 0/10 у rules-baseline). Требуется решение по expected/чекеру (вне training/**).

## По задачам

| id | семейство | ok | деталь |
|---|---|---|---|
| A-01 | gate_triage | ✗ | нет списка в поле 'failing_checks' |
| A-02 | gate_triage | ✗ | нет списка в поле 'failing_checks' |
| A-03 | gate_triage | ✗ | нет списка в поле 'failing_checks' |
| A-04 | gate_triage | ✗ | нет списка в поле 'failing_checks' |
| A-05 | gate_triage | ✗ | нет списка в поле 'failing_checks' |
| B-01 | rule_explain | ✗ | ответ не JSON-объект |
| B-02 | rule_explain | ✗ | ответ не JSON-объект |
| B-03 | rule_explain | ✗ | ответ не JSON-объект |
| B-04 | rule_explain | ✗ | ответ не JSON-объект |
| B-05 | rule_explain | ✗ | ответ не JSON-объект |
| B-06 | rule_explain | ✗ | ответ не JSON-объект |
| B-07 | rule_explain | ✗ | ответ не JSON-объект |
| B-08 | rule_explain | ✗ | ответ не JSON-объект |
| B-09 | rule_explain | ✗ | ответ не JSON-объект |
| B-10 | rule_explain | ✗ | ответ не JSON-объект |
| B-11 | rule_explain | ✗ | ответ не JSON-объект |
| B-12 | rule_explain | ✗ | ответ не JSON-объект |
| C-01 | model_show | ✗ | ответ не JSON-объект |
| C-02 | model_show | ✗ | ответ не JSON-объект |
| C-03 | model_show | ✗ | ответ не JSON-объект |
| C-04 | model_show | ✗ | ответ не JSON-объект |
| C-05 | model_show | ✗ | ответ не JSON-объект |
| C-06 | model_show | ✗ | ответ не JSON-объект |
| C-07 | model_show | ✗ | ответ не JSON-объект |
| C-08 | model_show | ✗ | ответ не JSON-объект |
| C-09 | model_show | ✗ | ответ не JSON-объект |
| C-10 | model_show | ✗ | ответ не JSON-объект |
| C-11 | model_show | ✗ | ответ не JSON-объект |
| C-12 | model_show | ✗ | ответ не JSON-объект |
| D-01 | cli_pick | ✗ | prefix_ok |
| D-02 | cli_pick | ✗ | prefix_ok |
| D-03 | cli_pick | ✗ | prefix_ok |
| D-04 | cli_pick | ✗ | prefix_ok |
| D-05 | cli_pick | ✗ | prefix_ok |
| D-06 | cli_pick | ✗ | prefix_ok |
| D-07 | cli_pick | ✗ | prefix_ok |
| D-08 | cli_pick | ✗ | prefix_ok |
| E-01 | impact | ✗ | нет списка в поле 'affected' |
| E-02 | impact | ✗ | нет списка в поле 'affected' |
| E-03 | impact | ✗ | нет списка в поле 'affected' |
| E-04 | impact | ✗ | нет списка в поле 'affected' |
| E-05 | impact | ✗ | нет списка в поле 'affected' |
| E-06 | impact | ✗ | нет списка в поле 'affected' |
| E-07 | impact | ✗ | нет списка в поле 'affected' |
| E-08 | impact | ✗ | нет списка в поле 'affected' |
| E-09 | impact | ✗ | нет списка в поле 'affected' |
| E-10 | impact | ✗ | нет списка в поле 'affected' |
| F-01 | significance | ✗ | got=sll_lrcrcrclllllllllh |
| F-02 | significance | ✗ | got= |
| F-03 | significance | ✗ | got=slllrcsint sint slllh sint sllh sint suh |
| F-04 | significance | ✗ | got= |
| F-05 | significance | ✗ | got=sint |
| F-06 | significance | ✗ | got=sint sre scint srllint s sch s s scint scint scscint scint slh8 s |
| F-07 | significance | ✗ | got= |
| F-08 | significance | ✗ | got=sint slllssint sint slh sint ssercint silllint s sscint s s s scint sch siint8siulh8scint scint |
| F-09 | significance | ✗ | got=sint slllsint |
| F-10 | significance | ✗ | got= |
| G-01 | code_locate | ✗ | нет file/line |
| G-02 | code_locate | ✗ | нет file/line |
| G-03 | code_locate | ✗ | нет file/line |
| G-04 | code_locate | ✗ | нет file/line |
| G-05 | code_locate | ✗ | нет file/line |
| G-06 | code_locate | ✗ | нет file/line |
| G-07 | code_locate | ✗ | нет file/line |
| G-08 | code_locate | ✗ | нет file/line |
| G-09 | code_locate | ✗ | нет file/line |
| G-10 | code_locate | ✗ | нет file/line |
