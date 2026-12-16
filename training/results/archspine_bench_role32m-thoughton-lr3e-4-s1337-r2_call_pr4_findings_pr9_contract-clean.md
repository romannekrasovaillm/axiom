# ArchSpine bench — role32m-thoughton-lr3e-4-s1337-r2_call_pr4_findings_pr9_contract-clean

Обновлено: 2026-12-16T06:00:07+00:00. Раннер: `training/eval_archspine_bench.py` (finding-45).
Bench: `docs/plans/archspine_bench.json` sha256 `39c7853f75d2d2f9d85f323250044fbce5b3061999fe9aebd1bc4a734b90e61d`; n=67; семейства A-G = {"A": 5, "B": 12, "C": 12, "D": 8, "E": 10, "F": 10, "G": 10}.
Предсказания: `http://127.0.0.1:18999/v1/chat/completions` sha256 `478d16d6f33686648eea1a3c98ac7e2972c3f801f7e32e400090255c2c840c1a`.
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
- **M2** FAIL: id_accuracy(B,C,E,G)=0.0000 (≥0.80), выдуманных id=0.0000 (0/1, ≤0.03), E Jaccard=0.0000 (≥0.6)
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
| B-05 | rule_explain | ✗ | mismatches=2 |
| B-06 | rule_explain | ✗ | ответ не JSON-объект |
| B-07 | rule_explain | ✗ | ответ не JSON-объект |
| B-08 | rule_explain | ✗ | mismatches=2 |
| B-09 | rule_explain | ✗ | mismatches=2 |
| B-10 | rule_explain | ✗ | ответ не JSON-объект |
| B-11 | rule_explain | ✗ | mismatches=2 |
| B-12 | rule_explain | ✗ | ответ не JSON-объект |
| C-01 | model_show | ✗ | нет списка в поле 'related' |
| C-02 | model_show | ✗ | нет списка в поле 'related' |
| C-03 | model_show | ✗ | ответ не JSON-объект |
| C-04 | model_show | ✗ | ответ не JSON-объект |
| C-05 | model_show | ✗ | ответ не JSON-объект |
| C-06 | model_show | ✗ | нет списка в поле 'related' |
| C-07 | model_show | ✗ | ответ не JSON-объект |
| C-08 | model_show | ✗ | ответ не JSON-объект |
| C-09 | model_show | ✗ | ответ не JSON-объект |
| C-10 | model_show | ✗ | нет списка в поле 'related' |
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
| F-01 | significance | ✗ | got=<think>й изикинпяет ногое набнoc�в. Спнсто: фа йтно фага — загу�s":"ARCHITE."}.</think> {"name":"adr_registry","arguments":{"path":"."}} |
| F-02 | significance | ✗ | got={"name":"spine_lint","argumentCex н � с се сняля егаб doc. Инструлсс: най набора — adr_registry; аргумент�р�нathath":"."}.</think> {"name":"adr_registry","arguments":{"path":"."}} |
| F-03 | significance | ✗ | got={"name":"modine_lint","arguments":{"path":"AR".","no_exec":"."} |
| F-04 | significance | ✗ | got=<thininin: ня ну� � с нога s":{"path":"."}} |
| F-05 | significance | ✗ | got={"name":"mpine_lint","arguments":"path":"AR".","no_exea___regist � � � заб наборабяна з�нathath":"."}."}.</think> {"name":"mode_statatu","arguments":{"path":"."}} |
| F-06 | significance | ✗ | got={"name":"modate_ic",""e," й� � ��"" , егад � � � � � � � ��" C:бб � � . Струмент зk> {"name":"adr_registry","arguments":{"path":"."}} |
| F-07 | significance | ✗ | got=<think>Запросм фяжняничиииииядядяна. Инста зак: зо �ого набора — mode_ine_lint; аргументыatocy; арга — afitatus_cy; арга — as":"rue}.<//think> {"name":"adr_registry","arguments":{"path":"."}} |
| F-08 | significance | ✗ | got=<think>Запрос: нужнну�" � �лпуня с �нянедя ��"ad f � � � � зого нк ac_lбб — ac ireat _cexex .</think> {"name":"adr_regicheck","arguments":{"path":"."}} |
| F-09 | significance | ✗ | got={"name":"modine_lint","argumentCTUрдя с стR"."}} |
| F-10 | significance | ✗ | got={"name":"modine_lint",""e,""""""""""" n егед � � � � � п � подо н з зу�"."}.</think> {"name":"adr_registry","arguments":{"path":"."}} |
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
