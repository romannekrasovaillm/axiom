# W3-5B: починка verify сборщика оракульных SFT-целей R9 v3

- **Дата:** 2026-11-30
- **Предмет:** `tools/build_r9_oracle_sft.py::verify` (эксперимент B, W2-12).
- **Контракт (не изменялся):** `tools/tests/test_build_r9_oracle_sft.py`,
  `tools/tests/test_run_sft_r9_oracle_plan.py`,
  `tools/tests/test_write_sft_roles_journal.py`.
- **Итог:** 60 passed, 0 failed (Python 3.12.3, pytest 9.2.0, CPU-jax 0.12.1);
  `tools/check_reward_isolation.py` — PASS; хеши тестовых файлов не изменились.

## 1. Краткий вывод

Все 10 падений — один каскад от одного дефекта: `verify` не мог прочитать golden,
заявленный в манифесте, и поэтому всегда возвращал FAIL на чистой сборке,
сделанной с `--golden`.

Причина в коде:

* `golden_intersection()` (строка 489) записывает путь golden через
  `portable_path()`; `teacher_think.portable_path()` (C-054) для домашних путей
  даёт `$HOME/…`, а для чужих абсолютных — **только имя файла**;
* ветка `verify` для манифеста со `status=ok` (до правки — строки 945–963)
  разворачивала это имя только через `resolve_portable()` (строки 182–184:
  `expanduser`/`expandvars`), то есть относительный `golden.jsonl` разрешался
  от текущего каталога процесса, а не от каталога набора;
* файл не находился → проверка `golden_intersection_ids_zero` (строка 978)
  падала → вердикт FAIL. Проверки содержимого (sha, ids, пересчёт контракта)
  при этом работали, но до них дело не доходило в тестах, которые первым делом
  требуют PASS на чистой сборке.

Исправление: новый helper `resolve_declared_golden()` (строки 187–209) и его
использование в ветке манифеста (строки 965–993). Разворачивание пути теперь
пробует: путь как есть (абсолютный или `$HOME/…`), затем относительно каталога
набора, затем относительно родителя каталога набора, затем относительно
текущего каталога; первый существующий файл — ответ. Если не найден ни один —
проверка падает с перечнем недоступных ссылок (fail-closed), а не пропускается.
Тот же отказ, если манифест объявляет `golden_check.status=ok` с пустым списком
`golden`: пересечение не измерено — не успех (проверено адверсариумом).
Сверка `sha256`/`records` пересчитанных golden-ссылок с заявленными в манифесте
сохранена, поэтому изменённый golden по-прежнему даёт FAIL.

Формат манифеста и `portable_path` не менялись (C-054): резолв сделан на
стороне проверки, а не записи.

## 2. Падения: причина и что изменено

Все падения снимаются правкой `verify` выше; ниже — точка отказа каждого теста.

| # | Тест | Наблюдаемый отказ | Причина в коде | Что изменено |
|---|------|-------------------|----------------|--------------|
| 1 | `TestVerifyCorruption::test_clean_build_passes` | helper `_built` (тест, строка 656) требует PASS на чистой сборке | `verify`: `golden_intersection_ids_zero` = False из-за ненайденного `golden.jsonl` (ветка 945–963 до правки) | резолв declared golden (187–209, 965–993) |
| 2 | `TestVerifyCorruption::test_missing_ids_file_fails` | падает в helper `_built` до удаления ids | тот же FAIL чистой сборки; проверка `ids_readable` (914–918) до теста не доходит | то же |
| 3 | `TestVerifyCorruption::test_missing_manifest_fails` | падает в helper `_built` до удаления манифеста | тот же FAIL чистой сборки; проверка `manifest_readable` (866–868) до теста не доходит | то же |
| 4 | `TestVerifyCorruption::test_one_byte_in_ids_fails` | падает в helper `_built` до порчи ids | тот же FAIL чистой сборки | то же |
| 5 | `TestVerifyCorruption::test_one_byte_in_manifest_fails` | падает в helper `_built`; тест также требует ровно `["manifest_recipe_ref"]` | тот же FAIL чистой сборки; без резолва в список падений попадала бы и golden-проверка | то же |
| 6 | `TestVerifyCorruption::test_one_byte_in_train_fails` | падает в helper `_built` до порчи train | тот же FAIL чистой сборки | то же |
| 7 | `TestVerifyCorruption::test_tampered_target_with_refreshed_sha_fails` | падает в helper `_built`; тест требует ровно `["target_equals_minimal_oracle_contract"]` | тот же FAIL чистой сборки; без резолва в списке падений была бы и golden-проверка | то же |
| 8 | `TestGolden::test_with_golden_verify_passes_and_pins_sha` | `bs.verify(verify_ns(set))` ожидает PASS (тест, строка 898) | тот же FAIL: путь golden в манифесте — basename | то же |
| 9 | `TestCliAndEndToEnd::test_cli_build_then_verify_then_tamper` | `run_cli("verify", set)` ожидает код 0 на чистом наборе | CLI-код возврата корректен (1227: 1 при FAIL), но сам FAIL — ложный | то же |
| 10 | `TestCliAndEndToEnd::test_end_to_end_from_real_generator` | `bs.verify(...)` ожидает PASS (тест, строка 851) | тот же FAIL на наборе, собранном генератором с golden | то же |

Доказательство диагноза (отладочный прогон до правки): в манифесте
`golden_check.golden[0].path == "golden.jsonl"`, а единственная падающая
проверка — `golden_intersection_ids_zero` с деталью
«golden из манифеста недоступен для пересчёта: golden.jsonl»; остальные
проверки чистой сборки — PASS.

## 3. Шесть пунктов класса дефекта: где они закрыты в этом дереве

Исходник в рабочей копии уже содержит проверки содержимого; они не менялись,
кроме пути к golden. Сверка с формулировками TASK.md:

1. **Отсутствующий манифест — FAIL, код 1.** `manifest_readable` (866–868) и
   ранний возврат FAIL при нечитаемом манифесте (873–874); CLI возвращает 1
   на FAIL (1227). Покрыто `test_missing_manifest_fails`.
2. **sha против заявленных в манифесте, а не пересчёта того же файла.**
   `train_sha256` (889–893), `train_bytes` (894), `ids_sha256` (919–923).
   Покрыто `test_one_byte_in_train_fails`, `test_one_byte_in_ids_fails`.
3. **ids.json запинен содержимым и сверен с записями.** `ids_readable`
   (913–918), `ids_sha256` (919–923), `ids_format_one_per_line` (925),
   `ids_match_records` (926–930), `ids_sorted_unique` (931). Покрыто
   `test_one_byte_in_ids_fails`, `test_missing_ids_file_fails`.
4. **Цель не доверяется по sha.** `target_equals_minimal_oracle_contract`
   (839–842): для каждой записи цель сравнивается с контрактом заново
   вычисленного оракула; подмена цели с пересчётом sha/байтов не проходит.
   Покрыто `test_tampered_target_with_refreshed_sha_fails`.
5. **Пересчёт оракула из журнала до сверки цели (ADR-088, поправка (ж)).**
   В `_verify_records` статус считается `visible_oracle_status(record)` по
   журналу user-сообщения (813) до сравнения цели (815);
   `meta.expected == json.loads(assistant.content)` (841–843) вместе с
   равенством цели контракту даёт `meta.expected.status == оракул`.
   Отдельная проверка-дубль не вводилась намеренно: тесты требуют точного
   списка падений (`["target_equals_minimal_oracle_contract"]`).
6. **CLI: 1 — провал verify, 2 — отказ входа.** `main`: `return 0 if PASS
   else 1` (1227), `BuildError → 2` (1244–1245), argparse — 2. Покрыто
   `test_cli_build_then_verify_then_tamper`, `test_cli_exit_codes`.

Наблюдение для архитектора: в этом дереве воспроизводилась не вся описанная
шестёрка, а только резолв объявленного пути golden (пункт AD-12); остальные
проверки присутствовали и подтверждены тестами после снятия каскада.

## 4. Команды и числа

Окружение песочницы: Python 3.12.3; pytest ставился в эфемерное окружение
(системный `python3` без pytest); для снятия jax-пропуска — CPU-сборка
`jax==0.12.1` (GPU не использовался, AD-7).

До правки (без jax):

```
python3 -m pytest -q tools/tests/test_build_r9_oracle_sft.py \
    tools/tests/test_run_sft_r9_oracle_plan.py \
    tools/tests/test_write_sft_roles_journal.py
→ 10 failed, 49 passed, 1 skipped, 46 subtests passed
```

Базовая линия архитектора (с jax): `10 failed, 50 passed, 51 subtests passed`
(пропуск снимается jax-тестом токен-идентичности префикса).

После правки (без jax): `59 passed, 1 skipped, 46 subtests passed`.
После правки (с CPU-jax):

```
python3 -m pytest -q tools/tests/test_build_r9_oracle_sft.py \
    tools/tests/test_run_sft_r9_oracle_plan.py \
    tools/tests/test_write_sft_roles_journal.py
→ 60 passed, 51 subtests passed
```

Изоляция награды:

```
python3 tools/check_reward_isolation.py
→ PASS (нарушений 0; замечание SCAN-FALLBACK-FILESYSTEM — git недоступен, скан по ФС)
```

Фоновых процессов после прогонов нет (проверка `ps -ef` по pytest /
run_sft_smoke / pocket_server — пусто).

## 5. Неизменность тестового контракта

`sha256sum` трёх файлов до и после работы — совпадает:

```
7cff684da43c1cca898e42b4fa55852b1c19018b563e7d8f23035dc68574a2bc  tools/tests/test_build_r9_oracle_sft.py
25a801f3b892d160c17a2cd0266e0d203b803c36900bc7c90b394742da0d1606  tools/tests/test_run_sft_r9_oracle_plan.py
af8d11e2917527948c20a08e90deb8f9b7828829126d168f4cc1610b2fa115e3  tools/tests/test_write_sft_roles_journal.py
```

Ожидаемые префиксы `7cff684d`, `25a801f3`, `af8d11e2` подтверждены.

## 6. Что не сделано

* `tools/run_sft_r9_oracle.sh` и `tools/write_sft_roles_journal.py` не менялись:
  их модули зелёные на исходнике, дефект локализован в сборщике.
* Новые тестовые файлы не создавались: 60 passed достигнуто существующим
  контрактом.
* Формат манифеста, `portable_path` (C-054) и набор полей `golden_check` не
  менялись; резолв объявленного пути — обязанность `verify`. Если набор
  перенесён без golden рядом и `--golden` не передан, `verify` даёт FAIL
  (fail-closed); план прогона и так передаёт `--golden` явно.
* Живой SFT и GPU-путь не запускались (AD-7); тесты плана идут на стабах.
* Коммит в песочнице не выполнен: git-объекты не смонтированы
  (`fatal: not a git repository`), по TASK.md финальный коммит делает контур.

## 7. Откат

Правка — одна: `tools/build_r9_oracle_sft.py` (новый helper и ветка golden в
`verify`). Откат — возврат этого файла к baseline-коммиту `96428ab2`; тесты и
остальные инструменты не затронуты.
