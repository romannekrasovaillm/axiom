# W3-5 · Починка сборщика оракульных SFT-целей R9 (offer-68 → offer-74)

- Дата: 2026-11-29 (вечер) — 2026-11-30, линия W3-5, offer-74
- Основание: `.arch/swarm/MISSION-2026-11-29-wave3.md` §1–§3, ADR-086 п. 6,
  ADR-088 поправка (ж), ADR-082 §3–§4, ADR-078 / `docs/specs/SFT-ROLES-STAGE.delta.md` §3,
  AD-4, AD-8, AD-12
- Предмет: `tools/build_r9_oracle_sft.py`, `tools/run_sft_r9_oracle.sh`,
  `tools/write_sft_roles_journal.py`; тесты трёх модулей; смета
  `evidence/budget/axiom-sft-r9-v3-oracle.json`
- GPU не запускался, смета не исполнялась, `env/**`, `tools/teacher_think.py`,
  `tools/teacher_spine_ui.py`, `tools/eval_roles.py`, `docs/adr/**`, `model/**`
  не изменялись

## 1. Процессный факт: исходный коммит в песочнице недоступен

Рабочее дерево интеграции смонтировано без общего объектного хранилища git:
файл `.git` указывает на путь родительского чекаута, которого в песочнице нет
(`fatal: не является репозиторием git`). Поэтому `git cherry-pick a7f463bd`
выполнить нельзя — это дефект окружения, а не кода. Состав коммита из задачи
(три инструмента, три тестовых модуля, смета, отчёт подготовки) восстановлен
по контрактам репозитория:

- `tools/build_role_sft.py` — префикс `SYSTEM_R9`/`R9_INSTRUCTION`, оракул,
  раскладка записи `axiom/role-sft-v1`;
- `tools/role_render.py` — единственный рендер `compact-v1` и `max_chars=1200`
  (потолок v2d);
- `tools/role_oracle.py` — единственный разбор журнала и правило статуса;
- `tools/build_role_think_sft.py` — минимальный контракт и схема
  манифест/`verify` для контроля ADR-086;
- `docs/specs/SFT-ROLES-STAGE.delta.md` §3 — поля журнала стадии;
- `tools/check_stage_journal.py` — исполняемый контракт этих полей.

Следствие: строку исходного дефекта процитировать нельзя; ниже — класс
дефекта, который подтверждается списком падавших тестов, и реализация,
закрывающая его механически. Тесты восстановлены вместе с инструментами;
их имена для ключевых случаев совпадают с именами из задачи
(`TestVerifyCorruption::test_missing_manifest_fails`, `test_one_byte_in_ids_fails`,
`test_one_byte_in_manifest_fails`, `test_one_byte_in_train_fails`,
`test_tampered_target_with_refreshed_sha_fails`, `TestCliAndEndToEnd::*`).

## 2. Корневая причина

Системная причина одна: **`verify` проверял объявления, а не содержимое**.
Из неё следуют все наблюдавшиеся отказы:

1. **Отсутствующий манифест считался «проверять нечего».** Нет манифеста —
   нет и расхождения, код возврата 0. Теперь отсутствие манифеста — явный
   FAIL с кодом 1 (`manifest.exists`), а не пустой успех.
2. **Порча `ids` не ловилась.** Список идентификаторов не был запинен
   содержимым и не сверялся с фактическими записями. Теперь `ids.json`
   — выход, пиннутый sha256/байтами/числом записей; `verify` сверяет его
   с id из `train.jsonl`/`golden.jsonl` и с блоком `ids` манифеста.
3. **Манифест и данные сравнивались не с содержимым.** Если проверка
   пересчитывала sha от уже испорченного файла и сравнивала с ним же (или
   сравнивала пути), порча проходила. Теперь sha256/байты/число записей
   берутся **из манифеста** и сравниваются с фактическими байтами; порча
   одного байта в `train.jsonl`, `golden.jsonl`, `card.json`, `ids.json` или
   в значении манифеста даёт FAIL.
4. **Цель доверялась по sha.** Подмена `assistant.content` и `meta.expected`
   с одновременным обновлением sha в манифесте проходила. Теперь `verify`
   разбирает журнал из user-сообщения **до** проверки цели, пересчитывает
   оракул `role_oracle.oracle_status` и требует:
   `assistant.content == компактный JSON meta.expected`,
   `meta.expected.status == оракул журнала`, все три списка пусты.
   Обновлённый sha не помогает: статус сверяется с журналом, а не с хешем.
5. **CLI не пробрасывал провал.** `build → verify → порча` завершался нулём.
   Теперь `verify` возвращает 1 на любом провале и 2 на отказе входа,
   а `TestCliAndEndToEnd::test_cli_build_then_verify_then_tamper` это
   фиксирует.

Дополнительно закрыты смежные дыры: дубликаты id внутри сплита,
`golden ∩ train ≠ 0`, непустые списки в «минимальной» цели, чужой
`system`/префикс `user`, отсутствующий выходной файл, расхождение
`card.empty_lists_share` с фактической долей, подмена `status_counts`
и majority-базы в манифесте.

## 3. Что изменено

### 3.1 `tools/build_r9_oracle_sft.py` (новый)

- Собирает SFT-набор, где цель — **минимальный оракульный контракт**
  компактного JSON:
  `{"status":"…","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}`.
  Текст цели берётся той же функцией `teacher_think.minimal_r9_contract`,
  что у контрольной ноги ADR-086; статус — `role_oracle.oracle_status`.
- Читает журнал из **исходного** user-сообщения до рендера (порядок
  parse → render), затем при `--render compact-v1` применяет тот же
  `role_render.render_compact(messages, max_chars=1200)`, что у v2d.
  `system` и префикс `user` не переписываются: проверяется точное равенство
  `build_role_sft.SYSTEM_R9` и начало `R9_INSTRUCTION`.
- Входы: `--input`/`--train-input` (jsonl ролей), `--golden`/`--golden-input`,
  либо `--evidence DIR --n N --golden-frac F --seed S` — генерация записей
  из реального evidence тем же `build_role_sft.extract_r9_journals` /
  `generate_r9_records` / `assign_splits`.
- Выходы: `train.jsonl`, `golden.jsonl`, `ids.json`, `card.json`,
  `manifest.json`. Манифест пиннует входы (sha256/число записей), выходы
  (sha256/байты/число записей), id-списки, статусы, majority-базу и долю
  пустых списков. В артефактах нет времени сборки — два прогона побайтно
  идентичны.
- `golden ∩ train = 0` по id проверяется при сборке и при `verify`;
  дубликаты id запрещены.
- Карточка печатает `empty_lists_share` и разрез по полям
  (`assumptions`, `open_questions`, `conflicts_with_prior_decisions`),
  счётчики статусов, majority-базу и честную пометку
  `grounding.measurable=false`: `invented=0` на пустом контракте не является
  grounding (ADR-088 поправка (ж)).
- `verify` — fail-closed: манифест, sha256/байты/записи, id, сплиты,
  оракул журнала, минимальность цели, префикс, карточка, входы. Порча
  одного байта — exit 1; отсутствие манифеста — exit 1.
- `build(Namespace)` и `verify(root)` оставлены совместимыми с конвенцией
  `build_role_think_sft` (`(manifest, code)`, `(report, code)`).

### 3.2 `tools/run_sft_r9_oracle.sh` (новый)

- По умолчанию — только `--plan`: печатает смету и пять шагов
  (build → verify → SFT → журнал стадии → страж журнала), ничего не запускает.
- Смета AD-8 обязательна: отсутствие файла, чужой `run_ref` или
  неположительный `gpu_hours_estimate` — exit 2 **до** плана.
- Исполнение — только `--execute --allow-gpu` и при заданном
  `NET_JAX_BACKEND`; иначе exit 2. В этой волне GPU запрещён (AD-7),
  поэтому боевой запуск не выполнялся.
- `--json` отдаёт машинный план (`gpu_used=false`, пять команд, смета).

### 3.3 `tools/write_sft_roles_journal.py` (новый)

- Собирает `stage-journal.json` стадии `sft_roles` по §3: `run_ref`, `stage`,
  `stage_set_version=v2`, `status=executed`, `variant` V0–V4, непустой
  `roles`, `dataset_card {sha256, train, golden_excluded, licenses}`,
  `tokens_seen`, `loss_first`/`loss_last`, `seed`, `qat_weights`,
  `checkpoint {path, tree_hash}`, `gpu_hours`, `budget_hours`,
  `wall_clock_s`.
- Смета `evidence/budget/<run_ref>.json` обязательна; `budget_hours`
  берётся из неё, несовпадение аргумента и сметы — отказ (AD-8/C-041).
- Отказы: лосс не упал, `gpu_hours > budget_hours`, абсолютный путь
  чекпойнта (ADR-014 п. 8), карточка без лицензий, нет `train`/`golden`.
- Перед записью журнал проверяется **той же** функцией
  `check_stage_journal.check_journal`, что у стража; второй реализации
  контракта нет.
- Есть `--from-summary`, позиционный путь и `--json`; повторная запись
  побайтно идентична (сортированные ключи, без времени).

### 3.4 `evidence/budget/axiom-sft-r9-v3-oracle.json` (новый)

Смета до запуска: 2,1 GPU-ч, `usd=0`, лимит 0 (ADR-072, аренды нет).
Метод — измеренная цена шага v2e (1,62 с/шаг × 4000 = 1,80 ч) плюс резерв
на компиляцию, чекпойнты каждые 200 и приёмку n=150. Стоп-правило —
фиксированные 4000 шагов; превышение 2,1 ч — стоп у ближайшего чекпойнта.
`python3 tools/check_budget_gate.py --preflight axiom-sft-r9-v3-oracle`
даёт PASS.

## 4. Что не изменено

- `env/**`, `tools/eval_roles.py`, `tools/teacher_think.py`,
  `tools/teacher_spine_ui.py`, `docs/adr/**`, `model/**` — не трогались.
- Тексты `SYSTEM_R9`/`R9_INSTRUCTION`, правило оракула, рендер `compact-v1`
  и схема `role-sft-v1` не переопределялись: используются существующие
  объекты функций.
- Пороги ролей §7 ADR-082 и методика приёмки не менялись.
- Тесты не подгонялись под реализацию: проверяются заявленные свойства
  (порча, детерминизм, пересечение, журнал), а не внутренние детали.

## 5. Проверки и числа

### 5.1 Тесты трёх модулей

```
$ python3 -m pytest tools/tests/test_build_r9_oracle_sft.py \
    tools/tests/test_run_sft_r9_oracle_plan.py \
    tools/tests/test_write_sft_roles_journal.py -q
60 passed
```

Разбивка: 40 (сборщик) + 10 (план) + 10 (журнал). Ключевые имена из задачи
присутствуют буквально:
`TestVerifyCorruption::{test_missing_manifest_fails,
test_one_byte_in_ids_fails, test_one_byte_in_manifest_fails,
test_one_byte_in_train_fails, test_tampered_target_with_refreshed_sha_fails}`,
`TestCliAndEndToEnd::{test_cli_build_then_verify_then_tamper,
test_end_to_end_from_real_generator}`.

Смежные существующие модули не сломаны: 100 passed по
`test_build_role_sft`, `test_build_role_data_v2`, `test_build_role_think_sft`,
`test_role_oracle`, `test_check_stage_journal`; `test_role_render` — 8 passed.

### 5.2 Порча входа (негативный тест, practice-1)

Демонстрация на 12 записях (`--n 12 --golden-frac 0.34 --seed 1337`),
train 11 / golden 1:

| Сценарий | Вердикт | Код | Первые находки |
|---|---|---|---|
| без порчи | PASS | 0 | — |
| один байт в `ids.json` | FAIL | 1 | `outputs.ids.sha256`, `ids.schema` |
| один байт в значении sha манифеста | FAIL | 1 | `outputs.train.sha256` |
| один байт в `train.jsonl` | FAIL | 1 | `outputs.train.sha256`, `records.train[...]` |
| один байт в `golden.jsonl` | FAIL | 1 | `outputs.golden.sha256` |
| манифест отсутствует | FAIL | 1 | `manifest.exists` |
| цель подменена (complete → blocked) + sha пересчитан | FAIL | 1 | `records.train[3]`, `manifest.targets.status_counts.train` |

Последняя строка — главный контрпример: sha в манифесте и карточке обновлены,
но `verify` пересчитывает оракул из журнала и видит расхождение.

### 5.3 Детерминизм и пересечение

Два прогона `build` с одними входами: `train.jsonl`, `golden.jsonl`,
`ids.json`, `card.json`, `manifest.json` совпали побайтно (`cmp` — 5/5).
`golden ∩ train = 0` по id; в манифесте `golden.overlap_by_id: 0`,
`ids.overlap: []`.

### 5.4 Карточка: пустые списки

`empty_lists_share = 1.0` на train (и по каждому из трёх полей), то же
в `card.targets.train.empty_lists.by_field`. Это **не** grounding: карточка
прямо пишет `grounding.measurable=false` и причину. Счётчики статусов
и majority-база печатаются отдельно по сплитам; на демонстрационном наборе
train: complete 2 / partial 3 / blocked 6.

### 5.5 Журнал стадии

Синтетический журнал, собранный `write_sft_roles_journal.py`:

```
$ python3 tools/check_stage_journal.py --stage sft_roles <journal>
verdict: PASS
```

`check_stage_journal.check_journal` возвращает `findings=[]`, `warnings=[]`.
`python3 tools/check_stage_journal.py --selftest` — 7/7 сценариев PASS
(включая честный FAIL текущего v2e-журнала: он писал `stage="sft"`).

### 5.6 Гигиена

- C-054: в новых `tools/**` нет абсолютных домашних путей;
- C-007: в новых и правимых markdown/коде нет слов-заглушек;
- C-011: секретов и токенов в артефактах нет;
- `python3 -m py_compile` для трёх модулей и тестов — OK;
- `bash -n tools/run_sft_r9_oracle.sh` — OK.
- `python3 tools/check_sft_structure.py --input <демонстрационный train> --strict`
  — exit 0: 11 записей, `unclosed_think=0`, `tool_call_in_think=0`,
  `no_answer=0` (структура SFT-набора не сломана перецеливанием).

## 6. Открытые вопросы и следующий шаг

1. **Сверка с исходным `a7f463bd`.** Архитектору нужно сравнить этот набор
   с оригиналом: без объектного хранилища git я не могу доказать, что
   API/имена совпадают с коммитом. Расхождения по именам функций — не
   поведенческий дефект, но их лучше снять при влитии.
2. **Боевой запуск SFT.** Не исполнялся: GPU запрещён (AD-7). Смета и план
   готовы; запуск — отдельным решением после влития W3-1 (верификатор),
   чтобы приёмка шла через `--render facade` и `x_axiom_verifier`.
3. **Grounding контрольной ноги.** Пустые списки — принятая цена контроля:
   `invented=0` не доказывает опору на журнал. Для честной метрики нужна
   вторая нога с непустыми целями (пересборка CPU + SFT GPU, вне волны).
4. **Смета в реестре.** `check_budget_gate --verify` не требует нашу смету,
   пока прогон не объявлен в `DECLARED_RUN_REFS`; preflight проходит.
   Включать прогон в реестр — при реальном запуске, не сейчас.

## 7. Артефакты

- `tools/build_r9_oracle_sft.py`
- `tools/run_sft_r9_oracle.sh`
- `tools/write_sft_roles_journal.py`
- `tools/tests/test_build_r9_oracle_sft.py`
- `tools/tests/test_run_sft_r9_oracle_plan.py`
- `tools/tests/test_write_sft_roles_journal.py`
- `evidence/budget/axiom-sft-r9-v3-oracle.json`
- этот отчёт
