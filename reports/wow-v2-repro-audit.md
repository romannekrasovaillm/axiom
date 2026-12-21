# Аудит воспроизводимости wow-пакета v2

- Дата выполнения: 2026-12-21T10:27:09Z.
- Исполнитель: субагент 3, независимый повторный запуск; статус документа — `auditor_draft`.
- Корень: `/home/roman/jev-slm`; Python для валидатора: `Python 3.11.8`.
- Объект: `reports/wow-reproducibility-20261221.json` (`schema=axiom-wow-reproducibility/1`).
- [ДОПУЩЕНИЕ] Абсолютные пути проверяются как локальный пакет на этой машине; переносимость на другую машину оценивается отдельно.
- Ограничение: новые generation/training/JAX-замеры не запускались. Повторно исполнялись только лёгкий validator и сравнения уже сохранённых JSON; большие файлы лишь последовательно хешировались.

## Вердикт

**PASS для целостности девяти перечисленных артефактов и повторной проверки шести примеров; PARTIAL для самодостаточной доказательной цепочки.**

Все 9/9 полных SHA-256 и размеров совпали с реальными файлами; все пути существуют. Оба независимых процесса validator завершились `rc=0`, дали 6/6 PASS и побайтово одинаковый stdout. Контроль с tracked-файлами из зафиксированного коммита `714f0874` также дал `rc=0`. Расхождений в заявленных CE при сравнении сохранённых repeat-артефактов нет.

Это не fresh-generation reproduction и не повторный JAX inference, что согласуется с caveat в манифесте (`reports/wow-reproducibility-20261221.json:86-90`). Найденные пробелы касаются полноты фиксации входов и ссылок на repeat-evidence, а не обнаруженной подмены результатов.

## Фактические коды возврата

`0` ниже означает успешное выполнение команды; для преднамеренно ложных сравнений и negative control отдельно указан ожидаемый ненулевой результат.

| Проверка / фактическая команда | rc | Результат |
|---|---:|---|
| `python -m json.tool reports/wow-reproducibility-20261221.json >/dev/null` | 0 | JSON валиден |
| Python `hashlib.sha256` по всем `artifacts`, блоки 8 MiB + сверка bytes | 0 | 9 проверено, 0 ошибок |
| `git cat-file -t 714f0874^{commit} >/dev/null` в `jev-slm` | 0 | Коммит существует |
| `git merge-base --is-ancestor 714f0874 HEAD` | 0 | Коммит — предок HEAD |
| Сравнение полного `714f0874...` с текущим HEAD | 1 | Ожидаемо не равен: HEAD на один коммит новее |
| `git -C /home/roman/axiom-r5 cat-file -t 563c5879^{commit} >/dev/null` | 0 | Коммит существует |
| Сравнение `axiom-r5` HEAD с `563c5879...` | 0 | Полное совпадение |
| Проверки точных code paths и branch names | 0 | Оба пути и обе ветки совпали |
| Validator, процесс 1 | 0 | 6/6 PASS; stderr пуст |
| Validator, процесс 2 | 0 | 6/6 PASS; stderr пуст |
| `cmp -s run1.stdout run2.stdout` | 0 | stdout побайтово одинаков |
| Validator в минимальном shadow-tree с tracked sources из `714f0874` | 0 | 6/6 PASS |
| Negative control: изменён `raw_output` во временной копии | 1 | Ожидаемый fail-closed, `validator:107` |
| Negative control: изменён сохранённый `machine_check.passed` | 1 | Ожидаемый fail-closed, `validator:149` |
| Обёртка negative controls (оба дочерних rc обязаны быть ненулевыми) | 0 | Оба контроля сработали |
| Сравнение существующих post1880 и pre1730 repeat JSON | 0 | 3/3 и 24/24 CE равны |
| Сверка `/tmp/eval-slice.bin` с repeat-источниками | 0 | 163840 bytes, SHA-prefix `13ff1619` совпал |
| `git diff --quiet 714f0874 -- <tracked validation sources>` | 1 | Есть drift только `evals/archspine-sim/v1/sim.py` |

Точная команда обоих основных процессов:

```bash
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
```

Каждый stdout: **439 bytes, 7 строк**, SHA-256 prefix `39139030`; stderr: **0 bytes**. Финальная строка:

```text
PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

Перед ней процесс действительно печатает шесть индивидуальных `PASS <example_id> (<task_id>)`; это не заглушка, возвращающая только сводку. Validator заново загружает источники (`reports/validate_wow_strong_examples_20261221.py:31-37,140-149`), сравнивает prompt/raw/expected и вызывает `sim.verify` (`:103-125`).

## 1. Пути, SHA-256 и размеры

Ниже repo-local пути сокращены до относительных; проверка выполнялась по абсолютным значениям из манифеста. Сравнивались **полные 64-hex SHA-256**, в таблице хеши сокращены только для читаемости.

| Артефакт | Путь | Bytes | SHA-prefix | Итог |
|---|---|---:|---|---|
| `sft_checkpoint` | `/home/roman/gb10-shared/jev-slm-sync/training/runs/deep1665-soup3-1463-tokDS.pkl` | 797872510 | `38213c90` | match |
| `sft_baseline_checkpoint` | `training/runs/ax199-hard1-s1337.pkl` | 398940351 | `f600bbb5` | match |
| `role_dataset` | `training/data/sft_carveout.jsonl` | 209891 | `230e2acf` | match |
| `role_eval_raw` | `training/results/deep1665/eval_tune1463_soup3_tokDS.f32h.json` | 34610 | `2e41d936` | match |
| `role_baseline_eval_raw` | `training/results/deep1665/eval_ax199-hard1-s1337_prod.f32h.json` | 45228 | `0f970343` | match |
| `elastic_k_data` | `/home/roman/gb10-shared/val-batches/D.bin` | 1048576 | `4b61a7a5` | match |
| `strong_examples` | `reports/wow-strong-examples-20261221.jsonl` | 17887 | `150a8508` | match |
| `role_summary` | `reports/wow-role-eval-20261221.json` | 8916 | `385a9331` | match |
| `ab_summary` | `reports/wow-ab-architecture-20261221.json` | 13497 | `fe2c5775` | match |

Дополнительная перекрёстная связь: `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json:3-6` содержит тот же полный weights SHA и размер, что `sft_checkpoint`; `source_eval` в `:44-47` указывает на хешированный `role_eval_raw`. Проверка связи завершилась `link_check_rc=0`.

## 2. Коммиты и состояние рабочих деревьев

- `jev-slm`: путь `/home/roman/jev-slm` и branch `main` совпали. Заявленный `714f0874...` существует, имеет subject `G-11: рой по wow-доказательствам AXIOM...`; текущий HEAD `fbf63cb0...` (`G-13...`) ровно на один коммит новее. Это **не hash mismatch**: eval/source commit и более поздний package commit следует различать семантически.
- `axiom-r5`: путь и branch `feat/looped-r5` совпали; HEAD равен полному `563c5879...`. `.git` здесь является файлом worktree, поэтому проверка «каталог `.git`» неприменима; нормальные `git -C` команды работают.
- В `jev-slm` рабочее дерево нечистое. Среди входов validator от pinned `714f0874` отличается только `evals/archspine-sim/v1/sim.py`: добавлен fail-closed при отсутствующем fixture (`sim.py:117-123` текущего worktree). Validator, examples, dataset, `build_sim.py` и grammar побайтово равны версиям `714f0874`.
- В `axiom-r5` есть изменение `evidence/facts/S-033.jsonl`; оно не использовалось лёгким validator примеров.

Чтобы отделить текущий drift от заявленного коммита, был собран временный минимальный shadow-tree: tracked validator/examples/dataset/sim/build_sim/grammar извлечены через `git show 714f0874:<path>`, существующие raw generation и model manifest скопированы без изменения. Запуск дал `rc=0`, 439-byte stdout. Общий `/tmp/archspine-sim-v1` fixture при этом оставался текущим — это ограничение контроля, а не полная изоляция всех входов.

## 3. Существующие repeat-доказательства без нового inference

Лёгкий независимый parser сравнил первичные JSON, на которые ссылается `reports/wow-ab-architecture-20261221.json:108-115`:

- post1880: `post1880-plain-l128-n32.json` против `smoke-post1880-l128.json`, окно `(record=0, offset=0)`; k1/k2/k4 = `1.599924 / 1.624307 / 1.760577`, 3/3 равны на сохранённых 6 dp и равны значениям манифеста (`wow-reproducibility...:72-80`).
- pre1730: `/home/roman/archspine-axiom-test/ci_eval_1730.json` против `/home/roman/axiom-r5/reports/looped-k-baseline-1730.json`; первые 8 окон × 3 значения, 24/24 равны (`wow-reproducibility...:81-84`).
- Все четыре repeat JSON используют `/tmp/eval-slice.bin` с SHA `13ff1619...`, а не `D.bin` из `artifacts.elastic_k_data`. Файл существует; независимо посчитанные 163840 bytes и SHA-prefix совпали. Все четыре checkpoint path из JSON также существуют.

Итог: заявленное равенство сохранённых чисел подтверждено. Это проверка evidence, не новый процесс elastic-k; узкий scope (`first identical window` / `первые 8 окон`) необходимо сохранять.

## 4. Разрывы доказательной цепочки

### G1 — не все обязательные входы validator закрыты хешами или чистым commit

**Средний приоритет.** Манифест фиксирует основной raw generation (`:33-36`), examples и dataset, а tracked код закрыт коммитом. Но validator также обязан прочитать `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json` (`validate...py:19,31-37`); этот файл не tracked и отсутствует среди `artifacts`. Для r4 используется mutable `/tmp/archspine-sim-v1/train/repo035` через `build_sim.SANDBOX` (`build_sim.py:22-24`, `sim.py:35-36`); в reproducibility manifest нет ни пути, ни tree manifest. Наличие `fixtures_sha256` в model manifest (`:42`) само по себе не даёт алгоритма/состава для восстановления конкретного fixture.

Дополнительно текущий `sim.py` отличается от заявленного коммита. Поэтому одного поля `code.commit` недостаточно, чтобы понять, какой worktree дал записанные run1/run2. Контроль с pinned tracked sources прошёл, поэтому это пробел доказательства, а не расхождение результата.

### G2 — поле `stdout` содержит не stdout, а только финальную строку

**Низкий приоритет.** В `repeat_determinism.strong_examples_validator.stdout` (`wow-reproducibility...:69`) записано 78 bytes / 1 строка. Фактический stdout каждого независимого процесса — 439 bytes / 7 строк. Заявления `run1_returncode=0`, `run2_returncode=0` и `stdout_byte_identical=true` подтвердились, но название поля и отсутствие полного log hash затрудняют независимую сверку.

### G3 — repeat claims не ссылаются на первичные evidence из reproducibility manifest

**Средний приоритет.** Блоки `elastic_k_existing_repeat` и `pre_loop_existing_repeat` (`:72-84`) содержат только прозаическое comparison и числа: нет paths, SHA-256, bytes или машинной команды сравнения. Первичные файлы пришлось восстанавливать через `wow-ab-architecture-20261221.json:103-115`. При этом `artifacts.elastic_k_data` (`:43-46`) — другой файл (`D.bin`, `4b61a7a5...`), тогда как оба repeat используют `/tmp/eval-slice.bin` (`13ff1619...`). Наличие правильного `D.bin` не закрывает вход repeat-проверок.

Хеш `ab_summary` защищает сводку, но не первичные post/pre JSON и не `/tmp/eval-slice.bin`. Следовательно, манифест сам по себе не позволяет обнаружить подмену этих первичных repeat-источников.

### G4 — локальная проверка не равна переносимому пакету

**Низкий приоритет.** Все code/artifact paths абсолютные и привязаны к `/home/roman`, `/tmp` и `/home/roman/gb10-shared`. Они реальны сейчас, но на другой машине потребуется ручная подстановка. Также `code.jev-slm.commit=714f0874...` не равен package HEAD `fbf63cb0...`; это допустимо, но без явных `evaluation_commit` и `package_commit` легко ошибочно считать несоответствием или наоборот пропустить drift.

## Минимальные исправления

1. **Закрыть входы лёгкого validator, не повторяя generation.** Добавить в `artifacts` существующий `training/runs/ax199-soup3-s1337-tokDS.pkl.manifest.json` с полными SHA-256/bytes. Добавить deterministic manifest для `train/repo035` fixture: список относительных имён, bytes и SHA-256 каждого файла плюс алгоритм tree hash. Запускать validator в clean detached worktree на `714f0874` либо сохранять результат `git diff --quiet 714f0874 -- <все tracked validation inputs>`. Текущий пользовательский `sim.py` не перезаписывать.
2. **Сделать repeat validator самопроверяемым.** В `strong_examples_validator` добавить точную `command`, `python_version`, `validator_path`, `stdout_bytes=439`, `stdout_lines=7`, полный `stdout_sha256`, `stderr_bytes=0`. Поле `stdout` переименовать в `stdout_final_line` либо заменить полными семью строками. Это только метаданные уже выполненных процессов.
3. **Связать repeat claims с первичными файлами.** В каждый из двух блоков добавить `sources: [{path, sha256, bytes}]`: post main + smoke для elastic-k; ci_eval + independent baseline для pre-loop. В общие artifacts добавить `/tmp/eval-slice.bin` (163840 bytes, полный SHA уже записан в исходных JSON) и маленький `compare_existing` script/command, который проверяет window identity и 3/3 либо 24/24 CE. Не запускать JAX повторно. Checkpoint tree hashes можно перенести из уже существующих метаданных; если полного хеша нет, явно оставить это ограничением, не требуя нового тяжёлого обхода.
4. **Различить evaluation и package state.** Добавить `evaluation_commit=714f0874...` и отдельный `package_commit=fbf63cb0...` (или пояснение, что HEAD на один коммит новее). Для файлов внутри репозитория хранить relative path; для внешних — логическое имя + настраиваемый root, сохранив текущий absolute path как `local_path`.

После пунктов 1–3 статус `verified_artifacts_and_repeated_validator` будет подкреплён самодостаточной цепочкой для заявленного узкого scope. Для fresh generation, независимого holdout и нового elastic-k inference эти исправления ничего не доказывают — существующие caveats должны остаться.

## Итоговая оценка

Подтверждено фактами: целостность 9/9 артефактов, существование и отношения коммитов, действительный запуск 6/6 validator в двух процессах, fail-closed negative controls и равенство старых repeat CE. Не подтверждено и не заявлялось: fresh generation, полный повтор elastic-k, чистая изолированная среда, переносимость absolute paths и независимый holdout. Исходный JSON не изменялся; создан только этот аудит.
