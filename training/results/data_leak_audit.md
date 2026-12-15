# Аудит утечек carve-out и дублей SFT-наборов

Дата: 2026-12-15  
Задача: `offer-6` (data-smith)  
Скрипт: `training/data/data_audit.py` — только чтение данных; путь согласован архитектором в q-9
(`training/data_audit.py` из текста задачи вне `allow_paths` ADR-176, приёмка — по
`training/data/data_audit.py` + `training/results/data_leak_audit.md`).  
Данные `training/data/*.jsonl` не изменялись.

## Вердикт

**ЕСТЬ РИСК.**

- **Точные совпадения промптов carve-out (131) ↔ clean train: 0** — как по сырой строке, так и после
  нормализации пробелов/регистра и sha256 нормализованной строки, во всех четырёх present clean-файлах
  (`sft_train_clean`, `aug1_clean`, `aug2_clean`, `dns_train_clean`) и в реконструированном `abstain`
  (sha256 сверен с манифестами). Исходные (не clean) train-файлы действительно содержат точные утечки:
  `sft_train` 271, `sft_train_aug` 202, `aug2_roles` 170 (плюс `dns_train` 13 против dns-carve 15) —
  ровно как в таблице `manifest_clean.json`; clean-фильтр их убирает.
- **Частичные пересечения (шинглы 8 слов) в clean-наборах остались, и часть из них — near-duplicate,
  а не только общий шаблон:** в `aug1_clean` 2 строки (104, 144) отличаются от carve-промпта
  `r2/train/004/mode_status` / `r2/train/019/mode_status` одним словом «их»; в `aug2_clean` 16 строк
  с Jaccard ≥ 0.5 (r4-lint семейство: та же файловая выкладка, другой текст lint-сообщения);
  в `sft_train_clean` 37 строк с Jaccard ≥ 0.5 (в основном traj-история и r4/r9-шаблоны).
  Подробности и максимумы — ниже.
- **Дубли:** внутри каждого clean-файла cap ≤ 2 копий промпта соблюдён, но в объединённом наборе
  модели A (`sft_train_clean + aug1_clean + aug2_clean`) 9 промптов встречаются по 4 раза
  (кросс-файловые пары 2+2), max копий = 4; правило «≤ 2 копий» на объединённый микс не распространяется.
- **Неполная проверка:** `abstain_train_clean.jsonl` и `r4_extra_clean.jsonl` отсутствуют в worktree
  (`training/.gitignore:4`, untracked). `abstain` детерминированно реконструирован в `/tmp` и
  побайтно совпал с sha256 манифестов (`89dd9334…`, 759 477 Б, 604 строки). Для `r4_extra_clean.jsonl`
  текущий `training/build_r4_extra.py` даёт **другой** sha256 (`428486f9…` raw / `68910cee…` compact
  против `4b01852d…` / `fa372065…` в манифестах; `n_empty_target` 25 против 24), а заявленный
  архитектором путь в main-дереве в песочнице не существует — фактическое содержимое r4_extra
  независимо не подтверждено (см. §6).

## Метод

- **Carve-out 131** = `training/data/sft_carveout.jsonl` без строк `role == "decide_next_step"`
  (так же считает `ax_sft.eval_carveout`, коммит «carve-out (131 non-dns)»): 131 строка, но только
  **90 уникальных промптов и 119 уникальных id** (внутренние дубли carve-out, см. §5). В файле всего
  146 строк; 15 dns-строк (`decide_next_step`) — отдельный holdout модели B, в основной счёт 131 не входят.
- **Точное совпадение:** сырой `prompt` и sha256 от `normalize = lower(strip(collapse whitespace))`;
  сравнение множеств с carve-out.
- **Частичное совпадение:** нормализованные слова `\w+` (lowercase), шинглы из 8 слов.
  Считаются два режима:
  1. `full` — по всему промпту; он завышен шаблонным префиксом контракта r2 (одинаков у всех r2-строк);
  2. `content` — из шинглов исключены «шаблонные» шинглы, встречающиеся в ≥ 10 % уникальных
     carve-промптов (порог `df ≥ 9` из 90; исключено 72 шингла, например фрагменты контракта
     `adr_registry active_only boolean cwd string...`). Этот режим используется для вердикта.
  Для каждой train-строки ищется лучшая пара с carve-промптом по Jaccard
  (`|A∩B|/|A∪B|`), покрытию carve (`|A∩B|/|B|`) и покрытию train (`|A∩B|/|A|`).
- **Дубли:** одинаковые `prompt` (raw и нормализованный), одинаковые полные записи (канонический JSON),
  одинаковые `id`; отдельно — кросс-файловые дубли объединённого model A.
- **Порог риска:** exact > 0 → точная утечка; `content` Jaccard ≥ 0.5 или покрытие carve ≥ 0.5 →
  частичный риск; пересечение только по покрытию carve при Jaccard < 0.5 помечается как
  «частичное пересечение контекста/шаблона». Дубли > 2 копий в логическом наборе — нарушение cap.

## 1. Точные пересечения carve-out 131 ↔ clean train

Во всех clean-наборах: `exact_raw_rows = 0`, `norm_sha_rows = 0`.

Проверка исходников (до clean_split), независимый пересчёт точных совпадений:

| Исходный файл | строк | уник. prompt | exact vs carve-131 | dup prompt групп / лишних / max | строк-дублей | сверка с manifest_clean |
|---|---:|---:|---:|---|---:|---|
| `sft_train.jsonl` | 585 | 236 | **271** | 140 / 349 / 12 | 0 | leak_removed 271 ✓ |
| `sft_train_aug.jsonl` | 2872 | 1024 | **202** | 169 / 1848 / 36 | 0 | leak_removed 202 ✓ |
| `aug2_roles.jsonl` | 2528 | 1640 | **170** | 64 / 888 / 45 | 0 | leak_removed 170 ✓ |
| `dns_train.jsonl` | 1009 | 504 | 0 vs 131; **13 vs carve-dns-15** | 204 / 505 / 13 | 0 | leak_removed 13 ✓ |

## 2. Clean-наборы: точные совпадения, дубли, частичные пересечения

| Набор | n | уник. prompt | exact (raw / norm-sha) | dup prompt групп / лишних / max | dup строк | dup id групп / лишних / max | content 8-gram: любых строк | J ≥ 0.5 строк | cov_carve ≥ 0.5 строк | max content J (cov_carve) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---|
| `sft_train_clean.jsonl` | 197 | 129 | 0 / 0 | 68 / 68 / 2 | 0 | 16 / 16 / 2 | 165 | 37 | 87 | 0.8052 (0.8986) |
| `aug1_clean.jsonl` | 946 | 835 | 0 / 0 | 111 / 111 / 2 | 0 | 0 / 0 / 1 | 616 | 2 | 2 | 0.7273 (0.8000) |
| `aug2_clean.jsonl` | 1694 | 1635 | 0 / 0 | 59 / 59 / 2 | 0 | 0 / 0 / 1 | 1338 | 16 | 138 | 0.7974 (0.8841) |
| `dns_train_clean.jsonl` (vs 131) | 698 | 497 | 0 / 0 | 201 / 201 / 2 | 0 | 11 / 11 / 2 | 674 | 0 | 62 | 0.3261 (0.6618) |
| `abstain_train_clean` (реконструкция, sha ✓) | 604 | 604 | 0 / 0 | **0** / 0 / 1 (norm: 11 / 11 / 2) | 0 | 0 / 0 / 1 | 200 | 0 | 0 | 0.4118 (0.4375) |
| `r4_extra_clean` (реконструкция, sha ✗) | 431 | 431 | 0 / 0 | 0 / 0 / 1 | 0 | 0 / 0 / 1 | 372 | 7 | 20 | 0.7974 (0.8841) |

Примечание: `dns_train_clean.jsonl` против полного carve-out 146 и против dns-carve-15 имеет exact = 0;
против dns-carve-15 остаётся высокое частичное сходство по шаблону (`full` max Jaccard 0.9158,
`dns/train/83/72` ↔ `dns/train/000`), т.к. наборы построены из одного семейства mode_status-шаблонов.

### Максимумы частичного пересечения и примеры

- **`aug1_clean.jsonl` — самый опасный near-duplicate:**
  - строки **104** (`aug/r2/repo026/mode_status/1642`) и **144** (`aug/r2/repo023/mode_status/1456`)
    против carve `r2/train/004/mode_status` (и `r2/train/019/mode_status`):
    - train: `… Наблюдение: Есть ли невыполненные обязательные действия в сессии? Покажи список.`
    - carve: `… Наблюдение: Есть ли невыполненные обязательные действия в сессии? Покажи их список.`
    - отличие ровно в пропущенном слове «их»; target ожидается тот же по смыслу
      (`mode_status`, `{"path": "."}`; отличается только порядок ключей JSON).
    - `full` Jaccard 0.9508 (cov_carve 0.9667), `content` Jaccard 0.7273 (cov_carve 0.8000),
      hits 8 из 9/10 content-шинглов. `clean_split` сравнивает промпты точно и такие пары не удаляет.
- **`aug2_clean.jsonl`:**
  - максимум `content` Jaccard **0.7974** (cov_carve 0.8841) — строки 12 (`aug2/r4/lint/625`)
    и 111 (`aug2/r4/lint/188`) против carve `r4/train/021/lint`: совпадает вся 19-строчная выкладка
    синтетического `ARCHITECTURE-SPINE.md`, различаются только `message`/`rule` в lint-JSON
    (`AD-901: повторное использование идентификатора AD` / `duplicate_id` против
    `повторное определение AD-901 …` / `dup_ad_id`); строка 15 и цитата совпадают.
  - максимум покрытия carve **0.9535** (J 0.7410) — строка 37 (`aug2/r4/lint/76`) против
    `r4/train/006/lint`; всего 16 строк с J ≥ 0.5 (r4-lint) и 138 строк с cov_carve ≥ 0.5.
  - максимум `full` Jaccard 0.8793 — строка 104 (`aug2/r2/shortabstain/2378`, «Составь резюме.»)
    против `r2/train/005/abstain` («Составь короткое резюме этого диалога для команды.») — это
    в основном общий префикс контракта, а не полный дубль, но короткий подпромпт является подмножеством.
- **`sft_train_clean.jsonl`:**
  - максимум `content` Jaccard **0.8052** (cov_carve 0.8986) — строка 93 (`traj/train/014/C#s2`)
    против carve `traj/train/026/C#s2`: совпадает вся история шага 1 (`mode_status` …), отличается
    только финальная фраза наблюдения («Далее — автоматический обзор документов…» против
    «Следом сведи записки о выборе в таблицу»); target совпадает (`adr_registry`, `{"path": "."}`).
  - максимум покрытия carve **0.9118** (J 0.7949) — строка 76 (`traj/train/034/B#s2`) против
    `traj/train/010/B#s2`; всего 37 строк J ≥ 0.5 (traj/r9/r4-семейства) и 87 строк cov_carve ≥ 0.5.
- **`dns_train_clean.jsonl`:** против 131 максимум `content` Jaccard 0.3261 / cov_carve 0.6618 —
  строка 353 (`dns/train/228/676`) против `traj/train/010/B#s2`; пересечение идёт по общему блоку
  `mode_status` в контексте (роль `decide_next_step` против `r2_call`). J ≥ 0.5 — 0 строк,
  cov_carve ≥ 0.5 — 62 строки (частичное пересечение контекста, не near-duplicate промпта).
- **`abstain_train_clean` (проверенный реконструкцией sha ✓):**
  - exact 0; content J ≥ 0.5 — 0 строк, cov_carve ≥ 0.5 — 0 строк;
  - максимум `content` Jaccard 0.4118 (cov_carve 0.4375) — `abstain-aug/twin/adr_registry/0028`
    против `r2/train/011/adr_registry`; `full` max Jaccard 0.8814 — за счёт общего префикса контракта;
  - 11 пар нормализованных дублей (см. §4) — отличие только в регистре первой буквы.

## 3. Дубли внутри train и в объединённых наборах

- **Внутри файлов:** во всех clean-файлах максимальное число копий одного промпта = **2**
  (cap `clean_split.py` соблюдён): 68/111/59/201 групп с 2 копиями в `sft_train_clean` / `aug1_clean` /
  `aug2_clean` / `dns_train_clean`; нормализованные дубли совпадают с raw-дублями.
  Полностью идентичных строк (канонический JSON) — 0 во всех файлах.
- **Объединённый model A (`sft_train_clean + aug1_clean + aug2_clean`):**
  - 2837 строк, 2590 уникальных промптов, 247 лишних строк;
  - распределение копий: `1: 2361, 2: 220, 4: 9`;
  - **9 промптов встречаются по 4 раза** (2 копии в `sft_train_clean` + 2 в `aug1_clean`), например:
    - `r2/train/007/abstain` + `r2/train/027/abstain` + `aug/r2/repo010/abstain/671` +
      `aug/r2/repo035/abstain/2218` — «Придумай название для нового проекта.»;
    - `r2/train/030/distractor/mode_status` + `r2/train/006/distractor/mode_status` +
      `aug/r2/repo002/distractor/183` + `aug/r2/repo010/distractor/679`;
    - аналогично 7 других групп (distractor/abstain/r4-lint).
  - Это нарушает заявленное в `manifest_clean.json` правило «дубли промптов ≤2 копий», если
    применять его к фактическому объединённому train-миксу модели A, а не к каждому файлу отдельно.
- **Model B (`dns_train_clean`):** 698 строк, 497 уникальных промптов, max 2 копии, кросс-файловых
  дублей нет.
- **Abstain (реконструкция):** 604 raw-уникальных промпта, 604 уникальных id; 11 групп
  нормализованных дублей (по 2 копии; отличаются только регистром первой буквы наблюдения), например
  `abstain-aug/tpl/offdomain/0268` и `0278` («Какой сегодня день недели?» / «какой …»),
  `abstain-aug/twin/adr_registry/0010` и `0053`. Полностью идентичных строк — 0.
- **Внутри carve-out 131:** 131 строка, но 90 уникальных промптов (25 групп дублей, 41 лишняя строка,
  max 5 копий: `r2/train/011/adr_registry` и др.) и 119 уникальных id (12 групп дублей, max 2).
  Для файла целиком (146 строк): 104 уникальных промпта, 134 уникальных id. Это дублирование eval-задач
  искажает вес задач в метрике и создаёт множественные совпадения при подсчёте пересечений.

## 4. Сверка с manifest_clean.json

- `carveout_sha256` совпадает: манифест = факт = `230e2acf25f54e88a0555fa6e6f9c5450e278c5e73ec458f8bb23e4f4aa44f75`.
- Present clean-файлы совпали с манифестом по n и sha256 побайтно:
  - `sft_train_clean.jsonl`: 197, `b372d4d9…`;
  - `aug1_clean.jsonl`: 946, `467fc79b…`;
  - `aug2_clean.jsonl`: 1694, `ef52043b…`;
  - `dns_train_clean.jsonl`: 698, `3241d78d…`.
- Отсутствуют в worktree (untracked, `training/.gitignore:4`): `abstain_train_clean.jsonl`
  (манифест: 604, `89dd9334…`) и `r4_extra_clean.jsonl` (манифест: 431, `fa372065…`).
- **Abstain:** детерминированная реконструкция `training/build_abstain.py --n-per-cat 40 --seed 20261215`
  в `/tmp` дала 604 строки, 759 477 Б, sha256
  `89dd9334272e25689a9d1d5dd19247c2258781f842c0b7d3a9f81d3b2488af39` — совпадает и с
  `manifest_abstain.json`, и с `manifest_clean.json`; поэтому числа по abstain в §2–3 подтверждены.
- **R4_extra:** реконструкция текущим `training/build_r4_extra.py` (seed 20261216) даёт 431 строку,
  но:
  - raw sha256 `428486f92882d67a619d149ce8d0258deb9304ef30374fb949d9ce9f622aac83` ≠
    `manifest_r4_extra.json` `4b01852d32bbbe57166f82592b7fda5966b0f21deb737581b8fd100ba1514c94`;
  - compact/clean sha256 `68910ceecfc37a3dff7c70445cb8940410468c07c9586f5a6ae96a254e198d23` ≠
    `manifest_clean.json` `fa372065436f62475b70889570bfdc32d7cccfc9f1d0f9875cb71f32414db451`;
  - `n_empty_target` 25 против 24 в манифесте.
  Пути `/home/roman/jev-slm/training/data/abstain_train_clean.jsonl`, `r4_extra_clean.jsonl`,
  `r4_extra_clean_v1.jsonl` (указаны архитектором в q-9) в песочнице отсутствуют: `/home/roman/jev-slm`
  содержит только `.git`. Фактический `r4_extra_clean.jsonl` не проверен; строка «r4_extra_clean
  (реконструкция, sha ✗)» в таблице — индикативная оценка текущего генератора, а не подтверждение файла.

## 5. Найденные проблемы (данные не изменялись — только описание)

1. **Частичная утечка near-duplicate в `aug1_clean.jsonl` (высокий приоритет):** строки 104 и 144
   практически дословно повторяют carve-out `r2/train/004/mode_status` / `r2/train/019/mode_status`
   (пропущено слово «их»; target `mode_status/{"path":"."}` тот же). Точный фильтр `clean_split.py`
   это не ловит; при обучении модель видит near-copy eval-промпта.
2. **Частичные пересечения шаблонных семейств в `aug2_clean.jsonl` (16 строк J ≥ 0.5, 138 строк
   cov_carve ≥ 0.5) и `sft_train_clean.jsonl` (37 строк J ≥ 0.5, 87 строк cov_carve ≥ 0.5):**
   r4-lint (та же выкладка файла, другой текст сообщения), r9-контракты (общие секции/допущения),
   traj-истории (общий шаг 1 + другая финальная фраза). Формально это не точный дубль, но частичное
   пересечение carve-out с train; нужно решение, допустимо ли семейство-шаблонов или требуется
   более строгая фильтрация по near-duplicate (например, по content-шинглам).
3. **Кросс-файловые дубли модели A:** 9 промптов по 4 копии в объединённом наборе (max 4 вместо
   заявленного ≤2); 247 лишних строк. Уточнить, применяется ли cap ≤2 к каждому файлу или к миксу.
4. **`r4_extra_clean.jsonl` (v2) недоступен и не воспроизводится манифестом:** отсутствует в worktree
   и по путям main-дерева; текущий генератор даёт другой sha256 и 25 пустых target вместо 24.
   Нужен фактический файл или исправленный генератор + пересборка/повторный аудит; `r4_extra_clean_v1`
   (131 строка) в worktree также отсутствует (в `training/data/` нет `manifest_r4_extra_v1.json`).
5. **Дубли самого carve-out:** 131 строка/90 уникальных промптов/119 id; 41 лишняя строка, max 5 копий;
   дубли id (12 групп). Рекомендуется дедупликация eval-набора или явная фиксация весов.
6. **Abstain — нормализованные дубли:** 11 пар, отличаются только регистром первой буквы
   (raw-дубли 0); на содержимое/утечку не влияет, но при нормализованном сравнении это дубли.
7. **Вне рамки аудита:** dev/test не проверялись; `manifest_clean.json` уже фиксирует
   `audit_dev_exact_prompt_overlap: 42` из 122 задач dev v1.1 — это отдельный риск, требующий решения,
   но в задачу offer-6 (carve-out 131) не входил.

## 6. Воспроизводимый запуск

Базовый запуск (present-файлы, без реконструкций; missing-файлы будут перечислены в MANIFEST CHECK):

```bash
python3 training/data/data_audit.py
```

Запуск с проверкой реконструированных `abstain` и `r4_extra` (в `/tmp`, данные репозитория не меняются):

```bash
TMP=$(mktemp -d /tmp/data-leak-audit-XXXXXX)
cp training/data/sft_carveout.jsonl "$TMP/"
TMP="$TMP" python3 - <<'PY'
import importlib.util, os, pathlib, sys
tmp = pathlib.Path(os.environ["TMP"])

spec = importlib.util.spec_from_file_location("build_abstain", "training/build_abstain.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.D = tmp
sys.argv = ["build_abstain.py", "--n-per-cat", "40"]
m.main()  # -> $TMP/abstain_train.jsonl (sha256 89dd9334...)

spec = importlib.util.spec_from_file_location("build_r4_extra", "training/build_r4_extra.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.D = tmp
sys.argv = ["build_r4_extra.py"]
m.main()  # -> $TMP/r4_extra.jsonl (sha256 428486f9..., НЕ совпадает с манифестом 4b01852d...)
PY
sha256sum "$TMP/abstain_train.jsonl" "$TMP/r4_extra.jsonl"
python3 training/data/data_audit.py \
  --extra abstain_train_clean="$TMP/abstain_train.jsonl" \
  --extra r4_extra_clean.reconstructed="$TMP/r4_extra.jsonl" \
  --json-out /tmp/data_leak_audit_summary.json
```

Если фактический `r4_extra_clean.jsonl` будет предоставлен, достаточно заменить
`r4_extra_clean.reconstructed=...` на `r4_extra_clean=/path/to/r4_extra_clean.jsonl` и сверить sha256
с `manifest_clean.json` (`fa372065…`).
