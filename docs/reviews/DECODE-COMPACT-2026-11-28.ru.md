# Компактный JSON и приоритет масок в `--decode-guard` (R9)

- Date: 2026-11-28
- Decisions: ADR-082 §2 (контракт выхода роли), ADR-083 (раскладка `chat-v1`, не менялась), ADR-085 (награда/декод — контекст)
- Zone: `env/pocket_server.py`, `env/tests/test_decode_guard.py`, `env/decode_compact_probe.py`, `docs/reviews/**`, `evidence/facts/**`
- Статус: **implementation done; model-level приёмка — PARTIAL/NOT_MEASURED** (GB10 запрещён, AD-7)
- Миссия: `.arch/swarm/MISSION-2026-11-28.md` в этом чекауте отсутствует (`.arch/swarm/` содержит только `profiles.yaml` и `reports/`); работа выполнена по тексту задачи, переданному в сессии.

## 1. Что было сломано (причинная цепочка)

1. **Whitespace-цикл.** Грамматика `RoleJsonGrammar` пропускала ` \t\r\n` в структурных
   состояниях (`value`, `between`, `key`, `colon`, `array_first/array_value`). Модель,
   обученная на длинных ответах, получала разрешение писать `": "`, `", "` и цикл
   пробелов; стоп на принимающем состоянии наступал поздно, ответ упирался в
   `role_max_tokens=512`.
2. **Бан повторов вне строк → `grammar_deadlock`.** `_RoleGuardDecoder` объединял
   грамматическую маску с no-repeat **по всему префиксу**. Вне строк грамматика
   оставляет 1–4 допустимых токена; повторявшийся структурный токен (например
   открывающая кавычка второго значения) банился вместе с остальными — словарь
   опустошался, сервер отдавал 500.
3. **Приоритет был обратный декларации ADR-082:** no-repeat мог отменить
   грамматически допустимый токен — то есть грамматика оказывалась ниже бана.

## 2. Что изменено

| Место | Изменение |
|---|---|
| `env/pocket_server.py::RoleJsonGrammar` | параметр `compact: bool = True`; `in_free_string`; `_ws()` — в компактной грамматике незначащий whitespace вне строковых значений не допускается. `compact=False` возвращает прежнюю whitespace-терпимую грамматику для A/B и регрессии. Внутри строк текст свободен, как и было. |
| `env/pocket_server.py::_RoleGuardDecoder._banned` | приоритет масок: `banned = all \ allowed`; no-repeat применяется **только** в `grammar.in_free_string`; внутри строки бан — `repeated ∩ allowed` и только пока остаётся другой допустимый токен (последний грамматически допустимый токен не снимается). |
| `env/pocket_server.py::_GuardDeadlock`, `PocketModel.generate` | истинный дедлок (грамматика не допускает ни одного токена словаря) больше не 500: генерация останавливается, отдаётся уже сгенерированный префикс, `finish_reason=guard_deadlock`, HTTP 200. No-repeat такой дедлок создать не может. |
| `env/tests/test_decode_guard.py` | +12 тестов: компактная грамматика (отклоняет `": "`, `", "`, `\n` вне строк; принимает пробелы внутри строк), маска много-байтовых токенов с пробелом, приоритет грамматики над no-repeat (вне строк — не банит, внутри строки — банит без дедлока), регресс R4-массива (третий объект), «последний допустимый токен не банится», истинный дедлок → `guard_deadlock`/HTTP 200, сквозной компактный вывод, стресс 200 вариантов, golden-бюджет, эталон на реальном словаре 48k (пин `03277bf1…`, 858/858 токенов допущены). |
| `env/decode_compact_probe.py` | новый CPU-пробник (stdlib, без JAX): числа «до/после» и машинная карточка для отчёта. |

Публичный CLI **не менялся**: флагов не добавлено, `--decode-guard none` остаётся
прежним путём побайтово (регресс-тест `test_decode_guard_none_stub_is_byte_identical`
зелёный). Компактность действует только при явно включённом guard — это и есть
предмет миссии; `--role-max-tokens` по умолчанию остался 512, но stop по
принимающему состоянию теперь наступает раньше.

## 3. Числа до/после

### 3.1 Факты «до» (реальные прогоны, не оценки)

| Метрика | Значение | Источник |
|---|---|---|
| `json_valid` R9, n=50, фасад без грамматики | **0,0** | `evidence/sft-v1-2026-11-26/eval-roles-r9-50.json` (verdict FAIL) |
| Раскладка `chat-v1`, без грамматики, n=30 | **27/30 = 0,90** | `evidence/probes/r9-prompt-layout-2026-11-28/probe-v2c-facade-chat-v1-n30.txt` |
| Длина валидных ответов (B_train, n=10) | **98 и 101 ток.**; остальные — упор в 200 | `evidence/probes/r9-prompt-layout-2026-11-28/probe.log` |
| Дедлок «запятая после последнего свойства» | воспроизведён и закрыт ранее | `test_r9_trailing_comma_after_last_property_is_rejected` |

### 3.2 CPU-замер «после» (грамматический слой, не модель)

Команда: `python3 env/decode_compact_probe.py --stress 200 --tokenizer .scratch/pipeline-v6/tok48k/variantB/tokenizer.json --json evidence/facts/decode-compact-2026-11-28.json`

Токены — **реальный BPE 48k**, не оценка: файл `.scratch/pipeline-v6/tok48k/variantB/tokenizer.json`
имеет sha256 `03277bf1d9ee5c9389e8cb16d823d3094eee56c8d41cbddfb189d1a4436f5658` — ровно
`tokenizer.hash` из `evidence/sft-v1-2026-11-26/stage-journal.json:143` (пин
`~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model`).

| Метрика | До (прежнее правило, симуляция) | После (текущий код) |
|---|---|---|
| `grammar_deadlock` на 200 стресс-вариантах | **161/200** | **0/200** |
| Принимающее состояние (объект закрыт) | 0/200 | **200/200** |
| Незначащий whitespace в ответе | 80 симв. на 10 golden (формат `": "`/`", "`) | **0** |
| `json_valid` на golden | — | **1,0 (n=10)** |
| Средний ответ (реальный BPE) | 98–101 ток. (валидные, реальная модель) / 200–512 (цикл) | **85,8 ток.** (max 106) — в цели 60–90 |
| Токенов на 10 golden: spaced vs compact | 89,7 (spaced) | **85,8 (compact)**, −3,9 ток. на ответ |
| Эталон проходит маску на словаре 48k | — | **858/858 токенов допущены**, 10/10 принимающих состояний |
| Компактная грамматика отвергает spaced-сериализацию | — | **10/10** |

Стресс: 200 вариантов «модель-политика хочет пробелы после `:`/`,` и повторяет
фрагменты»; скрипт предпочтений собран из 10 реальных golden-ответов
(`evidence/sft-r9-2026-11-28/raw-pairs-step1408.jsonl`), каждая запись
прогоняется 20 раз с разными whitespace-вставками. «До» — точная
реконструкция прежнего правила (union-бан по всему префиксу +
whitespace-терпимая грамматика), «после» — текущий `_RoleGuardDecoder`.
Это замер **декодерного слоя**, а не качества модели.

### 3.3 Что НЕ измерено (честно)

| Что | Почему | Как измерить |
|---|---|---|
| `json_valid ≥ 0,95` на golden **n=50 реальной моделью** | GB10 запрещён (идёт `sft-r9-v2d`, AD-7); на этом CPU-хосте `nvidia-smi` не видит драйвера (песочница), нет чекпойнта и `~/gb10-shared`; в evidence лежит только 10 реальных `expected`-записей R9 (`raw-pairs-step1408.jsonl`), поэтому n=10, а не 50/20. Токенизатор найден в `.scratch` по пину `03277bf1…` | команда в §4.2, после `nvidia-smi` util<10% |
| `0 grammar_deadlock` на **200 реальных промптах модели** | то же | тот же прогон + лог сервера (`finish_reason=guard_deadlock` не должен появиться) |

GPU-прогон не запускался и не мог быть запущен: `nvidia-smi` на хосте
возвращает «couldn't communicate with the NVIDIA driver», процессов SFT нет.
Это записано как факт, а не как «GPU занят»: замер модельного уровня остаётся
за исполнителем с доступом к GB10.

Порог не подкручивался; частичность помечена в карточке
`evidence/facts/decode-compact-2026-11-28.json` (`model_measured: false`,
`gpu_used: false`).

## 4. Воспроизведение

### 4.1 CPU (выполнено здесь)

```bash
# тесты грамматики/масок/дедлока
python3 -m pytest env/tests/test_decode_guard.py -q

# числа до/после (stdlib, без JAX; ~27 с); токены — реальный BPE 48k,
# файл с пином 03277bf1… = tokenizer.hash из SFT-журнала
python3 env/decode_compact_probe.py --stress 200 \
  --tokenizer .scratch/pipeline-v6/tok48k/variantB/tokenizer.json \
  --json evidence/facts/decode-compact-2026-11-28.json

# без токенизатора — только оценка len/4 (n=10, fallback)
python3 env/decode_compact_probe.py --stress 200

# с пином ~/gb10-shared (когда смонтирован); n=50 — на реальном golden
python3 env/decode_compact_probe.py --stress 200 \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer
```

### 4.2 GB10 (НЕ выполнялось — запрещено до освобождения GPU)

```bash
# предусловие: nvidia-smi util < 10% и нет процессов SFT (записать pid/команду остановки)
python3 env/pocket_server.py \
  --config-path net/config-arch195m.json \
  --ckpt ~/gb10-shared/checkpoints/sft-checkpoints/<step> \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --decode-guard r9 --no-repeat-ngram 4 --prompt-format tokens --port 8098

python3 tools/eval_roles.py \
  --base-url http://127.0.0.1:8098 \
  --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \
  --roles r9 --n 50 --out ~/gb10-shared/runs/<run>/eval-r9-50.json
```

## 5. Тесты

- `env/tests/test_decode_guard.py`: **37 passed** (было 25; +12 новых, 0 падений).
- `env/tests` целиком: **208 passed, 39 skipped, 3 failed**.
- 3 падения — **предсуществующие, не на файлах задачи** (эти модули не импортируют
  `pocket_server`; падают на данных/окружении):
  1. `test_corruption_semantic.py::test_claim_inversion_invisible_to_structural_gates` —
     `CONSTRAINTS.yaml`: `glob` приходит списком, тест ожидает строку;
  2. `test_r1_workspace_ruleset.py::test_excluded_infra_rules_detected_dynamically` —
     `EXCLUDED_INFRA_RULES` в `env/verifier.py` не совпадает с составом `CONSTRAINTS.yaml`
     (`C-048` vs `C-050`, +12 правил);
  3. `test_r1_workspace_ruleset.py::test_filter_removes_infra_violation_but_keeps_it_transparent` — то же расхождение.
  Без git-metadata проверить baseline нельзя; по импортам и тексту падений они не
  связаны с правкой. Новых красных — 0.
- Окружение тестов: Python 3.12.3, `pytest 9.2.0`, `numpy 2.5.5`, `httpx 0.29.0`
  (поставлены `pip --user` в этом CPU-чекауте; `env/requirements.txt`).

## 6. Блокеры: коммит и приёмка

**git.** В этом чекауте git не работает:

```
$ git status
fatal: не является репозиторием git: ~/axiom/.git/worktrees/swarm-cc-impl-1-18ec4b164ce98a47-4041547-0
```

`.git` — файл `gitdir: ~/axiom/.git/worktrees/...`, но каталога
`~/axiom` на хосте нет. Коммит **невозможен**; изменения лежат в
рабочем дереве. Предлагаемый subject:

```
env(decode-guard): compact JSON + grammar-over-ngram priority (offer-43)
```

`offer-43` — id из `.arch-handoff/SWARM.json` (`"task": "offer-43"`).

**Приёмка.** Команда из `TASK.md`:

```bash
spine control check . --baseline .arch-handoff/accept-baseline.json --json \
  --base 9b754d9c9c783888588edd6baf2a7bded6588ec3
```

в песочнице невыполнима: `spine` и `target/release/arch-ml` отсутствуют
(`which spine` → пусто), как и `~/axiom`. Гейт не запускался;
это не PASS и не FAIL, а NOT_RUN — вердикт остаётся за оркестратором.

## 7. Границы

Тронуты только `env/**`, `docs/reviews/**`, `evidence/facts/**` (ADR-176).
`net/**`, `docs/adr`, `ARCHITECTURE-SPINE.md`, SFT-стадия и пороги не менялись.
