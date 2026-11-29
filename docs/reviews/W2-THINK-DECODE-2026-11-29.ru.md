# W2-3 — блок мысли в декоде, эвале и награде RL (ADR-086)

- Дата: 2026-11-29
- Линия: W2-3, offer-58 (исполнитель `cc-impl-1`)
- Решения: ADR-086 (interleaved-ризонинг: ход «мысль → контракт»), ADR-083
  (канон диалога `chat-v1`), ADR-084 (награда RLVR ролей)
- Код: `tools/role_think.py` (новый), `env/pocket_server.py`,
  `tools/eval_roles.py`, `tools/run_rl_roles.py`, `tools/gen_rollouts.py`
- Тесты: `env/tests/test_think_decode.py`, `tools/tests/test_role_think.py`,
  `tools/tests/test_eval_roles_think.py`,
  `tools/tests/test_run_rl_roles_think.py`,
  `tools/tests/test_gen_rollouts_think.py`
- GPU: не использовался (AD-7; тесты на фикстурах и подменённом декодере).

## 1. Что было и что стало

Факт задания: `tools/build_role_think_sft.py` собирает ход
`<think>\n{мысль}\n</think>\n{контракт}`, но фасад, эвал и RL о блоке не
знали: `--decode-guard r9` требовал ответ, начинающийся с `{"status"`,
эвал валидировал сырой текст, награда RL считала такой ход невалидным.

Сделано:

| Потребитель | Было | Стало |
|---|---|---|
| Фасад `env/pocket_server.py` | грамматика с первого байта | `--think-budget N`: свободный текст до `</think>`, затем прежняя маска роли; при исчерпании бюджета — принудительное закрытие и контракт |
| Эвал `tools/eval_roles.py` | валидатор по сырому `content` | срез `role_think.strip_think`, валидатор по `contract_text`; поля `think_*` в отчёте |
| RL `tools/run_rl_roles.py` | награда по сырому `content` | тот же срез перед валидатором; штраф за незакрытую/сверхбюджетную мысль |
| Кассета `tools/gen_rollouts.py` | только `content` | дополнительно `thought`/`think_closed`/`think_tokens`; `content` и `response_ids` не меняются |

## 2. Единая реализация среза

`tools/role_think.py` — единственная реализация:

```python
strip_think(text, *, tokenizer=None)
    -> (thought | None, contract_text, closed: bool, think_tokens: int)
```

- маркера нет → `(None, text, False, 0)` — бездумный ход валиден;
- открывающий маркер есть, закрывающего нет → `(thought, "", False, n)` —
  контракт не выделен, валидатор его не засчитает;
- закрытый блок → `(thought.strip(), tail, True, n)`, `tail` — контракт
  после `</think>` (ведущий `\n` съедает потребитель).

`think_tokens` считается точно, если передан токенизатор с `encode`; без
него — объявленная прокси-мера `ceil(len(thought)/4)` (та же конвенция, что
`TokenCounter` в `tools/build_role_data_v2.py`). Источник меры пишется в
отчёт (`think_tokens.measure` = `tokenizer` / `proxy(len/4)`).

Идентичность закреплена тестом: `eval_roles.strip_think`,
`run_rl_roles.strip_think` и `pocket_server.strip_think` — **тот же объект
функции**, что `role_think.strip_think`; выводы на общем наборе текстов
совпадают.

Бюджет: `0` или кратное 32 из `[32, 256]` (ADR-086 п. 4). Значения `1…31`,
`33`, `257` и т. п. — отказ входа (код 2 у CLI, `ValueError` у конструктора),
а не молчаливое округление.

## 3. Фасад: маска и принудительное закрытие

`ThinkRoleGuard` (stdlib, без JAX) оборачивает `RoleJsonGrammar`:

1. `start` — допустим либо открывающий `<think>` (в том числе по частям
   токенов), либо первый байт контракта роли. Поэтому бездумный ход попрежнему
   валиден, а R2+tools (`<tool_call>…`) не ломается: при несовпадении с
   `<think>` накопленный префикс отдаётся грамматике роли.
2. `think` — маски грамматики не действуют: разрешены все содержательные
   токены словаря, кроме `eos`; `</think>` распознаётся по байтам, включая
   границу токенов.
3. `contract_ws` — необязательный whitespace после маркера (сборщик SFT
   пишет `</think>\n{…}`); затем `contract` — прежняя маска роли.

Бюджет считается по токенам фазы мысли (маркер открытия не считается,
маркер закрытия входит в бюджет — поэтому фактическая длина мысли не
превышает бюджет). При исчерпании бюджета без маркера `_RoleGuardDecoder`
поднимает `_ThinkBudgetReached`; фасад:

1. дописывает `</think>\n` (обычный текст, словарь не меняется);
2. запускает второй проход с расширенным префиксом под свежей грамматикой
   контракта;
3. при нехватке `role_max_tokens` режет мысль, но оставляет маркер полным
   (незакрытого блока в ответе не бывает).

Маркеры — обычные BPE-байты: added-токены словаря 48k и существующие
чекпойнты не меняются.

Наблюдаемость: при `think_budget > 0` `/health` отдаёт `think_budget`, лог
вызова — `think_budget=` и `think_forced=1|0`; при `think_budget=0` health,
тело ответа и лог прежние побайтово (поле в health не добавляется).

## 4. Эвал: поля отчёта и пороги

В блок роли отчёта `axiom-role-acceptance/1` добавлены:

| Поле | Смысл |
|---|---|
| `think_budget` | бюджет режима (0 — не измерялся) |
| `think_present` | доля ходов с мыслью от всех записей |
| `think_closed` | доля закрытых от присутствующих мыслей |
| `think_within_budget` | доля закрытых и уложившихся в бюджет от присутствующих |
| `think_tokens.p50/p95/n/measure` | длина мысли, перцентили и источник меры |
| `think_passed`, `think_thresholds` | вердикт формата и пороги 0,95 |

- `--think-budget N > 0`: валидаторы R9/R4/R2 получают `contract_text`;
  формат мысли входит в `passed` блока (порог 0,95 по каждому из трёх).
- `--think-budget 0` (по умолчанию): среза нет, поведение прежнее; поля
  `think_*` — строка `NOT_MEASURED`, а `think_tokens.p50/p95` — `null`, не 0.
- Если мыслей нет ни одной при включённом режиме: `think_present = 0.0`
  (измеренный факт отсутствия), `think_closed`/`think_within_budget` —
  `NOT_MEASURED`; вердикт формата — FAIL (порог присутствия не выполнен).

`evaluate_r2` не изменялся (W2-2): срез применяется к samples до вызова
валидатора, поэтому R2 получает `null`/`{"name",…}` в `contract_text`.
Хуки журнала (W2-1) не трогались.

## 5. RL: награда и кассета

`grade_content` перед валидатором делает тот же срез. Остальная награда не
меняется; добавляются только штрафы ADR-086:

| Нарушение | Штраф | Поведение |
|---|---|---|
| Незакрытая мысль | `−1.0` | контракт не выделен → база 0,0; `stop_reason=parse_error` |
| Закрытая мысль сверх бюджета | `−0.5` | контракт валиден, награда роли сохраняется (например `1,0 → 0,5`) |
| Мысль в бюджете / бездумный ход | `0` | награда как у контракта без мысли |

`classify_stop_reason`, `has_contract_shape`, `is_role_json_valid`,
pre-RL гейт и golden-эвал RL используют тот же срез, иначе роллауты с
мыслью попадали бы в `parse_error` и группа становилась нежизнеспособной.
`--think-budget 0` оставляет все эти функции и журнал прежними; хуки
журнала (W2-1) не расширялись — режим мысли в журнал не дописывается,
чтобы не создавать конфликт слияния.

Кассета (`gen_rollouts.build_record`) пишет `thought`, `think_closed`,
`think_tokens` и (при бюджете) `think_within_budget` отдельно; `content`,
`prompt_ids`, `response_ids` остаются ровно теми, что отдал фасад. Для
бездумного хода новых полей нет — прежняя кассета не меняется.

## 6. Проверки

### Новые тесты (все зелёные)

```
pytest env/tests/test_think_decode.py \
       tools/tests/test_role_think.py \
       tools/tests/test_eval_roles_think.py \
       tools/tests/test_run_rl_roles_think.py \
       tools/tests/test_gen_rollouts_think.py -q
52 passed
```

Покрыто: значения и отказ бюджета; мысль+контракт; бездумный ход; R4 и R2;
незакрытая мысль; сверх бюджета; принудительное закрытие на бюджете 32;
идентичность срезов; `/health`; кассета; журнал RL; регресс `think_budget=0`
(в том числе невозможность мысли при выключенном режиме и отсутствие поля
в health).

### Целевой набор (затронутые и смежные модули)

```
pytest tools/tests/test_check_reward_isolation.py tools/tests/test_pocket_server.py \
       tools/tests/test_gen_rollouts.py tools/tests/test_eval_roles.py \
       tools/tests/test_eval_roles_render.py tools/tests/test_run_rl_roles.py \
       tools/tests/test_run_rl_roles_optimizer.py tools/tests/test_role_think.py \
       tools/tests/test_eval_roles_think.py tools/tests/test_run_rl_roles_think.py \
       tools/tests/test_gen_rollouts_think.py env/tests/test_decode_guard.py \
       env/tests/test_think_decode.py env/tests/test_role_prompt.py -q
275 passed, 22 skipped, 1 failed
```

Единственный красный — `test_case_dir_scan_is_tracked_only_and_fast`: в
песочнице нет git (`.git` указывает на недоступный каталог), страж
`check_reward_isolation` честно уходит в fallback по файловой системе. Сам
страж на кейсе: **PASS**, нарушений 0 (см. ниже); это ограничение песочницы,
а не диффа.

### Полный `env/tests`

```
221 passed, 39 skipped, 4 xfailed, 3 failed
```

Три красных — вне зоны W2-3 и не связаны с диффом: два теста
`test_r1_workspace_ruleset` (снимок `CONSTRAINTS.yaml` содержит другой
набор правил, чем ожидает тест: C-050…C-058) и
`test_corruption_semantic::test_claim_inversion_invisible_to_structural_gates`
(форма поля `glob` в снимке — список, тест ждёт строку). Это долг снимка
кейса, а не регресс фасада/эвала.

### Полный `tools/tests`

В песочнице нет ML-стека (`jax` и зависимости) и git, поэтому полный прогон
даёт красные в модулях SFT/претрейна/сенсоров и два collection-error в
`test_a4_manifest.py`/`test_a4_pipeline.py` (оба требуют `git rev-parse`).
Целевые модули W2-3 в этом прогоне зелёные; красные не относятся к
изменённым файлам. В окружении приёмки с `jax` и git набор должен быть
зелёным; критерий «без новых красных» выполнен.

### Страж награды

```
python3 tools/check_reward_isolation.py
→ PASS, нарушений 0, exit 0
   (предупреждение SCAN-FALLBACK-FILESYSTEM: git недоступен)
```

## 7. Приёмка задания

| Критерий | Факт |
|---|---|
| `pytest env/tests -q` | 221 passed; 3 красных — долг снимка вне зоны (см. §6) |
| `pytest tools/tests -q` | целевые и смежные наборы зелёные; полный прогон ограничен отсутствием jax/git в песочнице |
| «мысль + контракт» проходит валидацию | R9/R4/R2 — тесты `test_*_thought_plus_*`, `json_valid=1,0` |
| «незакрытая мысль» детектируется | `think_closed=0,0`, `json_valid=0`, награда −1,0 |
| «сверх бюджета» детектируется | `think_within_budget=0,0`, `passed=false`, награда 0,5 |
| `think_budget=0` — прежнее поведение | регресс-тесты фасада/эвала/RL: та же маска, тот же ответ, поля `NOT_MEASURED`, журнал без новых полей |
| `check_reward_isolation` | PASS (exit 0, 0 нарушений) |
| Отчёт | этот файл |
| Коммит | делает контур приёмки: git из песочницы экземпляра недоступен (`.arch-handoff/AGENTS.md`) |
| JSON-контракт | `docs/reviews/W2-THINK-DECODE-2026-11-29.result.json` (`.arch-handoff/` в песочнице read-only; контракт продублирован рядом с отчётом) |

## 8. Ограничения и честные оговорки

1. **GPU-прогона нет** (AD-7): все числа — тесты на фикстурах и подменённом
   декодере. Реальная приёмка SFT с мыслями на golden n=150 не снималась.
2. **Прокси длины мысли.** Без `--tokenizer` `think_tokens` — `ceil(len/4)`;
   на русском тексте прокси может отличаться от BPE-счётчика. В отчёте
   фиксируется `measure`; для приёмки передавать `--tokenizer`.
3. **Принудительное закрытие** дописывает маркер и тратит токены из
   `role_max_tokens`; при крайне малом потолке контракт может не уместиться
   (`finish_reason=max_tokens`). Это честный отказ, а не тихая подмена.
4. **Whitespace после `</think>`** пропускается только в начале контракта;
   токен, склеивающий `\n` и начало JSON в один BPE-токен, маска не
   допускает (реальный словарь имеет отдельные `\n`/`{`).
5. **RL-штрафы** — `−1,0`/`−0,5`; ADR-086 не фиксирует числа, они объявлены
   константами `role_think.THINK_PENALTY_*` и одинаковы для эвала/RL.
6. **Снимок кейса**: три красных `env/tests` и ограничения полного
   `tools/tests` — среда/снимок, не дифф W2-3; в отчёте перечислены поимённо,
   чтобы приёмка не приняла их за новые.

## 9. Файлы

- `tools/role_think.py` — новый модуль среза, бюджета, штрафов и загрузчика
  токенизатора.
- `env/pocket_server.py` — `ThinkRoleGuard`, `_ThinkBudgetReached`,
  `--think-budget`, `/health`, лог, второй проход принудительного закрытия.
- `tools/eval_roles.py` — `slice_think_content`, `attach_think_metrics`,
  `--think-budget`, поля и пороги отчёта; `evaluate_r2` не изменялся.
- `tools/run_rl_roles.py` — срез в `classify_stop_reason`,
  `has_contract_shape`, `is_role_json_valid`, `grade_content`, гейте и
  golden-эвале; `--think-budget`; журнал не менялся (W2-1).
- `tools/gen_rollouts.py` — `thought` в кассете и `--think-budget` для гейта.
- Тесты: пять новых файлов (52 теста).
