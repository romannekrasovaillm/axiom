# W2-9 — единый рендер входа ролей: фасад ≡ клиент эвала (29.11.2026)

- **Линия:** W2-9 (offer-65), база `853a635f` (ветка `feat/pocket-3day`), экземпляр `cc-impl-3`.
- **Основание:** ADR-082 §3 (контракт `compact-v1`), ADR-083 (единая сериализация
  `chat-v1`), ADR-075 (продуктовый путь `ArchSpine → OpenAI-compat → /v1/chat/completions`),
  AD-11 (вердикт не зависит от окружения — пины значениями).
- **Находка:** finding-39 (Board, 29.11): `tools/role_render.py:4-6` заявляет «одна
  функция на данные, эвал и фасад», но `env/pocket_server.py` рендер не применял.
  Рендер делали только клиент `tools/eval_roles.py` (`:645-656`, `:2007`) и сборщик
  `tools/build_role_sft.py`; продуктовый вызов получал «сырой» журнал. Измерено
  28.11 на v2d: `json_valid 0,48` при `render none` против `0,973` при `compact-v1`
  (n=150) — числа относятся к клиентскому рендеру и на продукт не переносились.

## 1. Что изменено

| Файл | Изменение |
|---|---|
| `env/pocket_server.py` | `--role-render {none,compact-v1}` (default `none`); `apply_role_render` — вызов ровно `tools/role_render.render_compact` с дефолтным `max_chars`; рендер в `prepare_messages`/`build_prompt` до сериализации; `/health.role_render`; флаг в `create_server`/CLI/лог |
| `env/tests/test_role_render_identity.py` | новый: 24 golden R9, идентичность фасад≡клиент токен-в-токен, байтовый регресс `none`, `/health` |
| `tools/eval_roles.py` | `--render facade`; фактический `render` из `/health` в отчёт и пины; отказ при расхождении заявленного и фактического режима; `render_requested`/`render_source` |
| `tools/tests/test_eval_roles_render.py` | +7 тестов: `facade`, отказ на расхождении, legacy-фасад без поля, отказ вне живого фасада |
| `tools/tests/test_pocket_server.py` | две точные сверки `/health` дополнены `role_render: "none"` |

Раскладка `chat-v1` (`--prompt-format tokens`, ADR-083) не менялась: BOS, EOS после
каждого хода, `<|assistant|>` в конце — прежние; рендер меняет только содержимое
user-ходов до токенизации. Декодер/guard, обработка `<think>`, `evaluate_r2` и хуки
журнала не тронуты (зоны offer-58/offer-64/offer-57).

### Контракт флага

- `--role-render none` — поведение побайтово прежнее (пин в тесте).
- `--role-render compact-v1` — к входным `messages` применяется
  `role_render.render_compact(messages)` (тот же модуль, тот же
  `DEFAULT_MAX_CHARS = 1200`), затем прежний путь `prepare_messages` →
  `build_prompt_ids` (или `build_prompt` для `text`).
- `/health` всегда отдаёт `role_render` — и при `--stub`, и после загрузки
  чекпойнта. Поле конфигурационное (не `null`): оператор сверяет режим до
  дорогих запросов.
- Неизвестный идентификатор — `ValueError` на конструкторе и в
  `apply_role_render`, а не тихий `none`.

## 2. Изменение промпта: байты и токены на трёх примерах

Замер на CPU, без модели и GPU. Токены — реальный локальный словарь
`.scratch/pipeline-v6/tok48k/variantB/tokenizer.json`
(`sha256 03277bf1d9ee5c9389e8cb16d823d3094eee56c8d41cbddfb189d1a4436f5658`,
`vocab_size 48000`); это копия 48k-словаря в дереве, **не** пинованный
`~/gb10-shared` tokenizer.model — числа токенов ниже служат для сравнения
«до/после», а не как пин приёмки.

Журнал — массив `{step, status, exit_code}`, сообщения: system «Ты — роль R9…» +
user «Определи статус по журналу.\n<журнал>». Промпт — `build_prompt` (text).

| Пример | user, байт | промпт, байт | промпт, токенов | обрезка |
|---|---|---|---|---|
| 3 шага | 202 → 98 | 322 → 218 | 86 → 57 | нет |
| 20 шагов | 1054 → 372 | 1174 → 492 | 364 → 182 | нет |
| 80 шагов | 4054 → 1230 | 4174 → 1350 | 1381 → 592 | да, `… (+9 шагов не показано)` |

Сокращение промпта: 32% / 58% / 57% по токенам. Для 80 шагов `max_chars=1200`
считает символы (не байты), поэтому user после рендера — 1190 символов / 1230
байт; таблица обрезана по целым строкам, суффикс честно называет скрытые шаги.
Рендер детерминирован и не мутирует вход (тесты `tools/tests/test_role_render.py`).

## 3. Тест идентичности (env/tests)

`env/tests/test_role_render_identity.py` — 31 тест, все зелёные:

- **24 golden-записи R9** (контракт `axiom/role-sft-v1`, `split=golden`):
  журналы 1…75 шагов, у длинных срабатывает обрезка (негативный контроль:
  минимум одна обрезанная запись обязательна). Для каждой записи:
  - `фасад(--role-render compact-v1)` → `prepare_messages` → `build_prompt_ids`
    **токен-в-токен** равен клиентскому пути
    `eval_roles.request_messages → apply_render(compact-v1) → prepare_messages →
    build_prompt_ids`;
  - контроль: промпт без рендера отличается (иначе тест не доказал бы, что
    фасад рендер применил).
- **`none` — байтовый регресс:** литеральный пин
  `<|system|>…\n<|user|>…\n<|assistant|>` (в т.ч. с каталогом `tools[]`) и
  литеральный пин chat-v1 id-списка (BOS + `<|role|>` + content + EOS…).
- **`/health`** на реальном HTTP-сервере (`--stub`) отдаёт `role_render` для
  `none` и `compact-v1`.
- Токенизатор теста — детерминированный посимвольный (1 символ = 1 токен):
  идентичность не зависит от словаря; сама раскладка chat-v1 проверяется
  `env/tests/test_role_prompt.py` на BPE.

## 4. eval_roles: режимы и отказ при расхождении

`--render` теперь `none | compact-v1 | facade`:

- `none` (default) — клиент не рендерит; фасад обязан не рендерить.
- `compact-v1` — клиент рендерит; фасад обязан быть в том же режиме.
- `facade` — клиент **не** рендерит; фактический режим берётся из
  `/health.role_render` и пишется в отчёт значением. Требует живого фасада
  (`--base-url` без `--stub-responses`); без поля `role_render` — отказ.

Правило сверки (до дорогих запросов, fail-closed): если `/health` отдаёт
`role_render`, он обязан совпасть с `--render`; иначе `InputError` (exit 2), отчёт
не пишется, ни один запрос не уходит. Отсутствие поля у фасада старой ревизии
трактуется как `none` (старый фасад действительно не рендерил) — это сохраняет
обратную совместимость `--render none`, но `--render compact-v1` против такого
фасада отказывает, потому что фактический режим не подтверждён.

Отчёт (`axiom-role-acceptance/1`) несёт:

```json
{
  "render": "compact-v1",
  "render_requested": "facade",
  "render_source": "facade_health",
  "render_max_chars": 1200,
  "pins": {"render": "compact-v1", "render_requested": "facade",
           "render_source": "facade_health"}
}
```

`render` — фактический режим (для `facade` — значение из `/health`), не
декларация CLI. `render_source` отличает `cli` от `facade_health` (и
`facade_unresolved`, если фасад не ответил и вердикт и так `NOT_MEASURED`).

Семантика `compact-v1` + фасад `compact-v1`: клиент рендерит и фасад применяет
ту же функцию повторно. Для журнала-первого-массива повтор идемпотентен, но
единственный чистый путь приёмки — `--render facade` (рендер ровно один раз, в
фасаде; тот же вход, что давал старый клиентский рендер).

## 5. Команды запуска

### 5.1 Стенд приёмки (фасад рендерит, эвал не рендерит)

```bash
python3 env/pocket_server.py \
  --config-path net/config-arch195m.json \
  --ckpt ~/gb10-shared/runs/sft-r9-v2d/sft_step_4000 \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --host 127.0.0.1 --port 8095 --prompt-format tokens \
  --role-render compact-v1 --seed 1337 --decode-guard r9

curl -s http://127.0.0.1:8095/health   # role_render == "compact-v1"

python3 tools/eval_roles.py \
  --base-url http://127.0.0.1:8095/v1 --model axiom-arch-slice \
  --golden ~/gb10-shared/datasets/roles-v1-s1337/golden.jsonl \
  --roles r9 --n 150 --render facade \
  --backend gpu --precision highest --determinism xla_gpu_deterministic_ops \
  --ckpt ~/gb10-shared/runs/sft-r9-v2d/sft_step_4000 \
  --ckpt-tree-hash <tree_hash из /health> \
  --tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model \
  --out evidence/runs/w2-9-accept/eval-r9-150.json
```

Перед запуском оператор обязан сверить `tree_hash`/`tokenizer`/`role_render`
значениями с `/health` (урок finding-38: пины — значения, а не декларации).
Путь чекпойнта и golden здесь — шаблон: подставить фактические из кампании.

### 5.2 Продукт (ArchSpine → generic OpenAI-compat → фасад)

```bash
python3 env/pocket_server.py \
  --config-path net/config-arch195m.json \
  --ckpt <каталог шага> --tokenizer-dir <каталог словаря> \
  --host 0.0.0.0 --port 8095 --prompt-format tokens \
  --role-render compact-v1 --decode-guard r9 --seed 1337
```

ArchSpine шлёт в `POST /v1/chat/completions` **исходные** сообщения с журналом;
рендер выполняет фасад до `prepare_messages`/`build_prompt_ids`. Клиенту
рендерить не нужно и нельзя (иначе двойной рендер). Проверка режима —
`GET /health` → `role_render`.

### 5.3 Только проверка без GPU

```bash
python3 -m pytest env/tests/test_role_render_identity.py -q
python3 -m pytest tools/tests/test_eval_roles_render.py tools/tests/test_pocket_server.py -q
python3 tools/check_reward_isolation.py
```

## 6. Прогоны и результаты

Выполнено на CPU (GPU не трогался, AD-7; GB10 занят rl4-anchor):

| Команда | Результат |
|---|---|
| `pytest env/tests -q` | `248 passed, 34 skipped, 4 xfailed, 3 failed` — 3 красных **до** правки и вне её модулей (см. §7) |
| `pytest env/tests/test_role_render_identity.py -q` | `31 passed` |
| `pytest tools/tests -q` | полный прогон в песочнице: наблюдалось `99 failed, 1717 passed, 19 skipped, 51 errors` — красные/env-дефекты песочницы (нет git для `test_a4_*`, нет optional-зависимостей); это не вердикт линии (см. §7) |
| `pytest` по 12 файлам, импортирующим `pocket_server`/`eval_roles`/`role_render` | `225 passed, 14 skipped, 4 xfailed` — новых красных нет |
| `python3 tools/check_reward_isolation.py` | PASS, 0 нарушений; замечание `SCAN-FALLBACK-FILESYSTEM` (в песочнице нет git) |
| сквозной смоук | stub-фасад `--role-render compact-v1` + `eval_roles --render facade`: `/health` → `compact-v1`, отчёт `render=compact-v1`, `render_source=facade_health`, 1 запрос, статус `NOT_MEASURED` только из-за `--diagnostic` |

Сводка прогонов и причина красных — `evidence/runs/w2-9-role-render/pytest-summary.json`;
замеры промпта — `evidence/runs/w2-9-role-render/measurements.json`.

## 7. Ограничения среды и честные красные

Песочница исполнителя — bwrap с read-only корнем дерева и без git-метаданных:
`.git` указывает на `~/axiom/.git/worktrees/...`, которого в песочнице нет.
Следствия, не относящиеся к правке:

- `git`-команды падают, поэтому коммит в ветке сделать нельзя из этой среды;
  изменения лежат в рабочих файлах worktree, их забирает харнесс/архитектор.
- `tools/tests/test_a4_manifest.py` и `tools/tests/test_a4_pipeline.py` не
  собираются: на этапе импорта вызывают `git rev-parse --show-toplevel` и
  падают на отсутствии репозитория.
- `env/tests/test_r1_workspace_ruleset.py::test_excluded_infra_rules_detected_dynamically`
  и `::test_filter_removes_infra_violation_but_keeps_it_transparent` красные:
  `EXCLUDED_INFRA_RULES` в `env/verifier.py` отстал от `CONSTRAINTS.yaml`
  (в наборе появились C-050…C-058). Правка константы — вне зоны W2-9.
- `env/tests/test_corruption_semantic.py::test_claim_inversion_invisible_to_structural_gates`
  красный: хелпер теста передаёт список glob'ов в `Path.glob` (ожидается строка);
  в `CONSTRAINTS.yaml` правило стало списком. Это дефект тестового хелпера, не
  рендера.

Ни один из этих красных не импортирует `env/pocket_server.py`/`tools/eval_roles.py`
и воспроизводится без правки. Целевые тесты линии зелёные.

## 8. Что НЕ доказано без GPU

- Перенос `json_valid 0,973` (клиентский рендер) на продуктовый путь: нужен
  живой чекпойнт v2d и `/v1/chat/completions` с `--role-render compact-v1`;
  числа снимет архитектор на стенде. Ожидание: продуктовый путь даёт тот же
  вход, что и приёмочный клиентский рендер, поэтому `json_valid` не должен
  отличаться; это гипотеза, а не измерение.
- Влияние `compact-v1` на латентность/TTFT и на долю `grammar_deadlock` при
  `--decode-guard r9` — только GPU-прогон.
- Токены в §2 — локальный 48k-словарь, не пинованный `~/gb10-shared`; на стенде
  сверить `tokenizer_hash` и пересчитать при необходимости.
- Поведение реального ArchSpine-клиента (какие сообщения и в каком порядке он
  шлёт) проверено по контракту ADR-075, но не живым вызовом.

## 9. Риски и границы

- Двойной рендер в режиме `--render compact-v1` при фасаде с тем же флагом:
  идемпотентен для журнала-первого-массива, но не гарантирован для текста с
  несколькими журналами. Для приёмки использовать `--render facade`.
- Legacy-фасад без `role_render` в `/health`: `--render none` совместим,
  `--render compact-v1`/`facade` отказывают — это намеренно, чтобы отчёт не
  заявлял неподтверждённый режим.
- Флаг по умолчанию `none` сохраняет побайтовое поведение продукта до включения
  оператором; после включения `compact-v1` продукт обязан перезапуститься с
  флагом (ADR-082 §3), иначе рендер снова потеряется — стражем служит
  `/health.role_render` в отчёте приёмки.
