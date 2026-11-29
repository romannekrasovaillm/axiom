# DELTA: THINK-DATA — «мысль перед контрактом» для ролей R2/R9 (ADR-086)

- Дата: 2026-11-29 · Решение: `docs/adr/ADR-086-interleaved-rizoning-v-axiom-hod-mysl-kontrakt.md`
  (принят 29.11.2026)
- Связь: ADR-070 (роли R2/R9), ADR-082 (инженерные рычаги), ADR-083 (канон диалога),
  AD-2 (вердикт механический), AD-12 (чистота eval), AD-14 (формат генератора = формат обучения)
- Артефакты: `tools/teacher_think.py`, `tools/build_role_think_sft.py`, тесты
  `tools/tests/test_teacher_think.py`, `tools/tests/test_build_role_think_sft.py`
- Существующие файлы, данные, чекпойнты и фасад не меняются.

## 1. Что и зачем

ADR-086 вводит ход роли «блок мысли → контракт»: ассистентский ход сериализуется как
`<think>…</think>`, затем JSON-контракт роли. Маркеры — обычный текст, словарь 48k и
все чекпойнты не меняются.

Данные для этого хода собираются **дистилляцией учителя** по методике скилла
`tui-agent-beam-k2-horizon:tool-call-reasoning-data`:

- исходные записи контракта `axiom/role-sft-v1` сохраняются дословно; учитель только
  дописывает короткую оперативную мысль;
- мысль обосновывает следующее действие (вызов инструмента или вывод статуса) по
  информации, доступной в этот момент, а не пересказывает будущий результат;
- каждая запись проверяется механически; отказы считаются по причинам;
- ученик оценивается по точности вызова/статуса и стоимости вывода, а не по длине мысли
  (сама приёмка полезности — ADR-086 §7, вне этого пакета).

Пакет даёт две вещи:

1. `tools/teacher_think.py` — генерация мысли учителем + механическая верификация +
   карточка набора.
2. `tools/build_role_think_sft.py` — сборка двух SFT-наборов на одних и тех же записях:
   `train-think.jsonl` (с мыслью) и `train-control.jsonl` (контроль без мысли), манифест
   и `verify` каталога.

Соответствие методике скилла:

- непустая мысль требуется для каждого целевого хода ассистента: в наборы попадают
  только записи с принятой мыслью, отвергнутые честно считаются в карточке по причинам;
- запись принимается, только если исходные сообщения, вызовы, аргументы и их порядок
  не изменены (структурная проверка при генерации и повторная при сборке/verify);
- доходность набора отчитывается категориями отказов (`rejected_by_reason`, `skipped`);
- ученик оценивается по точности вызова/статуса, доле невалидных вызовов и токенам
  вывода, а не по длине мысли (приёмка полезности — ADR-086 §7, вне этого пакета;
  длина мысли — объект контроля бюджета, не цель).

## 2. Контракт данных

### 2.1. Вход учителя

jsonl, запись контракта `axiom/role-sft-v1` (`docs/specs/role-sft-v1.schema.json`):
`{id, role, messages: [system, user, assistant], meta}`, роль `R2` или `R9`.
Вход учителя не должен уже содержать `think`/`meta.teacher` — учитель принимает только
исходные записи.

### 2.2. Выход учителя (каталог `--out`)

`teacher-think.jsonl` — одна строка на обработанную запись:

```json
{
  "id": "r9-…",
  "role": "R9",
  "messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"},
               {"role": "assistant", "content": "…", "assistant_mask": 1}],
  "meta": {
    "…": "исходные поля meta без изменений",
    "teacher": {
      "model": "имя-модели-учителя",
      "prompt_version": "think-v1",
      "accepted": true,
      "reject_reason": null,
      "attempts": 1,
      "hindsight_warning": false
    }
  },
  "think": "короткая оперативная мысль"
}
```

Правила:

- все исходные поля равны исходнику (равенство значений; добавлены только верхний
  `think` и `meta.teacher`);
- `think` — непустая строка без символов управления (перевод строки допускается:
  мысль R9 многострочная), длина ≤ `--max-think-chars` (по умолчанию 700);
- у отвергнутой записи ключа `think` **нет**; `meta.teacher.accepted=false`, в
  `reject_reason` — машинная причина (отказ учителя — с диагностикой транспорта);
- `meta.teacher.attempts` — сколько запросов сделано (1 или 2: один повтор по правилам
  роли), `hindsight_warning` — эвристика «будущих» цифр/идентификаторов (§4.3).

`card.json`:

```json
{
  "schema": "axiom-teacher-think-card/1",
  "status": "ok | failed",
  "role": "r2 | r9",
  "prompt_version": "think-v1",
  "model": "…", "base_url": "…", "temperature": 0.3, "max_tokens": 220,
  "max_think_chars": 700, "seed": 1337, "concurrency": 4,
  "source": {"path": "…", "sha256": "…", "records": 100, "selected": 100},
  "prompts": {"path": "docs/specs/THINK-DATA.delta.md", "sha256": "…",
              "prompt_version": "think-v1"},
  "output": {"path": "…/teacher-think.jsonl", "sha256": "…", "records": 100},
  "records_in": 100,
  "resumed": 0,
  "processed": 100,
  "accepted": 87,
  "rejected": 13,
  "rejected_by_reason": {"r9_status_mismatch": 5, "teacher_http_error": 8},
  "teacher_tokens": 51234,
  "teacher_tokens_responses": 95,
  "think_chars": {"p50": 210, "p95": 430},
  "hindsight_warnings": 0,
  "throughput_records_per_hour": 1234.5,
  "wall_clock_s": 291.7,
  "started_at": "2026-11-29T…"
}
```

`rejected_by_reason` — ключи без текста диагностики (категория до `:`); полный текст
отказа — в `meta.teacher.reject_reason` соответствующей строки. `throughput_records_per_hour`
считается по обработанным в этом прогоне записям (accepted+rejected); `--resume` его не
завышает.

### 2.3. Выход сборки (каталог `--out`)

`train-control.jsonl` — запись контракта `axiom/role-sft-v1`:

- поля записи исходные, верхний `think` удалён;
- `meta.think_source = {"teacher_model": "…", "prompt_version": "think-v1"}`;
  `meta.teacher` сохраняется как провенанс;
- `assistant.content` — исходный ответ (R2) или заново собранный минимальный
  контракт R9: `{"status":"<оракул>","assumptions":[],"open_questions":[],
  "conflicts_with_prior_decisions":[]}` — компактный JSON без пробелов после `:` и `,`.
  Исходные цели R9 несут шаблонные фразы с выдуманными ссылками (ADR-086 §2 п. 4
  Context), поэтому контроль учится на механическом оракуле.
- `meta.expected` исходника сохраняется как провенанс, но целью обучения не является:
  целью служит `assistant.content`.

`train-think.jsonl` — та же запись, `assistant.content`:

```text
<think>
{мысль}
</think>
{контракт из control}
```

(Для R2 «контракт из control» — исходный ответ дословно.)

Порядок записей и `id` в обоих файлах совпадают. Записи без принятой мысли в набор не
попадают и считаются в `skipped.missing_think`; записи чужих ролей — в
`skipped.other_role`. Повторная проверка мысли при сборке: R2 — имя инструмента или
признак отказа, R9 — вывод совпадает с оракулом по журналу; расхождение — отказ сборки.

`manifest.json`:

```json
{
  "schema": "axiom-role-think-sft-manifest/1",
  "builder": {"name": "tools/build_role_think_sft.py", "version": "axiom-role-think-sft/1"},
  "inputs": [{"path": "…", "sha256": "…", "records": 100}],
  "tokenizer": {"path": "… | null", "sha256": "… | null", "measure": "…"},
  "outputs": {
    "train_think":   {"path": "train-think.jsonl",   "sha256": "…", "bytes": 0, "records": 0},
    "train_control": {"path": "train-control.jsonl", "sha256": "…", "bytes": 0, "records": 0}
  },
  "records": {"total": 0},
  "records_by_role": {"r2": 0, "r9": 0},
  "r9_status_counts": {"complete": 0, "partial": 0, "blocked": 0},
  "r2_null": {"null": 0, "calls": 0, "null_share": 0.0},
  "think_chars": {"p50": 0, "p95": 0, "max": 0, "n": 0},
  "think_tokens": {"p50": 0, "p95": 0, "max": 0, "n": 0, "measure": "…"},
  "turn_tokens": {
    "think":   {"p50": 0, "p95": 0, "max": 0, "n": 0, "measure": "…"},
    "control": {"p50": 0, "p95": 0, "max": 0, "n": 0, "measure": "…"}
  },
  "skipped": {"missing_think": 0, "other_role": 0},
  "golden": {"inputs": [], "ids": [], "overlap_by_id": 0, "status": "clean | not_checked"},
  "checks": {…}
}
```

- Токены мысли и полного хода считаются тем же stdlib-парсером, что
  `tools/build_role_data_v2.py`: `build_sft_mix.TokenizerV2` (`--tokenizer`); без
  токенизатора — честная прокси-мера `len/4` с пометкой `measure`.
- `turn_tokens.*.p95` — ориентир для выбора `seq_len` (полный ход с мыслью и без).
- `golden.ids` — id golden-записей, переданных `--golden`; проверка пересечения по id
  выполняется при сборке (пересечение > 0 — отказ сборки, AD-12) и повторяется
  `verify`. Без `--golden` статус `not_checked`, а `verify` помечает проверку как
  неизмеренную.
- В манифесте нет времени сборки: повторный прогон на тех же входах даёт побайтно те же
  `train-think.jsonl`, `train-control.jsonl` и `manifest.json`.

## 3. Промпты учителя (`prompt_version = think-v1`)

Тексты промптов живут **в этом файле**, а не в коде: `teacher_think.py` по умолчанию
читает `docs/specs/THINK-DATA.delta.md` и извлекает блоки с метками
`<!-- think-prompt:r2 -->` / `<!-- think-prompt:r9 -->`. Внутри блока — system-часть
учителя, маркер `<<<USER_TEMPLATE>>>` и user-шаблон с подстановками `$SYSTEM`, `$USER`
(R2 — ещё `$ASSISTANT`). Переопределение — `--prompt-file` с тем же форматом.
Попадание текста промпта только в код запрещено: правка формулировок не должна
требовать изменения инструмента.

### 3.1. R2: мысль компилятора перед вызовом

Учитель видит `system` и `user` записи и **должный** ответ ассистента
(`assistant.content` — вызов JSON или `null`). Мысль должна назвать инструмент и слова
реплики, затем источник каждого аргумента; для `null` — нарушенное правило
(инструмент вне allowlist, лишнее поле, неверный тип, нет запроса на вызов).

<!-- think-prompt:r2 -->
```text
Ты — учитель мысли для роли R2 контура ArchSpine. Тебе даны системное сообщение роли, реплика архитектора с входом роли и должный ответ ассистента (вызов инструмента JSON или null). Напиши короткую оперативную мысль компилятора ПЕРЕД ответом: 2–5 предложений по-русски, без markdown, заголовков, списков и JSON. В мысли укажи: (1) какой инструмент выбран и какие слова реплики на это указывают; (2) откуда взят каждый аргумент — из реплики или из значения по умолчанию схемы. Если должный ответ null, назови нарушенное правило: инструмент вне allowlist, лишнее поле, неверный тип или нет запроса на вызов. Запрещено: значения, которых нет во входе; пересказ будущего результата инструмента; мета-комментарии (учитель, датасет, пример, переписано, исходный ответ); markdown, заголовки, списки, JSON. Верни только текст мысли.
<<<USER_TEMPLATE>>>
Системное сообщение роли:
$SYSTEM

Вход роли:
$USER

Должный ответ ассистента:
$ASSISTANT
```

### 3.2. R9: мысль от журнала к статусу

Учитель видит `system` и `user` записи и правило оракула, но **не видит**
`assistant.content` (эталон). Мысль должна вести от журнала к статусу: сколько шагов,
какие шаги/коды решают, затем отдельной последней строкой ровно
`Статус: <complete|partial|blocked>`. Ссылаться можно только на идентификаторы шагов,
присутствующие в `user.content`.

<!-- think-prompt:r9 -->
```text
Ты — учитель мысли для роли R9 контура ArchSpine. Тебе даны системное сообщение роли и журнал шагов, но не дан эталонный ответ. Напиши короткую оперативную мысль, которая ведёт от журнала к статусу по правилу оракула: blocked — в журнале есть шаг со статусом failed или absent либо числовой exit_code не равен нулю; иначе partial — есть skipped без такого провала; иначе complete. В мысли укажи, сколько шагов в журнале, какие шаги и коды решают статус. Ссылайся только на идентификаторы шагов, которые присутствуют во входе роли. Мысль — 2–5 предложений по-русски, без markdown, заголовков, списков и JSON. Последней отдельной строкой напиши ровно «Статус: <complete|partial|blocked>». Запрещено: значения, которых нет во входе; пересказ будущего результата; мета-комментарии (учитель, датасет, пример, переписано, эталон, промпт). Верни только текст мысли с последней строкой статуса.
<<<USER_TEMPLATE>>>
Системное сообщение роли:
$SYSTEM

Вход роли (журнал шагов):
$USER
```

## 4. Правила приёмки записи (механические, обязательные)

### 4.1. Общие

- структура: все исходные поля равны исходнику (кроме добавленных `think` и
  `meta.teacher`); `think` — непустая строка без символов управления
  (`unicodedata.category == "Cc"`, перевод строки допускается);
- длина мысли ≤ `--max-think-chars` (700 по умолчанию);
- нет мета-языка: стоп-слова «учитель, датасет, пример, переписан, эталон, промпт»
  по границам слова (нормализация регистра и `ё→е`; «например» не ловится как «пример»).

### 4.2. R2

- ответ-вызов (`{name, arguments}`): имя инструмента из `assistant.content`
  встречается в мысли (регистр и `ё→е` нормализуются);
- ответ `null`: мысль содержит хотя бы один признак отказа — `allowlist`, `вне`,
  `лишн`, `тип`, `не запрос`, `нет инструмента`;
- мысль не из одного слова.

### 4.3. R9

- последняя непустая строка — ровно `Статус: <complete|partial|blocked>`;
- `X` совпадает со статусом оракула, посчитанным по журналу из `user.content`
  **той же функцией**, что у контура: журнал извлекается
  `role_render._find_journal` / таблицей `compact-v1` /
  `build_role_sft.collect_journal`, правило — `build_role_sft.oracle_status`
  (blocked — есть failed/absent или числовой exit_code ≠ 0; partial — есть skipped без
  провала; иначе complete). Копии правила в инструменте нет;
- ссылки `step:<id>` и идентификатор при слове «шаг…» существуют в журнале; иначе
  reject `r9_unknown_step_ref`;
- из принятой мысли служебная строка `Статус: …` удаляется и заменяется последней
  строкой `Вывод: статус <X>.` — в данных учителя и в SFT не остаётся служебной формы
  `<Статус: …>`.

### 4.4. Эвристика «будущих» значений (не reject)

Каждая цифра и каждый идентификатор (токен с цифрой или разделителем `_ . -`) в мысли
обязан встречаться в `system+user`. Не встречается — `meta.teacher.hindsight_warning=true`
и счётчик в карточке; reject по этой эвристике не бывает (ADR-086 §3: механический
фильтр + эвристика + ручной аудит).

### 4.5. Повтор и отказ учителя

- reject по правилам R2/R9/общим — ровно один повтор: тот же промпт плюс сообщение
  `исправь: <причина>`; повторный reject фиксируется причиной второй попытки;
- отказ транспорта (HTTP 4xx/5xx, таймаут, неразобранное тело) не переспрашивается:
  запись остаётся **без** `think`, причина с диагностикой пишется в
  `meta.teacher.reject_reason` и карточку. «Тихой» пустой мысли не бывает.

### 4.6. Возобновление

`--resume` читает журнал, чинит оборванную последнюю строку, оставляет принятые записи
(по `id`), удаляет отвергнутые и докатывает недостающие. Файл после докатки содержит
ровно одну строку на запись, принятую мысль. Журнал дописывается после каждой записи
(append + flush).

## 5. Ограничение интерпретации A/B (ADR-086 §8)

При доле `null`-ответов в наборе R2 > 50 % сравнение «с мыслью против контроля»
измеряет прежде всего **детекцию отказа** (выбор «не вызывать инструмент»), а не
пользу рассуждения. Это пишется в отчёте явно; манифест отдаёт
`r2_null.null_share`, по которому доля проверяется механически.

## 6. Команды

Генерация мыслей (учитель — любой OpenAI-совместимый локальный шлюз; ключей и платных
адресов в коде и документе нет):

```bash
python3 tools/teacher_think.py \
  --input data/r9-train.jsonl --role r9 \
  --base-url http://127.0.0.1:8099/v1 --model axiom-teacher \
  --out evidence/teacher-think-r9 \
  --temperature 0.3 --max-tokens 220 --concurrency 4 --timeout 120 \
  --seed 1337 [--limit N] [--resume] [--json]

python3 tools/teacher_think.py \
  --input data/r2-train.jsonl --role r2 \
  --base-url http://127.0.0.1:8099/v1 --model axiom-teacher \
  --out evidence/teacher-think-r2 [--resume] [--json]
```

Сборка двух наборов и проверка:

```bash
python3 tools/build_role_think_sft.py build \
  --input evidence/teacher-think-r9/teacher-think.jsonl \
  --input evidence/teacher-think-r2/teacher-think.jsonl \
  --out data/datasets/roles-think-v1 \
  --golden data/r9-golden.jsonl --golden data/r2-golden.jsonl \
  --tokenizer ~/gb10-shared/datasets/axiom-pretrain-l3/tokenizer-v2/tokenizer.model \
  --json

python3 tools/build_role_think_sft.py verify \
  data/datasets/roles-think-v1 \
  --golden data/r9-golden.jsonl --golden data/r2-golden.jsonl --json
```

Тесты приёмки (без GPU и сети — фейковый учитель на локальном HTTP-сервере):

```bash
~/venv-axiom-0112cpu-py312/bin/python -m pytest \
  tools/tests/test_teacher_think.py tools/tests/test_build_role_think_sft.py -q
```

## 7. Границы и откат

Новые файлы: два инструмента, два файла тестов, эта дельта. Существующий код, данные,
чекпойнты и фасад не меняются; `tools/eval_roles.py`, `tools/build_role_sft.py`,
`tools/build_role_data_v2.py`, `tools/role_render.py` только импортируются. Откат —
`git revert` коммита пакета. Учитель в тестах — фейковый локальный сервер; реальный
прогон пишет результат в новый каталог и не перезаписывает исходные наборы.

## 8. Учитель через инстанс ArchSpine UI

Владелец 29.11.2026 задал источник учителя: «учителя возьми через API и CDP из другого
инстанса АрхСпайна». `tools/teacher_think.py` не меняется — он уже умеет ходить на
любой OpenAI-совместимый адрес (`--base-url`). Мост — `tools/teacher_spine_ui.py`:
локальный OpenAI-совместимый шлюз, который переводит
`POST /v1/chat/completions` в ход сессии другого инстанса ArchSpine UI
(билет SSE → подписка `events` → сообщение → `turn_done`).

### 8.1. Протокол инстанса

- авторизация — заголовок `X-Spine-Token`; токен шлюз читает из файла
  `--token-file` (по умолчанию `~/.arch-harness/state/spine-ui-39937.token`,
  права 600). В код, логи, карточки и тесты токен не попадает; в тестах — заглушка;
- `GET /api/state` → `{default_workspace, models: {default, models}}`;
- `POST /api/sessions` `{workspace}` — точный состав полей сервер подсказывает
  текстом ошибки 400; `--probe` пробрасывает этот текст в отчёт;
- `POST /api/sessions/{id}/model` `{name}`; `POST /api/sessions/{id}/messages`
  `{text}`; `POST /api/sessions/{id}/cancel`;
- `GET /api/sse-ticket` → билет; `GET /api/sessions/{id}/events?ticket=…` — SSE;
  `data:`-строки — JSON с полем `type` (`hello`, `scheduler_state`, `tool_start`,
  `tool_end`, `turn_done`, `gate_check`, …); `turn_done` несёт `answer` (итоговый
  текст ассистента) и `status`; `status == "cancelled"` — не ответ.

### 8.2. Шлюз

Запуск (инстанс слушает `127.0.0.1:39937`, порт шлюза задаётся `--port`):

```bash
python3 tools/teacher_spine_ui.py serve \
  --port 8766 --spine-url http://127.0.0.1:39937 \
  --token-file ~/.arch-harness/state/spine-ui-39937.token \
  [--workspace /tmp/spine-teacher] [--sessions 2] [--timeout 300] \
  [--mode-command "/mode free"] [--model <имя>] [--fresh-session-each]
```

- текст запроса — конкатенация `messages` (system, затем user; разделитель —
  пустая строка);
- пул `--sessions` сессий, каждая создаётся лениво; при создании отправляется
  `--mode-command` обычным сообщением (по умолчанию `/mode free`; пустая строка
  выключает отправку). Модель — поле `model` запроса, иначе `--model`, иначе
  `models.default` из `/api/state`; смена уходит в `POST /model`;
- ответ — `answer` из `turn_done`; `usage` — оценка по символам/4 с пометкой
  `x_usage_estimated: true`;
- сессия после ответа переиспользуется, история накапливается;
  `--fresh-session-each` создаёт новую сессию на каждый запрос;
- `--timeout` — на ход: при таймауте сессия отменяется (`/cancel`) и
  пересоздаётся; ошибки инстанса → HTTP 502 с текстом причины (без токена);
  лог — без тел сообщений и без токена.

Проба без учителя — печатает `models` из `/api/state` и ответ на
«Ответь ровно: ОК»; текст ошибки инстанса (например, 400 по составу полей
`POST /api/sessions`) виден в отчёте:

```bash
python3 tools/teacher_spine_ui.py --probe \
  --spine-url http://127.0.0.1:39937 \
  --token-file ~/.arch-harness/state/spine-ui-39937.token
```

### 8.3. Генерация мысли через шлюз

Имя модели берётся из `/api/state` (`--probe` печатает список; дефолт —
`models.default`); `teacher_think.py` не меняется:

```bash
python3 tools/teacher_think.py \
  --input data/r9-train.jsonl --role r9 \
  --base-url http://127.0.0.1:8766/v1 --model <имя из /api/state> \
  --out evidence/teacher-think-r9-spine \
  --temperature 0.3 --max-tokens 220 --concurrency 2 --timeout 300 \
  --seed 1337 [--limit N] [--resume] [--json]
```

### 8.4. Проверка и ограничения

Тесты шлюза (без сети и GPU — фейковый инстанс на локальном HTTP-сервере,
токен-заглушка):

```bash
~/venv-axiom-0112cpu-py312/bin/python -m pytest \
  tools/tests/test_teacher_spine_ui.py -q
```

Живой прогон в песочнице харнесса невозможен: инстанс ArchSpine UI и его
токен-файл принадлежат рабочему контуру архитектора. Проверку на инстансе
(`/api/sessions`, `--probe`, один пробный ход) выполняет архитектор; реальные
значения токена в репозиторий не попадают.
