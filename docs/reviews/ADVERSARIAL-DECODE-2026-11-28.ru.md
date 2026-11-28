# Адверсариальный аудит компактного JSON-декода и приоритета масок (A1)

- Дата: 2026-11-28
- Роль: adversarial (profile `qw-adv-1`, задача `offer-44`)
- Предмет: `env/pocket_server.py` — `RoleJsonGrammar`, `_TokenIndex`, `_RoleGuardDecoder`, `PocketModel.generate`, `parse_tool_call`
- Метод: direct-call unit-проверки на CPU/stdlib, без GPU/JAX; реальный `TokenizerV2` — на локальном артефакте репозитория
- Реализация не переписывалась: изменения только в `tools/**`, `env/tests/**`, `docs/reviews/**`, `evidence/facts/**`
- Артефакты: `tools/adversarial_decode_probe.py`, `env/tests/test_decode_guard_adversarial.py`, этот отчёт, `docs/reviews/ADVERSARIAL-DECODE-2026-11-28.board.jsonl`, `evidence/facts/adversarial-decode-2026-11-28.json`

## 1. Вердикт по пяти классам

| № | Класс | Вердикт | Ключевое свидетельство |
|---|---|---|---|
| 1 | Ложный бан валидного продолжения | **ПОДТВЕРЖДЁН** (critical) | 10/10 golden-ответов R9: no-repeat банит целевой токен; ключ `conflicts_with_prior_decisions` недостижим (F3); eos банится на принимающем состоянии (F1) |
| 2 | Дедлок после запятой/двоеточия/скобки | **ПОДТВЕРЖДЁН** (critical) | F3 — 500 `grammar_deadlock` на обязательном ключе R9; F4 — дедлок на префиксе дубликата ключа **без** no-repeat; F1 — eos-дедлок на accept |
| 3 | Обрыв: стоп-правило раньше принимающего состояния | **ПОДТВЕРЖДЁН ЧАСТИЧНО** | F11 — длинная строка обрывает объект по `role_max_tokens`; F13 — невалидный UTF-8 в ключе делает accepting недостижимым (ловушка до max_tokens); F7 — закрытый объект ложно помечен `max_tokens/truncated`. Грамматика на перечисленных конструкциях (вложенные `$ref`, `{}`, `[]`, `null`, числа, `\u` в значениях, длинные строки, ключи с дефисом) до accepting доходит — C1/C2 |
| 4 | Компактность: незначащий whitespace | **ПОДТВЕРЖДЁН** (high) | F6: `{ \n\t"status" : ... }` принимается; пробел/таб/CR/LF разрешены маской; компактного режима в коде нет |
| 5 | Контракт: лишние/отсутствующие поля | **ПОДТВЕРЖДЁН ЧАСТИЧНО** | Лишние поля и отсутствие required **отвергаются** (это не дефект). Но F8: `minLength`/`pattern`/`minimum` схема-оракул отвергает, а guard отдаёт `grammar_accept`; F9: `</tool_call>` внутри строки теряет валидный вызов; F12: allowlist инструментов не проверяется |

Итог: **классы 1, 2 и 4 подтверждены; класс 3 — в части стоп-правила/наблюдаемости; класс 5 — в части value-ограничений и парсера, но не в части extra/missing.** Наиболее опасен F3: он ломает штатный R9-контракт на штатном системном промпте, а не экзотический вход.

## 2. Метод и ограничения этой ячейки

- `env/pocket_server.py` импортируется без JAX: грамматика, маска и `ban_fn` — чистый stdlib; `generate_fast` подменялся записывающей заглушкой с той же сигнатурой, как в `env/tests/test_decode_guard.py`.
- Реальный токенизатор: `TokenizerV2` из `tools/build_sft_mix.py` на артефакте `.scratch/pipeline-v6/tok48k/variantB/tokenizer.json` (vocab 48 000, pad/bos/eos = 0/1/2, sha256 `03277bf1d9ee5c9389e8cb16d823d3094eee56c8d41cbddfb189d1a4436f5658`). Это **не** production-путь `~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model`: он в песочнице не смонтирован. Числа real-tokenizer ниже — доказательство механизма, не приёмочные числа.
- A1 в этом чекауте отсутствует: файла `.arch/swarm/MISSION-2026-11-28.md` нет, gitdir (`git status`) не смонтирован, ветки/коммита A1 нет; в коде нет ни компактного режима, ни приоритета масок. Проверен текущий HEAD; по коду он включает фикс запятой после последнего свойства (`_has_next_property`, `env/pocket_server.py:818-824`), то есть состояние после `c44c404d` из `evidence/facts/guard-deadlock-fix-2026-11-28.json`. Хеш коммита не проверяем: git-метаданных нет.
- `pytest` в песочнице не установлен; новые регрессы запускаются `python3 -m unittest`. Существующие 24+ теста не перезапускались — это ограничение ячейки, не заявление об их зелёности.
- `spine control check` в песочнице недоступен (`spine` не установлен); гейт должен запустить исполнитель вне песочницы.
- GPU не запускался (AD-7); `net/**` и `docs/adr/**` не менялись.

## 3. Находки

### F1. no-repeat банит eos на принимающем состоянии → 500 `grammar_deadlock`

**Минимальный вход** (`tools/adversarial_decode_probe.py::probe_accept_eos_ban`):

```
EOS=0; токен 310 = b"null" (R2)
prompt = [1, 2, 310, 0, 1, 2]
out    = [310]                 # ровно null, грамматика в accepting
n = 2
```

**Ожидаемое:** `allowed_ids` на accepting — ровно `{eos}` (`env/pocket_server.py:714-719`); no-repeat не должен его банить.

**Фактическое:** `_banned` возвращает `banned = all_ids - {eos} | {eos} = all_ids`, `len == vocab_size`, бросает `PocketError(500, "grammar_deadlock")` (`env/pocket_server.py:1269-1280`).

**Файл:строка:** `env/pocket_server.py:1194-1210` (`_banned_next_tokens` не знает о accepting), `1269-1280` (объединение банов и проверка).

**Почему это не «редкий случай»:** в tokens-раскладке eos стоит после каждого хода промпта; достаточно, чтобы последние `n-1` токенов выхода совпали с контекстом перед любым eos в промпте. Для `n=2` это фактически любой повтор последнего токена.

### F2. no-repeat банит единственный разрешённый токен

**Минимальный вход** (`probe_single_allowed_token_ban`):

```
таблица: {10: b"null", 11: b"1", 12: b"t", 13: b'"'}, vocab=20, eos=0
prompt = [5, 10, 5]        # (5,10) уже было, хвост 5
n = 2
```

Грамматика R2 в корне разрешает только `10` (`null`); no-repeat банит `10`, потому что `(5,10)` уже встречалась. `banned` покрывает все 20 id → `grammar_deadlock`.

**Ожидаемое:** `10` не забанен — это единственное продолжение грамматики.

**Фактическое:** `PocketError(500, "grammar_deadlock")`.

**Файл:строка:** `env/pocket_server.py:714-719`, `1269-1280`.

Это же множество — минимальная модель F3: если единственный разрешённый токен забанен, альтернативы нет by construction.

### F3. Штатный ключ R9 `conflicts_with_prior_decisions` недостижим при `--no-repeat-ngram 4` (critical)

**Синтетический вход** (`probe_system_key_deadlock`):

```
однобайтовые токены (id = 16 + byte), n = 4
prompt = b"conflicts_with_prior_decisions<|assistant|>"
out    = b'{"status":"complete","assumptions":[],"open_questions":[],"conflicts_with_prior'
```

**Ожидаемое:** в состоянии `key_string` с буфером `conflicts_with_prior` грамматика разрешает `_` (id 111) — это обязательное продолжение ключа из схемы (`docs/specs/role-sft-v1.schema.json:78`). Ключ должен быть достижим.

**Фактическое:** `allowed_ids == {111}`, no-repeat банит `111`, `banned` покрывает все 400 id → `PocketError(500, "grammar_deadlock")`, состояние `key_string`.

**Файл:строка:** `env/pocket_server.py:1046-1081` (ключ/`_key_can_extend`), `1194-1210` (no-repeat по всему префиксу), `1269-1280` (объединение и дедлок).

**Реальный TokenizerV2** (артефакт из §2, vocab 48 000):

```
промпт: "SYSTEM: поля status, assumptions, open_questions,
         conflicts_with_prior_decisions.<|assistant|>"
выход:  {"status":"complete","assumptions":[],"open_questions":[],
         "conflicts_with_prior
n = 4
```

`allowed_ids == {66}` (`_`), no-repeat банит 66 → `PocketError(500, "grammar_deadlock")`, состояние `key_string`. Проверено: `n=3`, `n=4`, `n=5` — дедлок; `n=6` — `_` разрешён. Продовый режим — `--no-repeat-ngram 4` (`docs/specs/RLVR-RUN.ru.md:30`, `docs/specs/POCKET-BROWSER-SETUP.ru.md:25`).

**Штатный системный промпт R9** (`tools/build_role_sft.py:127-133`) содержит те же имена полей. Если убрать из промпта фразу `conflicts_with_prior_decisions`, дедлок исчезает; если оставить только её — воспроизводится. То есть причина не в пользовательском журнале, а в самом контрактном промпте.

**10/10 golden-записей R9** (`evidence/sft-r9-2026-11-28/raw-pairs-step1408.jsonl`, системный промпт `SYSTEM_R9`, `prompt_user`, ответ — `expected` в компактном JSON):

| запись | токенов | первый забаненный целевой токен | состояние | жёсткий дедлок |
|---|---:|---|---|---|
| `r9-00651b5922ac` | 79 | idx 73, id 14552 `prior` | `key_string` | idx 74, `grammar_deadlock`, `key_string` |
| `r9-009de792de1e` | 106 | idx 34, id 16476 `Function` | `string` | idx 101, `grammar_deadlock`, `key_string` |
| `r9-01e96715f67d` | 88 | idx 82, id 14552 `prior` | `key_string` | idx 83, `grammar_deadlock`, `key_string` |
| `r9-0305ad3ac6c7` | 86 | idx 38, id 19 `0` | `string` | idx 81, `grammar_deadlock`, `key_string` |
| `r9-03080d986804` | 82 | idx 53, id 16 `-` | `string` | idx 77, `grammar_deadlock`, `key_string` |
| `r9-045b2e512f81` | 101 | idx 95, id 14552 `prior` | `key_string` | idx 96, `grammar_deadlock`, `key_string` |
| `r9-0514bc5d3237` | 79 | idx 50, id 16 `-` | `string` | idx 74, `grammar_deadlock`, `key_string` |
| `r9-052df0625bf2` | 80 | idx 51, id 16 `-` | `string` | idx 75, `grammar_deadlock`, `key_string` |
| `r9-05a112a07241` | 75 | idx 31, id 26 `7` | `string` | idx 70, `grammar_deadlock`, `key_string` |
| `r9-05b404a7b30a` | 82 | idx 53, id 16 `-` | `string` | idx 77, `grammar_deadlock`, `key_string` |

Суммарно до первого дедлока забанено **35 из 858** целевых токенов (4,1%). Важное распределение: **3 первых бана — в `key_string`, 7 — в свободной `string`**. Это прямо показывает, что формула A1 «бан повторов — только внутри строковых состояний» **не устраняет** ни одного из этих 10 банов: ключи и значения — строки.

**Методика таблицы (важно):** целевой токен дописывался в грамматику даже когда он попадал в `banned`, иначе нельзя проверить следующий шаг. Поэтому «жёсткий дедлок» в таблице — это дедлок **на эталонном пути**, а не утверждение, что модель обязана выбрать именно этот токен. Практический смысл тот же: целевой токен замаскирован, модель обязана перетокенизировать ключ/строку, чего в обучении не было; если она выбирает `prior` (как в эталоне), следующий шаг — 500. Остальные альтернативы ведут в off-distribution генерацию, а не к эталонному ответу.

**Механизм:** грамматика ведётся только по `out` (`env/pocket_server.py:1244-1263`), а no-repeat — по `prompt + out` (`1269-1273`). Это асимметрия: повтор в системном промпте легален, но объявляется баном для выхода. На ключе `conflicts_with_prior_decisions` токен `prior`/`_` повторяет системный промпт; маска отсекает единственное продолжение.

### F4. Дедлок на префиксе дубликата ключа — **без** no-repeat

**Минимальные входы** (`probe_duplicate_key_deadlock`, `n=0`):

```
r9: {"status":"partial","status
r4: [{"line":0,"line
r2: {"name":"","name
```

**Ожидаемое:** грамматика не входит в состояние с пустым `allowed`; префикс, у которого нет ни одного допустимого продолжения, должен быть отвергнут ещё на первом байте ключа (или маска не должна его разрешать).

**Фактическое:** `feed` возвращает `True`, состояние `key_string` с буфером полного имени, `allowed_ids == ∅`; `_banned` вырождается в «весь словарь» → `PocketError(500, "grammar_deadlock")`. Воспроизведено для R9/R4/R2.

**Файл:строка:** `env/pocket_server.py:1046-1065` (`_finish_key` проверяет дубликат только на закрывающей кавычке), `1074-1081` (`_key_can_extend` не знает `seen` и разрешает префикс уже использованного ключа), `1194-1210`/`1269-1280` (дедлок).

**Почему это отдельный дефект:** существующий регресс `test_r9_trailing_comma_after_last_property_is_rejected` (`env/tests/test_decode_guard.py:681-696`) закрывает только случай «запятая после последнего свойства». Здесь запятая легальна (есть незанятые свойства), но выбранный ключ — дубликат; грамматика разрешает его префикс и упирается в пустое множество. Это класс 2 в чистом виде, без участия no-repeat.

### F5. `\u`-escape в ключе/enum: валидный JSON отвергается грамматикой

**Входы и ожидание:**

```
r9: {"status":"\u0063omplete", ...}          # json.loads → status="complete"
r9: {"\u0073tatus":"complete", ...}          # json.loads → ключ "status"
r2: {"name":"\u0444","arguments":{"\u0436":1}}  # ключи/значения декодируются
```

`json.loads` и механический оракул (`tools/eval_roles.py:605-652`) принимают все три; схема не запрещает escape.

**Фактическое:** `RoleJsonGrammar.feed` возвращает `False` на первом `\` в `key_string` (`env/pocket_server.py:842-847`) и в `enum_string` (`898-907`). В свободной строке-значении escape при этом работает: `{"a":"\u0436"}` принимается (`872-896`).

**Ожидаемое:** семантически эквивалентный JSON должен приниматься, иначе модель, обученная на `ensure_ascii=True`-подобных данных, теряет валидные продолжения.

**Файл:строка:** `env/pocket_server.py:842-847`, `898-907`.

### F13. Невалидный UTF-8 в ключе: ключ нельзя закрыть, accepting недостижим

**Минимальный вход** (`probe_invalid_utf8_key_trap`):

```
R2: {"name":"x","arguments":{"<0xFF>
```

**Ожидаемое:** байт `0xFF` отвергается сразу (он не может быть началом UTF-8), либо состояние имеет хотя бы одно валидное закрытие.

**Фактическое:** `feed` возвращает `True`, состояние `key_string` с буфером `b"\xff"`; `allowed_ids` содержит 222 байта (грамматика разрешает бесконечно продолжать ключ), но кавычка не разрешена: `_finish_key` падает на `UnicodeDecodeError` (`env/pocket_server.py:1046-1050`). Любой суффикс после `0xFF` (`\x80`, `a`, `\xc3\xa9`) оставляет буфер невалидным; закрыть ключ нельзя. Модель уходит в max_tokens, JSON невалиден. Это не дедлок (allowed непуст), а **ловушка**: обещанного accepting не существует.

**Файл:строка:** `env/pocket_server.py:842-853` (приём байтов ключа), `1046-1050` (UTF-8 только на закрывающей кавычке).

**Почему это не ловится F5:** F5 — про валидные escape; здесь байт невалиден как UTF-8, но грамматика не отслеживает UTF-8-состояние буфера инкрементально. Валидные многобайтовые ключи (например, `"ж"`) обязаны остаться разрешёнными; фикс — UTF-8-декодер состояния, а не запрет байтов ≥0x80.

### F6. Компактность: незначащий whitespace разрешён и генерируется

**Минимальный вход** (`probe_whitespace_compact`):

```
{ \n\t"status" : "complete" , "assumptions" : [ ] ,
  "open_questions" : [ ] , "conflicts_with_prior_decisions" : [ ] }
```

**Ожидаемое (A1):** компактный JSON не содержит пробелов/табов/переводов строк вне строковых значений.

**Фактическое:** грамматика принимает документ; в корне R9 `allowed_ids` содержит токен пробела (id 48); после `{`, `:`, `,` разрешены ` \t\r\n` (`env/pocket_server.py:809-870`). Компактного режима/флага в коде нет: `DECODE_GUARDS = ("none","r9","r4","r2")` (`111`), `PROMPT_FORMATS` — раскладка входа, не выхода.

**Реальное следствие:** `evidence/runs/eval-r9-v2/acceptance-20-guard5.json` — `json_valid 0,0`, `call_seconds median 38,37`, `tokens_per_sec 13,35`, 0 ошибок; `evidence/facts/role-model-v1-2026-11-28.json` прямо называет причину: «грамматика разрешает незначащие пробелы/переводы строк: модель жжёт 256–512 токенов на whitespace-цикл и обрывается по max_tokens».

**Риск для A1:** простой бан whitespace-id недостаточен. Токен `b' {"status"'` (пробел + `{` + ключ) грамматикой разрешён; его не поймает бан отдельных пробельных id. И наоборот, глобальный бан пробелов ломает значимые пробелы внутри строк: `assumptions:["a b"]` должно остаться валидным; в состоянии `string` `allowed_ids` включает пробел. Компактная маска обязана быть state-aware и проверять **байты токена вне строкового состояния**, а не только id.

**Файл:строка:** `env/pocket_server.py:809-870` (WS в `value`/`between`/`key`/`colon`/`array_*`), `714-741` (маска), `178-190` (`render_tool_catalog` печатает `indent=2` — незначащий whitespace ещё и в промпте R2).

Отдельно: `tools/role_render.py` (`compact-v1`) — это компактный **вход**, не A1-выход; его замена TAB/переводов строк на пробел документирована в модуле и не считается дефектом декода. Выходного компактного режима в `env/pocket_server.py` нет.

### F7. Закрытый объект на потолке помечается `max_tokens/truncated`

**Вход** (`probe_finish_reason_cap`): валидный R9-объект ровно из 94 однобайтовых токенов, `role_max_tokens=94`, `max_tokens=94`.

**Ожидаемое:** грамматика в accepting → `finish_reason=grammar_accept`, `truncated=False`.

**Фактическое:** `truncated = len(out_ids) >= new_tokens` (`env/pocket_server.py:1636-1642`) даёт `True`, `finish_reason=max_tokens`. Объект при этом **валиден** (`json.loads` проходит). Это ложная пометка обрыва: приёмка, считающая `max_tokens` обрывом, забракует валидный ответ.

**Файл:строка:** `env/pocket_server.py:1636-1642`.

### F8. `grammar_accept` не означает `schema_valid`: value-ограничения не проверяются

**Минимальные входы** (`probe_schema_constraints`):

```
r2: {"name":"","arguments":{}}                       # minLength 1 нарушен
r4: line=0                                           # minimum 1 нарушен
r4: quote="x"                                        # minLength 20 нарушен
r4: finding_id="x"                                   # pattern нарушен
```

Все четыре **принимаются** грамматикой (`accepting=True`), но механический оракул их отвергает: `tools/eval_roles.py:621-640` (`valid_r4_item`: pattern/minimum/minLength) и `643-652` (`valid_r2_call`: `name` непустой). Схема: `docs/specs/role-sft-v1.schema.json:94-98,111`.

**Фактическое:** HTTP-путь не вызывает оракул; ответ уходит с `x_axiom_finish_reason=grammar_accept`, хотя `schema_valid=0`. Это подтверждает риск «ответ принят как валидный» для value-ограничений. Документация (`docs/specs/POCKET-BROWSER-SETUP.ru.md:113`) честно говорит «guard гарантирует структуру, но не корректность», однако поле `finish_reason` этой оговорки не несёт.

**Что при этом **не** подтвердилось:** лишние поля и отсутствие required грамматика отвергает. R9: `"extra":1` → reject; отсутствие `conflicts_with_prior_decisions` → reject; R4/R2 — аналогично (`env/tests/test_decode_guard.py:129-180`). Класс 5 в буквальной формулировке «лишние/отсутствующие поля» — **не подтверждён**; подтверждён соседний gap value-ограничений.

### F9. `</tool_call>` внутри строки ломает `parse_tool_call`

**Минимальный вход** (`probe_tool_call_parser`):

```
<tool_call>{"name":"write_file","arguments":
{"path":"a.md","content":"x</tool_call>y"}}</tool_call>
```

**Ожидаемое:** `parse_tool_call` возвращает `tool_calls[0]` с `content="x</tool_call>y"`; грамматика R2+tools этот текст принимает.

**Фактическое:** `_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)` (`env/pocket_server.py:118-119`) обрезает payload на первом `</tool_call>` внутри строки; `json.loads` падает; `parse_tool_call` возвращает `None` (`247-281`). `compose_message` отдаёт `tool_calls: []`, текст остаётся прозой — fail-closed, но валидный вызов потерян.

**Файл:строка:** `env/pocket_server.py:118-119`, `247-281`, `284-306`.

### F10. Истинный дедлок отдаётся как HTTP 500, а не 200 + `finish_reason=guard_deadlock`

Требование архитектора (Board, 2026-11-28, пакет …-3747508-1): «при истинном дедлоке — стоп генерации с `finish_reason=guard_deadlock` и HTTP 200».

**Фактическое:** константы `FINISH_GUARD_DEADLOCK` нет (`env/pocket_server.py:114-116`); `_banned` бросает `PocketError(500, "grammar_deadlock")` (`1276-1280`); `_Handler.do_POST` ловит `PocketError` и отдаёт `error` с этим статусом (`1954-1958`, `2024-2025`). Клиент получает 500, а не 200 с наблюдаемой причиной. Это ломает и контракт фасада, и приёмку (50/20 ошибок в `acceptance-*-guard*.json`).

**Файл:строка:** `env/pocket_server.py:114-116`, `1276-1280`, `1954-1958`, `2024-2025`.

### F11. Длинная строка обрывает объект до принимающего состояния

**Минимальный вход** (`probe_long_string_truncation`): валидный R9 с `assumptions:["<600 символов>"]`, 1296 однобайтовых токенов; `role_max_tokens=64`.

**Ожидаемое:** либо объект закрыт, либо стоп с явной причиной `guard_deadlock` (не битый JSON). **Фактическое:** `finish_reason=max_tokens`, `truncated=True`, `json.loads` не проходит: 64 из 1296 токенов, объект не закрыт.

Это «обрыв объекта» в смысле класса 3, но природа — бюджет `role_max_tokens`, а не ошибка грамматики. Решение за архитектором: резервировать токены на закрытие, ограничивать длину строк в схеме/оракуле или считать `max_tokens` допустимым исходом и не смешивать его с `grammar_accept`. В текущем виде guard не гарантирует schema-valid объект для длинных строк.

**Файл:строка:** `env/pocket_server.py:1583-1588` (`role_max_tokens`), `1636-1642`.

### F12. Allowlist инструментов R2 не проверяется; парсер принимает `args`/лишние поля при `guard=none`

`parse_tool_call('<tool_call>{"name":"rm_rf","arguments":{"path":"/"}}</tool_call>')` возвращает настоящий `tool_calls[0]` независимо от `tools[]` запроса: `normalize_tools`/`compose_message` не получают allowlist, `parse_tool_call` проверяет только непустое имя (`env/pocket_server.py:247-281`). Грамматика R2 также не ограничивает `name` — в схеме это просто строка (`docs/specs/role-sft-v1.schema.json:111`). Ожидаемое: вызов вне `tools[]` — fail-closed (или явный отказ), иначе фасад отдаёт харнессу несуществующий инструмент.

При `guard=none` парсер дополнительно принимает `args` как синоним `arguments` и игнорирует лишние поля верхнего уровня (`env/pocket_server.py:265-270`); при `guard=r2` грамматика лишние поля отвергает, но allowlist всё равно не проверяет.

**Файл:строка:** `env/pocket_server.py:145-175`, `247-281`, `284-306`.

## 4. Что проверено и не сломано (контроль C1/C2)

`tools/adversarial_decode_probe.py` дополнительно прогоняет положительную матрицу; все пункты доходят до `accepting`:

| Конструкция | Результат |
|---|---|
| R9 пустые массивы | accept |
| R9 `\u`-escape в значении строки | accept |
| R9 длинная строка (300 символов) | accept (грамматика; обрыв по бюджету — F11) |
| R4 пустой массив `[]` | accept |
| R4 числа (`-0`) | accept (минимум 1 — работа оракула, F8) |
| R2 `null` | accept |
| R2 пустой объект `arguments:{}` | accept |
| R2 ключ с дефисом + вложенные объект/массив/числа | accept |
| R2 `\u`-escape в значении | accept |
| Вложенные `$ref` (3 уровня, повторное использование `$defs`) | accept |
| Рекурсивный `$ref` | честный `_UnsupportedSchema` (не дефект) |

Отдельно подтверждено: сырые control-байты в строке отвергаются (`env/pocket_server.py:878-880`), escape-пары `\"`, `\\`, `\n`, `\uXXXX` в значениях принимаются (`872-896`), eos вне accepting запрещён (`714-719`), дубликаты ключей и `additionalProperties:false` отвергаются.

## 5. Что именно должен сделать A1 (иначе он не закрывает находки)

A1 в чекауте отсутствует; ниже — требования, вытекающие из контрпримеров, а не патч.

1. **Приоритет грамматики должен быть безусловным.** Текущий `_banned` объединяет баны (`env/pocket_server.py:1274`). Инвариант для каждого состояния: `effective = grammar.allowed_ids - repeated`; если `effective` пуст — использовать `grammar.allowed_ids` (грамматика выше), а не падать. На accepting `effective` обязан содержать eos.
2. **«Бан только в строковых состояниях» недостаточен.** 10/10 реальных ответов R9 имеют первый бан в `key_string` (3) или `string` (7); ключ `conflicts_with_prior_decisions` банится именно в `key_string`. Если A1 исключает `key_string`/`enum_string`, это снимет часть банов, но 7/10 free-string банов останутся. Нужен либо полный приоритет грамматики, либо no-repeat только как «совет» с fallback на грамматику.
3. **Компактная маска должна быть state-aware.** Запрещать пробельные байты **вне** строковых состояний, включая merged-токены (`b' {"status"'`); не запрещать пробел внутри `string` (`assumptions:["a b"]`). Простой бан whitespace-id неполон (F6).
4. **Не допускать префиксов без продолжения.** `_key_can_extend` должен учитывать `seen` и `additional`: если после буфера нет ни одного незанятого свойства, префикс не разрешать. Это закрывает F4 без no-repeat.
5. **Дедлок — наблюдаемый исход.** Добавить `FINISH_GUARD_DEADLOCK` и возвращать 200 с `x_axiom_finish_reason=guard_deadlock` (требование архитектора), а не 500 (F10). `finish_reason` при закрытом объекте на потолке — `grammar_accept`, не `max_tokens` (F7).
6. **Контракт.** Либо вызывать механический оракул перед `grammar_accept`, либо не называть `grammar_accept` schema-validity; `parse_tool_call` — не regex по всему тексту, а разбор с учётом строк; allowlist `tools[]` — обязательная проверка (F8/F9/F12).

## 6. Воспроизведение

```bash
# 1) синтетические контрпримеры (CPU, stdlib)
python3 tools/adversarial_decode_probe.py

# 2) опционально — реальный TokenizerV2 (локальный артефакт репозитория)
python3 tools/adversarial_decode_probe.py \
  --tokenizer .scratch/pipeline-v6/tok48k/variantB/tokenizer.json

# 3) ожидаемые падения-регрессы (8 expected failures; после фикса станут unexpected success)
python3 -m unittest env.tests.test_decode_guard_adversarial -v
```

Ожидаемый вывод зонда: **12/14 checks reproduced** (12 дефектов, 2 контроля C1/C2 — OK). Код возврата 0, пока дефекты воспроизводятся; если дефект исправлен, зонд вернёт 1 и потребует обновить отчёт.

## 7. Доска роя

Публикация в host-side MCP в этой ячейке недоступна (адаптер без подтверждённого MCP; см. `.arch-handoff/AGENTS.md`). Подготовлен payload `docs/reviews/ADVERSARIAL-DECODE-2026-11-28.board.jsonl`; архитектор публикует записи `topic=finding`:

| id | severity | заголовок | boundaries | owner |
|---|---|---|---|---|
| `ADV-DECODE-F1` | critical | no-repeat банит eos на accepting → 500 | `env/**` | fixer |
| `ADV-DECODE-F2` | high | no-repeat банит единственный разрешённый токен | `env/**` | fixer |
| `ADV-DECODE-F3` | critical | ключ R9 `conflicts_with_prior_decisions` недостижим (n=4) | `env/**` | fixer |
| `ADV-DECODE-F4` | critical | дедлок на префиксе дубликата ключа без no-repeat | `env/**` | fixer |
| `ADV-DECODE-F5` | medium | `\u`-escape в ключе/enum отвергнут | `env/**` | fixer |
| `ADV-DECODE-F6` | high | компактность: whitespace вне строк разрешён | `env/**` | fixer |
| `ADV-DECODE-F7` | low | закрытый объект на потолке помечен `max_tokens` | `env/**` | fixer |
| `ADV-DECODE-F8` | medium | `grammar_accept` не означает `schema_valid` | `env/**`, `tools/**` | fixer/архитектор |
| `ADV-DECODE-F9` | high | `</tool_call>` внутри строки теряет вызов | `env/**` | fixer |
| `ADV-DECODE-F10` | high | дедлок → HTTP 500 вместо `guard_deadlock`+200 | `env/**` | fixer |
| `ADV-DECODE-F11` | medium | длинная строка обрывает объект по бюджету | `env/**`, `docs/specs/**` | архитектор |
| `ADV-DECODE-F12` | high | allowlist инструментов R2 не проверяется | `env/**` | fixer |
| `ADV-DECODE-F13` | medium | невалидный UTF-8 в ключе: accepting недостижим | `env/**` | fixer |

## 8. Ограничения и честные оговорки

- **A1 не проверен на дельте**: ветки/коммита A1 в чекауте нет, mission-файл отсутствует, gitdir не смонтирован. Все контрпримеры — на текущем HEAD; F3/F4 прямо адресованы требованиям A1.
- **Production-токенизатор не смонтирован**: `~/gb10-shared/.../tokenizer.model` недоступен; real-tokenizer числа сняты на локальном артефакте `.scratch/.../tokenizer.json` (sha256 в §2). Это доказательство механизма, не приёмочные числа.
- **GPU не запускался (AD-7)**: проверки не зависят от модели; `generate_fast` подменялся, как в существующих тестах.
- **R4/R2 на реальных golden не проверялись**: в чекауте нет R4/R2 golden; F4/F9/F12 — синтетические/контрактные, F3 — реальные R9.
- **F3 не отменяет факт 5/5 из `guard-deadlock-fix-2026-11-28.json`**: там другой чекпойнт, production-токенизатор и, возможно, другой промпт; здесь проверен эталонный путь на локальном токенизаторе. Для окончательного вердикта нужен прогон на production-токенизаторе; числа не сравниваются.
- **`pytest`/`spine` отсутствуют**: существующий набор не перезапускался; гейт `spine control check` должен выполнить исполнитель вне песочницы. Новый набор из 8 `expectedFailure` проверен `python3 -m unittest` (OK, expected failures=8).
- **F11/F7 — стоп-правило/наблюдаемость**, а не ошибка грамматики; архитектор может отнести их к политике бюджета. F11 всё равно воспроизводит «обрыв объекта» из критерия приёмки.
- **F8** — осознанно делегированные оракулу ограничения (`pattern`/`minLength`/`minimum`), но в HTTP-пути оракул не вызывается; это не «extra/missing», а value-ограничения.
