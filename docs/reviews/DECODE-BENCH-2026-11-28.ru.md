# Единый измеритель декода `decode_bench` (2026-11-28)

- **Задача:** offer-55 (implementation, границы `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**`).
- **Миссия:** `.arch/swarm/MISSION-2026-11-28.md` (в чекауте отсутствует; текст задачи — `.arch-handoff/TASK.md`).
- **Статус:** реализовано и проверено на CPU; GPU не запускался, `env/**` и `net/**` не менялись.
- **Выход:** `tools/decode_bench.py`, `tools/tests/test_decode_bench.py`, `tools/tests/fixtures/decode_bench/golden20.jsonl`, этот отчёт, артефакты прогонов в `evidence/runs/decode-bench-2026-11-28/`.

## 1. Проблема

A1 и A5 собирались мерить «токенов на ответ» и «скорость декода» каждая по-своему: у A1 это `usage.completion_tokens / call_seconds` в `tools/eval_roles.py`, у A5 — свой путь; TTFT в офлайн-кассете `eval_roles` при отсутствии заголовка подставлялся как **полное время вызова** (`_stub_latency`: `ttft_ms = call_seconds * 1000`). Числа получались несравнимыми: «TTFT» в артефакте A1 (`eval-roles-r9-50.json`: ttft p50 = 9785,641 мс, call p50 = 9,786 с) — это не первый токен, а весь вызов.

`tools/decode_bench.py` — один измеритель и одни определения для A1 и A5. Второй реализации счётчика нет: и живой HTTP-режим, и сухой режим на кассете проходят через одну функцию `normalize()` → `summarize()`.

## 2. Определения (единственные для A1 и A5)

| Величина | Определение | Единица | Откуда берётся |
|---|---|---|---|
| `n` | число ответов в метриках | ответы | успешные записи; `error`/`stop_reason=timeout\|parse_error` исключены и посчитаны в `errors_n` |
| `token` | **декодированный токен ответа без prompt** | токен | `usage.completion_tokens` сервера (живой режим) или записанное `completion_tokens`/`token_ids` (кассета). Если числа нет — только запиннутый `--tokenizer` (`tokenizers-json/v1`), его sha256 фиксируется в отчёте; иначе ошибка входа |
| `tokens_per_answer` | распределение `token` по ответам | токены/ответ | p50 — медиана, p95 — nearest-rank `ceil(0.95·n)`, max — максимум |
| `ttft_ms` | время от отправки запроса до **первого непустого** декодированного токена ответа | мс | живой режим — первый непустой delta-чанк SSE (или `x_axiom_ttft_ms`, если сервер его отдал); сухой режим — записанное `ttft_ms`; нет записи — `null`, не подставляется |
| `tokens_per_sec` | **скорость декода end-to-end**: `completion_tokens / (latency_ms/1000)` | ток/с | p50 — медиана по измеренным ответам; ровно та же конвенция, что `tokens_per_sec` в `tools/gen_rollouts.py` и `decode_toks` в `tools/run_rl_roles.py` |
| `truncated_by_max_tokens` | доля ответов, оборванных лимитом | доля | `stop_reason=max_tokens` → да; `finish_reason∈{length,max_tokens}` → да; явный `finish_reason=stop` → нет; иначе (если причин нет) `completion_tokens >= max_tokens` → да; `share` — по `n`, `known_share` — по записям с известным признаком |
| `empty_answers` | доля ответов без единого непробельного символа | доля | знаменатель `n` |
| `errors_n` | число записей-отказов | записи | `error`, `timed_out=true`, `stop_reason=timeout\|parse_error`; в `n` не входят |

Перцентили: `p50` — `statistics.median` (среднее двух центральных при чётном `n`), `p95` — nearest-rank без интерполяции. Округление — 0,001. Это те же правила, что в `eval_roles.latency_summary`, поэтому медиана A1 воспроизводится один в один.

Пустой вход — легальный: `n=0`, все перцентили `null`, доли `0.0`, код 0, деления на ноль нет.

## 3. Вход и выход

### 3.1 Сухой режим `--from-jsonl FILE`

JSONL, одна запись — один ответ. Обязательны `id` (или `prompt_id`) и текст ответа (`content`/`answer`/`answer_head`). Для непустого ответа обязательны токены: `completion_tokens` (или `usage.completion_tokens`, или `token_ids` — берётся длина) **либо** запиннутый `--tokenizer`. Поля времени и обрыва — опциональны:

```json
{"id": "r9-…", "content": "…", "completion_tokens": 200,
 "latency_ms": 4520.0, "ttft_ms": 320.0,
 "finish_reason": "stop", "truncated": false, "max_tokens": 200}
```

Допускается и запись контракта `axiom/role-sft-v1`: ответ берётся из последнего `assistant` с `assistant_mask=1`, промпт — из `user`-сообщений. Такой файл можно подать и в `--url`, тогда supervised-ход ассистента в модель не уходит (как в `eval_roles.request_messages`).

Кассета `tools/gen_rollouts.py` читается напрямую: `prompt_id`, `content`, `completion_tokens`, `latency_ms`, `stop_reason`, `truncated`, `finish_reason`. Это и есть «записанные ответы» A1/A5.

Явного `completion_tokens` нет и ответ непустой, а `--tokenizer` не задан → **ошибка входа (2)**, а не выдуманный ноль: число токенов без токенизатора не определено. С `--tokenizer` токены считаются один раз и объявлено: в отчёте сохраняются `parameters.tokenizer.{path,sha256,vocab_size}` и `tokens_source=tokenizer`.

### 3.2 HTTP-режим `--url BASE --prompts FILE`

`POST {BASE}/chat/completions`, по умолчанию `stream=true` + `stream_options.include_usage=true`. TTFT — первый непустой delta-чанк; `completion_tokens` — из `usage`; `latency_ms` — полное время вызова. Если сервер отвечает не-SSE JSON, TTFT берётся из `x_axiom_ttft_ms`, иначе `null` (честно «не измерено»). Ошибки HTTP/сети/разбора — в `errors_n`, не в `n`; код 1.

### 3.3 Отчёт

`axiom-decode-bench/1` (JSON, stdout + `--out`), поля: `n`, `records_n`, `tokens_per_answer{p50,p95,max}`, `ttft_ms{p50,p95,measured_n,sources}`, `tokens_per_sec{p50,measured_n}`, `truncated_by_max_tokens{n,share,known_n,unknown_n,known_share,basis}`, `empty_answers{n,share}`, `errors_n/errors`, `tokens_source`, `tokens_source_mixed`, `parameters{…,tokenizer}`, `input{path,sha256}`, `definitions`. В отчёте нет времени генерации и случайности: повторный прогон на том же входе даёт побайтно тот же JSON.

## 4. Примеры команд

```bash
# 1) сухой режим: 20 golden-записей (CPU, без GPU)
python3 tools/decode_bench.py \
  --from-jsonl tools/tests/fixtures/decode_bench/golden20.jsonl \
  --out evidence/runs/decode-bench-2026-11-28/golden20-report.json

# 2) живой фасад (когда GB10 доступен)
python3 tools/decode_bench.py --url http://127.0.0.1:8099/v1 \
  --prompts tools/tests/fixtures/decode_bench/golden20.jsonl \
  --model axiom-arch-slice --max-tokens 1024 --temperature 0 --seed 1337 \
  --out evidence/runs/decode-bench-2026-11-28/http-report.json

# 3) кассета A1 (gen_rollouts) — воспроизведение чисел A1
python3 tools/decode_bench.py --from-jsonl CASSETTE.jsonl

# 4) если в кассете нет completion_tokens — запиннутый токенизатор
python3 tools/decode_bench.py --from-jsonl ANSWERS.jsonl \
  --tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model
```

`--limit N` берёт первые N записей; `--max-tokens` действует только в HTTP-режиме и как лимит запроса. В сухом режиме лимит для контроля обрыва берётся **только из записи** (`max_tokens`/`max_new_tokens`), иначе ответ ровно в 200 токенов ложно считался бы обрывом.

## 5. Проверка на CPU (числа из прогонов)

Все прогоны — обычный `python3` (3.12), без GPU. Артефакты и sha256 — в `evidence/runs/decode-bench-2026-11-28/`.

### 5.1 20 golden-записей

Вход: `tools/tests/fixtures/decode_bench/golden20.jsonl` (sha256 `15e41c90d069861e6832012bfcd47c41455cc5f16b0ad1fc31c4ab564331bbac`). Это первые 20 golden-записей R9 (`--seed 1337`; в этом чекауте `build_role_sft.py` дал 54 golden, взяты первые 20 по порядку файла), ответ — эталонный `assistant_mask=1`; токены посчитаны 48k-токенизатором `tokenizer-v4-48k` (manifest sha256 `03277bf1d9ee5c9389e8cb16d823d3094eee56c8d41cbddfb189d1a4436f5658`, словарь 48 000, спецтокены pad/bos/eos = 0/1/2 — совпадает с зондом `probe.log`).

```bash
python3 tools/decode_bench.py --from-jsonl tools/tests/fixtures/decode_bench/golden20.jsonl
```

| Метрика | Значение |
|---|---|
| `n` / `records_n` | 20 / 20 |
| tokens/answer p50 | **93,0** |
| tokens/answer p95 | **152,0** |
| tokens/answer max | **181** |
| пустые ответы | 0 / 20 (0,0) |
| обрывы по max_tokens | `unknown_n=20`, `share=0,0` — в golden-эталоне нет ни `finish_reason`, ни `max_tokens`; признак не выдумывается (контроль обрыва — §5.2) |
| TTFT / tok/s | `null` / `null`: у эталонных ответов нет записанного времени; метрики не подставляются (TTFT проверен в §5.5) |
| источник токенов | `recorded` × 20 |

Отчёт: `evidence/runs/decode-bench-2026-11-28/golden20-report.json`.

### 5.2 Файл с заведомо оборванными ответами

Вход: `evidence/runs/decode-bench-2026-11-28/truncated-control.jsonl` (sha256 `104cee8562d0137c4b5fa430178575fbd9a4c2b405d390f95cb4d19cef37dad2`): 4 записи `stop_reason=max_tokens`, 1 запись `finish_reason=length`, 1 запись без причин с `completion_tokens=32=max_tokens`, 1 естественный `finish_reason=stop` при том же лимите.

```bash
python3 tools/decode_bench.py \
  --from-jsonl evidence/runs/decode-bench-2026-11-28/truncated-control.jsonl
```

| Метрика | Значение |
|---|---|
| `n` | 7 |
| обрывы | **6 из 7 = 0,8571** (`known_n=7`, `known_share=0,8571`, `unknown_n=0`) |
| основания | `stop_reason` 4, `finish_reason` 2, `max_tokens_equality` 1 |
| естественный `stop` при 32/32 | обрывом **не** считается |

**Контроль пройден:** `max_tokens` ловится всеми тремя механизмами, явный `stop` не даёт ложного срабатывания. Отчёт: `truncated-control-report.json`.

### 5.3 Пустой файл

Вход: `evidence/runs/decode-bench-2026-11-28/empty.jsonl` (0 байт, sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`).

```bash
python3 tools/decode_bench.py --from-jsonl evidence/runs/decode-bench-2026-11-28/empty.jsonl
```

Результат: код 0, `n=0`, `tokens_per_answer={p50:null,p95:null,max:null}`, `ttft_ms.p50=null`, `tokens_per_sec.p50=null`, `truncated share=0,0`, `empty share=0,0`. Деления на ноль нет. Отчёт: `empty-report.json`.

### 5.4 Записанная кассета A1 (sft_step_1408)

Вход: `evidence/runs/decode-bench-2026-11-28/real-sft-step1408.jsonl` (sha256 `510eef7a4745ad56181d6bfe36038c1cb95631b521717e261a04b92dcd98b88c`): 10 реальных ответов `evidence/sft-r9-2026-11-28/raw-pairs-step1408.jsonl`, `completion_tokens=200` из `probe.log` (раскладка A_srv, `MAX_NEW=200`), `latency_ms` из записанных `seconds`, `stop_reason=max_tokens`.

| Метрика | Значение |
|---|---|
| `n` | 10 |
| tokens/answer p50 / p95 / max | 200,0 / 200,0 / 200 |
| tok/s p50 | **44,25** (медиана `200 / seconds`; независимая проверка `statistics.median` дала то же 44,25) |
| обрывы | 10 / 10 = 1,0 (`stop_reason` 10) |
| пустые | 0 / 10 |
| TTFT | `null` — в записи нет `ttft_ms`; подстановка запрещена |

Это ровно та конвенция, которой живёт A1: `eval_roles.latency.tokens_per_sec.median = median(completion_tokens / call_seconds)`. Если положить кассету A1 (с `completion_tokens` и `latency_ms`) в `--from-jsonl`, `tokens_per_sec.p50` совпадёт с A1-медианой; если A1 пишет `ttft_ms` — совпадёт и TTFT. Отчёт: `real-sft-step1408-report.json`.

### 5.5 HTTP-режим на CPU (локальный stub, не модель)

Локальный SSE-сервер (тест `test_http_stream_ttft_first_nonempty_delta`) отдаёт: пустой пробельный чанк, пауза 60 мс, непустой чанк `ok`, `finish_reason=stop`, `usage.completion_tokens=1`. Пример прогона: `http-stub-report.json`.

| Метрика | Значение |
|---|---|
| `n` | 1 |
| TTFT p50 | **76,371 мс** (первый **непустой** чанк; пробельный не засчитан) |
| tokens/answer | 1 |
| tok/s p50 | 13,088 (один токен: число доминируется TTFT/оверхедом — это проверка механизма, не замер скорости модели) |
| источник TTFT | `stream_first_nonempty_delta` |
| обрыв | нет (`stop_reason=eos`, `known_n=1`) |

Это единственное место, где TTFT измеряется по потоку (на stub-сервере, не на модели). На реальном фасаде `env/pocket_server.py:_send_stream` пока отдаёт всю ленту одним `write`, поэтому TTFT в HTTP-режиме будет ≈ полному времени вызова, пока сервер не начнёт стримить по токену; инструмент это не скрывает (`sources` называет источник).

## 6. Как воспроизводятся числа A1

1. **Токены ответа.** A1 берёт `usage.completion_tokens`; `decode_bench` берёт то же поле (живой режим) или записанное `completion_tokens` (кассета). Prompt-токены не входят ни там, ни там.
2. **tok/s.** A1: `tokens_per_sec = completion_tokens / call_seconds`, затем медиана. `decode_bench`: `completion_tokens / (latency_ms/1000)`, затем `p50 = median`. Это одна формула; на 10 записанных ответах step_1408 обе дают 44,25.
3. **TTFT.** Старый A1 при отсутствии `x_axiom_ttft_ms` подставлял `call_seconds` (артефакт `eval-roles-r9-50.json`: ttft p50 9785,641 мс при call p50 9,786 с). Это **не** первый токен. `decode_bench` различает: TTFT есть только при записанном `ttft_ms` или потоковом измерении; иначе `null` + `sources`. Старые TTFT-числа A1 нельзя цитировать как TTFT первого токена — это finding для архитектора.
4. **Сравнение.** Если A1 и A5 подают свои кассеты в `decode_bench`, сравнение идёт по одним полям `tokens_per_answer.p50`, `tokens_per_sec.p50`, `ttft_ms.p50`; расхождение источников видно в `tokens_source`/`ttft_ms.sources`.

## 7. Ограничения и честные оговорки

- **Сухой режим не измеряет время.** Он воспроизводит записанные `ttft_ms`/`latency_ms`; если их нет — `null`. Это защита от «синтетического TTFT», но означает, что для TTFT-числа нужна кассета с временем или живой сервер.
- **20 golden — эталонные ответы, не генерации модели.** В чекауте нет кассеты ответов модели на 20 golden (есть 10 записанных ответов step_1408, §5.4). Проверка §5.1 — проверка измерителя на golden-данных, а не качества модели. Для приёмки A1 нужна кассета `gen_rollouts`; инструмент её читает.
- **Токены golden20 посчитаны 48k-токенизатором** (sha256 в §5.1), потому что канонический `~/gb10-shared/.../tokenizer.model` в песочнице не смонтирован. Числа зафиксированы в фикстуре; при другом токенизаторе их нужно пересчитать и перепинить. В самом инструменте есть `--tokenizer` — запиннутый пересчёт допустим, но в §5.1 он не использовался: фикстура уже несёт числа, а путь канонического артефакта в песочнице отсутствует.
- **Фасадный SSE одноразовый** (см. §5.5): истинный per-token TTFT появится после перехода сервера на инкрементальный стрим или заголовок `x_axiom_ttft_ms`; это вне границ задачи (`env/**` не трогали).
- `p95` — nearest-rank, `p50` — медиана; для малых `n` (1–2) перцентили совпадают с крайними значениями, это ожидаемо.
- Отчёт не содержит `generated_at` намеренно: детерминизм сухого режима проверяется побайтным сравнением.

## 8. Тесты

```bash
python3 -m pytest tools/tests/test_decode_bench.py -q
# 16 passed
```

Покрыто: 20 golden (числа p50/p95/max), детерминизм двух прогонов, пустой файл (`n=0`), доля пустых, контроль обрывов тремя механизмами, приоритет механической причины над флагом, источники токенов (`completion_tokens`/`usage`/`token_ids`), подсчёт запиннутым `--tokenizer` с sha256 в отчёте, флаг смешения источников токенов, отказ при отсутствии токенов (код 2), исключение timeout/parse_error из `n`, формула tok/s, HTTP SSE TTFT (пустой чанк не засчитывается), не-SSE TTFT из заголовка, HTTP 500 → `errors_n=1`, определения в отчёте.

Полный `pytest tools/tests -q` в этой песочнице: **1421 passed, 112 failed, 20 skipped** (плюс 8 ошибок сбора). Все падения/ошибки — предсуществующее отсутствие ML-зависимостей: `jax` (119 упоминаний `ModuleNotFoundError`), `tokenizers` (4), `zstandard` (48); ни одно не указывает на файлы задачи. В окружении владельца с ML-стеком предыдущий аудит давал 217 passed, 2 skipped. Наш модуль добавляет 16 зелёных и не меняет коллекцию существующих тестов (импортирует только stdlib).

## 9. Границы и гигиена

- Изменены только `tools/**`, `docs/reviews/**`, `evidence/runs/**`. `env/**`, `net/**`, `CONSTRAINTS.yaml`, `docs/adr`, `model/**` не тронуты.
- GPU не запускался; сеть — только локальный `127.0.0.1` в тесте.
- В отчётах пути относительные (C-054), абсолютных домашних путей нет.
- Коммит делает контур после прогона (git в песочнице экземпляра недоступен — `.git` ссылается на отсутствующий gitdir).

## 10. Доска роя

- **finding** · *TTFT A1 — не первый токен* · `eval_roles._stub_latency` при отсутствии `x_axiom_ttft_ms` подставляет `call_seconds`, поэтому ttft p50 ≈ call p50 (9785,641 мс против 9,786 с в `eval-roles-r9-50.json`). Числа A1 нельзя цитировать как TTFT первого токена; нужен либо `ttft_ms` в кассете, либо потоковое измерение. Границы: `tools/**`, `docs/reviews/**`.
- **finding** · *Фасадный SSE одноразовый* · `env/pocket_server.py:_send_stream` собирает всю ленту и пишет одним `write`; TTFT в HTTP-режиме `decode_bench` будет ≈ полному вызову до перехода на инкрементальный стрим/заголовок `x_axiom_ttft_ms`. Границы: `env/**`, `net/**` — вне рамки задачи, нужен архитектор.
- **question** · *Формат кассеты A1/A5* · Достаточно ли полей `completion_tokens` + `latency_ms` (+ опционально `ttft_ms`) в кассете `gen_rollouts`, или A1/A5 будут писать свой формат? `decode_bench` читает оба; для единого числа нужен один писатель. Границы: `tools/**`.
- **announce** · *Единый измеритель готов* · `tools/decode_bench.py` (схема `axiom-decode-bench/1`), 16 тестов, отчёт `docs/reviews/DECODE-BENCH-2026-11-28.ru.md`; A1/A5 могут звать CLI и читать JSON, второй счётчик не нужен.
