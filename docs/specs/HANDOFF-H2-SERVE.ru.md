# H2 — пакет «OpenAI-фасад и механическая приёмка ролей» (спецификация для кодового харнесса)

- Родитель: `docs/adr/ADR-075`, `changes/3day-slice/DELTA.md` §3.1–3.4, контракт `docs/specs/role-sft-v1.schema.json`
- Границы записи: только `env/pocket_server.py`, `tools/eval_roles.py`, `tools/tests/test_pocket_server.py`, `tools/tests/test_eval_roles.py`
- Запрещено: сеть, правки `net/*`, `env/reward.py`, `env/verifier.py`, `env/run.py` (контур награды — AD-2/C-039), секреты, запись вне указанных файлов

## 1. `env/pocket_server.py` — OpenAI-совместимый фасад (ADR-075)

Назначение: отдать чекпоинт AXIOM по контракту `POST /v1/chat/completions`, перевести нативные `tools[]` в плоский текстовый каталог и разобрать `<tool_call>{...}</tool_call>` обратно в `tool_calls`.

### CLI

```
--config-path net/config-arch195m.json --ckpt PATH --tokenizer-dir DIR
--host 127.0.0.1 --port 8099 --seed 1337 [--max-len 8192] [--stub]
```

- `--stub` подменяет генератор детерминированной заглушкой (для тестов без JAX/чекпоинта): отвечает эхом последнего user-сообщения и `tool_call` при наличии `tools`.
- Реальная загрузка: `net.config.load_config`, `net.checkpoint` (Orbax), `net.infer.generate_fast` (stage A/A2 — KV и jit), токенизатор из `--tokenizer-dir` (`tokenizer.model` + `tokenizer-manifest.json`, сверка пина конфига).
- Импорт JAX/Orbax — **только при фактической загрузке** (лениво), чтобы тесты шли на stdlib.

### HTTP-контракт

- `GET /health` → `{"status":"ok","model":"axiom-arch-slice","loaded":bool,"seed":1337}`.
- `GET /v1/models` → `{"object":"list","data":[{"id":"axiom-arch-slice","object":"model"}]}`.
- `POST /v1/chat/completions` → OpenAI-формат: `{id,object:"chat.completion",created,model,choices:[{index:0,message:{role:"assistant",content,tool_calls?},finish_reason}],usage:{prompt_tokens,completion_tokens,total_tokens},x_axiom_seed}`.
- `tools[]` → каталог в системном промпте (`function.name`, `description`, `parameters`); ответ модели парсится: ровно один `<tool_call>{"name":...,"args"|"arguments":...}</tool_call>` → `tool_calls:[{id:"call_<sha8>",type:"function",function:{name,arguments:"<json-строка>"}}]`, `finish_reason:"tool_calls"`.
- Не разобран вызов → `tool_calls: []`, текст как есть (fail-closed).
- `stream=true` → одноразовый SSE (пакет H5, `docs/specs/HANDOFF-H5-STREAM.ru.md`): чанк `delta`, чанк `finish_reason`, опциональный `usage`, `data: [DONE]`; вход > `--max-len` → `400 {"error":{"code":"context_overflow"}}`; чекпоинт не загружен → `503 {"error":{"code":"model_not_loaded"}}`; битый JSON → `400 invalid_request`.
- `seed` из тела запроса; без него — CLI-значение; фактический seed возвращается в `x_axiom_seed`.
- Температура/`top_p`/`max_tokens` передаются в генератор; `temperature<=0` — жадный выбор.
- Промпт собирается детерминированно: `<|system|>…<|user|>…<|assistant|>` (формат `run_sft_smoke.document_text`), без скрытых добавок.

## 2. `tools/eval_roles.py` — механическая приёмка

```
--base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice
--golden FILE --roles r9,r4 --n 150 --out evidence/3day-slice/acceptance.json
[--timeout 90] [--stub-responses FILE]   # офлайн-прогон на записанных ответах
```

- Читает golden-записи по схеме `axiom/role-sft-v1`, отправляет `messages` (без `meta.expected`) в сервер, сверяет ответ с `meta.expected`.
- Метрики R9: `json_valid`, `schema_valid`, `status_match` (с оракулом из `meta.expected.status`), `false_complete`, `invented_step_refs`.
- Метрики R4: `coverage` (найденные `finding_id` / машинные), `id_match`, `quote_substring`, `comment_len_ok`, `line_exists`.
- Латентность: TTFT (если сервер отдаёт `x_axiom_ttft_ms`, иначе время первого ответа), `tokens_per_sec`, `call_seconds`; медиана и p95.
- Выход — JSON: `{schema:"axiom-role-acceptance/1", generated_at, model, seed, n, roles:{R9:{...metrics, passed}, R4:{...}}, latency:{...}, thresholds:{...}, verdict:"PASS|FAIL"}`.
- Пороги из DELTA §5: R9 json_valid ≥0.95, status_match = 1.0, false_complete = 0; R4 coverage ≥0.90, id_match = 1.0, quote_substring = 1.0; latency tokens_per_sec ≥130, ttft ≤2 c.
- `--stub-responses` — офлайн-режим: ответы берутся из файла (jsonl `{id, content}`), сервер не нужен; нужен для тестов и повторной приёмки.
- Код возврата: 0 — PASS, 1 — FAIL, 2 — ошибка входа. Судья-LLM не используется (AD-2).

## 3. Тесты

`tools/tests/test_pocket_server.py` (без JAX, `--stub`):
- `/health` и `/v1/models` отвечают;
- `tools[]` → каталог в промпте; `<tool_call>` → `tool_calls`, `arguments` — валидная JSON-строка; неразобранный вызов → пустой `tool_calls`;
- `seed` возвращается, при отсутствии — CLI-значение;
- `stream=true` → 200 `text/event-stream` и `data: [DONE]` (пакет H5); длинный вход → 400 `context_overflow`;
- сервер стартует на свободном порту в потоке и корректно останавливается (фикстура).

`tools/tests/test_eval_roles.py` (на `--stub-responses`):
- идеальные ответы → PASS; ложный `complete` → FAIL с `false_complete=1`;
- выдуманный `finding_id` и цитата не-подстрока → FAIL по `id_match`/`quote_substring`;
- расчёт латентности на синтетических числах; код возврата 0/1/2;
- golden-запись без `meta.expected` → ошибка входа (2), а не молчаливый пропуск.

## 4. Приёмка пакета

```bash
python3 -m pytest tools/tests/test_pocket_server.py tools/tests/test_eval_roles.py -q    # зелёный
python3 env/pocket_server.py --stub --port 8099 &  # smoke: /health, /v1/models, один chat
```

Финальный git-коммит обязателен; артефакты прогонов в git не добавляются.
