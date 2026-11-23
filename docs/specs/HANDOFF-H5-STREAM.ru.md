# H5 — одноразовый SSE-стриминг в pocket_server (блокер ADR-075)

- Родитель: `docs/adr/ADR-075` (правится настоящим пакетом), `changes/3day-slice/DELTA.md` §3.4
- Причина: ArchSpine всегда зовёт `provider.stream(request)` (`src/agent.rs:1767`), `OpenAiCompat::stream` (`src/llm/openai_compat.rs:783-789`) не имеет запасного пути на Complete, а 400 отдаёт ошибку хода. Фасад с `400 unsupported_stream` нефункционален.
- Границы записи: только `env/pocket_server.py`, `tools/tests/test_pocket_server.py`
- Запрещено: менять `net/*`, контур награды (`env/reward.py`, `verifier.py`, `run.py`), сеть, секреты

## 1. Контракт (стриминг не инкрементальный: один чанк данных)

`POST /v1/chat/completions` с `"stream": true` → `200`, `Content-Type: text/event-stream; charset=utf-8`,
`Cache-Control: no-cache`, `Connection: close`, заголовок `X-Axiom-Seed`. Тело — SSE-последовательность
строк `data: <json>\n\n`, завершённая `data: [DONE]\n\n`.

Чанк 1 (данные), `object: "chat.completion.chunk"`, `choices[0].delta`:
- если модель вернула текст: `{"content": "<text>"}`;
- если модель вернула tool-call: `{"tool_calls": [{"index": 0, "id": "call_<sha8>", "type": "function",
  "function": {"name": "<name>", "arguments": "<json-строка>"}}]}`;
- допускается оба поля одновременно.

Чанк 2 (финал): `choices[0].delta: {}`, `finish_reason` ∈ `stop|tool_calls|length`.

Чанк 3 (только при `stream_options.include_usage: true`): `choices: []`, `usage: {prompt_tokens,
completion_tokens, total_tokens}` — семантика OpenAI; харнесс читает usage из последнего чанка.

В каждом чанке: `id`, `object`, `created`, `model`, `x_axiom_seed` (тот же seed, что в non-stream).
Non-stream путь не меняется. `stream: false`/отсутствие — прежний JSON-ответ.

## 2. Тесты (замена `test_stream_is_honest_400`)

- `stream=true` → 200, `text/event-stream`, ≥3 `data:`-строк и `data: [DONE]`;
- разбор чанков: `delta.content` непустой (stub возвращает текст); при `tools[]` — `tool_calls[0].index==0`,
  `id` непустой, `function.name` из каталога, `function.arguments` парсится как JSON;
- `finish_reason` присутствует и ∈ `{stop, tool_calls, length}`;
- `stream_options.include_usage=true` → есть чанк с `usage` и пустыми `choices`;
- `X-Axiom-Seed` совпадает с `x_axiom_seed` чанка;
- non-stream (`stream` отсутствует) → прежний JSON `chat.completion`;
- негативы не сломаны: `context_overflow`, `model_not_loaded`, `invalid_request` остаются 400/503.

## 3. Приёмка

```bash
python3 -m pytest tools/tests/test_pocket_server.py -q      # зелёный
python3 env/pocket_server.py --stub --port 8099 &           # smoke
curl -N -s -X POST http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"x"}],"stream":true,"stream_options":{"include_usage":true}}'
# ожидаемо: 3 строки data: {...} (delta, finish, usage) + data: [DONE]
```

Финальный git-коммит обязателен.
