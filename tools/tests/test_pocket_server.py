"""Приёмочные тесты OpenAI-фасада ``env/pocket_server.py`` (ADR-075, H2 §3, H5 §2).

Тесты идут **без JAX и без чекпоинта**: ``--stub`` подменяет генератор
детерминированной заглушкой, а ленивый импорт JAX проверяется отдельно
(сервер без загрузки отвечает ``503 model_not_loaded``).

Проверяется контракт §1 спеки H2:

* ``/health`` и ``/v1/models`` отвечают в объявленной форме;
* ``tools[]`` попадает каталогом в системный промпт, а ``<tool_call>`` —
  разбирается в ``tool_calls`` с ``arguments``-JSON-строкой; неразобранный
  вызов — fail-closed (``tool_calls: []``, текст как есть);
* ``seed`` из тела запроса и CLI-значение при отсутствии; возврат в теле и
  заголовке;
* ``stream=true`` → 200 ``text/event-stream``: чанк delta, чанк
  ``finish_reason``, опциональный чанк usage при
  ``stream_options.include_usage`` и терминатор ``data: [DONE]``;
* честные отказы: вход длиннее ``--max-len`` → 400 ``context_overflow``,
  битый JSON → 400 ``invalid_request``, незагруженная модель → 503
  ``model_not_loaded``;
* сервер стартует на свободном порту в потоке и корректно останавливается
  (фикстура ``stub_server``).
"""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
MODULE_PATH = CASE_DIR / "env" / "pocket_server.py"

_spec = importlib.util.spec_from_file_location("pocket_server_h2", MODULE_PATH)
assert _spec is not None and _spec.loader is not None
pocket_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pocket_server)


# ---------------------------------------------------------------------------
# Фикстура: сервер в потоке на свободном порту
# ---------------------------------------------------------------------------


@pytest.fixture()
def stub_server():
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, seed=1337, max_len=512, stub=True
    )
    thread = threading.Thread(
        target=server.serve_forever, name="pocket-stub", daemon=True
    )
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "поток сервера не остановился"


def _request(
    url: str, method: str = "GET", payload: object = None
) -> tuple[int, object, dict[str, str]]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status, body, dict(response.headers)
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        return exc.code, body, dict(exc.headers)


def _post_raw(url: str, raw: bytes) -> tuple[int, object]:
    request = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _header(headers: dict[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def _chat(url: str, payload: dict) -> tuple[int, dict, dict[str, str]]:
    status, body, headers = _request(
        url + "/v1/chat/completions", method="POST", payload=payload
    )
    assert isinstance(body, dict)
    return status, body, headers


def _chat_stream(url: str, payload: dict) -> tuple[int, dict[str, str], str]:
    """POST с ``stream=true``: статус, заголовки и сырое SSE-тело."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        body = response.read().decode("utf-8")
        return response.status, dict(response.headers), body


def _sse_data_lines(body: str) -> list[str]:
    """Полезные нагрузки ``data:`` из SSE: по одному полю data на событие."""
    lines: list[str] = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        event_lines = block.splitlines()
        assert len(event_lines) == 1, f"событие не одного поля data: {event_lines!r}"
        assert event_lines[0].startswith("data: "), event_lines[0]
        lines.append(event_lines[0][len("data: "):])
    return lines


def _sse_chunks(body: str) -> list[dict]:
    """JSON-чанки SSE; терминатор ``[DONE]`` обязан быть последним."""
    lines = _sse_data_lines(body)
    assert lines and lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Вернуть статус шага журнала",
            "parameters": {
                "type": "object",
                "properties": {"step": {"type": "integer"}},
                "required": ["step"],
            },
        },
    }
]


# ---------------------------------------------------------------------------
# §3: health/models, мост tools[] ↔ <tool_call>, seed, отказы
# ---------------------------------------------------------------------------


def test_health_and_models(stub_server: str) -> None:
    status, body, _ = _request(stub_server + "/health")
    assert status == 200
    assert body == {
        "status": "ok",
        "model": "axiom-arch-slice",
        "loaded": True,
        "seed": 1337,
    }

    status, body, _ = _request(stub_server + "/v1/models")
    assert status == 200
    assert body["object"] == "list"
    assert body["data"] == [{"id": "axiom-arch-slice", "object": "model"}]


def test_tools_catalog_in_prompt_and_tool_call_parsed(stub_server: str) -> None:
    # Каталог инструментов — явная часть системного промпта (function.name,
    # description, parameters), промпт оканчивается тегом ассистента.
    prompt = pocket_server.build_prompt(
        [{"role": "user", "content": "статус шага 1"}], TOOLS
    )
    assert prompt.startswith("<|system|>")
    assert prompt.endswith("<|assistant|>")
    for fragment in ("get_status", "Вернуть статус шага журнала", '"step"'):
        assert fragment in prompt
    assert "<|user|>статус шага 1" in prompt

    status, body, _ = _chat(
        stub_server,
        {
            "model": "axiom-arch-slice",
            "messages": [{"role": "user", "content": "статус шага 1"}],
            "tools": TOOLS,
            "temperature": 0,
        },
    )
    assert status == 200
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tool_calls = choice["message"]["tool_calls"]
    assert len(tool_calls) == 1
    call = tool_calls[0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_status"
    assert call["id"].startswith("call_")
    assert len(call["id"]) == len("call_") + 8
    # arguments — валидная JSON-строка с объектом.
    arguments = json.loads(call["function"]["arguments"])
    assert isinstance(arguments, dict)


def test_unparsed_tool_call_is_fail_closed() -> None:
    assert pocket_server.parse_tool_call("<tool_call>{не json}</tool_call>") is None
    assert (
        pocket_server.parse_tool_call(
            '<tool_call>{"name": "a", "args": {}}</tool_call>'
            '<tool_call>{"name": "b", "args": {}}</tool_call>'
        )
        is None
    )
    message, finish = pocket_server.compose_message("просто текст", had_tools=True)
    assert message["content"] == "просто текст"
    assert message["tool_calls"] == []
    assert finish == "stop"
    # Без tools ключ tool_calls не появляется (форма OpenAI не расширяется).
    message, finish = pocket_server.compose_message("просто текст", had_tools=False)
    assert "tool_calls" not in message
    assert finish == "stop"


def test_parsed_tool_call_variants() -> None:
    call = pocket_server.parse_tool_call(
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.md"}}</tool_call>'
    )
    assert call is not None
    assert call["function"]["name"] == "read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "a.md"}
    # args тоже поддержан; аргументы — не объект → fail-closed.
    assert (
        pocket_server.parse_tool_call(
            '<tool_call>{"name": "x", "args": [1, 2]}</tool_call>'
        )
        is None
    )
    assert (
        pocket_server.parse_tool_call('<tool_call>{"args": {}}</tool_call>') is None
    )


def test_seed_echo_cli_and_request(stub_server: str) -> None:
    status, body, headers = _chat(
        stub_server,
        {"messages": [{"role": "user", "content": "привет"}]},
    )
    assert status == 200
    assert body["x_axiom_seed"] == 1337
    assert _header(headers, "x-axiom-seed") == "1337"
    assert _header(headers, "x_axiom_seed") == "1337"

    status, body, headers = _chat(
        stub_server,
        {"messages": [{"role": "user", "content": "привет"}], "seed": 42},
    )
    assert status == 200
    assert body["x_axiom_seed"] == 42
    assert _header(headers, "x-axiom-seed") == "42"


def test_stream_sse_contract(stub_server: str) -> None:
    status, headers, body = _chat_stream(
        stub_server,
        {"messages": [{"role": "user", "content": "привет"}], "stream": True},
    )
    assert status == 200
    content_type = _header(headers, "content-type") or ""
    assert content_type.startswith("text/event-stream")
    assert "charset=utf-8" in content_type
    assert _header(headers, "cache-control") == "no-cache"
    assert _header(headers, "connection") == "close"
    assert _header(headers, "x-axiom-seed") == "1337"

    data_lines = _sse_data_lines(body)
    assert len(data_lines) >= 3  # delta + finish + [DONE]
    assert data_lines[-1] == "[DONE]"

    chunks = [json.loads(line) for line in data_lines[:-1]]
    assert len(chunks) == 2  # без stream_options usage-чанка нет
    for chunk in chunks:
        assert chunk["object"] == "chat.completion.chunk"
        assert isinstance(chunk["id"], str) and chunk["id"]
        assert chunk["id"] == chunks[0]["id"]
        assert chunk["created"] == chunks[0]["created"]
        assert chunk["model"] == "axiom-arch-slice"
        assert chunk["x_axiom_seed"] == 1337

    delta = chunks[0]["choices"][0]["delta"]
    assert delta["content"] == "привет"
    finish = chunks[1]["choices"][0]
    assert finish["delta"] == {}
    assert finish["finish_reason"] in {"stop", "tool_calls", "length"}
    assert finish["finish_reason"] == "stop"


def test_stream_tool_call_delta(stub_server: str) -> None:
    status, _, body = _chat_stream(
        stub_server,
        {
            "messages": [{"role": "user", "content": "статус шага 1"}],
            "tools": TOOLS,
            "stream": True,
        },
    )
    assert status == 200
    chunks = _sse_chunks(body)

    delta = chunks[0]["choices"][0]["delta"]
    assert delta["content"]  # текст и tool_calls допустимы одновременно
    call = delta["tool_calls"][0]
    assert call["index"] == 0
    assert call["id"].startswith("call_")
    assert len(call["id"]) == len("call_") + 8
    assert call["type"] == "function"
    assert call["function"]["name"] == TOOLS[0]["function"]["name"]
    arguments = json.loads(call["function"]["arguments"])
    assert isinstance(arguments, dict)

    assert chunks[1]["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_usage_chunk_when_requested(stub_server: str) -> None:
    status, _, body = _chat_stream(
        stub_server,
        {
            "messages": [{"role": "user", "content": "привет"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert status == 200
    chunks = _sse_chunks(body)
    assert len(chunks) == 3  # delta + finish + usage
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"

    usage_chunk = chunks[-1]
    assert usage_chunk["choices"] == []
    assert usage_chunk["object"] == "chat.completion.chunk"
    assert usage_chunk["x_axiom_seed"] == 1337
    usage = usage_chunk["usage"]
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == (
        usage["prompt_tokens"] + usage["completion_tokens"]
    )


def test_stream_seed_header_matches_chunk_seed(stub_server: str) -> None:
    status, headers, body = _chat_stream(
        stub_server,
        {
            "messages": [{"role": "user", "content": "привет"}],
            "stream": True,
            "seed": 42,
        },
    )
    assert status == 200
    assert _header(headers, "x-axiom-seed") == "42"
    chunks = _sse_chunks(body)
    assert chunks
    assert all(chunk["x_axiom_seed"] == 42 for chunk in chunks)


def test_non_stream_stays_chat_completion(stub_server: str) -> None:
    status, body, _ = _chat(
        stub_server,
        {"messages": [{"role": "user", "content": "привет"}]},
    )
    assert status == 200
    assert body["object"] == "chat.completion"
    assert body["x_axiom_seed"] == 1337
    assert body["choices"][0]["message"]["content"] == "привет"
    assert set(body["usage"]) == {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }


def test_stream_negatives_stay_json_errors(stub_server: str) -> None:
    # Ошибка до первого SSE-байта — обычный JSON-отказ, не половина ленты.
    status, body, _ = _chat(
        stub_server,
        {
            "messages": [{"role": "user", "content": "x" * 4000}],
            "stream": True,
        },
    )
    assert status == 400
    assert body["error"]["code"] == "context_overflow"


def test_context_overflow_is_honest_400(stub_server: str) -> None:
    # max_len=512, правило ~4 байта/токен: 4000 символов >> 512 токенов.
    status, body, _ = _chat(
        stub_server,
        {"messages": [{"role": "user", "content": "x" * 4000}]},
    )
    assert status == 400
    assert body["error"]["code"] == "context_overflow"


def test_invalid_json_is_400(stub_server: str) -> None:
    status, body = _post_raw(
        stub_server + "/v1/chat/completions", b"{not a json"
    )
    assert status == 400
    assert body["error"]["code"] == "invalid_request"


def test_missing_checkpoint_is_503_without_jax() -> None:
    # Без --stub и без путей загрузка не начинается: JAX не импортируется,
    # а сервер честно отвечает 503 model_not_loaded (спека §1).
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, seed=7, max_len=128, stub=False
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, body, _ = _request(base_url + "/health")
        assert status == 200
        assert body["loaded"] is False

        status, body, _ = _chat(
            base_url, {"messages": [{"role": "user", "content": "привет"}]}
        )
        assert status == 503
        assert body["error"]["code"] == "model_not_loaded"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_server_starts_on_free_port_and_stops_cleanly() -> None:
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, seed=1337, max_len=64, stub=True
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body, _ = _request(f"http://127.0.0.1:{port}/health")
        assert status == 200 and body["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert port > 0


# ---------------------------------------------------------------------------
# --return-ids: id на верхнем уровне non-stream тела и return_ids в /health
# ---------------------------------------------------------------------------


def _serve_in_thread(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    return thread, base_url


@pytest.fixture()
def return_ids_server():
    """Сервер с ``return_ids=True``; id подставлены поверх stub-генерации.

    JAX/чекпоинта в тестах нет, поэтому реальные id ``--return-ids`` взять
    неоткуда: подменяем только ``_Generation`` (id — ровно то, что отдаёт
    флаг), сам путь HTTP/JSON остаётся боевым.
    """
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, seed=1337, max_len=512, stub=True,
        return_ids=True,
    )
    real_generate = server.app.model.generate

    def generate_with_ids(
        messages, tools, *, temperature, top_p, max_tokens, seed
    ):
        generation = real_generate(
            messages,
            tools,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )
        return generation._replace(
            prompt_ids=(11, 12, 13), response_ids=(21, 22, 23, 24)
        )

    server.app.model.generate = generate_with_ids
    thread, base_url = _serve_in_thread(server)
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "поток сервера не остановился"


def test_return_ids_flag_puts_ids_in_body_and_health(return_ids_server: str) -> None:
    status, health, _ = _request(return_ids_server + "/health")
    assert status == 200
    assert health["return_ids"] is True
    assert health["status"] == "ok"

    status, body, _ = _chat(
        return_ids_server,
        {"messages": [{"role": "user", "content": "привет"}]},
    )
    assert status == 200
    assert body["prompt_ids"] == [11, 12, 13]
    assert body["response_ids"] == [21, 22, 23, 24]
    for key in ("prompt_ids", "response_ids"):
        assert isinstance(body[key], list)
        assert all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in body[key]
        )
    # Прежняя форма ответа не сдвинулась.
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"]


def test_return_ids_flag_keeps_empty_ids_out_of_body() -> None:
    """``--stub`` id не считает: флаг включён, а пустые поля не добавляются."""
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, seed=1337, max_len=512, stub=True,
        return_ids=True,
    )
    thread, base_url = _serve_in_thread(server)
    try:
        status, body, _ = _chat(
            base_url, {"messages": [{"role": "user", "content": "привет"}]}
        )
        assert status == 200
        assert "prompt_ids" not in body
        assert "response_ids" not in body
        status, health, _ = _request(base_url + "/health")
        assert status == 200 and health["return_ids"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_without_return_ids_body_and_health_have_no_new_fields(
    stub_server: str,
) -> None:
    status, health, _ = _request(stub_server + "/health")
    assert status == 200
    # Полное равенство прежнему health: поле return_ids не появляется.
    assert health == {
        "status": "ok",
        "model": "axiom-arch-slice",
        "loaded": True,
        "seed": 1337,
    }
    status, body, _ = _chat(
        stub_server, {"messages": [{"role": "user", "content": "привет"}]}
    )
    assert status == 200
    for key in ("prompt_ids", "response_ids", "x_axiom_return_ids"):
        assert key not in body
