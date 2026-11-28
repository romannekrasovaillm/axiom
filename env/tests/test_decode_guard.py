"""Контракт выхода роли (ADR-082 §2): грамматика, маска, no-repeat, регресс.

Стандартная библиотека + pytest, без JAX/GPU: ``RoleJsonGrammar`` и
``_TokenIndex`` — чистый stdlib; ``--stub`` поднимает сервер в потоке, реальный
декодер подменяется записывающей заглушкой с той же сигнатурой
``generate_fast``.

Пиннится:

* R9 — принимает валидный объект в любом порядке ключей; отклоняет неверный
  enum, лишнее поле, отсутствие обязательного, дубликат ключа и обрыв строки;
* R2 — ``null`` и ``{name, arguments}`` принимаются, ``{"name": 1}`` и
  лишние поля — нет; при ``tools[]`` корень — конверт
  ``<tool_call>{...}</tool_call>``;
* R4 — массив находок с ``severity=warn`` принимается, ``severity=fatal`` нет;
* на принимающем состоянии маска разрешает только ``eos``; в любом другом
  состоянии ``eos`` запрещён;
* no-repeat N-граммы: после префикса с уже встречавшейся 4-граммой
  повторяющий её токен забанен (то же правило, что ``env/jaxlm_adapter``);
* ``--decode-guard none`` + ``--stub`` — ответ прежний побайтово (эталон снят
  с сервера до правки; нормализуются только ``id``/``created``);
* ``--decode-guard != none`` + ``--stub`` и неизвестный guard — 400
  ``invalid_request``;
* guard-путь ``PocketModel.generate``: ``temperature=0`` при включённой
  грамматике, потолок ``role_max_tokens``, ``ban_fn``+``eos_token_id`` в
  декодере, ``finish_reason=grammar_accept``, поля/заголовки наблюдаемости.
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
MODULE_PATH = CASE_DIR / "env" / "pocket_server.py"
SCHEMA_PATH = CASE_DIR / "docs" / "specs" / "role-sft-v1.schema.json"

_spec = importlib.util.spec_from_file_location(
    "pocket_server_decode_guard", MODULE_PATH
)
assert _spec is not None and _spec.loader is not None
pocket_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pocket_server)

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

EOS_ID = 0
TOKEN_OFFSET = 16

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

VALID_R9 = (
    b'{"status":"complete","assumptions":["'
    b"\xd0\xb6\xd1\x83\xd1\x80\xd0\xbd\xd0\xb0\xd0\xbb \xd1\x87"
    b'\xd0\xb8\xd1\x81\xd1\x82"],"open_questions":[],'
    b'"conflicts_with_prior_decisions":[]}'
)
VALID_R9_TEXT = VALID_R9.decode("utf-8")


# ---------------------------------------------------------------------------
# Вспомогательное: токенизатор id ↔ байт для маски
# ---------------------------------------------------------------------------


def _ids(data: bytes) -> list[int]:
    """Однобайтовые токены: id = TOKEN_OFFSET + byte."""
    return [TOKEN_OFFSET + byte for byte in data]


def _tiny_index() -> "pocket_server._TokenIndex":
    table = {TOKEN_OFFSET + byte: bytes((byte,)) for byte in range(256)}
    table[300] = b'"complete"'
    table[301] = b'"done"'
    table[302] = b"ab\nc"  # сырой control-байт: в строке JSON недопустим
    table[303] = b"\\n"  # escape-пара: в строке допустима
    return pocket_server._TokenIndex(
        table, 400, EOS_ID, exclude_ids=frozenset({EOS_ID, 1, 2})
    )


def _grammar(role: str, *, has_tools: bool = False) -> "pocket_server.RoleJsonGrammar":
    return pocket_server.RoleJsonGrammar(role, SCHEMA, has_tools=has_tools)


def _accepts(role: str, payload: bytes, *, has_tools: bool = False) -> bool:
    grammar = _grammar(role, has_tools=has_tools)
    return grammar.feed(payload) and grammar.accepting


# ---------------------------------------------------------------------------
# R9: валидный объект в любом порядке ключей; негативы схемы
# ---------------------------------------------------------------------------


def test_r9_accepts_valid_object_any_key_order() -> None:
    canonical = (
        b'{"status":"complete","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[]}'
    )
    reversed_order = (
        b'{"conflicts_with_prior_decisions":["a"],"open_questions":["b"],'
        b'"assumptions":["c"],"status":"partial"}'
    )
    assert _accepts("r9", canonical)
    assert _accepts("r9", reversed_order)


def test_r9_rejects_wrong_enum_extra_missing_duplicate_and_open_string() -> None:
    bad_enum = (
        b'{"status":"done","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[]}'
    )
    extra = (
        b'{"status":"complete","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[],"extra":1}'
    )
    missing = b'{"status":"complete","assumptions":[],"open_questions":[]}'
    duplicate = (
        b'{"status":"complete","status":"partial","assumptions":[],'
        b'"open_questions":[],"conflicts_with_prior_decisions":[]}'
    )
    assert not _accepts("r9", bad_enum)
    assert not _accepts("r9", extra)
    assert not _accepts("r9", missing)
    assert not _accepts("r9", duplicate)

    # Обрыв строки: префикс валиден, но принимающего состояния нет.
    grammar = _grammar("r9")
    assert grammar.feed(b'{"status":"complete","assumptions":["abc')
    assert not grammar.accepting

    # Корень не объект.
    assert not _accepts("r9", b"[]")


# ---------------------------------------------------------------------------
# R2: null | {name, arguments}; конверт при tools[]
# ---------------------------------------------------------------------------


def test_r2_accepts_null_and_call_object() -> None:
    assert _accepts("r2", b"null")
    assert _accepts(
        "r2", b'{"name":"read_file","arguments":{"path":"a.md","n":3}}'
    )
    assert _accepts(
        "r2", b'{"arguments":{},"name":"grep"}'
    )  # порядок ключей не важен


def test_r2_rejects_wrong_types_extra_and_missing() -> None:
    assert not _accepts("r2", b'{"name":1,"arguments":{}}')
    assert not _accepts("r2", b'{"name":"x","arguments":[]}')
    assert not _accepts("r2", b'{"name":"x","arguments":{},"extra":1}')
    assert not _accepts("r2", b'{"name":"x"}')
    assert not _accepts("r2", b'"name"')


def test_r2_tools_envelope() -> None:
    payload = b'<tool_call>{"name":"get_status","arguments":{"step":1}}</tool_call>'
    assert _accepts("r2", payload, has_tools=True)
    # Без tools[] конверт — уже не контракт роли.
    assert not _accepts("r2", payload)
    # Конверт с null внутри — не «JSON объекта».
    assert not _accepts("r2", b"<tool_call>null</tool_call>", has_tools=True)


# ---------------------------------------------------------------------------
# R4: массив находок, severity enum, integer line
# ---------------------------------------------------------------------------


def _finding(severity: bytes = b"warn", line: bytes = b"12") -> bytes:
    return (
        b'{"finding_id":"F-0123456789ab","file":"a.py","line":'
        + line
        + b',"quote":"abcdefghijklmnopqrstuvwxyz","ru_comment":"ok",'
        b'"severity":"' + severity + b'"}'
    )


def test_r4_accepts_warn_and_rejects_fatal() -> None:
    assert _accepts("r4", b"[" + _finding(b"warn") + b"]")
    assert _accepts("r4", b"[]")  # minItems в схеме нет
    assert not _accepts("r4", b"[" + _finding(b"fatal") + b"]")
    assert not _accepts("r4", b"[" + _finding(b"warn", b"1.5") + b"]")
    assert not _accepts("r4", b'[{"severity":"warn"}]')


# ---------------------------------------------------------------------------
# Маска: id-таблица, принимающее состояние, кэш
# ---------------------------------------------------------------------------


def test_accepting_state_allows_only_eos() -> None:
    grammar = _grammar("r9")
    index = _tiny_index()
    # Пока не принимающее — eos запрещён.
    assert EOS_ID not in grammar.allowed_ids(index)
    assert grammar.feed(VALID_R9)
    assert grammar.accepting
    assert grammar.allowed_ids(index) == frozenset({EOS_ID})
    assert EOS_ID in grammar.allowed_ids(index)
    # Любой непустой байтовый вход на принимающем состоянии запрещён.
    assert grammar.allowed(b"}") is False
    assert grammar.allowed(b"x") is False
    assert grammar.allowed(b"") is True


def test_mask_uses_bytelevel_table_and_caches_state() -> None:
    grammar = _grammar("r9")
    index = _tiny_index()
    assert grammar.feed(b'{"status":')
    allowed = grammar.allowed_ids(index)
    # Много-байтовый токен '"complete"' целиком укладывается в значение enum.
    assert 300 in allowed
    # '"done"' — не значение enum: токен отклонён автоматом.
    assert 301 not in allowed
    assert grammar.allowed_ids(index) is allowed  # кэш по состоянию

    # Внутри свободной строки текст свободен, но сырые control-байты JSON
    # запрещает: такой токен банится, а escape-пара — разрешена.
    assert grammar.feed(b'"complete","assumptions":["')
    string_allowed = grammar.allowed_ids(index)
    cyrillic_lead = TOKEN_OFFSET + 0xD0  # первый байт кириллицы (свободный текст)
    assert cyrillic_lead in string_allowed
    assert TOKEN_OFFSET + ord('"') in string_allowed  # кавычка закрывает строку
    assert 302 not in string_allowed  # b"ab\nc" — сырой перевод строки
    assert 303 in string_allowed  # b"\\n" — законный escape


# ---------------------------------------------------------------------------
# no-repeat N-граммы и композиция с грамматикой
# ---------------------------------------------------------------------------


def test_no_repeat_ngram_bans_repeating_token() -> None:
    banned = pocket_server._banned_next_tokens([1, 2, 3, 4, 9, 1, 2, 3], 4, 100)
    assert banned == {4}  # 4-грамма (1,2,3,4) уже была — повтор запрещён
    assert pocket_server._banned_next_tokens([1, 2, 3], 4, 100) == set()
    assert pocket_server._banned_next_tokens([1, 2, 3, 1, 2, 3], 3, 100) == {1}
    # Грамматика и no-repeat не мешают друг другу: маска — объединение банов.
    grammar = _grammar("r9")
    decoder = pocket_server._RoleGuardDecoder(grammar, _tiny_index(), 4)
    prefix = [7, 8]
    banned = decoder._banned(prefix + _ids(b'{"status":"'), len(prefix))
    assert TOKEN_OFFSET + ord("c") not in banned  # грамматика разрешает
    assert TOKEN_OFFSET + ord("z") in banned  # грамматика запрещает


def test_guard_decoder_at_accept_bans_everything_but_eos() -> None:
    grammar = _grammar("r9")
    index = _tiny_index()
    decoder = pocket_server._RoleGuardDecoder(grammar, index, 0)
    out = _ids(VALID_R9)
    prompt = [5, 6]
    banned = decoder._banned(prompt + out, len(prompt))
    assert 0 not in banned
    assert len(banned) == index.vocab_size - 1


# ---------------------------------------------------------------------------
# Регресс: --decode-guard none + --stub — прежний ответ побайтово
# ---------------------------------------------------------------------------

#: Снято с сервера ДО правки (baseline); id/created нормализуются ниже.
BASELINE_PLAIN = (
    '{"id": "chatcmpl-b470af4f3b17c27ef51eaf33", "object": "chat.completion", '
    '"created": 1795870457, "model": "axiom-arch-slice", "choices": [{"index": 0, '
    '"message": {"role": "assistant", "content": "проверка базовой линии"}, '
    '"finish_reason": "stop"}], "usage": {"prompt_tokens": 16, '
    '"completion_tokens": 11, "total_tokens": 27}, "x_axiom_seed": 1337}'
)
BASELINE_TOOLS = (
    '{"id": "chatcmpl-cb3f97254b952e87ae853f4b", "object": "chat.completion", '
    '"created": 1795870457, "model": "axiom-arch-slice", "choices": [{"index": 0, '
    '"message": {"role": "assistant", "content": "статус шага 1", "tool_calls": '
    '[{"id": "call_beca09a5", "type": "function", "function": {"name": "get_status", '
    '"arguments": "{\\"input\\":\\"статус шага 1\\"}"}}]}, '
    '"finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 139, '
    '"completion_tokens": 29, "total_tokens": 168}, "x_axiom_seed": 1337}'
)
BASELINE_STREAM = (
    'data: {"id": "chatcmpl-b470af4f3b17c27ef51eaf33", "object": '
    '"chat.completion.chunk", "created": 1795870457, "model": "axiom-arch-slice", '
    '"choices": [{"index": 0, "delta": {"content": "проверка базовой линии"}}], '
    '"x_axiom_seed": 1337}\n\n'
    'data: {"id": "chatcmpl-b470af4f3b17c27ef51eaf33", "object": '
    '"chat.completion.chunk", "created": 1795870457, "model": "axiom-arch-slice", '
    '"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], '
    '"x_axiom_seed": 1337}\n\n'
    'data: {"id": "chatcmpl-b470af4f3b17c27ef51eaf33", "object": '
    '"chat.completion.chunk", "created": 1795870457, "model": "axiom-arch-slice", '
    '"choices": [], "x_axiom_seed": 1337, "usage": {"prompt_tokens": 16, '
    '"completion_tokens": 11, "total_tokens": 27}}\n\n'
    'data: [DONE]\n\n'
)

PLAIN_REQUEST = {
    "model": "axiom-arch-slice",
    "messages": [{"role": "user", "content": "проверка базовой линии"}],
    "temperature": 0,
}
TOOLS_REQUEST = {
    "model": "axiom-arch-slice",
    "messages": [{"role": "user", "content": "статус шага 1"}],
    "tools": TOOLS,
    "temperature": 0,
}
STREAM_REQUEST = {
    "model": "axiom-arch-slice",
    "messages": [{"role": "user", "content": "проверка базовой линии"}],
    "stream": True,
    "stream_options": {"include_usage": True},
}


def _normalize(body: str) -> str:
    """Убрать только заведомо переменные поля (id/created), остальное — байты."""
    body = re.sub(r'"id": "chatcmpl-[0-9a-f]{24}"', '"id": "chatcmpl-<id>"', body)
    return re.sub(r'"created": \d{9,11}', '"created": <ts>', body)


def _post(base_url: str, payload: object) -> tuple[int, str, dict[str, str]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return (
                response.status,
                response.read().decode("utf-8"),
                dict(response.headers),
            )
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8"), dict(exc.headers)


class _RunningServer:
    """Сервер в потоке на свободном порту (stub или подменённая модель)."""

    def __init__(self, server) -> None:
        self.server = server
        self.thread = threading.Thread(
            target=server.serve_forever, name="pocket-decode-test", daemon=True
        )

    def __enter__(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()


def _stub_server(**kwargs) -> "_RunningServer":
    return _RunningServer(
        pocket_server.create_server(
            host="127.0.0.1", port=0, seed=1337, max_len=512, stub=True, **kwargs
        )
    )


def _lower(headers: dict[str, str]) -> dict[str, str]:
    return {name.lower(): value for name, value in headers.items()}


def test_decode_guard_none_stub_is_byte_identical() -> None:
    with _stub_server() as base_url:
        status, body, headers = _post(base_url, PLAIN_REQUEST)
        assert status == 200
        assert _normalize(body) == _normalize(BASELINE_PLAIN)
        # Длина фиксирована (id фиксированной длины, created — 10 цифр).
        assert _lower(headers)["content-length"] == "366"

        status, body, headers = _post(base_url, TOOLS_REQUEST)
        assert status == 200
        assert _normalize(body) == _normalize(BASELINE_TOOLS)
        assert _lower(headers)["content-length"] == "508"

        status, body, headers = _post(base_url, STREAM_REQUEST)
        assert status == 200
        assert _normalize(body) == _normalize(BASELINE_STREAM)
        assert _lower(headers)["content-length"] == "746"

        for payload in (PLAIN_REQUEST, TOOLS_REQUEST):
            _, _, headers = _post(base_url, payload)
            lowered = _lower(headers)
            assert "x-axiom-decode-guard" not in lowered
            assert "x-axiom-finish-reason" not in lowered
            assert lowered["x-axiom-seed"] == "1337"
            assert lowered["x_axiom_seed"] == "1337"


def test_guard_with_stub_is_400() -> None:
    with _stub_server(decode_guard="r9") as base_url:
        status, body, _ = _post(base_url, PLAIN_REQUEST)
        assert status == 400
        payload = json.loads(body)
        assert payload["error"]["code"] == "invalid_request"
        assert "guard требует реальной модели" in payload["error"]["message"]

        # SSE-запрос — тот же обычный JSON-отказ, а не половина ленты.
        status, body, _ = _post(base_url, STREAM_REQUEST)
        assert status == 400
        assert json.loads(body)["error"]["code"] == "invalid_request"


def test_unknown_guard_is_400() -> None:
    with _stub_server(decode_guard="r5") as base_url:
        status, body, _ = _post(base_url, PLAIN_REQUEST)
        assert status == 400
        assert json.loads(body)["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------
# Guard-путь генерации: подменённый generate_fast (без JAX)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    """encode — фиксированный prompt; decode — байты однобайтовых токенов."""

    def __init__(self, eos_id: int = EOS_ID) -> None:
        self.eos_id = eos_id
        self.vocab_size = 400

    def encode(self, text: str) -> list[int]:
        return [7]

    def decode(self, ids: list[int]) -> str:
        return bytes(int(token) - TOKEN_OFFSET for token in ids).decode(
            "utf-8", errors="replace"
        )


class _FakeCfg:
    vocab_size = 400


def _fake_generate(script: list[int], calls: list[dict]):
    """Декодер-имитация: идёт по script, уважая ban_fn и eos, как generate_fast."""

    def generate_fast(
        params,
        cfg,
        token_ids,
        max_new_tokens,
        temperature,
        seed,
        *,
        top_p=1.0,
        max_len=8192,
        ban_fn=None,
        eos_token_id=EOS_ID,
    ):
        calls.append(
            {
                "token_ids": list(token_ids),
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "seed": int(seed),
                "ban_fn": ban_fn,
                "eos_token_id": int(eos_token_id),
                "max_len": int(max_len),
            }
        )
        prefix = [int(token) for token in token_ids]
        out: list[int] = []
        for _ in range(int(max_new_tokens)):
            banned = set(ban_fn(prefix)) if ban_fn is not None else set()
            nxt = None
            for candidate in script[len(out):]:
                if candidate not in banned:
                    nxt = candidate
                    break
            if nxt is None or nxt == eos_token_id:
                break
            out.append(nxt)
            prefix.append(nxt)
        return out

    return generate_fast


def _fake_model(guard: str, script: list[int], **kwargs) -> "pocket_server.PocketModel":
    model = pocket_server.PocketModel(
        seed=1,
        max_len=4096,
        stub=False,
        decode_guard=guard,
        schema_path=SCHEMA_PATH,
        **kwargs,
    )
    model._loaded = True
    model._tokenizer = _FakeTokenizer()
    model._cfg = _FakeCfg()
    model._params = object()
    model._eos_id = EOS_ID
    model._token_index = _tiny_index()
    model._schema_doc = SCHEMA
    model.calls = []
    model._generate_fast = _fake_generate(script, model.calls)
    return model


def test_guard_generate_plumbing_and_finish_reason() -> None:
    model = _fake_model("r9", _ids(VALID_R9), role_max_tokens=256)
    result = model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0.9,  # при guard обязана стать 0 (AD-11)
        top_p=1.0,
        max_tokens=4096,
        seed=7,
    )
    assert result.text == VALID_R9_TEXT
    assert result.finish_reason == "grammar_accept"
    assert result.truncated is False
    call = model.calls[0]
    assert call["temperature"] == 0.0
    assert call["max_new_tokens"] == 256  # потолок роли победил max_tokens
    assert call["eos_token_id"] == EOS_ID
    assert callable(call["ban_fn"])
    assert call["seed"] == 7


def test_guard_role_max_tokens_truncates_with_max_tokens_reason() -> None:
    model = _fake_model("r9", _ids(VALID_R9), role_max_tokens=8)
    result = model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0.0,
        top_p=1.0,
        max_tokens=100,
        seed=0,
    )
    assert model.calls[0]["max_new_tokens"] == 8
    assert result.truncated is True
    assert result.finish_reason == "max_tokens"


def test_guard_call_log_line_in_stderr(capsys) -> None:
    model = _fake_model("r9", _ids(VALID_R9), role_max_tokens=256)
    model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0.0,
        top_p=1.0,
        max_tokens=256,
        seed=0,
    )
    err = capsys.readouterr().err
    assert "role=r9" in err
    assert "guard=r9" in err
    assert "finish_reason=grammar_accept" in err
    assert "completion_tokens=" in err


def test_no_guard_no_call_log(capsys) -> None:
    model = _fake_model("none", _ids(VALID_R9), role_max_tokens=256)
    model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0.0,
        top_p=1.0,
        max_tokens=256,
        seed=0,
    )
    assert "pocket_server: role=" not in capsys.readouterr().err


def test_guard_observability_fields_and_headers() -> None:
    model = _fake_model("r9", _ids(VALID_R9), role_max_tokens=256)
    app = pocket_server.PocketApp(model, default_seed=1337)
    server = pocket_server.PocketHTTPServer(("127.0.0.1", 0), app)
    with _RunningServer(server) as base_url:
        status, body, headers = _post(base_url, PLAIN_REQUEST)
        assert status == 200
        payload = json.loads(body)
        assert payload["x_axiom_decode_guard"] == "r9"
        assert payload["x_axiom_finish_reason"] == "grammar_accept"
        assert payload["x_axiom_seed"] == 1337
        assert payload["choices"][0]["message"]["content"] == VALID_R9_TEXT
        # Разбор ответа роли механическим оракулом: это валидный R9-объект.
        assert _accepts("r9", payload["choices"][0]["message"]["content"].encode())
        lowered = _lower(headers)
        assert lowered["x-axiom-decode-guard"] == "r9"
        assert lowered["x-axiom-finish-reason"] == "grammar_accept"


def test_r2_tools_envelope_end_to_end_tool_call() -> None:
    envelope = (
        b'<tool_call>{"name":"get_status","arguments":{"step":1}}</tool_call>'
    )
    model = _fake_model("r2", _ids(envelope), role_max_tokens=256)
    result = model.generate(
        [{"role": "user", "content": "статус шага 1"}],
        TOOLS,
        temperature=0.0,
        top_p=1.0,
        max_tokens=256,
        seed=0,
    )
    assert result.finish_reason == "grammar_accept"
    message, finish_reason = pocket_server.compose_message(
        result.text, had_tools=True
    )
    assert finish_reason == "tool_calls"
    assert message["tool_calls"][0]["function"]["name"] == "get_status"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "step": 1
    }


def test_r2_tools_envelope_rejected_without_grammar_switch() -> None:
    # Без tools[] конверт не является выходом r2: маска не даёт его начать.
    grammar = _grammar("r2", has_tools=False)
    index = _tiny_index()
    allowed = grammar.allowed_ids(index)
    assert TOKEN_OFFSET + ord("<") not in allowed
    assert TOKEN_OFFSET + ord("n") in allowed  # null — валидный отказ


# ---------------------------------------------------------------------------
# CLI-флаги: границы и fail-closed отказы
# ---------------------------------------------------------------------------


def test_cli_defaults_keep_old_path_off() -> None:
    args = pocket_server.build_parser().parse_args([])
    assert args.decode_guard == "none"
    assert args.no_repeat_ngram == 0
    assert args.role_max_tokens == 512
    assert args.schema == "docs/specs/role-sft-v1.schema.json"


def test_cli_rejects_ngram_out_of_range() -> None:
    assert pocket_server.main(["--no-repeat-ngram", "1"]) == 2
    assert pocket_server.main(["--no-repeat-ngram", "9"]) == 2


def test_cli_rejects_nonpositive_role_max_tokens() -> None:
    assert pocket_server.main(["--role-max-tokens", "0"]) == 2


def test_cli_rejects_unknown_guard() -> None:
    with pytest.raises(SystemExit) as excinfo:
        pocket_server.build_parser().parse_args(["--decode-guard", "r5"])
    assert excinfo.value.code == 2


def test_r9_trailing_comma_after_last_property_is_rejected() -> None:
    """Регресс дедлока R9 (28.11): запятая после последнего свойства.

    Реальный дефект: модель закрыла ``conflicts_with_prior_decisions``, послала
    ``,`` — грамматика приняла её и вошла в состояние «ключ невозможен»
    (все свойства заняты, ``additionalProperties: false``), весь словарь под
    запретом → 500 ``grammar_deadlock``. Теперь запятая отвергается сразу,
    закрывающая скобка остаётся допустимой.
    """
    body = (
        b'{"status":"complete","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[]'
    )
    grammar = _grammar("r9")
    assert grammar.feed(body)
    assert not grammar.feed(b",")
    assert grammar.feed(b"}")
    assert grammar.accepting
