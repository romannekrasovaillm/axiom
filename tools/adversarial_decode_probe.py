#!/usr/bin/env python3
"""Адверсариальный CPU-зонд декод-гарда ``env/pocket_server.py`` (без GPU/JAX).

Назначение — воспроизвести минимальные контрпримеры к компактному JSON-декоду
и приоритету масок (A1) до приёмки.  Зонд ничего не переписывает: он вызывает
``RoleJsonGrammar``, ``_TokenIndex`` и ``_RoleGuardDecoder`` напрямую и печатает
ожидаемое/фактическое.

Классы проверок:

* ложный бан: грамматика разрешает токен, no-repeat его отсекает;
* дедлок: в состоянии нет ни одного разрешённого токена (с no-repeat и без);
* обрыв/контракт: ``finish_reason``, escape-ключи, ``parse_tool_call``;
* компактность: незначащий whitespace вне строк разрешён;
* контракт: грамматика принимает то, что механический оракул отвергает.

Запуск::

    python3 tools/adversarial_decode_probe.py
    python3 tools/adversarial_decode_probe.py --json
    python3 tools/adversarial_decode_probe.py --tokenizer PATH/tokenizer.json

Код возврата: 0 — все ожидаемые дефекты воспроизведены; 1 — хотя бы один
ожидаемый дефект не воспроизвёлся (вероятно, исправлен — обновите отчёт);
2 — ошибка входа/окружения.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env import pocket_server as ps  # noqa: E402

EOS_ID = 0
TOKEN_OFFSET = 16
SCHEMA_PATH = REPO_ROOT / "docs" / "specs" / "role-sft-v1.schema.json"


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def ids(data: bytes) -> list[int]:
    """Однобайтовые токены: id = TOKEN_OFFSET + byte."""
    return [TOKEN_OFFSET + byte for byte in data]


def tiny_index(
    extra: dict[int, bytes] | None = None,
    vocab_size: int = 400,
    exclude: tuple[int, ...] = (EOS_ID,),
) -> "ps._TokenIndex":
    table = {TOKEN_OFFSET + byte: bytes((byte,)) for byte in range(256)}
    if extra:
        table.update(extra)
    return ps._TokenIndex(
        table, vocab_size, EOS_ID, exclude_ids=frozenset(exclude)
    )


def grammar(role: str, schema: dict, *, has_tools: bool = False):
    return ps.RoleJsonGrammar(role, schema, has_tools=has_tools)


def _result(
    check_id: str,
    title: str,
    expected: str,
    actual: str,
    reproduced: bool,
    *,
    expect_defect: bool = True,
    severity: str = "high",
    evidence: str = "",
    detail: str = "",
) -> dict:
    return {
        "id": check_id,
        "title": title,
        "expected": expected,
        "actual": actual,
        "reproduced": bool(reproduced),
        "expect_defect": bool(expect_defect),
        "severity": severity,
        "evidence": evidence,
        "detail": detail,
    }


def probe_accept_eos_ban(schema: dict) -> dict:
    """F1: на принимающем состоянии no-repeat банит eos → 500 grammar_deadlock."""
    table = tiny_index(extra={310: b"null"})
    decoder = ps._RoleGuardDecoder(grammar("r2", schema), table, 2)
    prompt = [1, 2, 310, EOS_ID, 1, 2]
    out = [310]  # ровно ``null`` — принимающее состояние R2
    try:
        banned = decoder._banned(prompt + out, len(prompt))
        reproduced = EOS_ID in banned
        actual = f"banned содержит eos={EOS_ID}: {EOS_ID in banned}"
    except ps.PocketError as error:
        reproduced = error.code == "grammar_deadlock"
        actual = f"PocketError({error.status}, {error.code})"
    return _result(
        "ADV-DECODE-F1",
        "no-repeat банит eos на принимающем состоянии",
        "eos разрешён (грамматика: allowed_ids == {eos})",
        actual,
        reproduced,
        evidence="env/pocket_server.py:714-719, 1269-1280",
        detail=f"prompt={prompt}, out={out}, n=2",
    )


def probe_single_allowed_token_ban(schema: dict) -> dict:
    """F2: грамматика разрешает ровно один токен, no-repeat банит его."""
    table = ps._TokenIndex(
        {10: b"null", 11: b"1", 12: b"t", 13: b'"'},
        20,
        EOS_ID,
        exclude_ids=frozenset({EOS_ID}),
    )
    decoder = ps._RoleGuardDecoder(grammar("r2", schema), table, 2)
    prompt = [5, 10, 5]  # (5, 10) уже было; хвост — 5
    try:
        banned = decoder._banned(prompt, len(prompt))
        reproduced = 10 in banned
        actual = f"allowed={sorted(decoder.grammar.allowed_ids(table))}, 10 banned={10 in banned}"
    except ps.PocketError as error:
        reproduced = error.code == "grammar_deadlock"
        actual = f"PocketError({error.status}, {error.code})"
    return _result(
        "ADV-DECODE-F2",
        "no-repeat банит единственный разрешённый токен",
        "10 (null) не забанен: это единственное продолжение грамматики",
        actual,
        reproduced,
        evidence="env/pocket_server.py:714-719, 1269-1280",
        detail="таблица {10: b'null', 11: b'1', 12: b't', 13: b'\"'}, prompt=[5,10,5], n=2",
    )


def probe_system_key_deadlock(schema: dict) -> dict:
    """F3: ключ контракта из системного промпта банится no-repeat (n=4)."""
    table = tiny_index()
    prompt = ids(b"conflicts_with_prior_decisions<|assistant|>")
    out = ids(
        b'{"status":"complete","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior'
    )
    decoder = ps._RoleGuardDecoder(grammar("r9", schema), table, 4)
    try:
        banned = decoder._banned(prompt + out, len(prompt))
        allowed = decoder.grammar.allowed_ids(table)
        blocked = allowed & banned
        reproduced = bool(allowed) and allowed.issubset(banned)
        actual = (
            f"allowed={sorted(allowed)}, banned_intersection={sorted(blocked)}"
        )
    except ps.PocketError as error:
        allowed = decoder.grammar.allowed_ids(table)
        reproduced = error.code == "grammar_deadlock"
        actual = (
            f"PocketError({error.status}, {error.code}); "
            f"state={decoder.grammar.state_key[1][0]}; allowed={sorted(allowed)}"
        )
    return _result(
        "ADV-DECODE-F3",
        "стандартный ключ R9 conflicts_with_prior_decisions недостижим",
        "символ '_' разрешён: ключ есть в схеме и обязателен",
        actual,
        reproduced,
        severity="critical",
        evidence="env/pocket_server.py:1046-1081, 1194-1210, 1269-1280",
        detail="однобайтовые токены; prompt содержит тот же ключ; n=4",
    )


def probe_duplicate_key_deadlock(schema: dict) -> dict:
    """F4: после запятой начат дубликат ключа — allowed пуст без no-repeat."""
    table = tiny_index()
    cases = {
        "r9": b'{"status":"partial","status',
        "r4": b'[{"line":0,"line',
        "r2": b'{"name":"","name',
    }
    actual_parts = []
    reproduced = True
    for role, out in cases.items():
        check = grammar(role, schema)
        fed = check.feed(out)
        allowed = check.allowed_ids(table) if fed else frozenset()
        decoder = ps._RoleGuardDecoder(grammar(role, schema), table, 0)
        try:
            banned = decoder._banned(ids(out), 0)
            error_text = f"no error, banned={len(banned)}"
            case_reproduced = False
        except ps.PocketError as error:
            error_text = f"{error.status}/{error.code}"
            case_reproduced = error.code == "grammar_deadlock"
        actual_parts.append(
            f"{role}: fed={fed}, allowed={len(allowed)}, {error_text}"
        )
        reproduced = reproduced and case_reproduced
    return _result(
        "ADV-DECODE-F4",
        "дедлок на префиксе дубликата ключа (без no-repeat)",
        "грамматика не входит в состояние с пустым allowed",
        "; ".join(actual_parts),
        reproduced,
        severity="critical",
        evidence="env/pocket_server.py:1046-1081",
        detail="state_key=('key_string', node, buf) и allowed_ids()==∅",
    )


def probe_escaped_key_false_reject(schema: dict) -> dict:
    """F5: валидный JSON с \\u-escape в ключе/enum отвергнут грамматикой."""
    checks = []
    reproduced = True
    for role, payload in (
        (
            "r9",
            b'{"status":"\\u0063omplete","assumptions":[],'
            b'"open_questions":[],"conflicts_with_prior_decisions":[]}',
        ),
        (
            "r9",
            b'{"\\u0073tatus":"complete","assumptions":[],'
            b'"open_questions":[],"conflicts_with_prior_decisions":[]}',
        ),
        ("r2", b'{"name":"\\u0444","arguments":{"\\u0436":1}}'),
    ):
        check = grammar(role, schema)
        accepted = check.feed(payload) and check.accepting
        try:
            parsed = json.loads(payload)
            json_ok = True
        except json.JSONDecodeError:
            parsed = None
            json_ok = False
        checks.append(
            f"{role}: grammar_accept={accepted}, json_ok={json_ok}, "
            f"parsed={parsed!r}"
        )
        reproduced = reproduced and (not accepted) and json_ok
    return _result(
        "ADV-DECODE-F5",
        "валидный JSON с \\u-escape в ключе/enum отвергнут",
        "грамматика принимает: json.loads и оракул схемы принимают",
        " | ".join(checks),
        reproduced,
        severity="medium",
        evidence="env/pocket_server.py:842-847, 898-907",
        detail="escape в свободной строке-значении при этом принимается",
    )


def probe_invalid_utf8_key_trap(schema: dict) -> dict:
    """F13: невалидный UTF-8 байт в ключе делает ключ незакрываемым."""
    table = tiny_index()
    prefix = b'{"name":"x","arguments":{"'
    out = prefix + b"\xff"
    check = grammar("r2", schema)
    fed = check.feed(out)
    allowed = check.allowed_ids(table)
    quote = TOKEN_OFFSET + ord('"')
    quote_allowed = quote in allowed
    can_close = check._feed(check._state, b'"') is not None
    # Продолжение не спасает: любой суффикс после 0xFF остаётся невалидным UTF-8.
    for suffix in (b"\x80", b"a", b"\xc3\xa9"):
        probe = grammar("r2", schema)
        probe.feed(out + suffix)
        can_close = can_close or probe._feed(probe._state, b'"') is not None
    reproduced = fed and not quote_allowed and not can_close and bool(allowed)
    return _result(
        "ADV-DECODE-F13",
        "невалидный UTF-8 в ключе: ключ нельзя закрыть, accepting недостижим",
        "байт 0xFF отвергается сразу (или состояние имеет валидное закрытие)",
        f"fed={fed}; state={check.state_key[1][0]}; allowed={len(allowed)}; "
        f"quote_allowed={quote_allowed}; can_close={can_close}",
        reproduced,
        severity="medium",
        evidence="env/pocket_server.py:842-853,1046-1050",
        detail="буфер ключа проверяется на UTF-8 только на закрывающей кавычке; "
        "0xFF принимается, но закрыть ключ нельзя",
    )


def probe_whitespace_compact(schema: dict) -> dict:
    """F6: незначащий whitespace вне строк разрешён; компактного режима нет."""
    text = (
        b'{ \n\t"status" : "complete" , "assumptions" : [ ] , '
        b'"open_questions" : [ ] , "conflicts_with_prior_decisions" : [ ] }'
    )
    check = grammar("r9", schema)
    accepted = check.feed(text) and check.accepting
    table = tiny_index()
    root = grammar("r9", schema)
    root_allowed = root.allowed_ids(table)
    space_allowed = (TOKEN_OFFSET + ord(" ")) in root_allowed
    merged_table = tiny_index(extra={310: b' {"status"'})
    merged = grammar("r9", schema)
    merged_allowed = merged.allowed_ids(merged_table)
    merged_allowed_flag = 310 in merged_allowed
    # Контроль: пробел внутри строки значим и должен остаться разрешённым.
    string_value = (
        b'{"status":"complete","assumptions":["a b"],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[]}'
    )
    string_check = grammar("r9", schema)
    string_ok = string_check.feed(string_value) and string_check.accepting
    reproduced = accepted and space_allowed
    return _result(
        "ADV-DECODE-F6",
        "компактность: whitespace вне строк разрешён и генерируется",
        "в компактном режиме пробел/таб/перевод строки вне строки запрещены",
        f"whitespace JSON accepted={accepted}; space token allowed={space_allowed}; "
        f"merged token b' {{\"status\"' allowed={merged_allowed_flag}; "
        f"space inside string accepted={string_ok}",
        reproduced,
        severity="high",
        evidence="env/pocket_server.py:809-870; docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md:50",
        detail="простой бан whitespace-id не ловит merged-токен; бан всех пробелов ломает строки",
    )


def probe_finish_reason_cap(schema: dict) -> dict:
    """F7: объект закрыт ровно на role_max_tokens → max_tokens вместо accept."""
    answer = (
        b'{"status":"complete","assumptions":[],"open_questions":[],'
        b'"conflicts_with_prior_decisions":[]}'
    )

    class _Tokenizer:
        eos_id = EOS_ID
        vocab_size = 400

        def encode(self, text: str) -> list[int]:
            return [7]

        def decode(self, token_ids: list[int]) -> str:
            return bytes(int(token) - TOKEN_OFFSET for token in token_ids).decode(
                "utf-8", errors="replace"
            )

    class _Cfg:
        vocab_size = 400

    def _fake_generate(script: list[int]):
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
            prefix = list(token_ids)
            out: list[int] = []
            for _ in range(int(max_new_tokens)):
                banned = set(ban_fn(prefix)) if ban_fn is not None else set()
                candidate = None
                for token in script[len(out):]:
                    if token not in banned:
                        candidate = token
                        break
                if candidate is None or candidate == eos_token_id:
                    break
                out.append(candidate)
                prefix.append(candidate)
            return out

        return generate_fast

    script = ids(answer)
    model = ps.PocketModel(
        seed=1,
        max_len=4096,
        stub=False,
        decode_guard="r9",
        schema_path=SCHEMA_PATH,
        role_max_tokens=len(script),
    )
    model._loaded = True
    model._tokenizer = _Tokenizer()
    model._cfg = _Cfg()
    model._params = object()
    model._eos_id = EOS_ID
    model._token_index = tiny_index()
    model._schema_doc = schema
    model._generate_fast = _fake_generate(script)
    generation = model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0,
        top_p=1.0,
        max_tokens=len(script),
        seed=1,
    )
    reproduced = (
        generation.finish_reason == ps.FINISH_MAX_TOKENS
        and generation.truncated
        and json.loads(generation.text)
        == {
            "status": "complete",
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        }
    )
    return _result(
        "ADV-DECODE-F7",
        "закрытый объект на потолке помечен max_tokens/truncated",
        "finish_reason=grammar_accept, truncated=False",
        f"finish_reason={generation.finish_reason}, "
        f"truncated={generation.truncated}, tokens={generation.completion_tokens}",
        reproduced,
        severity="low",
        evidence="env/pocket_server.py:1636-1642",
        detail="len(out_ids) >= new_tokens не различает «закрыт» и «обрезан»",
    )


def probe_long_string_truncation(schema: dict) -> dict:
    """F11: длинная строка не влезает в role_max_tokens — объект обрывается."""
    answer = (
        b'{"status":"complete","assumptions":["'
        + ("ж" * 600).encode("utf-8")
        + b'"],"open_questions":[],"conflicts_with_prior_decisions":[]}'
    )

    class _Tokenizer:
        eos_id = EOS_ID
        vocab_size = 400

        def encode(self, text: str) -> list[int]:
            return [7]

        def decode(self, token_ids: list[int]) -> str:
            return bytes(int(token) - TOKEN_OFFSET for token in token_ids).decode(
                "utf-8", errors="replace"
            )

    class _Cfg:
        vocab_size = 400

    def _fake_generate(script: list[int]):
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
            prefix = list(token_ids)
            out: list[int] = []
            for _ in range(int(max_new_tokens)):
                banned = set(ban_fn(prefix)) if ban_fn is not None else set()
                candidate = None
                for token in script[len(out):]:
                    if token not in banned:
                        candidate = token
                        break
                if candidate is None or candidate == eos_token_id:
                    break
                out.append(candidate)
                prefix.append(candidate)
            return out

        return generate_fast

    script = ids(answer)
    limit = 64
    model = ps.PocketModel(
        seed=1,
        max_len=4096,
        stub=False,
        decode_guard="r9",
        schema_path=SCHEMA_PATH,
        role_max_tokens=limit,
    )
    model._loaded = True
    model._tokenizer = _Tokenizer()
    model._cfg = _Cfg()
    model._params = object()
    model._eos_id = EOS_ID
    model._token_index = tiny_index()
    model._schema_doc = schema
    model._generate_fast = _fake_generate(script)
    generation = model.generate(
        [{"role": "user", "content": "x"}],
        [],
        temperature=0,
        top_p=1.0,
        max_tokens=limit,
        seed=1,
    )
    try:
        json.loads(generation.text)
        parsed = True
    except json.JSONDecodeError:
        parsed = False
    reproduced = (
        generation.finish_reason == ps.FINISH_MAX_TOKENS
        and generation.truncated
        and not parsed
    )
    return _result(
        "ADV-DECODE-F11",
        "длинная строка обрывает объект до принимающего состояния",
        "объект закрыт или стоп с finish_reason=guard_deadlock (не битый JSON)",
        f"finish_reason={generation.finish_reason}, "
        f"truncated={generation.truncated}, json_parsed={parsed}, "
        f"tokens={generation.completion_tokens}/{len(script)}",
        reproduced,
        severity="medium",
        evidence="env/pocket_server.py:1583-1588, 1636-1642",
        detail="role_max_tokens=64; строка 600 символов; обрыв по бюджету",
    )


def probe_schema_constraints(schema: dict) -> dict:
    """F8: грамматика принимает ответ, который механический оракул отвергает."""
    checks = []
    reproduced = False
    for label, role, payload in (
        ("r2/name=''", "r2", b'{"name":"","arguments":{}}'),
        (
            "r4/line=0",
            "r4",
            b'[{"finding_id":"F-0123456789ab","file":"a.py","line":0,'
            b'"quote":"abcdefghijklmnopqrstuvwxyz","ru_comment":"ok",'
            b'"severity":"info"}]',
        ),
        (
            "r4/quote=1",
            "r4",
            b'[{"finding_id":"F-0123456789ab","file":"a.py","line":1,'
            b'"quote":"x","ru_comment":"ok","severity":"info"}]',
        ),
        (
            "r4/finding_id=bad",
            "r4",
            b'[{"finding_id":"x","file":"a.py","line":1,'
            b'"quote":"abcdefghijklmnopqrstuvwxyz","ru_comment":"ok",'
            b'"severity":"info"}]',
        ),
    ):
        check = grammar(role, schema)
        accepted = check.feed(payload) and check.accepting
        checks.append(f"{label}: grammar_accept={accepted}")
        if accepted:
            reproduced = True
    return _result(
        "ADV-DECODE-F8",
        "guard принимает ответ, нарушающий minLength/pattern/minimum схемы",
        "finish_reason=grammar_accept не должен означать schema_valid",
        "; ".join(checks),
        reproduced,
        severity="medium",
        evidence="docs/specs/role-sft-v1.schema.json:94-98,111; "
        "tools/eval_roles.py:621-652",
        detail="оракул приёмки эти значения отвергает; в HTTP-пути оракул не вызывается",
    )


def probe_tool_call_parser(schema: dict) -> dict:
    """F9: ``</tool_call>`` внутри строки рвёт regex и теряет валидный вызов."""
    text = (
        '<tool_call>{"name":"write_file","arguments":'
        '{"path":"a.md","content":"x</tool_call>y"}}</tool_call>'
    )
    call = ps.parse_tool_call(text)
    check = ps.RoleJsonGrammar("r2", schema, has_tools=True)
    grammar_accept = check.feed(text.encode("utf-8")) and check.accepting
    reproduced = call is None and grammar_accept
    return _result(
        "ADV-DECODE-F9",
        "</tool_call> внутри строки ломает parse_tool_call",
        "tool_calls[0] с content='x</tool_call>y'",
        f"parse_tool_call={call!r}; grammar_accept={grammar_accept}",
        reproduced,
        severity="high",
        evidence="env/pocket_server.py:118-119, 247-281",
        detail="regex (.*?) обрезает payload на первом закрывающем теге",
    )


def probe_deadlock_http_status(schema: dict) -> dict:
    """F10: истинный дедлок отдаётся как 500, а не 200+guard_deadlock."""
    has_finish = hasattr(ps, "FINISH_GUARD_DEADLOCK")
    try:
        ps._RoleGuardDecoder(
            ps.RoleJsonGrammar("r2", schema, has_tools=False),
            ps._TokenIndex({}, 1, 1),
            0,
        )._banned([1, 2, 3], 3)
        status = None
    except ps.PocketError as error:
        status = error.status
    except Exception:
        status = "other"
    reproduced = (not has_finish) and status == 500
    return _result(
        "ADV-DECODE-F10",
        "дедлок возвращает HTTP 500 вместо finish_reason=guard_deadlock",
        "HTTP 200 + x_axiom_finish_reason=guard_deadlock (требование архитектора)",
        f"FINISH_GUARD_DEADLOCK={has_finish}; PocketError.status={status}",
        reproduced,
        severity="high",
        evidence="env/pocket_server.py:114-116, 1276-1280, 1954-1958, 2024-2025",
        detail="в коде нет константы guard_deadlock; _banned бросает PocketError(500)",
    )


def probe_real_tokenizer(path: str, schema: dict) -> dict:
    """Опционально: тот же дедлок на реальном tokenizers-json/v1 словаре."""
    tokenizer_path = Path(path).expanduser()
    if not tokenizer_path.is_file():
        return _result(
            "ADV-DECODE-R1",
            "реальный TokenizerV2: ключ R9 недостижим",
            "файл токенизатора существует",
            f"нет файла {tokenizer_path}",
            False,
            expect_defect=False,
            severity="info",
            detail="пропущено: артефакт не смонтирован",
        )
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import build_sft_mix  # stdlib-only, без JAX

    tokenizer = build_sft_mix.TokenizerV2(tokenizer_path)
    adapter = ps._TokenizerAdapter(tokenizer, "")
    index = ps._TokenIndex(
        adapter.token_bytes(),
        adapter.vocab_size,
        adapter.eos_id,
        exclude_ids=frozenset(adapter._added_tokens) | {adapter.eos_id},
    )
    prompt = adapter.encode(
        "SYSTEM: поля status, assumptions, open_questions, "
        "conflicts_with_prior_decisions.<|assistant|>"
    )
    out = adapter.encode(
        '{"status":"complete","assumptions":[],"open_questions":[],'
        '"conflicts_with_prior'
    )
    decoder = ps._RoleGuardDecoder(grammar("r9", schema), index, 4)
    try:
        banned = decoder._banned(prompt + out, len(prompt))
        allowed = decoder.grammar.allowed_ids(index)
        reproduced = bool(allowed) and allowed.issubset(banned)
        actual = f"allowed={sorted(allowed)}, intersection={sorted(allowed & banned)}"
    except ps.PocketError as error:
        allowed = decoder.grammar.allowed_ids(index)
        reproduced = error.code == "grammar_deadlock"
        actual = (
            f"PocketError({error.status}, {error.code}); state="
            f"{decoder.grammar.state_key[1][0]}; allowed={sorted(allowed)}"
        )
    return _result(
        "ADV-DECODE-R1",
        "реальный TokenizerV2: ключ R9 недостижим",
        "символ '_' разрешён; ключ обязателен",
        actual,
        reproduced,
        severity="critical",
        evidence="env/pocket_server.py:1046-1081, 1269-1280",
        detail=f"tokenizer={tokenizer_path.name}; vocab={adapter.vocab_size}; n=4",
    )


def probe_construct_matrix(schema: dict) -> dict:
    """Контроль класса 3: перечисленные конструкции доходят до accepting."""
    cases = {
        "r9/empty-arrays": (
            "r9",
            b'{"status":"blocked","assumptions":[],"open_questions":[],'
            b'"conflicts_with_prior_decisions":[]}',
        ),
        "r9/unicode-value": (
            "r9",
            b'{"status":"partial","assumptions":["\\u0436"],'
            b'"open_questions":[],"conflicts_with_prior_decisions":[]}',
        ),
        "r9/long-string": (
            "r9",
            b'{"status":"complete","assumptions":["' + b"x" * 300 + b'"],'
            b'"open_questions":[],"conflicts_with_prior_decisions":[]}',
        ),
        "r4/empty-array": ("r4", b"[]"),
        "r4/numbers": (
            "r4",
            b'[{"finding_id":"F-0123456789ab","file":"a.py","line":-0,'
            b'"quote":"abcdefghijklmnopqrstuvwxyz","ru_comment":"ok",'
            b'"severity":"warn"}]',
        ),
        "r2/null": ("r2", b"null"),
        "r2/empty-object": ("r2", b'{"name":"x","arguments":{}}'),
        "r2/dash-key": (
            "r2",
            b'{"name":"x","arguments":{"a-b":{"c":null,"d":[1,2.5,-3e4,'
            b'true,false,"s"]}}}',
        ),
        "r2/unicode-value": (
            "r2",
            b'{"name":"x","arguments":{"a":"\\u0436"}}',
        ),
    }
    accepted = {}
    for label, (role, payload) in cases.items():
        check = grammar(role, schema)
        accepted[label] = bool(check.feed(payload) and check.accepting)
    failed = [label for label, ok in accepted.items() if not ok]
    return _result(
        "ADV-DECODE-C1",
        "конструкции класса 3: пустые объекты/массивы, null, числа, "
        "unicode в значениях, длинные строки, ключи с дефисом",
        "все конструкции доходят до принимающего состояния",
        "accepted=" + ", ".join(
            f"{label}:{ok}" for label, ok in accepted.items()
        ),
        bool(failed),
        expect_defect=False,
        severity="info",
        evidence="env/pocket_server.py:802-1143",
        detail="класс 3 как обрыв грамматики не подтверждён; "
        "обрыв по бюджету — F11",
    )


def probe_nested_refs(schema: dict) -> dict:
    """Контроль класса 3: вложенные/ромбовидные $ref компилируются и принимаются."""
    ref_schema = {
        "$defs": {
            "r9_contract": {
                "type": "object",
                "required": ["a", "b"],
                "additionalProperties": False,
                "properties": {
                    "a": {"$ref": "#/$defs/inner"},
                    "b": {"$ref": "#/$defs/leaf"},
                },
            },
            "inner": {
                "type": "array",
                "items": {"$ref": "#/$defs/leaf"},
            },
            "leaf": {
                "type": "object",
                "required": ["x"],
                "additionalProperties": False,
                "properties": {"x": {"type": "string"}},
            },
        }
    }
    payload = b'{"a":[{"x":"1"},{"x":"2"}],"b":{"x":"3"}}'
    check = grammar("r9", ref_schema)
    accepted = bool(check.feed(payload) and check.accepting)
    recursive_schema = {
        "$defs": {"r9_contract": {"$ref": "#/$defs/r9_contract"}}
    }
    try:
        grammar("r9", recursive_schema)
        recursive_rejected = False
    except ps._UnsupportedSchema:
        recursive_rejected = True
    reproduced = (not accepted) or (not recursive_rejected)
    return _result(
        "ADV-DECODE-C2",
        "вложенные $ref и повторное использование $defs",
        "грамматика принимает документ; рекурсивный $ref отвергается при сборке",
        f"accepted={accepted}; recursive_rejected={recursive_rejected}",
        reproduced,
        expect_defect=False,
        severity="info",
        evidence="env/pocket_server.py:509-617",
        detail="рекурсивный $ref по-прежнему честно отвергается при сборке",
    )


PROBES = (
    probe_accept_eos_ban,
    probe_single_allowed_token_ban,
    probe_system_key_deadlock,
    probe_duplicate_key_deadlock,
    probe_escaped_key_false_reject,
    probe_invalid_utf8_key_trap,
    probe_whitespace_compact,
    probe_finish_reason_cap,
    probe_long_string_truncation,
    probe_schema_constraints,
    probe_tool_call_parser,
    probe_deadlock_http_status,
    probe_construct_matrix,
    probe_nested_refs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="машинный вывод")
    parser.add_argument(
        "--tokenizer",
        default="",
        help="путь к tokenizers-json/v1 для опциональной проверки R1",
    )
    args = parser.parse_args(argv)
    try:
        schema = load_schema()
    except (OSError, json.JSONDecodeError) as error:
        print(f"schema: {error}", file=sys.stderr)
        return 2
    results = [probe(schema) for probe in PROBES]
    if args.tokenizer:
        results.append(probe_real_tokenizer(args.tokenizer, schema))

    if args.json:
        print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    else:
        for item in results:
            mark = "DEFECT" if item["reproduced"] else "OK/NOT-REPRODUCED"
            print(f"[{mark}] {item['id']} ({item['severity']}): {item['title']}")
            print(f"  expected: {item['expected']}")
            print(f"  actual:   {item['actual']}")
            if item["evidence"]:
                print(f"  evidence: {item['evidence']}")
            if item["detail"]:
                print(f"  detail:   {item['detail']}")
        defects = sum(1 for item in results if item["reproduced"])
        print(f"\nreproduced {defects}/{len(results)} checks")

    missing = [
        item
        for item in results
        if item["expect_defect"] and not item["reproduced"]
    ]
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
