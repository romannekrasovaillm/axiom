"""Контракт выхода роли: грамматика JSON по схеме + no-repeat (ADR-082 §2).

Тесты идут на CPU и без JAX: грамматика работает по байтам токенов
(``token_bytes``), поэтому словарь задаётся здесь же — все 256 однобайтовых
токенов, конверт ``<tool_call>``/``</tool_call>`` и ``eos`` без байтов.

Проверяется:

* R9: корень — объект, обязательные ключи до ``}``, ключи из схемы,
  enum ``status``, свободные строки (русский текст), запрет ``eos`` до
  закрытия и **только eos** на принимающем состоянии;
* R4: корень — массив объектов-находок, enum ``severity``, числа;
* R2: ``null`` или объект, свободные ключи ``arguments``, при ``tools[]`` —
  конверт ``<tool_call>…</tool_call>``;
* пользовательская схема через ``$defs`` (файл ``role-sft-v1.schema.json``);
* no-repeat: семантика ``_banned_next_tokens``;
* **регресс deadlock**: если ``banned | repeated`` покрывает весь словарь —
  no-repeat ослабляется (возврат грамматики без repeated), ``PocketError``
  500 ``grammar_deadlock`` — только когда всё запретила сама грамматика
  (реальный дефект R9: ``max_tokens=384`` → 500).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from env import pocket_server  # noqa: E402

#: Все однобайтовые токены + два много­байтовых конверта; eos без байтов.
TOOL_OPEN_ID = 256
TOOL_CLOSE_ID = 257
TEST_EOS_ID = 999
VOCAB_SIZE = 1000

_EXTRA_BYTES = {
    TOOL_OPEN_ID: pocket_server.TOOL_CALL_OPEN,
    TOOL_CLOSE_ID: pocket_server.TOOL_CALL_CLOSE,
}


def _token_bytes(token_id: int) -> bytes:
    token_id = int(token_id)
    if token_id in _EXTRA_BYTES:
        return _EXTRA_BYTES[token_id]
    if 0 <= token_id < 256:
        return bytes((token_id,))
    return b""  # eos и пустые id — без байтов (грамматику не двигают)


def make_grammar(
    role: str,
    *,
    tools: bool = False,
    schema=None,
    eos_id: int = TEST_EOS_ID,
    vocab_size: int = VOCAB_SIZE,
) -> pocket_server.RoleJsonGrammar:
    return pocket_server.RoleJsonGrammar(
        role=role,
        token_bytes=_token_bytes,
        vocab_size=vocab_size,
        eos_id=eos_id,
        tools=tools,
        schema=schema,
    )


def feed(
    grammar: pocket_server.RoleJsonGrammar,
    text: str,
    prefix: list[int] | None = None,
) -> list[int]:
    """Прогнать текст побайтово, требуя, чтобы каждый байт был разрешён."""
    acc: list[int] = list(prefix or [])
    for byte in text.encode("utf-8"):
        banned = grammar.banned(acc)
        assert byte not in banned, (
            f"грамматика {grammar.role!r} запретила допустимый байт "
            f"{bytes((byte,))!r} на позиции {len(acc)}"
        )
        acc.append(byte)
    return acc


R9_FULL = (
    '{"status":"complete","assumptions":["источник шаг 1"],'
    '"open_questions":[],"conflicts_with_prior_decisions":[]}'
)
R4_FULL = (
    '[{"finding_id":"F-0123456789ab","file":"env/x.py","line":12,'
    '"quote":"цитата длиной больше двадцати символов","ru_comment":"замечание",'
    '"severity":"warn"}]'
)


# ---------------------------------------------------------------------------
# R9: форма контракта
# ---------------------------------------------------------------------------


def test_r9_root_must_be_object() -> None:
    grammar = make_grammar("r9")
    banned = grammar.banned([])
    assert ord("{") not in banned
    for bad in (ord("["), ord('"'), ord("1"), ord("t"), ord("n")):
        assert bad in banned, f"R9 не начинается с {chr(bad)!r}"
    assert ord(" ") not in banned and ord("\n") not in banned


def test_r9_accepting_state_allows_only_eos() -> None:
    grammar = make_grammar("r9")
    prefix = feed(grammar, R9_FULL)
    banned = grammar.banned(prefix)
    assert banned == {token for token in range(VOCAB_SIZE) if token != TEST_EOS_ID}
    assert prefix  # непустой префикс


def test_r9_eos_banned_until_object_closed() -> None:
    grammar = make_grammar("r9")
    assert TEST_EOS_ID in grammar.banned([])
    prefix = feed(grammar, '{"status":"complete"')
    assert TEST_EOS_ID in grammar.banned(prefix)
    prefix = feed(grammar, R9_FULL)
    assert TEST_EOS_ID not in grammar.banned(prefix)


def test_r9_required_keys_block_close() -> None:
    grammar = make_grammar("r9")
    assert ord("}") in grammar.banned([ord("{")])
    # после status закрывать ещё нельзя: остальные required не пришли
    prefix = feed(grammar, '{"status":"complete"')
    assert ord("}") in grammar.banned(prefix)


def test_r9_unknown_key_is_banned() -> None:
    grammar = make_grammar("r9")
    prefix = feed(grammar, "{")
    assert ord('"') not in grammar.banned(prefix)
    prefix = feed(grammar, '{"')
    assert ord("s") not in grammar.banned(prefix)  # status
    assert ord("z") in grammar.banned(prefix)  # ключа zzz нет в схеме
    assert ord("}") in grammar.banned(prefix)


def test_r9_duplicate_key_is_banned() -> None:
    grammar = make_grammar("r9")
    prefix = feed(grammar, '{"status":"complete",')
    prefix = feed(grammar, '"', prefix)
    # ключ "status" уже виден: повторный ключ запрещён с первого байта
    banned = grammar.banned(prefix)
    assert ord("s") in banned
    assert ord("a") not in banned  # assumptions — свободен


def test_r9_enum_status() -> None:
    grammar = make_grammar("r9")
    prefix = feed(grammar, '{"status":"co')
    banned = grammar.banned(prefix)
    assert ord("m") not in banned  # complete
    assert ord("z") in banned
    # закрыть строку можно только на целом значении enum
    prefix = feed(grammar, '{"status":"complete')
    assert ord('"') not in grammar.banned(prefix)
    prefix = feed(grammar, '{"status":"compl')
    assert ord('"') in grammar.banned(prefix)


def test_r9_free_string_keeps_russian_text() -> None:
    grammar = make_grammar("r9")
    prefix = feed(grammar, '{"status":"complete","assumptions":["')
    banned = grammar.banned(prefix)
    for byte in "источник шага".encode("utf-8"):
        assert byte not in banned


def test_r9_string_escapes() -> None:
    grammar = make_grammar("r9")
    prefix = feed(
        grammar,
        '{"status":"complete","assumptions":["a\\"b"],'
        '"open_questions":[],"conflicts_with_prior_decisions":[]}',
    )
    # экранированная кавычка не закрыла строку, объект закрылся штатно
    assert TEST_EOS_ID not in grammar.banned(prefix)


def test_r9_newline_between_tokens_is_allowed() -> None:
    grammar = make_grammar("r9")
    feed(grammar, '{\n  "status" : "complete" ,\n')


# ---------------------------------------------------------------------------
# R4: массив находок
# ---------------------------------------------------------------------------


def test_r4_root_must_be_array() -> None:
    grammar = make_grammar("r4")
    banned = grammar.banned([])
    assert ord("[") not in banned
    assert ord("{") in banned
    assert ord('"') in banned


def test_r4_full_findings_object() -> None:
    grammar = make_grammar("r4")
    prefix = feed(grammar, R4_FULL)
    banned = grammar.banned(prefix)
    assert banned == {token for token in range(VOCAB_SIZE) if token != TEST_EOS_ID}


def test_r4_severity_enum_and_number() -> None:
    grammar = make_grammar("r4")
    prefix = feed(grammar, '[{"finding_id":"F-0123456789ab","file":"a","line":12,')
    prefix = feed(
        grammar, '"quote":"цитата","ru_comment":"к","severity":"wa', prefix
    )
    assert ord("r") not in grammar.banned(prefix)  # warn
    assert ord("q") in grammar.banned(prefix)


def test_r4_incomplete_number_blocks_close() -> None:
    grammar = make_grammar("r4")
    prefix = feed(grammar, '[{"finding_id":"F-x","file":"a","line":-')
    assert ord("}") in grammar.banned(prefix)  # '-' без цифр не число
    prefix = feed(grammar, '[{"finding_id":"F-x","file":"a","line":0')
    assert ord("1") in grammar.banned(prefix)  # ведущий ноль запрещён JSON


# ---------------------------------------------------------------------------
# R2: null | объект, свободные ключи arguments, конверт tool-call
# ---------------------------------------------------------------------------


def test_r2_null_or_object() -> None:
    grammar = make_grammar("r2")
    banned = grammar.banned([])
    assert ord("n") not in banned  # null
    assert ord("{") not in banned
    assert ord("[") in banned
    prefix = feed(grammar, "null")
    assert grammar.banned(prefix) == {
        token for token in range(VOCAB_SIZE) if token != TEST_EOS_ID
    }


def test_r2_arguments_accept_any_key() -> None:
    grammar = make_grammar("r2")
    prefix = feed(grammar, '{"name":"x","arguments":{"zzz"')
    assert ord(":") not in grammar.banned(prefix)


def test_r2_envelope_with_tools() -> None:
    grammar = make_grammar("r2", tools=True)
    banned = grammar.banned([])
    assert TOOL_OPEN_ID not in banned  # конверт открывается одним токеном
    assert ord("{") in banned  # без конверта объект запрещён
    assert ord("x") in banned


def test_r2_envelope_full_and_only_eos_after_close() -> None:
    grammar = make_grammar("r2", tools=True)
    prefix = [TOOL_OPEN_ID]
    assert TOOL_CLOSE_ID in grammar.banned(prefix)
    payload = '{"name":"get_status","arguments":{"step":1}}'
    for byte in payload.encode("utf-8"):
        assert byte not in grammar.banned(prefix)
        prefix.append(byte)
    assert TOOL_CLOSE_ID not in grammar.banned(prefix)
    assert TEST_EOS_ID in grammar.banned(prefix)  # закрываем конверт, не eos
    prefix.append(TOOL_CLOSE_ID)
    banned = grammar.banned(prefix)
    assert banned == {token for token in range(VOCAB_SIZE) if token != TEST_EOS_ID}


# ---------------------------------------------------------------------------
# Пользовательская схема
# ---------------------------------------------------------------------------


def test_custom_schema_from_defs() -> None:
    schema = {
        "$defs": {
            "r9": {
                "type": "object",
                "required": ["status"],
                "additionalProperties": False,
                "properties": {"status": {"enum": ["complete"]}},
            }
        }
    }
    grammar = make_grammar("r9", schema=schema)
    assert ord("{") not in grammar.banned([])
    prefix = feed(grammar, '{"status":"complete"}')
    assert grammar.banned(prefix) == {
        token for token in range(VOCAB_SIZE) if token != TEST_EOS_ID
    }
    # enum из пользовательской схемы сузился до одного значения
    prefix = feed(grammar, '{"status":"')
    assert ord("p") in grammar.banned(prefix)
    assert ord("c") not in grammar.banned(prefix)  # complete


def test_custom_boolean_literal() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"ok": {"type": "boolean"}},
    }
    grammar = make_grammar("r9", schema=schema)
    prefix = feed(grammar, '{"ok":tru')
    assert ord("e") not in grammar.banned(prefix)
    assert ord("x") in grammar.banned(prefix)


# ---------------------------------------------------------------------------
# no-repeat и его слияние с грамматикой
# ---------------------------------------------------------------------------


def test_banned_next_tokens_basics() -> None:
    ids = [5, 6, 7, 5, 6]
    assert pocket_server._banned_next_tokens(ids, 2, 10) == {7}
    assert pocket_server._banned_next_tokens(ids, 3, 10) == {7}
    assert pocket_server._banned_next_tokens([5], 2, 10) == set()
    assert pocket_server._banned_next_tokens([], 4, 10) == set()
    assert pocket_server._banned_next_tokens(ids, 1, 10) == set()
    # id вне словаря не запрещается
    assert pocket_server._banned_next_tokens([5, 6, 7, 5, 6], 2, 7) == set()


class _FixedGrammar:
    """Грамматика-заглушка: фиксированный запрет (юнит-уровень слияния)."""

    def __init__(self, banned: set[int]) -> None:
        self._banned = set(banned)

    def banned(self, generated) -> set[int]:  # noqa: ANN001 — протокол
        return set(self._banned)


def _guard(grammar, *, no_repeat: int, vocab_size: int = 5, prompt_len: int = 0):
    return pocket_server.RoleGuard(
        grammar=grammar,
        no_repeat_ngram=no_repeat,
        vocab_size=vocab_size,
        prompt_len=prompt_len,
        eos_id=vocab_size - 1,
    )


def test_guard_merges_grammar_and_repeat() -> None:
    guard = _guard(_FixedGrammar({1}), no_repeat=2)
    generated = [0, 2, 0, 2, 0]  # повтор 2-граммы (0,2) → запрет 0? нет: prefix=(0,)
    banned = guard._banned(generated)
    assert 1 in banned  # грамматика
    assert 2 in banned  # no-repeat: (0,2) уже было после 0
    assert banned == {1, 2}


def test_guard_without_no_repeat_returns_grammar_only() -> None:
    guard = _guard(_FixedGrammar({1, 2}), no_repeat=0)
    assert guard._banned([0, 1, 2, 3]) == {1, 2}


def test_deadlock_weakens_no_repeat_instead_of_500() -> None:
    # Регресс реального дефекта (R9, max_tokens=384 → 500): после длинного
    # цикла no-repeat запрещает все продолжения, грамматика — всё остальное.
    # Правильное поведение — ослабить no-repeat, а не падать.
    guard = _guard(_FixedGrammar({1}), no_repeat=2, vocab_size=5)
    generated = [0, 0, 1, 0, 2, 0, 3, 0, 4, 0]
    assert pocket_server._banned_next_tokens(generated, 2, 5) == {0, 1, 2, 3, 4}
    result = guard._banned(generated)  # не бросает PocketError
    assert result == {1}
    assert 4 not in result  # eos остаётся достижимым


def test_deadlock_raises_only_when_grammar_banned_all() -> None:
    guard = _guard(_FixedGrammar(set(range(5))), no_repeat=2, vocab_size=5)
    with pytest.raises(pocket_server.PocketError) as error:
        guard._banned([0, 1])
    assert error.value.status == 500
    assert error.value.code == "grammar_deadlock"


def test_guard_slices_prompt_off_prefix() -> None:
    guard = _guard(_FixedGrammar(set()), no_repeat=2, vocab_size=5, prompt_len=3)
    prompt = [3, 3, 3]
    generated = [0, 1]
    # повтор считается только по сгенерированному хвосту: (0,1) — единожды
    assert guard._banned(prompt + generated) == set()
    # хвост (0,1) в сгенерированном уже встречался → 1 запрещён, 0 — нет
    banned = guard._banned(prompt + [0, 1, 0, 1, 0])
    assert 0 not in banned and 1 in banned


def test_accepting_state_survives_no_repeat_merge() -> None:
    # На принимающем состоянии грамматика запрещает всё, кроме eos; если
    # no-repeat добавляет запрет, объединение покрывает словарь — guard
    # обязан ослабить no-repeat и оставить eos (реальный путь R9).
    grammar = make_grammar("r9")
    prefix = feed(grammar, R9_FULL)
    guard = pocket_server.RoleGuard(
        grammar=grammar,
        no_repeat_ngram=4,
        vocab_size=VOCAB_SIZE,
        prompt_len=0,
        eos_id=TEST_EOS_ID,
    )
    banned = guard._banned(prefix)  # не бросает
    assert TEST_EOS_ID not in banned
    assert len(banned) >= VOCAB_SIZE - 1


def test_guard_ban_fn_calls_banned() -> None:
    guard = _guard(_FixedGrammar({2}), no_repeat=0, vocab_size=4)
    assert guard.ban_fn([0, 1]) == {2}


def test_comma_after_all_properties_is_rejected() -> None:
    """Регресс дедлока R9: после 4-го свойства запятая запрещена.

    28.11: модель закрыла conflicts_with_prior_decisions, грамматика приняла
    ``,`` и вошла в состояние «ключ невозможен» — весь словарь под запретом,
    500 grammar_deadlock на max_tokens=384.
    """
    grammar = make_grammar("r9")
    body = (
        b'{"status": "complete", "assumptions": [], '
        b'"open_questions": [], "conflicts_with_prior_decisions": []'
    )
    prefix = feed(grammar, body.decode("utf-8"))
    # запятая после последнего свойства — недопустима (additional нет):
    # любой токен, начинающийся с ",", обязан быть в banned
    token_bytes = getattr(grammar, "_token_bytes", None)
    comma_ids = None
    if callable(token_bytes):
        comma_ids = [tid for tid in range(grammar.vocab_size)
                     if (token_bytes(tid) or b"")[:1] == b","] or None
    banned = grammar.banned(prefix)
    assert comma_ids, "в тестовом словаре есть токен-запятая"
    for tid in comma_ids:
        assert tid in banned, f"запятая (id {tid}) должна быть запрещена после всех свойств"
    # закрытие объекта — допустимо: токен с первым байтом "}" не в banned
    close_ids = [tid for tid in range(grammar.vocab_size)
                 if (token_bytes(tid) or b"")[:1] == b"}"]
    assert close_ids, "в тестовом словаре есть токен-}"
    for tid in close_ids:
        assert tid not in banned, "закрывающая скобка должна быть разрешена"
