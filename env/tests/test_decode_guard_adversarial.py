"""Адверсариальные регрессы декод-гарда (ADR-082 §2, A1): CPU/stdlib, без JAX.

Каждый тест сформулирован как **желаемое** поведение и помечен
``expectedFailure``: на текущем HEAD он падает, потому что дефект есть.  После
исправления тест неожиданно пройдёт — это сигнал снять маркер и закрепить
поведение обычным assert (strict-xfail).

Покрыто:

* no-repeat не банит eos на принимающем состоянии;
* no-repeat не банит единственный разрешённый токен грамматики;
* ключ контракта ``conflicts_with_prior_decisions`` не банится повтором из
  системного промпта (n=4);
* префикс дубликата ключа не приводит к состоянию с пустым ``allowed``;
* ``\\u``-escape в ключе/значении enum — валидный JSON, грамматика обязана
  принимать;
* компактный режим не должен разрешать незначащий whitespace вне строк;
* ``</tool_call>`` внутри строки JSON не должен ломать ``parse_tool_call``.

Запуск без GPU::

    python3 -m unittest env.tests.test_decode_guard_adversarial -v
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from env import pocket_server as ps

CASE_DIR = Path(__file__).resolve().parents[2]
SCHEMA = json.loads(
    (CASE_DIR / "docs" / "specs" / "role-sft-v1.schema.json").read_text(
        encoding="utf-8"
    )
)

EOS_ID = 0
TOKEN_OFFSET = 16


def ids(data: bytes) -> list[int]:
    return [TOKEN_OFFSET + byte for byte in data]


def tiny_index(
    extra: dict[int, bytes] | None = None,
    vocab_size: int = 400,
) -> "ps._TokenIndex":
    table = {TOKEN_OFFSET + byte: bytes((byte,)) for byte in range(256)}
    if extra:
        table.update(extra)
    return ps._TokenIndex(
        table, vocab_size, EOS_ID, exclude_ids=frozenset({EOS_ID})
    )


def grammar(role: str, *, has_tools: bool = False):
    return ps.RoleJsonGrammar(role, SCHEMA, has_tools=has_tools)


class AdversarialDecodeTests(unittest.TestCase):
    # xfail снят 2026-11-28: дефект закрыт компактной грамматикой (A1)
    def test_accept_eos_not_banned(self) -> None:
        """D1: на принимающем состоянии eos — единственный разрешённый токен."""
        table = tiny_index(extra={310: b"null"})
        decoder = ps._RoleGuardDecoder(grammar("r2"), table, 2)
        prompt = [1, 2, 310, EOS_ID, 1, 2]
        out = [310]  # R2 null: принимающее состояние
        banned = decoder._banned(prompt + out, len(prompt))
        self.assertNotIn(EOS_ID, banned)

    # xfail снят 2026-11-28: дефект закрыт компактной грамматикой (A1)
    def test_only_grammar_token_not_banned(self) -> None:
        """D2: грамматика разрешает ровно null; no-repeat не должен банить его."""
        table = ps._TokenIndex(
            {10: b"null", 11: b"1", 12: b"t", 13: b'"'},
            20,
            EOS_ID,
            exclude_ids=frozenset({EOS_ID}),
        )
        decoder = ps._RoleGuardDecoder(grammar("r2"), table, 2)
        prompt = [5, 10, 5]
        banned = decoder._banned(prompt, len(prompt))
        self.assertNotIn(10, banned)

    # xfail снят 2026-11-28: дефект закрыт компактной грамматикой (A1)
    def test_system_key_not_masked(self) -> None:
        """D3: обязательный ключ R9 не банится повтором из системного промпта."""
        table = tiny_index()
        prompt = ids(b"conflicts_with_prior_decisions<|assistant|>")
        out = ids(
            b'{"status":"complete","assumptions":[],"open_questions":[],'
            b'"conflicts_with_prior'
        )
        decoder = ps._RoleGuardDecoder(grammar("r9"), table, 4)
        banned = decoder._banned(prompt + out, len(prompt))
        allowed = decoder.grammar.allowed_ids(table)
        self.assertTrue(allowed)
        self.assertFalse(allowed.issubset(banned))

    @unittest.expectedFailure
    def test_duplicate_key_prefix_never_deadlocks(self) -> None:
        """D4: после запятой префикс дубликата ключа не оставляет allowed=∅."""
        table = tiny_index()
        for role, out in (
            ("r9", b'{"status":"partial","status'),
            ("r4", b'[{"line":0,"line'),
            ("r2", b'{"name":"","name'),
        ):
            check = grammar(role)
            self.assertTrue(check.feed(out))
            self.assertTrue(check.allowed_ids(table))

    @unittest.expectedFailure
    def test_escaped_key_is_accepted(self) -> None:
        """D5: \\u-escape в ключе/enum — валидный JSON, не отказ грамматики."""
        payloads = (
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
        )
        for role, payload in payloads:
            json.loads(payload)  # валидный JSON
            check = grammar(role)
            self.assertTrue(check.feed(payload))
            self.assertTrue(check.accepting)

    # xfail снят 2026-11-28: дефект закрыт компактной грамматикой (A1)
    def test_compact_mode_rejects_insignificant_whitespace(self) -> None:
        """D6: компактный JSON не содержит пробелов/табов/переводов вне строк."""
        text = (
            b'{ \n\t"status" : "complete" , "assumptions" : [ ] , '
            b'"open_questions" : [ ] , '
            b'"conflicts_with_prior_decisions" : [ ] }'
        )
        check = grammar("r9")
        self.assertFalse(check.feed(text) and check.accepting)

    @unittest.expectedFailure
    def test_invalid_utf8_key_never_traps(self) -> None:
        """D8: невалидный UTF-8 байт ключа не оставляет ключ незакрываемым."""
        table = tiny_index()
        out = b'{"name":"x","arguments":{"\xff'
        check = grammar("r2")
        self.assertTrue(check.feed(out))
        # Либо байт отвергнут сразу, либо ключ можно закрыть. Сейчас: allowed
        # непуст, но кавычка запрещена навсегда.
        self.assertIsNotNone(check._feed(check._state, b'"'))

    @unittest.expectedFailure
    def test_tool_call_close_tag_inside_string(self) -> None:
        """D7: закрывающий тег внутри строки не обрывает JSON-вызов."""
        text = (
            '<tool_call>{"name":"write_file","arguments":'
            '{"path":"a.md","content":"x</tool_call>y"}}</tool_call>'
        )
        check = grammar("r2", has_tools=True)
        self.assertTrue(check.feed(text.encode("utf-8")) and check.accepting)
        call = ps.parse_tool_call(text)
        self.assertIsNotNone(call)
        self.assertIn("x</tool_call>y", call["function"]["arguments"])


if __name__ == "__main__":
    unittest.main()
