"""Канон раскладки ``chat-v1``: тест идентичности с обучением (ADR-083).

Обязательные кейсы CHAT-LAYOUT.delta §4:

1. **Тождество с обучением**: для ≥ 20 записей ролей (R9/R4/R2)
   ``build_prompt_ids(tok, messages[:-1])`` токен-в-токен равно
   ``[bos] + message_token_mask(tok, messages[:-1])[0] + encode("<|assistant|>")``.
   Источник — golden ``~/gb10-shared``, если он смонтирован; иначе
   синтетические записи той же формы (тест не зависит от стенда).
2. **Разделитель**: между ходами ``eos``, а не ``"\\n"``; первый токен —
   ``bos`` ровно один раз.
3. **Границы**: пустое содержимое, роль ``tool``, кириллица/латиница/JSON,
   строка ``"<|user|>"`` внутри содержимого — это содержимое, не маркер.
4. **Регресс legacy**: ``env.pocket_server.build_prompt`` для тех же
   сообщений даёт прежнюю строку (побайтово).
5. **CLI**: ``--prompt-format`` по умолчанию ``tokens``; ``--stub``
   вырождает раскладку в ``text``; библиотечный дефолт ``create_server`` —
   ``text``.

Тест идентичности требует ``net.data`` (jax); остальные кейсы идут без jax.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from env import pocket_server  # noqa: E402
from env import role_prompt  # noqa: E402
from env.role_prompt import (  # noqa: E402
    CHAT_LAYOUT,
    build_prompt_ids,
    prepare_messages,
    tokenizer_special_ids,
)


# ---------------------------------------------------------------------------
# Фикстуры: байтовый токенизатор и записи ролей
# ---------------------------------------------------------------------------


class ByteTokenizer:
    """Детерминированный токенизатор: 1 байт = 1 токен (offset + байт).

    Спецтокены объявлены атрибутами, как у ``TokenizerV2`` реального словаря;
    раскладка от устройства BPE не зависит — идентичность проверяется
    токен-в-токен на одних и тех же ``encode``.
    """

    def __init__(self, *, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2, offset: int = 4) -> None:
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.offset = offset
        self.vocab = {
            "<pad>": pad_id,
            "<bos>": bos_id,
            "<eos>": eos_id,
        }
        self.vocab_size = 260

    def encode(self, text: str) -> list[int]:
        return [self.offset + byte for byte in str(text).encode("utf-8")]


@pytest.fixture()
def tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


def _synthetic_records() -> list[dict]:
    """≥ 20 записей формы ``role-sft-v1.schema.json`` (R9/R4/R2)."""
    records: list[dict] = []
    for index in range(8):
        records.append(
            {
                "id": f"r9-{index:012x}",
                "role": "R9",
                "messages": [
                    {"role": "system", "content": "Ты — R9, отчёт по контракту."},
                    {
                        "role": "user",
                        "content": f"Журнал шагов: step {index} exit_code {index % 2}.",
                    },
                    {
                        "role": "assistant",
                        "assistant_mask": 1,
                        "content": json.dumps(
                            {
                                "status": "complete",
                                "assumptions": [f"источник шаг {index}"],
                                "open_questions": [],
                                "conflicts_with_prior_decisions": [],
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
        )
        records.append(
            {
                "id": f"r4-{index:012x}",
                "role": "R4",
                "messages": [
                    {"role": "system", "content": "Ты — R4, ревью диффа."},
                    {
                        "role": "user",
                        "content": f"Находка F-{index:012x}: строка {index}.",
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            [
                                {
                                    "finding_id": f"F-{index:012x}",
                                    "file": "env/x.py",
                                    "line": index + 1,
                                    "quote": "цитата фрагмента длиной больше двадцати",
                                    "ru_comment": "замечание",
                                    "severity": "warn",
                                }
                            ],
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
        )
        records.append(
            {
                "id": f"r2-{index:012x}",
                "role": "R2",
                "messages": [
                    {"role": "system", "content": "Ты — R2, компилятор tool-call."},
                    {"role": "user", "content": f"Верни статус шага {index}."},
                    {
                        "role": "assistant",
                        "assistant_mask": 0,
                        "content": json.dumps(
                            {
                                "name": "get_status",
                                "arguments": {"step": index},
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
        )
    return records


def _golden_records(limit_per_role: int = 8) -> list[dict]:
    """Golden ролей с канонического диска, если он смонтирован."""
    root = Path.home() / "gb10-shared/datasets/roles/roles-v1-s1337"
    records: list[dict] = []
    for role in ("r9", "r4", "r2"):
        path = root / role / "golden.jsonl"
        if not path.is_file():
            return []
        with open(path, encoding="utf-8") as handle:
            for _, line in zip(range(limit_per_role), handle):
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def _messages(record: dict) -> list[dict]:
    return [dict(message) for message in record["messages"]]


# ---------------------------------------------------------------------------
# 1. Тест идентичности с обучением (net.data.message_token_mask)
# ---------------------------------------------------------------------------


def test_identity_with_training_layout() -> None:
    pytest.importorskip("jax", reason="net.data тянет jax; тест идентичности")
    from net.data import message_token_mask

    tokenizer = ByteTokenizer()
    records = _golden_records() or _synthetic_records()
    assert len(records) >= 20, "нужно >= 20 записей ролей"

    for record in records:
        messages = _messages(record)
        prompt_messages = messages[:-1]  # последний ход — цель обучения
        training_ids, _ = message_token_mask(
            tokenizer, prompt_messages, eos_id=tokenizer.eos_id
        )
        expected = (
            [tokenizer.bos_id]
            + list(training_ids)
            + list(tokenizer.encode("<|assistant|>"))
        )
        actual = build_prompt_ids(tokenizer, prompt_messages)
        assert actual == expected, record.get("id")


def test_assistant_mask_does_not_change_prefix() -> None:
    tokenizer = ByteTokenizer()
    plain = [{"role": "user", "content": "журнал"}]
    masked = [{"role": "user", "content": "журнал", "assistant_mask": 1}]
    assert build_prompt_ids(tokenizer, plain) == build_prompt_ids(tokenizer, masked)


# ---------------------------------------------------------------------------
# 2. Разделители и BOS
# ---------------------------------------------------------------------------


def test_eos_separator_and_single_bos(tokenizer: ByteTokenizer) -> None:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    ids = build_prompt_ids(tokenizer, messages)
    newline_id = tokenizer.encode("\n")[0]
    assert ids[0] == tokenizer.bos_id
    assert ids.count(tokenizer.bos_id) == 1
    assert newline_id not in ids, "между ходами не \\n, а <eos>"
    assert ids.count(tokenizer.eos_id) == len(messages)
    # последний ход — маркер ассистента, его eos в префикс не входит
    assert ids[-len(tokenizer.encode("<|assistant|>")):] == tokenizer.encode(
        "<|assistant|>"
    )


def test_separator_eos_after_each_turn(tokenizer: ByteTokenizer) -> None:
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "tool", "content": "T"},
    ]
    ids = build_prompt_ids(tokenizer, messages)
    cursor = 1  # после bos
    for message in messages:
        marker = tokenizer.encode(f"<|{message['role']}|>")
        content = tokenizer.encode(message["content"])
        assert ids[cursor : cursor + len(marker)] == marker
        cursor += len(marker)
        assert ids[cursor : cursor + len(content)] == content
        cursor += len(content)
        assert ids[cursor] == tokenizer.eos_id
        cursor += 1
    assert ids[cursor:] == tokenizer.encode("<|assistant|>")


def test_empty_content_keeps_marker_and_eos(tokenizer: ByteTokenizer) -> None:
    ids = build_prompt_ids(tokenizer, [{"role": "user", "content": ""}])
    assert ids == (
        [tokenizer.bos_id]
        + tokenizer.encode("<|user|>")
        + [tokenizer.eos_id]
        + tokenizer.encode("<|assistant|>")
    )


# ---------------------------------------------------------------------------
# 3. Границы содержимого
# ---------------------------------------------------------------------------


def test_role_marker_inside_content_is_content(tokenizer: ByteTokenizer) -> None:
    content = 'до "<|user|>" после {json}'
    messages = [{"role": "user", "content": content}]
    ids = build_prompt_ids(tokenizer, messages)
    assert ids == (
        [tokenizer.bos_id]
        + tokenizer.encode("<|user|>")
        + tokenizer.encode(content)
        + [tokenizer.eos_id]
        + tokenizer.encode("<|assistant|>")
    )


@pytest.mark.parametrize(
    "content",
    [
        "кириллица и латиница mixed",
        '{"status": "complete", "step": 12}',
        "многострочный\nтекст\tс табами",
    ],
)
def test_content_is_encoded_verbatim(tokenizer: ByteTokenizer, content: str) -> None:
    ids = build_prompt_ids(tokenizer, [{"role": "user", "content": content}])
    assert ids[1 : 1 + len(tokenizer.encode("<|user|>"))] == tokenizer.encode(
        "<|user|>"
    )
    start = 1 + len(tokenizer.encode("<|user|>"))
    assert ids[start : start + len(tokenizer.encode(content))] == tokenizer.encode(
        content
    )


def test_explicit_special_ids_override(tokenizer: ByteTokenizer) -> None:
    ids = build_prompt_ids(
        tokenizer,
        [{"role": "user", "content": "x"}],
        bos_id=77,
        eos_id=88,
    )
    assert ids[0] == 77
    assert ids[-len(tokenizer.encode("<|assistant|>")) - 1] == 88


def test_layout_identifier() -> None:
    assert CHAT_LAYOUT == "chat-v1"


# ---------------------------------------------------------------------------
# tokenizer_special_ids: из словаря, не хардкод
# ---------------------------------------------------------------------------


def test_special_ids_from_attributes() -> None:
    class Attr:
        pad_id, bos_id, eos_id = 3, 4, 5

    assert tokenizer_special_ids(Attr()) == (3, 4, 5)


def test_special_ids_from_vocab_dict() -> None:
    class VocabOnly:
        vocab = {"<pad>": 7, "<bos>": 8, "<eos>": 9}

    assert tokenizer_special_ids(VocabOnly()) == (7, 8, 9)


def test_special_ids_from_added_list() -> None:
    class AddedOnly:
        added = [("<pad>", 11), ("<bos>", 12), ("<eos>", 13)]

    assert tokenizer_special_ids(AddedOnly()) == (11, 12, 13)


def test_special_ids_from_nested_tokenizer() -> None:
    class Inner:
        vocab = {"<pad>": 21, "<bos>": 22, "<eos>": 23}

    class Wrapper:
        tokenizer = Inner()

    assert tokenizer_special_ids(Wrapper()) == (21, 22, 23)


def test_special_ids_fallback() -> None:
    class Empty:
        pass

    assert tokenizer_special_ids(Empty()) == (0, 1, 2)


# ---------------------------------------------------------------------------
# prepare_messages: каталог tools[] до токенизации
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Вернуть статус шага",
            "parameters": {"type": "object", "properties": {"step": {"type": "integer"}}},
        },
    }
]


def test_prepare_messages_appends_catalog_to_system() -> None:
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    prepared = prepare_messages(messages, TOOLS)
    assert prepared[0]["role"] == "system"
    assert prepared[0]["content"].startswith("S\n\n# tools[]\n")
    assert "get_status" in prepared[0]["content"]
    assert prepared[1] == {"role": "user", "content": "U"}
    assert all("<|assistant|>" not in item["content"] for item in prepared)


def test_prepare_messages_inserts_system_when_absent() -> None:
    prepared = prepare_messages([{"role": "user", "content": "U"}], TOOLS)
    assert prepared[0]["role"] == "system"
    assert prepared[0]["content"].startswith("# tools[]\n")
    assert prepared[1] == {"role": "user", "content": "U"}


def test_prepare_messages_without_tools_is_identity() -> None:
    messages = [{"role": "user", "content": "U"}]
    assert prepare_messages(messages, None) == [
        {"role": "user", "content": "U"}
    ]


def test_token_layout_serializes_prepared_messages(tokenizer: ByteTokenizer) -> None:
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    prepared = prepare_messages(messages, TOOLS)
    assert build_prompt_ids(tokenizer, prepared) == build_prompt_ids(
        tokenizer,
        [
            {
                "role": "system",
                "content": prepared[0]["content"],
            },
            {"role": "user", "content": "U"},
        ],
    )


# ---------------------------------------------------------------------------
# 4. Регресс legacy text
# ---------------------------------------------------------------------------


def test_legacy_build_prompt_byte_identical() -> None:
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    expected = "<|system|>S\n<|user|>U\n<|assistant|>"
    assert pocket_server.build_prompt(messages) == expected

    with_tools = pocket_server.build_prompt(messages, TOOLS)
    assert with_tools.startswith("<|system|>S\n\n# tools[]\n")
    assert with_tools.endswith("<|user|>U\n<|assistant|>")
    assert "get_status" in with_tools


def test_legacy_build_prompt_inserts_system_catalog() -> None:
    prompt = pocket_server.build_prompt([{"role": "user", "content": "U"}], TOOLS)
    assert prompt.startswith("<|system|># tools[]\n")
    assert prompt.endswith("<|user|>U\n<|assistant|>")


# ---------------------------------------------------------------------------
# 5. CLI и библиотечные умолчания
# ---------------------------------------------------------------------------


def test_cli_prompt_format_defaults_to_tokens() -> None:
    parser = pocket_server.build_parser()
    args = parser.parse_args([])
    assert args.prompt_format == "tokens"
    assert args.decode_guard == "none"
    assert args.no_repeat_ngram is None
    assert args.role_max_tokens is None
    assert args.schema is None
    assert parser.parse_args(["--prompt-format", "text"]).prompt_format == "text"


def test_library_default_prompt_format_is_text() -> None:
    server = pocket_server.create_server(host="127.0.0.1", port=0, stub=False)
    try:
        assert server.app.model.prompt_format == "text"
    finally:
        server.server_close()


def test_stub_forces_text_format() -> None:
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, stub=True, prompt_format="tokens"
    )
    try:
        assert server.app.model.prompt_format == "text"
    finally:
        server.server_close()


def test_guard_defaults() -> None:
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, stub=False, decode_guard="r9"
    )
    try:
        model = server.app.model
        assert model.decode_guard == "r9"
        assert model.no_repeat_ngram == pocket_server.DEFAULT_NO_REPEAT_NGRAM
        assert model.role_max_tokens == pocket_server.DEFAULT_ROLE_MAX_TOKENS
    finally:
        server.server_close()
