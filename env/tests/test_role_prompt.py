"""Промпт фасада в токенах обучения: EOS-разделители ходов (ADR-082).

Фасад в формате ``text`` собирает ``build_prompt`` (``\\n`` между ходами, без
EOS), а SFT обучался на ``net.data.message_token_mask`` (EOS после каждого
хода).  Зонд ``evidence/probes/r9-prompt-layout-2026-11-28`` показал, что
раскладка меняет вердикт роли: на раскладке сервера 0/10 контрактов, на
раскладке обучения — 2/10.  Здесь проверяется:

* ``build_prompt_ids`` дословно повторяет обучение —
  ``message_token_mask(...)[0] + encode("<|assistant|>")`` — на реальном
  ``tokenizer.model``, если он доступен, иначе на фикстурном токенизаторе;
* EOS-разделитель стоит после каждого хода;
* ``--prompt-format text`` даёт прежний id-список
  (``tokenizer.encode(build_prompt(...))``);
* ``--prompt-format tokens`` дописывает каталог ``tools[]`` в system-сообщение
  до токенизации.

Тесты — чистый Python.  JAX нужен только ``net.data`` ради референса
``message_token_mask``; без JAX такие тесты пропускаются с причиной.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
TOOLS_DIR = CASE_DIR / "tools"
for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from env import pocket_server  # noqa: E402
from env.role_prompt import build_prompt_ids  # noqa: E402

#: Ролевые маркеры словаря: тот же текст, что в ``message_token_mask``.
ROLE_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|tool|>")

#: Сообщения типичного запроса R9 (system + журнал) и многоходовой истории.
MESSAGES = [
    {
        "role": "system",
        "content": "Ты — роль R9 контура ArchSpine. Верни ровно JSON-объект.",
    },
    {
        "role": "user",
        "content": 'Журнал: [{"step": "s1", "status": "executed", "exit_code": 0}]',
    },
]
HISTORY = MESSAGES + [
    {
        "role": "assistant",
        "content": '{"status": "complete", "assumptions": [], '
        '"open_questions": [], "conflicts_with_prior_decisions": []}',
    },
    {"role": "user", "content": "Уточни ссылки на шаги."},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Вернуть статус шага журнала",
            "parameters": {
                "type": "object",
                "properties": {"step": {"type": "string"}},
                "required": ["step"],
            },
        },
    }
]


def _require_jax() -> None:
    """Пропуск с причиной: референс ``message_token_mask`` живёт в net.data (JAX)."""
    pytest.importorskip(
        "jax",
        reason="net.data.message_token_mask импортирует JAX (референс раскладки)",
    )


# ---------------------------------------------------------------------------
# Токенизаторы: фикстурный (stdlib) и реальный tokenizer.model, если доступен
# ---------------------------------------------------------------------------


def _tokenizer_payload() -> dict:
    """Синтетический ``tokenizers-json/v1``: ByteLevel 1 байт = 1 токен.

    ByteLevel-алфавит полный (требование ``TokenizerV2``); ролевые маркеры —
    added-tokens, чтобы кодирование маркера было атомарным и проверялось
    отдельно от содержимого.
    """
    from build_sft_mix import bytes_to_unicode

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for byte, symbol in sorted(bytes_to_unicode().items()):
        vocab[symbol] = 4 + byte
    added = [
        {"id": 0, "content": "<pad>", "special": True},
        {"id": 1, "content": "<bos>", "special": True},
        {"id": 2, "content": "<eos>", "special": True},
    ]
    for offset, marker in enumerate(ROLE_MARKERS):
        added.append({"id": 260 + offset, "content": marker, "special": True})
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


@pytest.fixture(scope="session")
def fixture_tokenizer(tmp_path_factory):
    """Фикстурный токенизатор фасада (``_TokenizerAdapter`` поверх ``TokenizerV2``)."""
    from build_sft_mix import TokenizerV2

    path = tmp_path_factory.mktemp("role-prompt-tokenizer") / "tokenizer.model"
    path.write_text(
        json.dumps(_tokenizer_payload(), ensure_ascii=False), encoding="utf-8"
    )
    inner = TokenizerV2(path)
    return pocket_server._TokenizerAdapter(inner, inner.sha256)


#: Путь SFT-токенизатора (``evidence/probes/r9-prompt-layout-2026-11-28``) и
#: артефакт того же словаря v4-48k (``.scratch/pipeline-v6/tok48k``).
REAL_TOKENIZER_CANDIDATES = (
    Path("datasets") / "axiom-slice-v1" / "tokenizer" / "tokenizer.model",
    Path("tokenizer-v4-48k") / "tokenizer.json",
)


def _real_tokenizer_path() -> Path | None:
    shared = Path(
        os.environ.get("GB10_SHARED") or (Path.home() / "gb10-shared")
    )
    for relative in REAL_TOKENIZER_CANDIDATES:
        candidate = shared / relative
        if candidate.is_file():
            return candidate
    return None


@pytest.fixture(scope="session")
def real_tokenizer():
    """Реальный корпусный токенизатор; нет файла — skip, фикстура его заменит."""
    path = _real_tokenizer_path()
    if path is None:
        pytest.skip(
            "tokenizer.model недоступен (~/gb10-shared/datasets/axiom-slice-v1/"
            "tokenizer/tokenizer.model) — идентичность проверяется на фикстурном"
        )
    from build_sft_mix import TokenizerV2

    inner = TokenizerV2(path)
    return pocket_server._TokenizerAdapter(inner, inner.sha256)


@pytest.fixture(scope="session", params=("fixture", "real"))
def tokenizer(request):
    """Оба словаря: синтетический и (если файл есть) реальный tokenizer.model."""
    return request.getfixturevalue(
        "fixture_tokenizer" if request.param == "fixture" else "real_tokenizer"
    )


# ---------------------------------------------------------------------------
# 1. Идентичность раскладке обучения (net.data.message_token_mask)
# ---------------------------------------------------------------------------


def test_build_prompt_ids_is_message_token_mask_plus_assistant_tag(tokenizer):
    """``build_prompt_ids`` == ``message_token_mask(...)[0] + encode(assistant)``."""
    _require_jax()
    from net.data import message_token_mask

    _pad, bos_id, eos_id = pocket_server.tokenizer_special_ids(tokenizer)
    for messages in (MESSAGES, HISTORY):
        expected = [bos_id] + list(
            message_token_mask(tokenizer, messages, eos_id=eos_id)[0]
        )
        expected.extend(int(token) for token in tokenizer.encode("<|assistant|>"))
        assert (
            build_prompt_ids(tokenizer, messages, eos_id=eos_id) == expected
        ), f"раскладка разошлась с обучением на {len(messages)} сообщениях"


def test_build_prompt_ids_literal_turn_layout(tokenizer):
    """Формат хода — ``encode(<|role|>) + encode(content) + [eos]`` дословно."""
    _require_jax()
    _pad, bos_id, eos_id = pocket_server.tokenizer_special_ids(tokenizer)
    expected: list[int] = [bos_id]
    for message in MESSAGES:
        expected.extend(int(t) for t in tokenizer.encode(f"<|{message['role']}|>"))
        expected.extend(int(t) for t in tokenizer.encode(message["content"]))
        expected.append(eos_id)
    expected.extend(int(t) for t in tokenizer.encode("<|assistant|>"))

    prompt_ids = build_prompt_ids(tokenizer, MESSAGES, eos_id=eos_id)
    assert prompt_ids == expected
    # EOS — ровно по одному на ход; текстовая раскладка сервера их не несёт.
    assert prompt_ids.count(eos_id) == len(MESSAGES)
    text_ids = list(tokenizer.encode(pocket_server.build_prompt(MESSAGES, None)))
    assert text_ids != prompt_ids


def test_identity_holds_for_declared_eos_2(fixture_tokenizer):
    """Явный контракт задачи: ``eos_id=2`` на фикстурном словаре."""
    _require_jax()
    from net.data import message_token_mask

    expected = [1] + list(message_token_mask(fixture_tokenizer, MESSAGES, eos_id=2)[0])
    expected.extend(int(t) for t in fixture_tokenizer.encode("<|assistant|>"))
    assert build_prompt_ids(fixture_tokenizer, MESSAGES, eos_id=2) == expected


# ---------------------------------------------------------------------------
# 2. EOS-разделитель после каждого хода
# ---------------------------------------------------------------------------


def test_eos_separator_after_each_turn(tokenizer):
    _require_jax()
    _pad, bos_id, eos_id = pocket_server.tokenizer_special_ids(tokenizer)
    messages = [
        {"role": "system", "content": "Правила роли R9."},
        {"role": "user", "content": "Журнал: [{\"step\": \"s1\", \"exit_code\": 0}]"},
        {"role": "tool", "content": "{\"step\": \"s2\", \"exit_code\": 0}"},
    ]
    prompt_ids = build_prompt_ids(tokenizer, messages, eos_id=eos_id)
    assert prompt_ids[0] == bos_id and prompt_ids.count(bos_id) == 1, "нет BOS или он не один"

    cursor = 1
    for message in messages:
        block = (
            list(tokenizer.encode(f"<|{message['role']}|>"))
            + list(tokenizer.encode(message["content"]))
            + [eos_id]
        )
        assert prompt_ids[cursor:cursor + len(block)] == block
        assert prompt_ids[cursor + len(block) - 1] == eos_id, (
            f"нет EOS-разделителя после хода {message['role']}"
        )
        cursor += len(block)
    assert prompt_ids[cursor:] == list(tokenizer.encode("<|assistant|>"))


def test_bos_prefix_is_first_and_single(tokenizer):
    _require_jax()
    _pad, bos_id, _eos = pocket_server.tokenizer_special_ids(tokenizer)
    prompt_ids = build_prompt_ids(
        tokenizer, MESSAGES, eos_id=pocket_server.tokenizer_special_ids(tokenizer)[2]
    )
    assert prompt_ids[0] == bos_id
    assert prompt_ids.count(bos_id) == 1


def test_cli_default_is_tokens_and_stub_falls_back_to_text():
    import inspect
    parser = pocket_server.build_parser()
    args = parser.parse_args(["--stub"])
    assert args.prompt_format == "tokens", "умолчание CLI обязано быть tokens (chat-v1)"
    assert (
        inspect.signature(pocket_server.PocketModel.__init__)
        .parameters["prompt_format"].default == "text"
    ), "библиотечный дефолт остаётся text (заглушки и регресс H2)"


# ---------------------------------------------------------------------------
# 3. --prompt-format text: прежний id-список
# ---------------------------------------------------------------------------


class _RecordingGenerate:
    """Подмена ``net.infer.generate_fast``: запоминает prompt_ids."""

    def __init__(self) -> None:
        self.prompts: list[list[int]] = []

    def __call__(
        self,
        params,
        cfg,
        prompt_ids,
        new_tokens,
        temperature,
        seed,
        *,
        top_p=1.0,
        max_len=0,
    ):
        self.prompts.append([int(token) for token in prompt_ids])
        return [11, 12]


def _model(tokenizer, prompt_format: str, *, max_len: int = 4096) -> pocket_server.PocketModel:
    """PocketModel с внедрённым словарём: без JAX, чекпоинта и загрузки."""
    model = pocket_server.PocketModel(
        seed=1337, max_len=max_len, stub=False, prompt_format=prompt_format
    )
    model._loaded = True
    model._tokenizer = tokenizer
    model._generate_fast = _RecordingGenerate()
    return model


def test_text_format_keeps_previous_prompt_ids(fixture_tokenizer):
    """``text`` кодирует ровно ``build_prompt`` — поведение побайтово прежнее."""
    model = _model(fixture_tokenizer, "text")
    gen = model.generate(
        MESSAGES,
        TOOLS,
        temperature=0.0,
        top_p=1.0,
        max_tokens=8,
        seed=1337,
    )
    prompt_tokens = gen.prompt_tokens
    expected = list(
        fixture_tokenizer.encode(pocket_server.build_prompt(MESSAGES, TOOLS))
    )
    assert model._generate_fast.prompts == [expected]
    assert prompt_tokens == len(expected)


def test_tokens_format_overflow_counts_prompt_ids(fixture_tokenizer):
    """``context_overflow`` в ``tokens`` — по длине ``prompt_ids``."""
    _require_jax()
    eos_id = pocket_server.tokenizer_special_ids(fixture_tokenizer)[2]
    prepared = pocket_server.prepare_messages(MESSAGES, None)
    ids = build_prompt_ids(fixture_tokenizer, prepared, eos_id=eos_id)

    fits = _model(fixture_tokenizer, "tokens", max_len=len(ids))
    gen = fits.generate(
        MESSAGES, None, temperature=0.0, top_p=1.0, max_tokens=4, seed=1337
    )
    prompt_tokens = gen.prompt_tokens
    assert prompt_tokens == len(ids)

    tight = _model(fixture_tokenizer, "tokens", max_len=len(ids) - 1)
    with pytest.raises(pocket_server.PocketError) as excinfo:
        tight.generate(
            MESSAGES, None, temperature=0.0, top_p=1.0, max_tokens=4, seed=1337
        )
    assert excinfo.value.code == "context_overflow"


# ---------------------------------------------------------------------------
# 4. --prompt-format tokens: каталог tools[] в system-сообщении до токенизации
# ---------------------------------------------------------------------------


def test_tokens_format_folds_tool_catalog_into_system(fixture_tokenizer):
    _require_jax()
    eos_id = pocket_server.tokenizer_special_ids(fixture_tokenizer)[2]
    model = _model(fixture_tokenizer, "tokens")
    gen = model.generate(
        MESSAGES, TOOLS, temperature=0.0, top_p=1.0, max_tokens=8, seed=1337
    )
    prompt_tokens = gen.prompt_tokens

    catalog = pocket_server.render_tool_catalog(
        pocket_server.normalize_tools(TOOLS)
    )
    prepared = pocket_server.prepare_messages(MESSAGES, TOOLS)
    assert prepared[0]["role"] == "system"
    assert prepared[0]["content"] == MESSAGES[0]["content"] + catalog
    assert prepared[1] == MESSAGES[1]

    expected = build_prompt_ids(fixture_tokenizer, prepared, eos_id=eos_id)
    assert model._generate_fast.prompts == [expected]
    assert prompt_tokens == len(expected)

    # Каталог токенизирован вместе с system-ходом и стоит до user-хода.
    decoded = fixture_tokenizer.decode(expected)
    assert "get_status" in decoded
    assert decoded.index("get_status") < decoded.index("Журнал:")


def test_tokens_format_inserts_synthetic_system_when_absent(fixture_tokenizer):
    _require_jax()
    eos_id = pocket_server.tokenizer_special_ids(fixture_tokenizer)[2]
    messages = [{"role": "user", "content": "статус шага 1"}]
    catalog = pocket_server.render_tool_catalog(
        pocket_server.normalize_tools(TOOLS)
    )
    prepared = pocket_server.prepare_messages(messages, TOOLS)
    assert prepared[0] == {
        "role": "system",
        "content": catalog.lstrip("\n"),
    }

    model = _model(fixture_tokenizer, "tokens")
    model.generate(
        messages, TOOLS, temperature=0.0, top_p=1.0, max_tokens=8, seed=1337
    )
    expected = build_prompt_ids(fixture_tokenizer, prepared, eos_id=eos_id)
    assert model._generate_fast.prompts == [expected]
    assert "# tools[]" in fixture_tokenizer.decode(expected)


# ---------------------------------------------------------------------------
# Служебное: источник спецтокенов, отметка формата, несовместимость с --stub
# ---------------------------------------------------------------------------


def test_tokenizer_special_ids_same_source_as_sft():
    class _Dictionary:
        pad_id = 7
        bos_id = 8
        eos_id = 9

    assert pocket_server.tokenizer_special_ids(_Dictionary()) == (7, 8, 9)
    # Дефолты — те же, что у tools/run_sft_smoke.tokenizer_special_ids.
    assert pocket_server.tokenizer_special_ids(object()) == (0, 1, 2)


class _FakeModel:
    """Модель для проверки формы ответа без генерации."""

    def __init__(self, prompt_format: str) -> None:
        self.prompt_format = prompt_format

    def generate(self, messages, tools, **kwargs):
        return pocket_server._Generation("ok", 3, 1, False, "eos")


def test_json_response_marks_prompt_format_only_for_tokens():
    tokens_app = pocket_server.PocketApp(_FakeModel("tokens"), default_seed=1337)
    body = tokens_app.chat({"messages": [{"role": "user", "content": "hi"}]})
    assert body["x_axiom_prompt_format"] == "tokens"
    assert body["usage"]["prompt_tokens"] == 3

    _, chunks, _meta = tokens_app.chat_stream(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    assert chunks
    assert all(
        chunk["x_axiom_prompt_format"] == "tokens" for chunk in chunks
    )

    text_app = pocket_server.PocketApp(_FakeModel("text"), default_seed=1337)
    body = text_app.chat({"messages": [{"role": "user", "content": "hi"}]})
    assert "x_axiom_prompt_format" not in body


def test_tokens_format_rejects_stub_and_unknown_format():
    with pytest.raises(ValueError, match="tokens"):
        pocket_server.PocketModel(
            seed=1, max_len=8, stub=True, prompt_format="tokens"
        )
    with pytest.raises(ValueError, match="prompt_format"):
        pocket_server.PocketModel(
            seed=1, max_len=8, stub=False, prompt_format="bogus"
        )
