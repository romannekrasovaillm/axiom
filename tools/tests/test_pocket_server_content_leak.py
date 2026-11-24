"""T-CHAL-011 — фасад не дублирует разобранный tool-call в ``content``.

Дефект (найден ревью на feat/pocket-3day@69b05a7d): чанк отдавал одновременно
``tool_calls`` и тот же вызов прозой ``<tool_call>{…}</tool_call>`` в
``delta.content``. Харнесс копит ``content`` независимо от ``tool_calls``
(``StreamAcc.apply_chunk``), а ``OutMessage.content`` сериализуется всегда —
значит вызов уходил в историю следующего запроса дважды: структурой и текстом.
Наблюдаемые следствия: служебный JSON в чате и в журнале, лишние токены,
риск повторного вызова у маленькой модели.

Тест — регрессия находки: нераспознанный блок обязан остаться в ``content``
(fail-closed не трогаем), распознанный — исчезнуть.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
SERVER = CASE_DIR / "env" / "pocket_server.py"

pytestmark = pytest.mark.skipif(not SERVER.is_file(), reason="env/pocket_server.py ещё не в ветке")


def _module():
    spec = importlib.util.spec_from_file_location("pocket_server_under_test", SERVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parsed_call_is_not_duplicated_in_content() -> None:
    module = _module()
    text = 'Сейчас найду.\n<tool_call>{"name": "kb_search", "args": {"query": "AD-7"}}</tool_call>'
    message, finish = module.compose_message(text, True)
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["kb_search"]
    assert "<tool_call>" not in message["content"], "вызов продублирован прозой"
    assert message["content"] == "Сейчас найду."
    assert finish == "tool_calls"


def test_call_only_leaves_content_empty() -> None:
    module = _module()
    text = '<tool_call>{"name": "kb_search", "arguments": {"query": "AD-7"}}</tool_call>'
    message, finish = module.compose_message(text, True)
    assert message["tool_calls"] and message["content"] == ""
    assert finish == "tool_calls"


def test_unparsed_call_stays_as_text() -> None:
    """Fail-closed: нераспознанный блок не вырезается — модель «не вызвала инструмент»."""
    module = _module()
    text = "<tool_call>не json</tool_call>"
    message, finish = module.compose_message(text, True)
    assert message["tool_calls"] == []
    assert message["content"] == text
    assert finish == "stop"
