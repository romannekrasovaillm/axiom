#!/usr/bin/env python3
"""Каноническая сериализация диалога ``chat-v1`` (ADR-083, AD-16).

Одна функция префикса для обучения, фасада, RL и эвалов — ровно эта
последовательность токенов, ничего больше::

    [bos_id] + Σ_ход ( encode("<|role|>") + encode(content) + [eos_id] )
             + encode("<|assistant|>")

* маркер роли и содержимое кодируются **отдельными** вызовами ``encode``
  (как в ``net/data.py:message_token_mask``);
* между ходами — токен ``<eos>``, не ``"\\n"`` и не пустая строка;
* ``bos_id``/``eos_id`` берутся у токенизатора (словарь/added-токены), а не
  хардкодятся; фолбэк — 1 и 2 (спецификация CHAT-LAYOUT §3);
* каталог ``tools[]`` дописывается к содержимому system-сообщения **до**
  сериализации: ``prepare_messages`` — единственная добавка к сообщениям
  запроса, и она общая для текстовой и токенной раскладок.

Модуль — stdlib без jax: тест идентичности с обучением живёт отдельно
(``env/tests/test_role_prompt.py``), а фасад остаётся лёгким на импорте
(ADR-075).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

#: Идентификатор раскладки — значение ``prompt_version`` вердикта роли (AD-15).
CHAT_LAYOUT = "chat-v1"

#: Спецтокены словаря, id которых берутся из самого токенизатора.
_SPECIAL_NAMES = ("<pad>", "<bos>", "<eos>")

#: Фолбэк, если токенизатор вообще не объявил спецтокены (CHAT-LAYOUT §3).
_FALLBACK_SPECIAL_IDS = (0, 1, 2)

_ROLE_MARKER = "<|{role}|>"
_ASSISTANT_MARKER = "<|assistant|>"


def _holder_chain(tokenizer: Any) -> list[Any]:
    """Сам токенизатор и, если есть, вложенный ``.tokenizer`` без дублей."""
    chain: list[Any] = []
    for holder in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        if holder is not None and all(holder is not seen for seen in chain):
            chain.append(holder)
    return chain


def _special_from_mapping(mapping: Any, name: str) -> int | None:
    """id спецтокена из словаря ``token -> id``."""
    if isinstance(mapping, Mapping):
        value = mapping.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
    return None


def _special_from_added(added: Any, name: str) -> int | None:
    """id спецтокена из списка added-токенов ``[(token, id)]``/``[{content,id}]``."""
    if not isinstance(added, (list, tuple)):
        return None
    for item in added:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            token, index = item
            if str(token) == name and isinstance(index, int) and not isinstance(index, bool):
                return int(index)
        elif isinstance(item, Mapping) and str(item.get("content")) == name:
            index = item.get("id")
            if isinstance(index, int) and not isinstance(index, bool):
                return int(index)
    return None


def _special_id(tokenizer: Any, name: str, attr: str) -> int | None:
    """id спецтокена: атрибут → vocab → added-tokens (без хардкода)."""
    for holder in _holder_chain(tokenizer):
        value = getattr(holder, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
        found = _special_from_mapping(getattr(holder, "vocab", None), name)
        if found is not None:
            return found
        found = _special_from_added(getattr(holder, "added", None), name)
        if found is not None:
            return found
    return None


def tokenizer_special_ids(tokenizer: Any) -> tuple[int, int, int]:
    """``(pad_id, bos_id, eos_id)`` из словаря токенизатора, не хардкод.

    Порядок поиска на каждом холдере: атрибут (``pad_id``/``bos_id``/
    ``eos_id``), затем словарь ``vocab``, затем список ``added``.  Фолбэк
    ``(0, 1, 2)`` действует только если спецтокен не объявлен нигде.
    """
    fallback_pad, fallback_bos, fallback_eos = _FALLBACK_SPECIAL_IDS
    pad = _special_id(tokenizer, _SPECIAL_NAMES[0], "pad_id")
    bos = _special_id(tokenizer, _SPECIAL_NAMES[1], "bos_id")
    eos = _special_id(tokenizer, _SPECIAL_NAMES[2], "eos_id")
    return (
        fallback_pad if pad is None else pad,
        fallback_bos if bos is None else bos,
        fallback_eos if eos is None else eos,
    )


def render_tool_catalog(tools: Sequence[Mapping[str, Any]] | None) -> str:
    """Каталог инструментов для системного промпта (детерминированный JSON).

    Тот же текст, что и прежний ``env.pocket_server.render_tool_catalog``:
    регресс ``--prompt-format text`` обязан совпадать побайтово.
    """
    if not tools:
        return ""
    rendered = json.dumps(
        list(tools), ensure_ascii=False, sort_keys=True, indent=2
    )
    return (
        "\n\n# tools[]\n"
        + rendered
        + "\nВызов инструмента — ровно один блок "
        '<tool_call>{"name": "...", "args": {...}}</tool_call>.'
    )


def prepare_messages(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Сообщения с каталогом ``tools[]`` в system-ходе — **до** токенизации.

    Каталог дописывается в первое system-сообщение (если оно есть; иначе
    вставляется синтетическое system-сообщение в начало) — ровно та же
    подготовка, что у текстового ``build_prompt``.  Сериализация о каталоге
    ничего не знает (CHAT-LAYOUT §2).
    """
    catalog = render_tool_catalog(tools)
    prepared: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        item = {
            "role": str(message["role"]),
            "content": str(message["content"]),
        }
        if index == 0 and item["role"] == "system" and catalog:
            item["content"] += catalog
            catalog = ""
        prepared.append(item)
    if catalog:
        prepared.insert(0, {"role": "system", "content": catalog.lstrip("\n")})
    return prepared


def build_prompt_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    bos_id: int | None = None,
    eos_id: int | None = None,
) -> list[int]:
    """Канонический префикс ``chat-v1`` из сообщений (ADR-083, решение 1).

    ``[bos_id] + Σ(encode("<|role|>") + encode(content) + [eos_id])
    + encode("<|assistant|>")``.  Генерация начинается после маркера
    ассистента и останавливается на первом ``<eos>``.

    Функция не добавляет ``"\\n"``, не обрезает и не нормализует содержимое:
    пустой ``content`` даёт ``encode("") == []``, маркер и ``<eos>`` остаются.
    Поле сообщения ``assistant_mask`` игнорируется — оно про лосс, не про
    префикс.
    """
    if bos_id is None or eos_id is None:
        _, default_bos, default_eos = tokenizer_special_ids(tokenizer)
        if bos_id is None:
            bos_id = default_bos
        if eos_id is None:
            eos_id = default_eos
    ids: list[int] = [int(bos_id)]
    for message in messages:
        role = str(message.get("role") or "?")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise TypeError(
                f"содержимое сообщения роли {role!r} не строка: "
                f"{type(content).__name__}"
            )
        marker = _ROLE_MARKER.format(role=role)
        ids.extend(int(token) for token in tokenizer.encode(marker))
        ids.extend(int(token) for token in tokenizer.encode(content))
        ids.append(int(eos_id))
    ids.extend(int(token) for token in tokenizer.encode(_ASSISTANT_MARKER))
    return ids
