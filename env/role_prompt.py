"""Промпт фасада в токенах обучения: EOS-разделители ходов (ADR-082).

SFT обучается на последовательности ``net.data.message_token_mask``:
``<|role|>`` + содержимое хода + ``eos_id`` на каждое сообщение, затем
``<|assistant|>`` — тег запрошенного хода.  Фасад в формате ``text`` собирает
``build_prompt`` (перевод строки между ходами, без EOS), то есть на инференсе
модель видит раскладку, которой не было в обучении (train/serve skew;
``evidence/probes/r9-prompt-layout-2026-11-28``: 0/10 контрактов на раскладке
сервера против 2/10 на раскладке обучения).

Здесь — единственная точка сборки промпта в раскладке обучения.  Формат не
переписывается: ids берутся у той же функции, что строит обучающую маску
(``message_token_mask``), маска отбрасывается.  Импорт ``net.data`` ленивый:
пакет ``net`` тянет JAX, а этот модуль обязан оставаться stdlib-only на уровне
импорта (фасад ADR-075 грузит JAX только при загрузке чекпоинта).
"""

from __future__ import annotations

from typing import Any

__all__ = ["build_prompt_ids"]


def build_prompt_ids(
    tokenizer: Any,
    messages: list[dict],
    *,
    eos_id: int,
    bos_id: int | None = None,
) -> list[int]:
    """Id промпта ровно в раскладке обучения (без маски лосса).

    ``[bos_id]`` + для каждого сообщения
    ``encode("<|role|>") + encode(content) + [eos_id]``, затем
    ``encode("<|assistant|>")``.  Это ``[bos_id] + message_token_mask(...)[0]``
    (семантика SFT-стадии: разделитель роли, содержимое и завершающий токен
    хода) плюс тег запрошенного хода ассистента.  **BOS обязателен**: обучение
    добавляет его в ``net.data.pack_sequence_masked``; без BOS раскладка
    совпадает с обучением не полностью (зонд 28.11: без BOS 0/10 ответов
    завершились за 200 токенов, с BOS — 2/10 завершились по ``<eos>``).

    ``tokenizer`` — любой объект с ``.encode(str)``, включая
    ``_TokenizerAdapter`` фасада; ``eos_id`` — из того же источника, что у SFT
    (``tools/run_sft_smoke.tokenizer_special_ids``/эквивалент фасада), не
    константа: у корпусного словаря свои pad/bos/eos.
    """
    if bos_id is None:
        bos_id = int(getattr(tokenizer, "bos_id", 1))
    # Ленивый импорт: net.data импортирует JAX на уровне модуля.
    from net.data import message_token_mask

    token_ids, _mask = message_token_mask(
        tokenizer, messages, eos_id=int(eos_id)
    )
    prompt_ids = [int(bos_id)] + [int(token) for token in token_ids]
    prompt_ids.extend(int(token) for token in tokenizer.encode("<|assistant|>"))
    return prompt_ids
