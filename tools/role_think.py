#!/usr/bin/env python3
"""Единый контракт блока мысли роли «<think>…</think> контракт» (ADR-086).

Модуль — **единственная** реализация среза мысли для трёх потребителей
(ADR-086 §1, миссия W2-3 п. 4):

* фасад ``env/pocket_server.py`` — маска декода до ``</think>`` и бюджет;
* эвал ``tools/eval_roles.py`` — валидация контракта по ``contract_text``
  и поля отчёта ``think_present``/``think_closed``/``think_within_budget``;
* RL ``tools/run_rl_roles.py`` — срез перед механическим валидатором награды.

Маркеры — обычный BPE-текст: словарь 48k и существующие чекпойнты не
меняются (ADR-086 Decision п. 1).  Запись SFT-сборщика
(``tools/build_role_think_sft.py``) имеет вид::

    <think>\\n{мысль}\\n</think>\\n{контракт}

Срез:

``strip_think(text) -> (thought | None, contract_text, closed: bool,
think_tokens: int)``

* ``thought is None`` — маркера нет: ``contract_text`` равен исходному
  тексту (бездумный ход валиден по-прежнему);
* ``closed=False`` — открывающий маркер есть, закрывающего нет:
  ``contract_text`` пуст (контракт не сгенерирован), мысль невалидна;
* ``think_tokens`` — длина мысли в токенах.  При переданном ``tokenizer``
  (объект с ``encode``) — точное число id; без него — честная прокси-мера
  ``ceil(len(thought) / 4)`` (та же конвенция, что ``TokenCounter`` в
  ``tools/build_role_data_v2.py``): в отчёт пишется источник меры.

Бюджет обслуживания (ADR-086 п. 4): p95 длины мыслей обучающего набора,
округлённый вверх до кратного 32, но не более 256.  ``0`` — блок мысли
запрещён, поведение потребителей прежнее побайтово.  Значения вне
``{0} ∪ {32, 64, …, 256}`` — отказ входа, а не «подкрутка» бюджета.

Штрафы RL (ADR-086 п. 7а, закрытость обязательна) объявлены здесь же, чтобы
эвал и RL не расходились: незакрытая мысль — ``−1.0``, мысль сверх бюджета
(при закрытом блоке) — ``−0.5``.  Это добавка к механической награде роли;
остальная награда не меняется.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, NamedTuple, Optional

#: Маркеры блока мысли (обычный текст, не added-токены словаря).
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

#: Шаг и потолок бюджета обслуживания (ADR-086 п. 4).
THINK_BUDGET_STEP = 32
THINK_BUDGET_MAX = 256

#: Штрафы RL за нарушение формата мысли (ADR-086 п. 7а).
THINK_PENALTY_UNCLOSED = -1.0
THINK_PENALTY_OVER_BUDGET = -0.5

#: Порог приёмки формата мысли на golden (ADR-086 п. 7а): ≥ 0,95 по каждому.
THINK_ACCEPTANCE_THRESHOLD = 0.95


class ThinkSlice(NamedTuple):
    """Результат среза хода: ровно четыре поля контракта миссии.

    ``NamedTuple`` сохраняет обратную совместимость с распаковкой
    ``thought, contract_text, closed, think_tokens = strip_think(...)`` и
    даёт именованный доступ (``slice.closed``).
    """

    thought: Optional[str]
    contract_text: str
    closed: bool
    think_tokens: int

    @property
    def present(self) -> bool:
        """Открывающий маркер найден (мысль присутствует)."""
        return self.thought is not None


def validate_think_budget(value: Any) -> int:
    """Проверить бюджет мысли: ``0`` или кратное 32 из ``[32, 256]``.

    ``ValueError`` — отказ входа (fail-closed), а не молчаливое округление:
    бюджет — предрегистрированный параметр приёмки ADR-086 п. 4.
    """
    if isinstance(value, bool):
        raise ValueError("think_budget: bool не является бюджетом")
    try:
        budget = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"think_budget={value!r} не целое") from exc
    if budget == 0:
        return 0
    if budget < 0:
        raise ValueError("think_budget не может быть отрицательным")
    if budget > THINK_BUDGET_MAX:
        raise ValueError(
            f"think_budget={budget} > {THINK_BUDGET_MAX} (потолок ADR-086 п. 4)"
        )
    if budget % THINK_BUDGET_STEP != 0:
        raise ValueError(
            f"think_budget={budget} не кратен {THINK_BUDGET_STEP} "
            "(ADR-086 п. 4: p95, округлённый вверх до кратного 32)"
        )
    return budget


def count_think_tokens(
    text: str, tokenizer: Optional[Any] = None
) -> int:
    """Длина мысли в токенах: точная при ``tokenizer``, иначе прокси len/4.

    Прокси — та же конвенция, что ``TokenCounter`` (``build_role_data_v2``):
    ``ceil(len(text) / 4)``.  Он не выдаёт себя за точное число: источник
    меры фиксируется в отчётах (``tokenizer``/``proxy``).
    """
    if not text:
        return 0
    if tokenizer is not None:
        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            try:
                return int(len(encode(text)))
            except Exception:  # noqa: BLE001 — битый токенизатор = прокси
                pass
    return max(1, int(math.ceil(len(text) / 4.0)))


def strip_think(
    text: str, *, tokenizer: Optional[Any] = None
) -> ThinkSlice:
    """Срезать блок мысли с начала хода (единая реализация, ADR-086).

    Открывающий маркер ищется в начале текста (допускается ведущий
    whitespace).  ``<think>`` в середине текста мыслью не считается: это не
    формат хода роли, и валидатор должен увидеть исходный текст.

    * нет маркера — ``(None, text, False, 0)``;
    * есть открывающий, нет закрывающего — ``(thought, "", False, n)``;
    * закрытый блок — ``(thought.strip(), tail, True, n)``.

    ``tail`` не нормализуется (ведущий ``\\n`` после ``</think>`` съедает
    ``parse_content``/``lstrip`` потребителей); ``thought`` очищается от
    обрамляющих переводов строк, которые добавляет сборщик SFT.
    """
    source = "" if text is None else str(text)
    stripped = source.lstrip()
    if not stripped.startswith(THINK_OPEN):
        return ThinkSlice(None, source, False, 0)
    body_start = len(source) - len(stripped) + len(THINK_OPEN)
    close_at = source.find(THINK_CLOSE, body_start)
    if close_at < 0:
        thought = source[body_start:].strip()
        return ThinkSlice(
            thought, "", False, count_think_tokens(thought, tokenizer)
        )
    thought = source[body_start:close_at].strip()
    contract_text = source[close_at + len(THINK_CLOSE):]
    return ThinkSlice(
        thought,
        contract_text,
        True,
        count_think_tokens(thought, tokenizer),
    )


def within_think_budget(slice_: ThinkSlice, budget: int) -> bool:
    """Закрытая мысль укладывается в бюджет (незакрытая — всегда нет)."""
    return bool(
        slice_.present
        and slice_.closed
        and int(budget) > 0
        and int(slice_.think_tokens) <= int(budget)
    )


def load_tokenizer(path: Optional[str | Path]) -> Optional[Any]:
    """Загрузить ``TokenizerV2`` для точного счёта токенов мысли (stdlib).

    Возврат ``None`` — токенизатор не задан/не найден: вызывающий обязан
    честно пометить меру как прокси, а не падать.  Ошибки чтения файла
    обрабатывает сам ``TokenizerV2``; здесь — только отказ «нет пути».
    """
    if not path:
        return None
    candidate = Path(str(path)).expanduser()
    if not candidate.is_file():
        return None
    try:
        import build_sft_mix  # stdlib-парсер словаря, без torch/tokenizers

        return build_sft_mix.TokenizerV2(candidate)
    except Exception:  # noqa: BLE001 — битый/чужой словарь: прокси, не падение
        return None


__all__ = [
    "THINK_OPEN",
    "THINK_CLOSE",
    "THINK_BUDGET_STEP",
    "THINK_BUDGET_MAX",
    "THINK_PENALTY_UNCLOSED",
    "THINK_PENALTY_OVER_BUDGET",
    "THINK_ACCEPTANCE_THRESHOLD",
    "ThinkSlice",
    "validate_think_budget",
    "count_think_tokens",
    "strip_think",
    "within_think_budget",
    "load_tokenizer",
]
