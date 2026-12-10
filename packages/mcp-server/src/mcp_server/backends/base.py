"""Контракт бэкенда модели (ADR-007 D4: embedded|remote; stub — только тесты)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ModelUnavailable(RuntimeError):
    """Модель недоступна: вызывающий обязан уйти в fail-safe (AD-4)."""


@dataclass
class ModelInfo:
    model_id: str
    version_sha: str
    checkpoint_date: str
    data_mix_id: str
    tokenizer_sha256: str
    policy_version: str
    decoding: dict[str, Any] = field(
        default_factory=lambda: {"mode": "greedy", "temperature": 0.0, "seed": 0}
    )
    transport_mode: str = "embedded"

    @property
    def version_ref(self) -> str:
        return f"{self.model_id}@{self.version_sha[:12]}"


@dataclass
class ModelOutput:
    """Поля, предложенные моделью. Авторитетом не являются (AD-3)."""

    fields: dict[str, Any]
    prompt_template_version: str = "1.0"


class ModelBackend:
    """Базовый интерфейс; конкретный бэкенд обязан объявить info и available()."""

    info: ModelInfo

    def available(self) -> bool:  # pragma: no cover - интерфейс
        raise NotImplementedError

    def generate(self, tool: str, inputs: dict[str, Any], context: dict[str, Any]) -> ModelOutput:
        raise NotImplementedError
