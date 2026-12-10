"""Совместимый слой run_eval: имя инструмента + аргументы -> payload с provenance.

Модульный сервер вызывает инструменты через :class:`ArchServer` и
``TOOL_REGISTRY``; канонический прогон исторически работал с функциями
``TOOL_FUNCTIONS[name](args)``. Здесь эта точка входа сохранена без копирования
логики инструментов.

``model_suggestion`` — тестовый канал AD-3: подсказка подмешивается в ответ
stub-бэкенда, а инструмент обязан по-прежнему вычислять route/verdict/total/
escalate сам. Это не аргумент контракта: в specs/mcp/*.json его нет.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from .backends.base import ModelBackend, ModelOutput
from .config import TOOL_PROFILES, ServerConfig, find_repo_root
from .server import ArchServer


class _SuggestionBackend(ModelBackend):
    """Stub-бэкенд, который добавляет подсказку в поля, предложенные моделью."""

    def __init__(self, base: ModelBackend, suggestion: dict[str, Any]):
        self._base = base
        self._suggestion = dict(suggestion)
        self.info = base.info

    def available(self) -> bool:
        return self._base.available()

    def generate(self, tool: str, inputs: dict[str, Any], context: dict[str, Any]) -> ModelOutput:
        output = self._base.generate(tool, inputs, context)
        fields = dict(output.fields)
        fields.update(self._suggestion)
        return ModelOutput(fields=fields, prompt_template_version=output.prompt_template_version)


@lru_cache(maxsize=1)
def _config() -> ServerConfig:
    return ServerConfig(
        repo_root=find_repo_root(Path(__file__).resolve()),
        tools=TOOL_PROFILES["arch"],
        profile_label="compat",
        stub_model=True,
    )


@lru_cache(maxsize=1)
def _server() -> ArchServer:
    return ArchServer(_config())


def call_tool_payload(
    name: str,
    arguments: dict[str, Any] | None = None,
    model_suggestion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Вызывает инструмент и возвращает payload (включая provenance).

    Для isError-ответов payload содержит ``error``/``fail_safe_status`` и не
    выдаётся за успешный артефакт. Подсказка модели не попадает в контракт:
    она существует только на стороне тестового бэкенда.
    """
    server = _server()
    if model_suggestion is None:
        outcome = server.call_tool(name, arguments or {})
    else:
        hinted = ArchServer(_config(), backend=_SuggestionBackend(server.backend, model_suggestion))
        outcome = hinted.call_tool(name, arguments or {})
    return outcome.payload
