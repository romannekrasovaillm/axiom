"""Реестр инструментов: импорт модулей регистрирует функции в TOOL_REGISTRY."""

from . import decision, generative, router  # noqa: F401  (побочный эффект регистрации)
from .common import TOOL_REGISTRY, ToolContext, ToolError, ToolResult

__all__ = ["TOOL_REGISTRY", "ToolContext", "ToolError", "ToolResult"]
