"""Общий контекст инструментов и ошибки MCP (isError)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from ..audit import AuditLog
from ..backends.base import ModelBackend, ModelUnavailable
from ..config import ServerConfig
from ..jsonschema_lite import SchemaStore, Validator
from ..registries import Registries, ToolSpec
from ..rubrics import Rubric


class ToolError(Exception):
    """Доменная ошибка инструмента: JSON-RPC isError=true (спеки tools.errors)."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class ToolResult:
    payload: dict[str, Any]
    deterministic: dict[str, Any] = field(default_factory=dict)
    deterministic_fields: list[str] = field(default_factory=list)
    model_fields: list[str] = field(default_factory=list)
    validators: tuple[str, ...] | None = None


@dataclass
class ToolContext:
    config: ServerConfig
    spec: ToolSpec
    registries: Registries
    backend: ModelBackend
    store: SchemaStore
    schema_validator: Validator
    audit: AuditLog
    inputs: dict[str, Any]
    latency_ms: float = 0.0
    rubrics: dict[str, Rubric] = field(default_factory=dict)


ToolFn = Callable[[ToolContext], ToolResult]
TOOL_REGISTRY: dict[str, ToolFn] = {}


def tool(name: str) -> Callable[[ToolFn], ToolFn]:
    def register(fn: ToolFn) -> ToolFn:
        TOOL_REGISTRY[name] = fn
        return fn

    return register


_ERROR_PLACEHOLDER_RE = re.compile(r"<([a-z_]+)>")


def error_message(ctx: ToolContext, code: str, **values: Any) -> str:
    template = ctx.spec.errors.get(code, f"{code}: операция не выполнена")
    prefix = "isError=true: "
    if template.startswith(prefix):
        template = template[len(prefix):]
    template = _ERROR_PLACEHOLDER_RE.sub(
        lambda match: str(values.get(match.group(1), match.group(0))), template
    )
    if len(template) >= 2 and template[0] == template[-1] == "'":
        template = template[1:-1]
    return template


def make_error(ctx: ToolContext, code: str, **values: Any) -> ToolError:
    return ToolError(code, error_message(ctx, code, **values), details=dict(values))


def require_allowed(ctx: ToolContext, field_name: str, *, must_exist: bool = True) -> str | None:
    """Проверяет путь из входа до генерации (defense-in-depth вместе с валидатором)."""
    value = ctx.inputs.get(field_name)
    if value is None:
        return None
    if not ctx.config.is_allowed(value):
        raise make_error(ctx, "path_not_allowed", path=value, field=field_name)
    if must_exist:
        resolved = ctx.config.resolve_allowed(value)
        if resolved is None or not resolved.exists():
            raise make_error(ctx, "constraints_unreadable", path=value, field=field_name)
    return value


def model_generate(ctx: ToolContext, deterministic: dict[str, Any]) -> Any:
    try:
        return ctx.backend.generate(ctx.spec.name, ctx.inputs, deterministic)
    except ModelUnavailable as exc:
        raise make_error(ctx, "model_unavailable", reason=str(exc)) from exc


def calibration_id(ctx: ToolContext) -> str:
    if ctx.backend.info.transport_mode == "stub":
        return "stub-calibration-v1"
    return "uncalibrated"
