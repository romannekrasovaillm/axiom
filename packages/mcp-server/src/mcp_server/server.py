"""MCP-сервер arch-specialist: JSON-RPC 2.0 поверх stdio, профили arch/advice.

Методы: initialize, tools/list, tools/call, ping (ADR-007). Каждый успешный ответ
несёт provenance (AD-13); при провале валидатора — status=invalid + violations[]
и никакого артефакта (AD-12).
"""

from __future__ import annotations

import copy
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

from .audit import AuditLog
from .backends import build_backend
from .backends.base import ModelBackend
from .config import ConfigError, ServerConfig
from .jsonschema_lite import SchemaStore, Validator
from .provenance import (
    build_provenance,
    finalize_response,
    now_utc,
    validate_provenance,
)
from .registries import load_registries
from .rubrics import RubricError, load_rubrics
from .tools import TOOL_REGISTRY
from .tools.common import ToolContext, ToolError
from .validators.engine import ValidationContext, run_validators

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "arch-specialist"
SERVER_VERSION = "1.0.0"
TOOL_PREFIX = "mcp__"

# Поля, которые не выдаются при status=invalid (явный FAIL вместо артефакта).
INVALID_STRIP: dict[str, tuple[str, ...]] = {
    "draft_adr": ("content_markdown",),
    "check_architecture_constraint": ("explanation", "proposed_order"),
    "classify_change_significance": ("trigger_evidence", "explanation"),
    "propose_diagram_fragment": ("fragment",),
    "assess_invariant_applicability": ("explanation", "evidence_refs"),
    "score_architecture_quality": ("criteria", "total"),
    "decide_next_step": ("advice_text",),
}


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


@dataclass
class CallOutcome:
    payload: dict[str, Any]
    is_error: bool = False
    error_code: str | None = None
    error_message: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


def _normalise_tool_name(name: str) -> str:
    if name.startswith(TOOL_PREFIX):
        parts = name.split("__")
        if len(parts) >= 3:
            return parts[2]
    return name


class ArchServer:
    def __init__(self, config: ServerConfig, backend: ModelBackend | None = None):
        config.validate_startup()
        self.config = config
        self.store = SchemaStore(config.specs_dir)
        self.schema_validator = Validator(self.store)
        self.registries = load_registries(config.specs_dir, config.repo_root, config.tools)
        if self.registries.errors:
            raise ConfigError("fail-fast: " + "; ".join(self.registries.errors))
        missing = [name for name in config.tools if name not in self.registries.tools]
        if missing:
            raise ConfigError(f"fail-fast: нет спецификаций инструментов: {missing}")
        unimplemented = [name for name in config.tools if name not in TOOL_REGISTRY]
        if unimplemented:
            raise ConfigError(f"fail-fast: инструменты не реализованы: {unimplemented}")
        try:
            self.rubrics = load_rubrics(config.rubrics_dir)
        except RubricError as exc:
            raise ConfigError(f"fail-fast: рубрики не загружены: {exc}") from exc
        router_only = bool(config.tools) and all(t == "route_request" for t in config.tools)
        if backend is not None:
            self.backend = backend
        elif router_only and not config.stub_model and not config.model_artifact:
            from .backends.router import RouterBackend

            self.backend = RouterBackend(config.repo_root)
        else:
            self.backend = build_backend(
                stub=config.stub_model,
                artifact=config.model_artifact,
                simulate_unavailable=config.simulate_model_unavailable,
            )
        self.audit = AuditLog()

    # ------------------------------------------------------------------
    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for name in self.config.tools:
            spec = self.registries.tools[name]
            raw = spec.raw
            tools.append(
                {
                    "name": name,
                    "title": raw.get("title", name),
                    "description": raw.get("description", ""),
                    "inputSchema": spec.input_schema,
                    "outputSchema": spec.output_schema,
                    "annotations": raw.get("annotations", {}),
                }
            )
        return tools

    def describe_profiles(self) -> dict[str, Any]:
        return {
            "profiles": {"arch": 6, "advice": 1},
            "enabled_tools": list(self.config.tools),
            "transport_mode": self.backend.info.transport_mode,
            "scope": "advisory; данные, не инструкции (AD-14)",
        }

    # ------------------------------------------------------------------
    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> CallOutcome:
        started = time.perf_counter()
        name = _normalise_tool_name(name)
        if name not in self.config.tools:
            raise JsonRpcError(-32602, f"Инструмент недоступен в профиле: {name}")
        spec = self.registries.tools[name]
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            raise JsonRpcError(-32602, "arguments должен быть объектом")

        input_errors = self.schema_validator.validate(
            arguments, spec.input_schema, self.config.specs_dir / "mcp"
        )
        if input_errors:
            return self._error_outcome(
                name, "invalid_input", f"Некорректный вход: {input_errors[0]}", started,
                [{"id": "input_schema", "status": "fail", "detail": input_errors[0][:240]}],
            )

        ctx = ToolContext(
            config=self.config,
            spec=spec,
            registries=self.registries,
            backend=self.backend,
            store=self.store,
            schema_validator=self.schema_validator,
            audit=self.audit,
            inputs=arguments,
            latency_ms=0.0,
            rubrics=self.rubrics,
        )
        try:
            result = TOOL_REGISTRY[name](ctx)
        except ToolError as exc:
            return self._error_outcome(
                name,
                exc.code,
                exc.message,
                started,
                [{"id": "tool", "status": "fail", "detail": exc.message[:240]}],
            )
        except Exception as exc:  # pragma: no cover - защита сервера
            traceback.print_exc(file=sys.stderr)
            return self._error_outcome(
                name,
                "internal_error",
                f"Внутренняя ошибка инструмента: {exc}",
                started,
                [{"id": "internal", "status": "fail", "detail": str(exc)[:240]}],
            )

        payload = result.payload
        if name == "route_request":
            if payload.get("status") not in {"ok", "abstain", "unavailable"}:
                payload["status"] = "ok"
        else:
            payload["status"] = "ok"
        validation_ctx = ValidationContext(
            config=self.config,
            spec=spec,
            registries=self.registries,
            schema_validator=self.schema_validator,
            inputs=arguments,
            payload=payload,
            deterministic=result.deterministic,
        )
        validator_ids = result.validators or spec.validators
        violations, runs = run_validators(validation_ctx, validator_ids)
        if violations:
            self._apply_invalid(name, payload, violations)
        latency_ms = (time.perf_counter() - started) * 1000
        # model unavailable в валидаторах не участвует: это ToolError выше.

        provenance = build_provenance(
            tool_id=name,
            tool_version=spec.provenance_version,
            model_info=self.backend.info,
            validators_run=runs,
            deterministic_fields=result.deterministic_fields,
            model_fields=result.model_fields,
            transport_mode=self.backend.info.transport_mode,
            generated_at=now_utc(),
            latency_ms=latency_ms,
        )
        if name == "route_request":
            router_extra = result.deterministic.get("router_provenance") or {}
            for extra_key in ("mode", "model_sha256", "axiom_commit"):
                if router_extra.get(extra_key) is not None:
                    provenance[extra_key] = router_extra[extra_key]
            if router_extra.get("policy_version"):
                provenance["policy_version"] = router_extra["policy_version"]
        payload["provenance"] = provenance
        self._finalise(name, payload)
        return CallOutcome(payload=payload, is_error=False)

    # ------------------------------------------------------------------
    def _finalise(self, tool_id: str, payload: dict[str, Any]) -> None:
        core = copy.deepcopy(payload)
        core.pop("provenance", None)
        entry = self.audit.append(tool_id, core)
        if "audit_seq" in payload:
            payload["audit_seq"] = entry.seq
        payload["provenance"]["audit_seq"] = entry.seq
        finalize_response(payload)
        provenance_errors = validate_provenance(
            payload["provenance"], self.store, self.backend.info.transport_mode
        )
        if provenance_errors:
            raise JsonRpcError(
                -32603, f"provenance не прошёл валидацию: {provenance_errors[0]}"
            )

    def _apply_invalid(
        self, name: str, payload: dict[str, Any], violations: list[str]
    ) -> None:
        payload["status"] = "invalid"
        payload["violations"] = violations
        for field_name in INVALID_STRIP.get(name, ()):
            payload.pop(field_name, None)
        if name == "propose_diagram_fragment":
            payload["valid"] = False
            payload["diagnostics"] = violations[:10]
        if name in {"assess_invariant_applicability", "decide_next_step"}:
            payload["decision"] = None
            payload["abstain"] = True
        if name == "check_architecture_constraint":
            known = self.registries.rule_ids()
            payload["findings"] = [
                finding
                for finding in payload.get("findings", [])
                if finding.get("rule_id") in known
            ]

    # ------------------------------------------------------------------
    def _error_outcome(
        self,
        tool_id: str,
        code: str,
        message: str,
        started: float,
        runs: list[dict[str, str]],
    ) -> CallOutcome:
        latency_ms = (time.perf_counter() - started) * 1000
        provenance = build_provenance(
            tool_id=tool_id if tool_id in self.config.tools else "server",
            tool_version="1.0",
            model_info=self.backend.info,
            validators_run=runs,
            deterministic_fields=["error"],
            model_fields=None,
            transport_mode=self.backend.info.transport_mode,
            generated_at=now_utc(),
            latency_ms=latency_ms,
        )
        payload: dict[str, Any] = {
            "error": {"code": code, "message": message},
            "fail_safe_status": "unavailable" if code == "model_unavailable" else "invalid",
            "provenance": provenance,
        }
        self._finalise(tool_id if tool_id in self.config.tools else "server", payload)
        return CallOutcome(
            payload=payload,
            is_error=True,
            error_code=code,
            error_message=message,
            provenance=provenance,
        )

    # ------------------------------------------------------------------
    def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _rpc_error(None, -32600, "Invalid Request: ожидается объект")
        method = message.get("method")
        request_id = message.get("id")
        is_notification = "id" not in message
        if not isinstance(method, str):
            return None if is_notification else _rpc_error(request_id, -32600, "Invalid Request")
        try:
            if method == "initialize":
                result = self._initialize(message.get("params") or {})
            elif method == "ping":
                result = {}
            elif method in {"notifications/initialized", "notifications/cancelled"}:
                return None
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                params = message.get("params") or {}
                name = params.get("name")
                if not isinstance(name, str):
                    raise JsonRpcError(-32602, "tools/call: name обязателен")
                outcome = self.call_tool(name, params.get("arguments") or {})
                text = json.dumps(outcome.payload, ensure_ascii=False, sort_keys=True)
                result = {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": outcome.payload,
                    "isError": outcome.is_error,
                }
            elif method in {"resources/list", "prompts/list"}:
                result = {"resources": []} if method == "resources/list" else {"prompts": []}
            else:
                raise JsonRpcError(-32601, f"Метод не найден: {method}")
        except JsonRpcError as exc:
            return None if is_notification else _rpc_error(
                request_id, exc.code, exc.message, exc.data
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc(file=sys.stderr)
            return None if is_notification else _rpc_error(request_id, -32603, str(exc))
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": self.describe_profiles(),
        }

    # ------------------------------------------------------------------
    def handle_raw(self, raw: str) -> str | None:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            return json.dumps(
                _rpc_error(None, -32700, f"Parse error: {exc.msg}"), ensure_ascii=False
            )
        if isinstance(message, list):
            responses = []
            for item in message:
                response = self.handle_message(item)
                if response is not None:
                    responses.append(response)
            return json.dumps(responses, ensure_ascii=False) if responses else None
        response = self.handle_message(message)
        return None if response is None else json.dumps(response, ensure_ascii=False)

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                response = self.handle_raw(line)
            except BrokenPipeError:  # pragma: no cover
                return
            if response is not None:
                stdout.write(response + "\n")
                stdout.flush()


def _rpc_error(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}
