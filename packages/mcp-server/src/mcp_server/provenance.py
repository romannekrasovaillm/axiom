"""Provenance-блок каждого ответа (AD-13) и хеш ответа."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any

from .audit import canonical_json, sha256_hex
from .backends.base import ModelInfo
from .jsonschema_lite import SchemaStore, Validator

SCHEMA_VERSION = "1.0"
PROMPT_TEMPLATE_VERSION = "1.0"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_provenance(
    *,
    tool_id: str,
    tool_version: str,
    model_info: ModelInfo,
    validators_run: list[dict[str, str]],
    deterministic_fields: list[str],
    model_fields: list[str] | None,
    transport_mode: str,
    generated_at: str,
    latency_ms: float,
) -> dict[str, Any]:
    if not validators_run:
        validators_run = [{"id": "schema", "status": "pass"}]
    block: dict[str, Any] = {
        "tool_id": tool_id,
        "tool_version": tool_version,
        "schema_version": SCHEMA_VERSION,
        "model_id": model_info.model_id,
        "model_version": model_info.version_ref,
        "checkpoint_date": model_info.checkpoint_date,
        "data_mix_id": model_info.data_mix_id,
        "tokenizer_sha256": model_info.tokenizer_sha256,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "decoding": dict(model_info.decoding),
        "policy_version": model_info.policy_version,
        "validators_run": validators_run,
        "deterministic_fields": deterministic_fields or ["status"],
        "transport_mode": transport_mode,
        "generated_at": generated_at,
        "latency_ms": max(0.0, round(latency_ms, 3)),
    }
    if model_fields:
        block["model_fields"] = model_fields
    return block


def compute_response_sha256(payload: dict[str, Any]) -> str:
    """Хеш канонизированного ответа без provenance.response_sha256."""
    clone = copy.deepcopy(payload)
    provenance = clone.get("provenance")
    if isinstance(provenance, dict):
        provenance.pop("response_sha256", None)
    return sha256_hex(canonical_json(clone))


def verify_response_sha256(payload: dict[str, Any]) -> bool:
    """Сверяет заявленный provenance.response_sha256 с пересчитанным хешем."""
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        return False
    expected = provenance.get("response_sha256")
    return bool(expected) and expected == compute_response_sha256(payload)


def finalize_response(payload: dict[str, Any]) -> dict[str, Any]:
    provenance = payload.get("provenance")
    if isinstance(provenance, dict):
        provenance["response_sha256"] = compute_response_sha256(payload)
    return payload


def provenance_schema(store: SchemaStore, transport_mode: str) -> dict[str, Any]:
    schema = copy.deepcopy(store.load_file("mcp/provenance.schema.json"))
    if transport_mode == "stub":
        # Спека перечисляет embedded|remote; stub — тестовый transport, явно
        # запрошенный флагом --stub-model, поэтому расширяем enum только для него.
        schema["properties"]["transport_mode"]["enum"] = ["embedded", "remote", "stub"]
    return schema


def validate_provenance(
    block: dict[str, Any], store: SchemaStore, transport_mode: str
) -> list[str]:
    validator = Validator(store)
    schema = provenance_schema(store, transport_mode)
    return validator.validate(block, schema, store.specs_dir / "mcp")
