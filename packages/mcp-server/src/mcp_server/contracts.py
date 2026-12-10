"""Контракты инструментов: specs/mcp/*.tool.json — единственный источник схем (AD-12).

Копий схем в пакетах нет (AD-18). `$ref: provenance.schema.json` разрешается
относительно каталога specs/mcp.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema

TOOL_NAMES = (
    "classify_change_significance",
    "assess_invariant_applicability",
    "check_architecture_constraint",
    "score_architecture_quality",
    "draft_adr",
    "propose_diagram_fragment",
)
ADVICE_TOOLS = ("decide_next_step",)
DECISION_TOOLS = (
    "classify_change_significance",
    "assess_invariant_applicability",
    "check_architecture_constraint",
    "score_architecture_quality",
    "decide_next_step",
)


class ContractError(ValueError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def specs_dir() -> Path:
    return repo_root() / "specs" / "mcp"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_tool_spec(name: str) -> dict:
    path = specs_dir() / f"{name}.tool.json"
    if not path.is_file():
        raise ContractError(f"нет контракта инструмента: {path}")
    return load_json(path)


def load_provenance_schema() -> dict:
    return load_json(specs_dir() / "provenance.schema.json")


def all_tool_specs() -> dict[str, dict]:
    return {name: load_tool_spec(name) for name in TOOL_NAMES + ADVICE_TOOLS}


def _resolver(schema: dict, transport_mode: str | None = None) -> jsonschema.RefResolver:
    provenance = load_provenance_schema()
    if transport_mode == "stub":
        # stub — тестовый транспорт, включаемый только явным --stub-model;
        # сервер расширяет enum так же в provenance.provenance_schema.
        provenance = copy.deepcopy(provenance)
        provenance.setdefault("properties", {}).setdefault("transport_mode", {})["enum"] = [
            "embedded",
            "remote",
            "stub",
        ]
    base = specs_dir().as_uri() + "/"
    return jsonschema.RefResolver(
        base_uri=base,
        referrer=schema,
        store={
            "provenance.schema.json": provenance,
            base + "provenance.schema.json": provenance,
        },
    )


def validate_instance(instance: Any, schema: dict, transport_mode: str | None = None) -> None:
    """Валидация по схеме из specs/mcp; при ошибке — ContractError (не мягкое предупреждение)."""
    try:
        jsonschema.validate(instance, schema, resolver=_resolver(schema, transport_mode))
    except jsonschema.ValidationError as exc:
        raise ContractError(f"{exc.message} (path={list(exc.absolute_path)})") from exc


def validate_input(name: str, arguments: dict) -> dict:
    spec = load_tool_spec(name)
    validate_instance(arguments, spec["inputSchema"])
    return spec


def validate_output(name: str, response: dict) -> dict:
    spec = load_tool_spec(name)
    transport_mode = (response.get("provenance") or {}).get("transport_mode")
    validate_instance(response, spec["outputSchema"], transport_mode=transport_mode)
    return spec


def validate_provenance(provenance: dict) -> None:
    validate_instance(
        provenance,
        load_provenance_schema(),
        transport_mode=provenance.get("transport_mode"),
    )
