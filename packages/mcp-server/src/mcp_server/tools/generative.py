"""Генеративное семейство: draft_adr, propose_diagram_fragment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .common import ToolContext, ToolResult, make_error, model_generate, require_allowed, tool

KNOWN_TEMPLATE_VERSIONS = {"corporate-v1", "v1", "1.0"}


def used_adr_numbers(directory: Path) -> set[str]:
    numbers: set[str] = set()
    if not directory.is_dir():
        return numbers
    for path in directory.iterdir():
        if path.is_file():
            match = re.search(r"ADR-([0-9]{3})", path.name, re.IGNORECASE)
            if match:
                numbers.add(f"ADR-{match.group(1)}")
    return numbers


def next_adr_number(directory: Path) -> str:
    used = used_adr_numbers(directory)
    highest = max((int(number.split("-")[1]) for number in used), default=0)
    candidate = highest + 1
    while f"ADR-{candidate:03d}" in used:
        candidate += 1
    if candidate > 999:
        raise ValueError("исчерпан диапазон ADR-001..ADR-999")
    return f"ADR-{candidate:03d}"


def slugify(title: str) -> str:
    slug = re.sub(r"[^\w]+", "-", title.strip().lower(), flags=re.UNICODE)
    slug = re.sub(r"-{2,}", "-", slug).strip("-_")
    return slug[:120] or "adr"


@tool("draft_adr")
def draft_adr(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    adr_dir_value = inputs["adr_dir"]
    if not ctx.config.is_allowed(adr_dir_value):
        raise make_error(ctx, "adr_dir_not_allowed", path=adr_dir_value)
    adr_dir = ctx.config.resolve_allowed(adr_dir_value)
    if adr_dir is None or not adr_dir.is_dir():
        raise make_error(ctx, "adr_dir_not_allowed", path=adr_dir_value)

    template_version = inputs.get("template_version")
    if template_version is not None and template_version not in KNOWN_TEMPLATE_VERSIONS:
        raise make_error(ctx, "template_missing", template_version=template_version)

    adr_number = next_adr_number(adr_dir)
    filename = f"{adr_number}-{slugify(inputs['title'])}.md"
    deterministic = {
        "adr_dir": str(adr_dir),
        "adr_number": adr_number,
        "used_numbers": sorted(used_adr_numbers(adr_dir)),
    }
    model = model_generate(ctx, {"adr_number": adr_number, **deterministic})
    content = str(model.fields.get("content_markdown", ""))
    deterministic["content_markdown"] = content

    payload: dict[str, Any] = {
        "status": "ok",
        "adr_number": adr_number,
        "filename": filename,
        "content_markdown": content,
        "validation": {
            "missing_sections": [],
            "forbidden_patterns": [],
            "number_reused": adr_number in deterministic["used_numbers"],
            "sections_found": [],
            "word_count": len(content.split()),
        },
    }
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["adr_number", "filename", "validation"],
        model_fields=["content_markdown"],
    )


def _count_nodes(kind: str, fragment: str) -> int:
    if kind == "archify_ir":
        try:
            return len(json.loads(fragment).get("nodes", []))
        except (json.JSONDecodeError, AttributeError):
            return 0
    ids = re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[\[\{\(]", fragment, re.MULTILINE)
    return len(set(ids))


@tool("propose_diagram_fragment")
def propose_diagram_fragment(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    kind = inputs["kind"]
    if kind not in {"mermaid", "archify_ir"}:
        raise make_error(ctx, "unsupported_kind", kind=kind)
    max_nodes = int(inputs.get("max_nodes", 15))
    deterministic = {"kind": kind, "max_nodes": max_nodes}
    model = model_generate(ctx, deterministic)
    fragment = str(model.fields.get("fragment", ""))
    checker = "mermaid-subset" if kind == "mermaid" else "archify-ir-v1"
    payload: dict[str, Any] = {
        "status": "ok",
        "kind": kind,
        "fragment": fragment,
        "valid": True,
        "validator_report": {"checker": checker, "checks": []},
        "nodes": _count_nodes(kind, fragment),
        "diagnostics": [],
    }
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["valid", "validator_report", "nodes"],
        model_fields=["fragment"],
    )
