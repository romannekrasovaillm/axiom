"""Реестры репозитория: спецификации tools, CONSTRAINTS.yaml (C-*), ARCHITECTURE-SPINE.md (AD-*)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_RULE_ID_RE = re.compile(r"^\s*-\s+id:\s*([A-Za-z]+-[0-9]+)\s*$")
_RULE_KEY_RE = re.compile(r"^\s+(name|type|severity|path|glob):\s*(.+?)\s*$")
_AD_HEADING_RE = re.compile(r"^##\s+(AD-[0-9]+):\s*(.+?)\s*$")
_AD_REF_RE = re.compile(r"\bAD-[0-9]+\b")


@dataclass
class Rule:
    rule_id: str
    name: str = ""
    value_type: str = ""
    severity: str = "medium"
    path: str = ""
    glob: str = ""


@dataclass
class Invariant:
    invariant_id: str
    title: str
    text: str


@dataclass
class ToolSpec:
    name: str
    version: str
    raw: dict[str, Any]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    validators: tuple[str, ...]
    validation: dict[str, Any]
    errors: dict[str, str]
    family: str

    @property
    def provenance_version(self) -> str:
        """provenance.tool_version требует X.Y без патча."""
        parts = self.version.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else self.version


@dataclass
class Registries:
    constraints: dict[str, Rule] = field(default_factory=dict)
    invariants: dict[str, Invariant] = field(default_factory=dict)
    tools: dict[str, ToolSpec] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def rule_ids(self) -> set[str]:
        return set(self.constraints)

    def invariant_ids(self) -> set[str]:
        return set(self.invariants)


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_constraints_yaml(text: str) -> dict[str, Rule]:
    """Разбирает плоский список constraints: (name/type/severity/path/glob).

    Полноценный YAML не нужен: реестр имеет фиксированную простую структуру,
    а лишняя зависимость закрытому контуру не нужна.
    """
    rules: dict[str, Rule] = {}
    current: Rule | None = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _RULE_ID_RE.match(line)
        if match:
            current = Rule(rule_id=match.group(1))
            rules[current.rule_id] = current
            continue
        if current is not None:
            key_match = _RULE_KEY_RE.match(line)
            if key_match:
                key, value = key_match.group(1), _unquote(key_match.group(2))
                if key == "name":
                    current.name = value
                elif key == "severity":
                    current.severity = value
                elif key == "type":
                    current.value_type = value
                elif key == "path":
                    current.path = value
                elif key == "glob":
                    current.glob = value
                continue
            if not line.startswith((" ", "\t")):
                current = None
    return rules


def parse_architecture_spine(text: str) -> dict[str, Invariant]:
    invariants: dict[str, Invariant] = {}
    current_id: str | None = None
    current_title = ""
    body: list[str] = []
    for line in text.splitlines():
        match = _AD_HEADING_RE.match(line)
        if match:
            if current_id is not None:
                invariants[current_id] = Invariant(current_id, current_title, "\n".join(body).strip())
            current_id, current_title, body = match.group(1), match.group(2), []
        elif current_id is not None:
            if line.startswith("## "):
                invariants[current_id] = Invariant(current_id, current_title, "\n".join(body).strip())
                current_id, current_title, body = None, "", []
            else:
                body.append(line)
    if current_id is not None:
        invariants[current_id] = Invariant(current_id, current_title, "\n".join(body).strip())
    return invariants


def load_tool_spec(path: Path) -> ToolSpec:
    raw = json.loads(path.read_text(encoding="utf-8"))
    validation = raw.get("validation", {})
    return ToolSpec(
        name=raw["name"],
        version=raw.get("tool_version", "1.0.0"),
        raw=raw,
        input_schema=raw["inputSchema"],
        output_schema=raw["outputSchema"],
        validators=tuple(validation.get("validators", ["schema"])),
        validation=validation,
        errors=raw.get("errors", {}),
        family=raw.get("family", "generative"),
    )


def load_registries(specs_dir: Path, repo_root: Path, tool_names: tuple[str, ...]) -> Registries:
    registries = Registries()
    constraints_path = repo_root / "CONSTRAINTS.yaml"
    if constraints_path.exists():
        registries.constraints = parse_constraints_yaml(
            constraints_path.read_text(encoding="utf-8")
        )
    else:
        registries.errors.append(f"CONSTRAINTS.yaml не найден: {constraints_path}")
    spine_path = repo_root / "ARCHITECTURE-SPINE.md"
    if spine_path.exists():
        registries.invariants = parse_architecture_spine(
            spine_path.read_text(encoding="utf-8")
        )
    else:
        registries.errors.append(f"ARCHITECTURE-SPINE.md не найден: {spine_path}")
    for name in tool_names:
        path = specs_dir / "mcp" / f"{name}.tool.json"
        registries.tools[name] = load_tool_spec(path)
    return registries


def extract_ad_refs(text: str) -> list[str]:
    seen: list[str] = []
    for match in _AD_REF_RE.findall(text or ""):
        if match not in seen:
            seen.append(match)
    return seen
