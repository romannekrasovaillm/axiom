"""Закрытый каталог инструментов: загрузка и валидация grammar-mcp-0.8.31.json."""

from __future__ import annotations

import hashlib
import json
import os
import re

DEFAULT_CATALOG_REL = "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
CATALOG_VERSION = "0.8.31"


class CatalogError(ValueError):
    """Каталог недоступен или невалиден: модель не может выбирать вне него."""


class ToolCallValidation:
    __slots__ = ("ok", "error", "detail")

    def __init__(self, ok: bool, error: str | None = None, detail: str | None = None):
        self.ok = ok
        self.error = error
        self.detail = detail


class Catalog:
    def __init__(
        self,
        *,
        path: Path,
        sha256: str,
        version: str,
        spine_version: str,
        tools: dict[str, dict[str, Any]] | None = None,
    ):
        self.path = path
        self.sha256 = sha256
        self.version = version
        self.spine_version = spine_version
        self.tools = tools if tools is not None else {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.tools)

    def has_tool(self, name: str) -> bool:
        return isinstance(name, str) and name in self.tools

    # --- версия ----------------------------------------------------------
    @staticmethod
    def version_aliases(value: str | None) -> set[str]:
        if value is None:
            return set()
        raw = str(value).strip()
        low = raw.lower()
        out = {raw, low}
        for prefix in ("grammar-mcp-", "grammar-", "mcp-", "spine "):
            if low.startswith(prefix):
                out.add(low[len(prefix):])
        # '0.8.31' / 'spine 0.8.31' — принимаем и с префиксом v
        if low.startswith("v") and re.match(r"^v[0-9]", low):
            out.add(low[1:])
        return out

    def check_version(self, catalog_version: str | None) -> bool:
        if catalog_version is None:
            return True
        aliases = self.version_aliases(catalog_version)
        expected = {self.version, CATALOG_VERSION, f"spine {self.version}", f"grammar-mcp-{self.version}"}
        return bool(aliases & {x.lower() for x in expected})

    # --- валидация вызова инструмента ------------------------------------
    def validate_call(self, name: Any, arguments: Any) -> ToolCallValidation:
        if not isinstance(name, str) or not name.strip():
            return ToolCallValidation(False, "invalid_output", "имя инструмента не строка")
        if name not in self.tools:
            return ToolCallValidation(False, "unknown_tool", f"инструмент {name!r} вне каталога {self.version}")
        if not isinstance(arguments, dict):
            return ToolCallValidation(False, "invalid_arguments", "arguments должен быть объектом")
        schema = self.tools[name].get("inputSchema") or {}
        errors = self._validate_object(arguments, schema, path="arguments")
        if errors:
            return ToolCallValidation(False, "invalid_arguments", "; ".join(errors)[:240])
        return ToolCallValidation(True)

    def _validate_object(self, value: dict[str, Any], schema: dict[str, Any], *, path: str) -> list[str]:
        errors: list[str] = []
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        additional = schema.get("additionalProperties", True)
        allow_none = False
        types = schema.get("type")
        if types is not None and not isinstance(types, list):
            types = [types]
        if types and "object" not in types:
            errors.append(f"{path}: ожидается тип {types[0]}")
            return errors
        for key in required:
            if key not in value:
                errors.append(f"{path}.{key}: обязательное поле отсутствует")
        if additional is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}.{key}: лишнее поле")
        for key, item in value.items():
            if key not in properties:
                continue
            errors.extend(self._validate_value(item, properties[key], path=f"{path}.{key}"))
        return errors

    def _validate_value(self, value: Any, schema: dict[str, Any], *, path: str) -> list[str]:
        errors: list[str] = []
        if value is None and schema.get("nullable"):
            return errors
        types = schema.get("type")
        if types is not None:
            allowed = types if isinstance(types, list) else [types]
            if not any(self._type_ok(value, item) for item in allowed):
                return [f"{path}: тип не соответствует {allowed}"]
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: значение вне enum")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{path}: меньше minimum")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{path}: больше maximum")
        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                errors.append(f"{path}: короче minLength")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                errors.append(f"{path}: длиннее maxLength")
            if "pattern" in schema and not re.search(schema["pattern"], value):
                errors.append(f"{path}: не соответствует pattern")
        if isinstance(value, dict):
            errors.extend(self._validate_object(value, schema, path=path))
        if isinstance(value, list):
            if "minItems" in schema and len(value) < schema["minItems"]:
                errors.append(f"{path}: меньше minItems")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                errors.append(f"{path}: больше maxItems")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for i, item in enumerate(value):
                    errors.extend(self._validate_value(item, item_schema, path=f"{path}[{i}]"))
        return errors

    @staticmethod
    def _type_ok(value: Any, expected: str) -> bool:
        if expected == "string":
            return isinstance(value, str)
        if expected == "boolean":
            return isinstance(value, bool)
        if expected == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "object":
            return isinstance(value, dict)
        if expected == "array":
            return isinstance(value, list)
        if expected == "null":
            return value is None
        return True

    # --- минимальные аргументы для инструмента каталога -------------------
    def default_arguments(self, name: str) -> dict[str, Any]:
        schema = (self.tools.get(name) or {}).get("inputSchema") or {}
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        args: dict[str, Any] = {}
        for key in required:
            prop = properties.get(key) or {}
            typ = prop.get("type")
            if isinstance(typ, list):
                typ = next((t for t in typ if t != "null"), None)
            if typ == "string":
                args[key] = "." if key in ("path", "cwd", "adr_dir", "constraints") else ""
            elif typ == "boolean":
                args[key] = False
            elif typ == "integer":
                args[key] = int(prop.get("minimum", 0))
            elif typ == "number":
                args[key] = float(prop.get("minimum", 0))
            elif typ == "array":
                args[key] = []
            elif typ == "object":
                args[key] = {}
            else:
                args[key] = None
        return args


def load_catalog(path: str | Path | None = None, *, repo_root: Path | None = None) -> Catalog:
    if path is None:
        root = os.fspath(repo_root) if repo_root is not None else os.getcwd()
        path = os.path.abspath(os.path.join(root, DEFAULT_CATALOG_REL))
    else:
        p = os.path.expanduser(os.fspath(path))
        if not os.path.isabs(p) and repo_root is not None:
            p = os.path.abspath(os.path.join(os.fspath(repo_root), p))
        path = p
    try:
        with open(path, "rb") as handle:
            raw_bytes = handle.read()
    except OSError as exc:
        raise CatalogError(f"каталог недоступен: {path}: {exc}") from exc
    sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"каталог не JSON: {path}: {exc}") from exc
    tools_raw = data.get("tools") if isinstance(data, dict) else None
    if not isinstance(tools_raw, list) or not tools_raw:
        raise CatalogError("каталог: отсутствует непустой список tools")
    tools: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(tools_raw):
        if not isinstance(item, dict):
            raise CatalogError(f"каталог: tools[{index}] не объект")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise CatalogError(f"каталог: tools[{index}].name отсутствует")
        if name in tools:
            raise CatalogError(f"каталог: дублирующийся инструмент {name!r}")
        schema = item.get("inputSchema")
        if not isinstance(schema, dict):
            raise CatalogError(f"каталог: у {name!r} нет inputSchema")
        tools[name] = item
    spine_version = str(data.get("spine_version") or f"spine {CATALOG_VERSION}")
    match = re.search(r"([0-9]+\.[0-9]+\.[0-9]+)", spine_version)
    version = match.group(1) if match else CATALOG_VERSION
    if version != CATALOG_VERSION:
        raise CatalogError(
            f"каталог {path.name}: версия {version!r}, ожидается {CATALOG_VERSION!r}"
        )
    return Catalog(
        path=path,
        sha256=sha,
        version=version,
        spine_version=spine_version,
        tools=tools,
    )


__all__ = [
    "CATALOG_VERSION",
    "Catalog",
    "CatalogError",
    "DEFAULT_CATALOG_REL",
    "ToolCallValidation",
    "load_catalog",
]
