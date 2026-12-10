"""Минимальный JSON Schema (2020-12) валидатор на stdlib.

Покрывает подмножество, используемое specs/: type, enum, const, pattern, format,
required, properties, additionalProperties, propertyNames, items, oneOf/allOf/if-then,
$ref (локальные, относительные файлы и https://jev-slm.local/specs/...).
Зависимостей нет намеренно: сервер должен подниматься в закрытом контуре.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

SPEC_URL_PREFIX = "https://jev-slm.local/specs/"


class SchemaStore:
    def __init__(self, specs_dir: Path):
        self.specs_dir = Path(specs_dir).resolve()
        self._cache: dict[Path, Any] = {}

    def load_path(self, path: Path) -> Any:
        path = Path(path).resolve()
        if path not in self._cache:
            self._cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._cache[path]

    def load_file(self, name: str) -> Any:
        return self.load_path(self.specs_dir / name)

    def resolve_ref(self, ref: str, base_dir: Path) -> tuple[Any, Path]:
        if ref.startswith("#"):
            raise ValueError("локальная ссылка разрешается от корневого документа")
        if ref.startswith(SPEC_URL_PREFIX):
            rel = ref[len(SPEC_URL_PREFIX):]
            path = self.specs_dir / rel
        else:
            path = (base_dir / ref)
        path = path.resolve()
        if not path.exists():
            raise ValueError(f"$ref не найден: {ref}")
        return self.load_path(path), path.parent


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})?$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _format_ok(value: str, fmt: str) -> bool:
    try:
        if fmt == "date":
            return bool(_DATE_RE.match(value))
        if fmt == "date-time":
            if not _DATETIME_RE.match(value):
                return False
            datetime.fromisoformat(value.replace("Z", "+00:00").replace("z", "+00:00"))
            return True
        if fmt == "uuid":
            return bool(_UUID_RE.match(value))
    except ValueError:
        return False
    return True


def _lookup_pointer(root: Any, pointer: str) -> Any:
    node = root
    for part in pointer.lstrip("#/").split("/"):
        if part == "":
            continue
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


class Validator:
    def __init__(self, store: SchemaStore):
        self.store = store

    def validate(self, instance: Any, schema: Any, base_dir: Path | None = None) -> list[str]:
        errors: list[str] = []
        self._validate(instance, schema, "$", errors, schema, base_dir or self.store.specs_dir, 0)
        return errors

    def validate_file(self, instance: Any, path: Path) -> list[str]:
        schema = self.store.load_path(path)
        return self.validate(instance, schema, Path(path).resolve().parent)

    # ------------------------------------------------------------------
    def _validate(
        self,
        value: Any,
        schema: Any,
        path: str,
        errors: list[str],
        root: Any,
        base_dir: Path,
        depth: int,
    ) -> None:
        if depth > 64 or not isinstance(schema, dict):
            return
        if "$ref" in schema:
            ref = schema["$ref"]
            try:
                if ref.startswith("#"):
                    target = _lookup_pointer(root, ref)
                    self._validate(value, target, path, errors, root, base_dir, depth + 1)
                else:
                    target, new_base = self.store.resolve_ref(ref, base_dir)
                    self._validate(value, target, path, errors, target, new_base, depth + 1)
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                errors.append(f"{path}: unresolved $ref {ref!r}: {exc}")
                return
            rest = {k: v for k, v in schema.items() if k != "$ref"}
            if rest:
                self._validate(value, rest, path, errors, root, base_dir, depth + 1)
            return

        if "type" in schema:
            expected = schema["type"]
            types = expected if isinstance(expected, list) else [expected]
            if not any(_type_ok(value, t) for t in types):
                errors.append(f"{path}: ожидается тип {expected}, получено {type(value).__name__}")
                return
        if "const" in schema and not _equal(value, schema["const"]):
            errors.append(f"{path}: значение должно быть {schema['const']!r}")
        if "enum" in schema and not any(_equal(value, item) for item in schema["enum"]):
            errors.append(f"{path}: значение {value!r} не из enum {schema['enum']!r}")

        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                errors.append(f"{path}: длина {len(value)} < minLength {schema['minLength']}")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                errors.append(f"{path}: длина {len(value)} > maxLength {schema['maxLength']}")
            if "pattern" in schema:
                try:
                    if re.search(schema["pattern"], value) is None:
                        errors.append(f"{path}: не соответствует pattern {schema['pattern']!r}")
                except re.error as exc:  # pragma: no cover - защита от битых спек
                    errors.append(f"{path}: invalid pattern: {exc}")
            if "format" in schema and not _format_ok(value, schema["format"]):
                errors.append(f"{path}: неверный формат {schema['format']}")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{path}: {value} < minimum {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{path}: {value} > maximum {schema['maximum']}")

        if isinstance(value, dict):
            self._validate_object(value, schema, path, errors, root, base_dir, depth)
        if isinstance(value, list):
            self._validate_array(value, schema, path, errors, root, base_dir, depth)

        if "oneOf" in schema:
            matches = 0
            for sub in schema["oneOf"]:
                local: list[str] = []
                self._validate(value, sub, path, local, root, base_dir, depth + 1)
                if not local:
                    matches += 1
            if matches != 1:
                errors.append(f"{path}: oneOf совпал {matches} раз(а), ожидается ровно 1")
        if "anyOf" in schema:
            local = []
            for sub in schema["anyOf"]:
                if not self._would_fail(value, sub, root, base_dir, depth):
                    break
            else:
                errors.append(f"{path}: ни одна ветка anyOf не подошла")
        if "allOf" in schema:
            for sub in schema["allOf"]:
                self._validate(value, sub, path, errors, root, base_dir, depth + 1)
        if "if" in schema:
            if not self._would_fail(value, schema["if"], root, base_dir, depth):
                if "then" in schema:
                    self._validate(value, schema["then"], path, errors, root, base_dir, depth + 1)
            elif "else" in schema:
                self._validate(value, schema["else"], path, errors, root, base_dir, depth + 1)

    def _would_fail(self, value: Any, schema: Any, root: Any, base_dir: Path, depth: int) -> bool:
        local: list[str] = []
        self._validate(value, schema, "$", local, root, base_dir, depth + 1)
        return bool(local)

    def _validate_object(
        self, value: dict, schema: dict, path: str, errors: list[str], root: Any, base_dir: Path, depth: int
    ) -> None:
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(f"{path}: {len(value)} свойств < minProperties {schema['minProperties']}")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: {len(value)} свойств > maxProperties {schema['maxProperties']}")
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: отсутствует обязательное поле {name!r}")
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            child = f"{path}.{key}"
            if key in properties:
                self._validate(item, properties[key], child, errors, root, base_dir, depth + 1)
            elif additional is False:
                errors.append(f"{path}: недопустимое поле {key!r}")
            elif isinstance(additional, dict):
                self._validate(item, additional, child, errors, root, base_dir, depth + 1)
        if "propertyNames" in schema:
            for key in value:
                local: list[str] = []
                self._validate(key, schema["propertyNames"], f"{path}.<key>", local, root, base_dir, depth + 1)
                errors.extend(local)

    def _validate_array(
        self, value: list, schema: dict, path: str, errors: list[str], root: Any, base_dir: Path, depth: int
    ) -> None:
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: {len(value)} элементов < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: {len(value)} элементов > maxItems {schema['maxItems']}")
        items = schema.get("items")
        if isinstance(items, dict):
            for index, item in enumerate(value):
                self._validate(item, items, f"{path}[{index}]", errors, root, base_dir, depth + 1)


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right
