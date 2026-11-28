#!/usr/bin/env python3
"""OpenAI-совместимый фасад pocket-модели AXIOM (ADR-075, пакет H2).

Сервер принимает ``POST /v1/chat/completions``, переводит нативные ``tools[]``
в плоский текстовый каталог системного промпта и разбирает ответ модели
``<tool_call>{"name": ..., "args"|"arguments": {...}}</tool_call>`` обратно в
``tool_calls`` OpenAI-формата.  Неразобранный вызов — fail-closed: ``tool_calls``
пуст, текст уходит как есть (харнесс увидит «модель не вызвала инструмент», а
не выдуманный вызов).

Границы (ADR-075):

* stdlib на импорте — JAX/Orbax и ``net/*`` грузятся **лениво**, только при
  фактической загрузке чекпоинта; тесты и ``--stub`` идут без JAX;
* ``stream=true`` → 200 ``text/event-stream``: одноразовая SSE-лента
  (чанк delta, чанк finish_reason, чанк usage при
  ``stream_options.include_usage=true``, терминатор ``data: [DONE]``);
  ``stream`` отсутствует или ``false`` — прежний JSON ``chat.completion``;
  вход длиннее ``--max-len`` → 400 ``context_overflow`` (обрезки нет);
  чекпоинт не загружен → 503 ``model_not_loaded``; битый JSON или
  невалидный запрос → 400 ``invalid_request``;
* ``seed`` из тела запроса, без него — CLI-значение (по умолчанию пин 1337);
  фактический seed возвращается в теле (``x_axiom_seed``) и заголовках
  ``x-axiom-seed``/``x_axiom_seed``;
* раскладка промпта — ``chat-v1`` (ADR-083): ``--prompt-format tokens``
  (умолчание CLI) кодирует ``env.role_prompt.build_prompt_ids`` — BOS,
  ``<|role|>content<EOS>`` на каждый ход, ``<|assistant|>``;
  ``--prompt-format text`` — прежний побайтовый ``build_prompt``
  (``<|system|>…<|user|>…<|assistant|>``); каталог инструментов — явная
  часть системного промпта **до** токенизации (``prepare_messages``);
* контракт выхода роли — ``--decode-guard {none,r9,r4,r2}`` (ADR-082 §2):
  грамматика JSON по схеме роли маскирует токены через ``ban_fn`` декодера,
  после закрытия объекта разрешён только ``eos``; ``--no-repeat-ngram``
  (по умолчанию 4 при включённом guard) и ``--role-max-tokens`` дополняют
  режим; при ``--stub`` guard недоступен (400 ``invalid_request``).

CLI::

    python3 env/pocket_server.py --config-path net/config-arch195m.json \\
        --ckpt PATH --tokenizer-dir DIR --host 127.0.0.1 --port 8099 \\
        --seed 1337 [--max-len 8192] [--prompt-format tokens|text] \\
        [--decode-guard none|r9|r4|r2] [--no-repeat-ngram N] \\
        [--role-max-tokens N] [--schema PATH] [--stub]

``--stub`` подменяет генератор детерминированной заглушкой: эхо последнего
user-сообщения и ``<tool_call>`` при наличии ``tools[]``.  Тесты пакета H2
используют только этот режим (без JAX/чекпоинта).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

#: Имя модели в контракте OpenAI (health/models/ответ чата).
MODEL_NAME = "axiom-arch-slice"

#: Пиннутый сид детерминизма по умолчанию (ADR-075).
DEFAULT_SEED = 1337

#: Честный предел контекста среза (ADR-075 п.5).
DEFAULT_MAX_LEN = 8192

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8099
DEFAULT_MAX_TOKENS = 512

#: Корень репозитория: ``env/`` лежит в нём; путь не зависит от cwd.
REPO_ROOT = Path(__file__).resolve().parents[1]

RENDERS = ("none", "compact-v1")


def _load_role_renderer():
    """Единый рендерер compact-v1 — ``tools/role_render.py`` (данные/эвал/фасад)."""
    import importlib.util

    path = REPO_ROOT / "tools" / "role_render.py"
    if not path.is_file():
        raise RuntimeError(f"нет рендерера {path}: --render compact-v1 недоступен")
    spec = importlib.util.spec_from_file_location("axiom_role_render", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_role_prompt() -> Any:
    """Загрузить ``env/role_prompt.py`` в любом режиме импорта.

    Фасад живёт в трёх режимах: пакетный импорт (``env.pocket_server``),
    прямой запуск скриптом (``python3 env/pocket_server.py``) и загрузка по
    пути в тестах (``importlib``) — канон раскладки обязан найтись во всех.
    """
    try:
        from env import role_prompt as module  # пакетный импорт

        return module
    except ImportError:
        pass
    try:
        import role_prompt as module  # прямой запуск скриптом

        return module
    except ImportError:
        pass
    import importlib.util

    path = Path(__file__).resolve().with_name("role_prompt.py")
    spec = importlib.util.spec_from_file_location("pocket_role_prompt", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"не найден env/role_prompt.py: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("pocket_role_prompt", module)
    spec.loader.exec_module(module)
    return module


_role_prompt = _load_role_prompt()
CHAT_LAYOUT = _role_prompt.CHAT_LAYOUT
build_prompt_ids = _role_prompt.build_prompt_ids
prepare_messages = _role_prompt.prepare_messages
render_tool_catalog = _role_prompt.render_tool_catalog
tokenizer_special_ids = _role_prompt.tokenizer_special_ids

#: Режимы контракта выхода роли; ``none`` — прежнее поведение побайтово.
GUARD_ROLES = ("none", "r9", "r4", "r2")

#: Запрет повтора n-граммы по умолчанию при включённом guard (ADR-082 §2).
DEFAULT_NO_REPEAT_NGRAM = 4

#: Потолок длины ответа роли, если ``--role-max-tokens`` не задан.
DEFAULT_ROLE_MAX_TOKENS = 512

#: Ровно один блок вызова; DOTALL — JSON может занимать несколько строк.
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

#: Роли сообщений, которые модель знает как теги промпта.
_ALLOWED_ROLES = ("system", "user", "assistant", "tool")


class PocketError(Exception):
    """Отказ с HTTP-статусом и машинным кодом (``error.code``)."""

    def __init__(self, status: int, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.status = status
        self.code = code
        self.message = message or code


def approx_tokens(text: str) -> int:
    """Правило среза: ``len(text)//4`` по UTF-8, минимум 1 (H1 §1)."""
    return max(1, (len(str(text).encode("utf-8")) + 3) // 4)


# ---------------------------------------------------------------------------
# Промпт и мост tools[] ↔ <tool_call>
# ---------------------------------------------------------------------------


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    """Проверить ``tools[]`` и оставить только поля контракта (fail-closed)."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise PocketError(400, "invalid_request", "tools[] должен быть списком")
    normalized: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise PocketError(
                400, "invalid_request", f"tools[{index}] должен быть объектом"
            )
        function = tool.get("function")
        if not isinstance(function, dict):
            raise PocketError(
                400,
                "invalid_request",
                f"tools[{index}] без объекта function (контракт function.name)",
            )
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise PocketError(
                400, "invalid_request", f"tools[{index}].function.name пуст"
            )
        entry: dict[str, Any] = {"name": name}
        if "description" in function:
            entry["description"] = function["description"]
        if "parameters" in function:
            entry["parameters"] = function["parameters"]
        normalized.append({"type": "function", "function": entry})
    return normalized


def build_prompt(messages: list[dict[str, Any]], tools: Any = None) -> str:
    """Прежний текстовый промпт ``<|role|>content`` + assistant-тег (legacy).

    Каталог ``tools[]`` дописывается в системное сообщение (первое, если оно
    есть; иначе вставляется синтетическое system-сообщение в начало) — той же
    ``prepare_messages``, что и у токенной раскладки, поэтому ``text`` и
    ``tokens`` видят одинаковые ходы.  Живёт до 2027-01-31 как регресс
    ``--prompt-format text`` (ADR-083, решение 4).
    """
    prepared = prepare_messages(messages, normalize_tools(tools))
    parts = [f"<|{item['role']}|>{item['content']}" for item in prepared]
    parts.append("<|assistant|>")
    return "\n".join(parts)


def parse_tool_call(text: str) -> Optional[dict[str, Any]]:
    """Разобрать ровно один ``<tool_call>`` в объект ``tool_calls[0]``.

    Возврат ``None`` — любой отказ (нет блока, блоков не ровно один, битый
    JSON, пустое имя, аргументы не объект): fail-closed, без догадок.
    """
    matches = _TOOL_CALL_RE.findall(text)
    if len(matches) != 1:
        return None
    try:
        payload = json.loads(matches[0].strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        args = payload["args"] if "args" in payload else payload["arguments"]
    except KeyError:
        return None
    if not isinstance(args, dict):
        return None
    arguments = json.dumps(
        args, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    call_id = "call_" + hashlib.sha256(
        (name + "\n" + arguments).encode("utf-8")
    ).hexdigest()[:8]
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def compose_message(text: str, had_tools: bool) -> tuple[dict[str, Any], str]:
    """Сообщение ассистента и ``finish_reason`` по тексту генерации."""
    call = parse_tool_call(text)
    # Разобранный вызов НЕ остаётся в content: иначе харнесс получит
    # одновременно tool_calls и тот же вызов прозой, отдаст прозу в историю
    # следующего запроса (OutMessage.content сериализуется всегда) — модель
    # увидит собственный вызов дважды, а в чате появится служебный JSON.
    # Стрипается ровно распознанный блок; нераспознанный (fail-closed) остаётся.
    visible = text
    if call is not None:
        visible = _TOOL_CALL_RE.sub("", text).strip()
    message: dict[str, Any] = {"role": "assistant", "content": visible}
    if call is not None:
        message["tool_calls"] = [call]
    elif had_tools:
        # Мост активен, но вызов не разобран — явный пустой список (fail-closed).
        message["tool_calls"] = []
    return message, ("tool_calls" if call is not None else "stop")


# ---------------------------------------------------------------------------
# Контракт выхода роли: грамматика JSON по схеме + no-repeat (ADR-082 §2)
# ---------------------------------------------------------------------------

#: Конверт tool-call: при ``tools[]`` грамматика R2 говорит его байтами.
TOOL_CALL_OPEN = b"<tool_call>"
TOOL_CALL_CLOSE = b"</tool_call>"

_WS_BYTES = frozenset(b" \t\r\n")
_DIGIT_BYTES = frozenset(b"0123456789")
_JSON_KINDS = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

#: Встроенные схемы ответа ролей — копия ``$defs`` из role-sft-v1.schema.json.
_BUILTIN_ROLE_SCHEMAS: dict[str, dict[str, Any]] = {
    "r9": {
        "type": "object",
        "required": [
            "status",
            "assumptions",
            "open_questions",
            "conflicts_with_prior_decisions",
        ],
        "additionalProperties": False,
        "properties": {
            "status": {"enum": ["complete", "partial", "blocked"]},
            "assumptions": {"type": "array", "items": {"type": "string"}},
            "open_questions": {"type": "array", "items": {"type": "string"}},
            "conflicts_with_prior_decisions": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    },
    "r4": {
        "type": "array",
        "items": {
            "type": "object",
            "required": [
                "finding_id",
                "file",
                "line",
                "quote",
                "ru_comment",
                "severity",
            ],
            "additionalProperties": False,
            "properties": {
                "finding_id": {"type": "string"},
                "file": {"type": "string"},
                "line": {"type": "integer"},
                "quote": {"type": "string"},
                "ru_comment": {"type": "string"},
                "severity": {"enum": ["info", "warn", "error"]},
            },
        },
    },
    "r2": {
        "anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "required": ["name", "arguments"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
            },
        ]
    },
}


class _SchemaNode:
    """Узел скомпилированной JSON-схемы (тип, свойства, enum, элементы)."""

    __slots__ = (
        "kind",
        "props",
        "required",
        "additional",
        "enum",
        "items",
        "nullable",
    )

    def __init__(
        self,
        kind: str,
        *,
        props: Optional[dict[str, int]] = None,
        required: tuple[str, ...] = (),
        additional: bool = True,
        enum: Optional[tuple[str, ...]] = None,
        items: Optional[int] = None,
        nullable: bool = False,
    ) -> None:
        self.kind = kind
        self.props = props or {}
        self.required = required
        self.additional = additional
        self.enum = enum
        self.items = items
        self.nullable = nullable

    def clone(self, *, nullable: bool) -> "_SchemaNode":
        return _SchemaNode(
            self.kind,
            props=self.props,
            required=self.required,
            additional=self.additional,
            enum=self.enum,
            items=self.items,
            nullable=nullable,
        )


def _compile_schema(
    schema: Optional[Mapping[str, Any]], *, role: Optional[str] = None
) -> tuple[list[_SchemaNode], int, int]:
    """Скомпилировать JSON-схему в узлы грамматики: ``(узлы, корень, any)``.

    Поддержан рабочий набор схем ролей (ADR-082 §2): тип, ``properties`` +
    ``additionalProperties``, ``required``, ``enum`` строк, ``items``,
    ``anyOf``/``oneOf`` с ``null`` и ``$ref`` на ``#/$defs/...``.  Остальные
    ключи (``pattern``, ``minLength``…) грамматику не меняют — их проверяет
    механический оракул роли, а не декодер.
    """
    if not isinstance(schema, Mapping):
        schema = _BUILTIN_ROLE_SCHEMAS.get(role or "", {})
    document: Mapping[str, Any] = schema
    root_schema: Mapping[str, Any] = schema
    if (
        isinstance(schema, Mapping)
        and "type" not in schema
        and "properties" not in schema
        and "anyOf" not in schema
        and "oneOf" not in schema
        and "$ref" not in schema
    ):
        defs = schema.get("$defs") if isinstance(schema, Mapping) else None
        if isinstance(defs, Mapping) and role and isinstance(defs.get(role), Mapping):
            # Файл role-sft-v1.schema.json: ответ роли лежит в $defs/<role>.
            root_schema = defs[role]  # type: ignore[assignment]

    nodes: list[_SchemaNode] = []
    any_index: Optional[int] = None

    def add(node: _SchemaNode) -> int:
        nodes.append(node)
        return len(nodes) - 1

    def ensure_any() -> int:
        nonlocal any_index
        if any_index is None:
            any_index = add(_SchemaNode("any"))
        return any_index

    def resolve_ref(ref: Any) -> Optional[Mapping[str, Any]]:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return None
        target: Any = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                return None
            target = target[part]
        return target if isinstance(target, Mapping) else None

    def compile_node(spec: Any) -> int:
        if not isinstance(spec, Mapping):
            return ensure_any()
        ref = spec.get("$ref")
        if ref is not None:
            target = resolve_ref(ref)
            return compile_node(target) if target is not None else ensure_any()
        alternative = spec.get("anyOf") or spec.get("oneOf")
        if isinstance(alternative, list):
            nullable = any(
                isinstance(item, Mapping) and item.get("type") == "null"
                for item in alternative
            )
            options = [
                item
                for item in alternative
                if not (isinstance(item, Mapping) and item.get("type") == "null")
            ]
            if len(options) == 1:
                index = compile_node(options[0])
            else:
                index = ensure_any()
            if nullable:
                index = add(nodes[index].clone(nullable=True))
            return index
        raw_kind = spec.get("type")
        nullable = False
        if isinstance(raw_kind, list):
            nullable = "null" in raw_kind
            kinds = [kind for kind in raw_kind if kind != "null"]
            raw_kind = kinds[0] if len(kinds) == 1 else "any"
        enum = spec.get("enum")
        enum_values: Optional[tuple[str, ...]] = None
        if isinstance(enum, list) and all(isinstance(value, str) for value in enum):
            enum_values = tuple(str(value) for value in enum)
        if raw_kind in _JSON_KINDS:
            kind = str(raw_kind)
        elif enum_values is not None:
            kind = "string"
        else:
            kind = "any"
        if enum_values is not None:
            kind = "string"
        if kind == "object":
            raw_props = spec.get("properties")
            props: dict[str, int] = {}
            if isinstance(raw_props, Mapping):
                for name, sub in raw_props.items():
                    props[str(name)] = compile_node(sub)
            additional = spec.get("additionalProperties", True)
            additional = True if isinstance(additional, Mapping) else bool(additional)
            raw_required = spec.get("required")
            required = tuple(
                str(name)
                for name in (raw_required if isinstance(raw_required, list) else [])
                if isinstance(name, str)
            )
            return add(
                _SchemaNode(
                    "object",
                    props=props,
                    required=required,
                    additional=additional,
                    nullable=nullable,
                )
            )
        if kind == "array":
            items = compile_node(spec.get("items")) if isinstance(
                spec.get("items"), Mapping
            ) else ensure_any()
            return add(_SchemaNode("array", items=items, nullable=nullable))
        if kind == "string":
            return add(
                _SchemaNode("string", enum=enum_values, nullable=nullable)
            )
        return add(_SchemaNode(kind, nullable=nullable))

    root = compile_node(root_schema)
    any_idx = ensure_any()
    return nodes, root, any_idx


class _TrieNode:
    """Узел байтового префиксного дерева словаря токенов."""

    __slots__ = ("children", "ends", "all_ids", "uid")

    def __init__(self, uid: int) -> None:
        self.children: dict[int, "_TrieNode"] = {}
        self.ends: list[int] = []
        self.all_ids: list[int] = []
        self.uid = uid


def _build_byte_trie(
    token_bytes: Callable[[int], bytes], vocab_size: int, eos_id: int
) -> _TrieNode:
    """Префиксное дерево ``id -> байты`` без ``eos`` (его ведёт грамматика)."""
    root = _TrieNode(0)
    counter = 1
    for token_id in range(int(vocab_size)):
        if token_id == int(eos_id):
            continue
        data = token_bytes(token_id) or b""
        if not data:
            continue
        node = root
        for byte in data:
            child = node.children.get(byte)
            if child is None:
                child = _TrieNode(counter)
                counter += 1
                node.children[byte] = child
            child.all_ids.append(token_id)
            node = child
        node.ends.append(token_id)
    return root


class RoleJsonGrammar:
    """Инкрементальная грамматика JSON по схеме роли (ADR-082 §2).

    Состояние — байтовый префикс выхода: токен запрещён, если его байты
    выводят автомат из допустимых состояний.  Внутри строк ограничений нет
    (свободный русский текст) — кроме перечислений схемы (``enum``) и имён
    свойств при ``additionalProperties: false``.  На принимающем состоянии
    (объект/массив закрыт) разрешён только ``eos``.  При ``tools[]`` роль R2
    говорит в конверте ``<tool_call>…</tool_call>``.
    """

    def __init__(
        self,
        *,
        role: str,
        token_bytes: Callable[[int], bytes],
        vocab_size: int,
        eos_id: int,
        tools: bool = False,
        schema: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.role = str(role)
        self.vocab_size = int(vocab_size)
        self.eos_id = int(eos_id)
        self._token_bytes = token_bytes
        self._nodes, self._root, self._any = _compile_schema(
            schema, role=self.role
        )
        self._envelope = bool(tools) and self.role == "r2"
        self._prop_bytes: dict[int, dict[bytes, int]] = {}
        self._required_bytes: dict[int, tuple[bytes, ...]] = {}
        for index, node in enumerate(self._nodes):
            if node.kind in ("object", "any"):
                self._prop_bytes[index] = {
                    name.encode("utf-8"): child
                    for name, child in node.props.items()
                }
                self._required_bytes[index] = tuple(
                    name.encode("utf-8") for name in node.required
                )
        self._enum_bytes: dict[int, tuple[bytes, ...]] = {}
        for index, node in enumerate(self._nodes):
            if node.enum:
                self._enum_bytes[index] = tuple(
                    value.encode("utf-8") for value in node.enum
                )
        self._trie = _build_byte_trie(token_bytes, self.vocab_size, self.eos_id)
        self._state: Any = self._initial_state()
        self._fed = 0
        self._transitions: dict[tuple[Any, int], Any] = {}
        self._banned_cache: dict[tuple[Any, int], frozenset[int]] = {}
        self._all_ids = tuple(range(self.vocab_size))

    # -- состояние и переходы ----------------------------------------------

    def _initial_state(self) -> Any:
        return ("pre", 0) if self._envelope else ("body", ())

    def _bytes_of(self, token_id: int) -> bytes:
        try:
            data = self._token_bytes(int(token_id))
        except Exception:  # noqa: BLE001 — неизвестный id не должен ломать декод
            return b""
        return data or b""

    def _advance(self, generated: Sequence[int]) -> Any:
        ids = [int(token) for token in generated]
        if len(ids) < self._fed:
            self._state = self._initial_state()
            self._fed = 0
        state = self._state
        for token_id in ids[self._fed:]:
            for byte in self._bytes_of(token_id):
                state = self._step(state, byte)
                if state is None:
                    self._fed = len(ids)
                    self._state = None
                    return None
        self._fed = len(ids)
        self._state = state
        return state

    def _step(self, state: Any, byte: int) -> Any:
        if state is None:
            return None
        key = (state, byte)
        if key in self._transitions:
            return self._transitions[key]
        nxt = self._step_uncached(state, int(byte))
        self._transitions[key] = nxt
        return nxt

    def _step_uncached(self, state: Any, byte: int) -> Any:
        mode = state[0]
        if mode == "done":
            return None
        if mode == "pre":
            index = state[1]
            if byte != TOOL_CALL_OPEN[index]:
                return None
            index += 1
            return ("body", ()) if index == len(TOOL_CALL_OPEN) else ("pre", index)
        if mode == "suf":
            index = state[1]
            if byte != TOOL_CALL_CLOSE[index]:
                return None
            index += 1
            return ("done",) if index == len(TOOL_CALL_CLOSE) else ("suf", index)
        if mode == "esc":
            return ("str", state[1])
        if mode == "str":
            stack = state[1]
            if byte == 0x22:  # '"' закрывает строку
                return self._commit(stack)
            if byte == 0x5C:  # '\' — экранирование, следующий байт свободен
                return ("esc", stack)
            return state
        if mode == "estr":
            stack, node_index, buffer = state[1], state[2], state[3]
            values = self._enum_bytes.get(node_index, ())
            if byte == 0x22:
                completed = bytes(buffer) in values
                return self._commit(stack) if completed else None
            candidate = buffer + bytes((byte,))
            if any(value.startswith(candidate) for value in values):
                return ("estr", stack, node_index, candidate)
            return None
        if mode == "key":
            return self._step_key(state, byte)
        if mode == "num":
            return self._step_number(state, byte)
        if mode == "lit":
            stack, word, index = state[1], state[2], state[3]
            if byte != word[index]:
                return None
            index += 1
            if index == len(word):
                return self._commit(stack)
            return ("lit", stack, word, index)
        if mode == "body":
            return self._step_body(state[1], byte)
        return None

    def _step_key(self, state: Any, byte: int) -> Any:
        stack, buffer = state[1], state[2]
        frame = stack[-1]
        node = self._nodes[frame[1]]
        props = self._prop_bytes.get(frame[1]) or {}
        seen = frame[3]
        if byte == 0x22:  # '"' закрывает имя ключа
            if props and not node.additional:
                if buffer not in props or buffer in seen:
                    return None
                child = props[buffer]
            elif not node.additional:
                return None
            else:
                child = props.get(buffer, self._any)
            new_frame = ("o", frame[1], "colon", seen + (buffer,), child)
            return ("body", stack[:-1] + (new_frame,))
        if byte == 0x5C or byte < 0x20:  # экранированные ключи не поддержаны
            return None
        candidate = buffer + bytes((byte,))
        if props and not node.additional:
            allowed = [name for name in props if name not in seen]
            if not any(name.startswith(candidate) for name in allowed):
                return None
        return ("key", stack, candidate)

    def _step_body(self, stack: tuple, byte: int) -> Any:
        if not stack:
            return self._start_value(stack, self._root, byte)
        frame = stack[-1]
        node = self._nodes[frame[1]]
        phase = frame[2]
        if frame[0] == "a":
            if phase == "comma":
                if byte in _WS_BYTES:
                    return ("body", stack)
                if byte == 0x2C:  # ','
                    return ("body", stack[:-1] + (("a", frame[1], "next"),))
                if byte == 0x5D:  # ']'
                    return self._pop(stack)
                return None
            if byte in _WS_BYTES:
                return ("body", stack)
            if byte == 0x5D and phase == "first":
                return self._pop(stack)
            child = node.items if node.items is not None else self._any
            return self._start_value(stack, child, byte)
        # объект
        if phase in ("first", "next"):
            if byte in _WS_BYTES:
                return ("body", stack)
            if byte == 0x22:
                if phase == "next" and not self._has_next_property(frame):
                    return None
                return ("key", stack, b"")
            if byte == 0x7D and phase == "first":  # '}'
                required = self._required_bytes.get(frame[1], ())
                if any(name not in frame[3] for name in required):
                    return None
                return self._pop(stack)
            return None
        if phase == "colon":
            if byte in _WS_BYTES:
                return ("body", stack)
            if byte == 0x3A:  # ':'
                updated = ("o", frame[1], "value", frame[3], frame[4])
                return ("body", stack[:-1] + (updated,))
            return None
        if phase == "value":
            child = frame[4] if frame[4] >= 0 else self._any
            return self._start_value(stack, child, byte)
        if phase == "comma":
            if byte in _WS_BYTES:
                return ("body", stack)
            if byte == 0x2C:  # ','
                if not self._has_next_property(frame):
                    # Все свойства уже записаны и additional запрещён: запятая
                    # вела бы в состояние «ключ невозможен» — дедлок всей
                    # грамматики (реальный дефект R9: 500 grammar_deadlock
                    # после закрытия conflicts_with_prior_decisions).
                    return None
                updated = ("o", frame[1], "next", frame[3], -1)
                return ("body", stack[:-1] + (updated,))
            if byte == 0x7D:
                required = self._required_bytes.get(frame[1], ())
                if any(name not in frame[3] for name in required):
                    return None
                return self._pop(stack)
            return None
        return None

    def _has_next_property(self, frame: tuple) -> bool:
        """Есть ли в объекте ещё допустимый ключ (незанятый или additional)."""
        node = self._nodes[frame[1]]
        if getattr(node, "additional", False):
            return True
        props = self._prop_bytes.get(frame[1]) or {}
        seen = frame[3]
        return any(name not in seen for name in props)

    def _start_value(self, stack: tuple, node_index: int, byte: int) -> Any:
        node = self._nodes[node_index]
        kind = node.kind
        if byte in _WS_BYTES:
            return ("body", stack)
        if byte == 0x7B:  # '{'
            if kind in ("object", "any"):
                return ("body", stack + (("o", node_index, "first", (), -1),))
            return None
        if byte == 0x5B:  # '['
            if kind in ("array", "any"):
                return ("body", stack + (("a", node_index, "first"),))
            return None
        if byte == 0x22:  # '"'
            if kind == "string":
                if node.enum:
                    return ("estr", stack, node_index, b"")
                return ("str", stack)
            if kind == "any":
                return ("str", stack)
            return None
        if byte == 0x6E:  # 'n'
            if kind in ("null", "any") or node.nullable:
                return ("lit", stack, b"null", 1)
            return None
        if byte == 0x74:  # 't'
            if kind in ("boolean", "any"):
                return ("lit", stack, b"true", 1)
            return None
        if byte == 0x66:  # 'f'
            if kind in ("boolean", "any"):
                return ("lit", stack, b"false", 1)
            return None
        if byte == 0x2D or byte in _DIGIT_BYTES:  # '-' или цифра
            if kind in ("number", "integer", "any"):
                if byte == 0x2D:
                    return ("num", stack, "neg")
                return ("num", stack, "zero" if byte == 0x30 else "int")
            return None
        return None

    def _step_number(self, state: Any, byte: int) -> Any:
        stack, sub = state[1], state[2]
        if sub == "neg":
            if byte in _DIGIT_BYTES:
                return ("num", stack, "zero" if byte == 0x30 else "int")
            return None
        if sub == "zero":
            if byte == 0x2E:
                return ("num", stack, "dot")
            if byte in (0x65, 0x45):  # 'e'/'E'
                return ("num", stack, "exp")
            if byte in _DIGIT_BYTES:  # ведущий ноль запрещён JSON
                return None
            return self._finish_number(stack, byte)
        if sub == "int":
            if byte in _DIGIT_BYTES:
                return state
            if byte == 0x2E:
                return ("num", stack, "dot")
            if byte in (0x65, 0x45):
                return ("num", stack, "exp")
            return self._finish_number(stack, byte)
        if sub == "dot":
            if byte in _DIGIT_BYTES:
                return ("num", stack, "frac")
            return None
        if sub == "frac":
            if byte in _DIGIT_BYTES:
                return state
            if byte in (0x65, 0x45):
                return ("num", stack, "exp")
            return self._finish_number(stack, byte)
        if sub == "exp":
            if byte in (0x2B, 0x2D):
                return ("num", stack, "exp_sign")
            if byte in _DIGIT_BYTES:
                return ("num", stack, "exp_digits")
            return None
        if sub == "exp_sign":
            if byte in _DIGIT_BYTES:
                return ("num", stack, "exp_digits")
            return None
        if sub == "exp_digits":
            if byte in _DIGIT_BYTES:
                return state
            return self._finish_number(stack, byte)
        return None

    def _finish_number(self, stack: tuple, byte: int) -> Any:
        committed = self._commit(stack)
        if committed is None:
            return None
        return self._step(committed, byte)

    def _commit(self, stack: tuple) -> Any:
        """Скаляр/закрытый контейнер завершён: сдвинуть фазу родителя."""
        if not stack:
            return ("suf", 0) if self._envelope else ("done",)
        frame = stack[-1]
        if frame[0] == "o":
            if frame[2] != "value":
                return None
            updated = ("o", frame[1], "comma", frame[3], -1)
        else:
            if frame[2] not in ("first", "next"):
                return None
            updated = ("a", frame[1], "comma")
        return ("body", stack[:-1] + (updated,))

    def _pop(self, stack: tuple) -> Any:
        """Закрыть текущий контейнер и завершить его как значение родителя."""
        return self._commit(stack[:-1])

    # -- маска следующего токена -------------------------------------------

    def banned(self, generated: Sequence[int]) -> set[int]:
        """id, которые нельзя дописать после префикса ``generated``."""
        state = self._advance(generated)
        if state is None or state[0] == "done":
            return {tid for tid in self._all_ids if tid != self.eos_id}
        banned = set(self._banned_under(state, self._trie))
        if 0 <= self.eos_id < self.vocab_size:
            banned.add(self.eos_id)  # eos допустим только на принимающем
        return banned

    def _banned_under(self, state: Any, node: _TrieNode) -> frozenset[int]:
        key = (state, node.uid)
        cached = self._banned_cache.get(key)
        if cached is not None:
            return cached
        banned: set[int] = set()
        for byte, child in node.children.items():
            nxt = self._step(state, byte)
            if nxt is None:
                banned.update(child.all_ids)
            else:
                banned |= self._banned_under(nxt, child)
        frozen = frozenset(banned)
        self._banned_cache[key] = frozen
        return frozen


def _banned_next_tokens(ids: Sequence[int], n: int, vocab_size: int) -> set[int]:
    """Токены, дописывание которых создаёт повтор ``n``-граммы (ADR-082 §2).

    Для каждого ``t``: если ``ids[-(n-1):] + [t]`` уже встречалось в
    ``ids`` — ``t`` запрещён.  Та же семантика, что у
    ``env.jaxlm_adapter._banned_next_tokens``.
    """
    if n < 2 or len(ids) < n - 1:
        return set()
    prefix = tuple(int(token) for token in ids[-(n - 1):])
    banned: set[int] = set()
    for start in range(0, len(ids) - n + 1):
        gram = tuple(int(token) for token in ids[start : start + n])
        if gram[: n - 1] == prefix:
            banned.add(gram[-1])
    return {token for token in banned if 0 <= token < vocab_size}


class RoleGuard:
    """``ban_fn`` контракта выхода: грамматика роли + no-repeat (ADR-082 §2).

    Слияние запретов живёт в одном месте (``_banned``).  Если объединение
    грамматики и no-repeat покрывает весь словарь, ослабляется именно
    no-repeat: защита от повторов — эвристика, и на длинном ответе она
    запирала весь словарь (реальный дефект R9: ``max_tokens=384`` → 500
    ``grammar_deadlock``).  ``PocketError`` бросается только если сама
    грамматика запретила всё — это отказ схемы, а не конфликт правил.
    """

    def __init__(
        self,
        *,
        grammar: RoleJsonGrammar,
        no_repeat_ngram: int,
        vocab_size: int,
        prompt_len: int,
        eos_id: int,
    ) -> None:
        self.grammar = grammar
        self.no_repeat_ngram = int(no_repeat_ngram)
        self.vocab_size = int(vocab_size)
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)

    def _banned(self, prefix: Sequence[int]) -> set[int]:
        generated = [int(token) for token in list(prefix)[self.prompt_len:]]
        banned = set(self.grammar.banned(generated))
        if len(banned) >= self.vocab_size:
            raise PocketError(
                500,
                "grammar_deadlock",
                "грамматика роли запретила весь словарь",
            )
        if self.no_repeat_ngram >= 2:
            repeated = _banned_next_tokens(
                generated, self.no_repeat_ngram, self.vocab_size
            )
            merged = banned | repeated
            if len(merged) >= self.vocab_size:
                # Ослабление no-repeat: возвращаем запреты грамматики без
                # repeated, eos остаётся доступным (иначе — тупик 500).
                return banned
            return merged
        return banned

    def ban_fn(self, prefix: Sequence[int]) -> set[int]:
        return self._banned(prefix)


# ---------------------------------------------------------------------------
# Генератор: ленивая загрузка JAX/чекпоинта и детерминированная заглушка
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_matches(actual: str, pinned: str) -> bool:
    """Пин — префикс фактического хеша (пин конфига 16 hex, хеш — 64)."""
    actual = str(actual or "").strip().lower()
    pinned = str(pinned or "").strip().lower()
    if not pinned:
        return True
    if len(pinned) <= len(actual):
        return actual.startswith(pinned)
    return pinned.startswith(actual)


def _bytes_to_unicode() -> dict[int, str]:
    """Обратное GPT-2 ByteLevel-отображение (для декодирования id → текст)."""
    direct = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codes = list(direct)
    n = 0
    for byte in range(256):
        if byte not in direct:
            direct.append(byte)
            codes.append(256 + n)
            n += 1
    return dict(zip(direct, (chr(code) for code in codes)))


class _TokenizerAdapter:
    """Encode/декод корпусного BPE (``tokenizers-json/v1``) без зависимостей.

    Кодировщик — ``TokenizerV2`` из ``tools/build_sft_mix.py`` (тот же словарь,
    которым размечен претрейн и SFT).  Декод собран здесь: ``TokenizerV2``
    декодера не несёт, а ByteLevel-обратное отображение однозначно.
    """

    def __init__(self, tokenizer: Any, actual_sha256: str) -> None:
        self.tokenizer = tokenizer
        self.sha256 = actual_sha256
        self.vocab_size = int(getattr(tokenizer, "vocab_size", 0))
        inverse = {value: key for key, value in _bytes_to_unicode().items()}
        self._unicode_to_byte = inverse
        self._id_to_token: dict[int, str] = {}
        for token, index in (getattr(tokenizer, "vocab", {}) or {}).items():
            self._id_to_token.setdefault(int(index), str(token))
        self._added_tokens: dict[int, str] = {}
        for token, index in (getattr(tokenizer, "added", []) or []):
            self._added_tokens[int(index)] = str(token)

    def encode(self, text: str) -> list[int]:
        return [int(token) for token in self.tokenizer.encode(text)]

    def token_bytes(self, token_id: int) -> bytes:
        """Байты токена (ByteLevel-обратное отображение) — вход грамматики."""
        raw_id = int(token_id)
        added = self._added_tokens.get(raw_id)
        if added is not None:
            return added.encode("utf-8")
        token = self._id_to_token.get(raw_id, "")
        data = bytearray()
        for char in token:
            byte = self._unicode_to_byte.get(char)
            if byte is None:
                # Не ByteLevel-символ (спецтокен в vocab) — как есть.
                data.extend(char.encode("utf-8"))
            else:
                data.append(byte)
        return bytes(data)

    def decode(self, ids: list[int]) -> str:
        chunks = [self.token_bytes(int(raw_id)) for raw_id in ids]
        return b"".join(chunks).decode("utf-8", errors="replace")


def _load_tokenizer(tokenizer_dir: Path, config_path: Path, cfg: Any) -> _TokenizerAdapter:
    """Загрузить ``tokenizer.model`` и сверить пин конфига/манифеста."""
    model_path = tokenizer_dir / "tokenizer.model"
    manifest_path = tokenizer_dir / "tokenizer-manifest.json"
    if not model_path.is_file():
        raise RuntimeError(f"нет файла токенизатора: {model_path}")
    if not manifest_path.is_file():
        raise RuntimeError(f"нет манифеста токенизатора: {manifest_path}")

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import build_sft_mix  # stdlib-only модуль сборщика микса, словарь v2

    tokenizer = build_sft_mix.TokenizerV2(model_path)
    actual = _sha256_file(model_path)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"манифест токенизатора не читается: {exc}") from exc
    declared = ""
    if isinstance(manifest, dict):
        artifact = manifest.get("artifact")
        if isinstance(artifact, dict):
            declared = str(artifact.get("sha256") or "").strip()
    if declared and declared.lower() != actual:
        raise RuntimeError(
            "манифест токенизатора не совпал с tokenizer.model "
            f"({declared[:16]} != {actual[:16]})"
        )

    pinned = ""
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if isinstance(raw_config, dict):
        pinned = str(raw_config.get("tokenizer_hash") or "").strip()
    if not _hash_matches(actual, pinned):
        raise RuntimeError(
            "пин токенизатора конфига не совпал с tokenizer.model "
            f"({pinned} != {actual[:16]})"
        )

    vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
    if vocab_size and tokenizer.vocab_size != vocab_size:
        raise RuntimeError(
            "словарь токенизатора не совпал с vocab_size конфига "
            f"({tokenizer.vocab_size} != {vocab_size})"
        )
    return _TokenizerAdapter(tokenizer, actual)


def _resolve_params_dir(ckpt: Path) -> Path:
    """``--ckpt`` — каталог шага (с ``params/``) или каталог Orbax-дерева."""
    if (ckpt / "params").is_dir():
        return ckpt / "params"
    markers = (
        "_METADATA",
        "manifest.ocdbt",
        "_CHECKPOINT_METADATA",
        "commit_success.txt",
        "manifest.json",
    )
    if any((ckpt / marker).exists() for marker in markers):
        return ckpt
    raise RuntimeError(
        f"чекпоинт не найден: {ckpt} (нет params/ и признаков Orbax-дерева)"
    )


class PocketModel:
    """Генератор фасада: ``--stub`` или ленивая JAX-загрузка чекпоинта."""

    def __init__(
        self,
        *,
        seed: int,
        max_len: int,
        stub: bool,
        config_path: Optional[Path] = None,
        ckpt: Optional[Path] = None,
        tokenizer_dir: Optional[Path] = None,
        prompt_format: str = "text",
        render: str = "none",
        render_max_chars: int = 1200,
        decode_guard: str = "none",
        no_repeat_ngram: Optional[int] = None,
        role_max_tokens: Optional[int] = None,
        schema: Optional[Mapping[str, Any]] = None,
    ) -> None:
        prompt_format = str(prompt_format)
        if prompt_format not in ("text", "tokens"):
            raise ValueError(
                f"prompt_format={prompt_format!r} не из ('text', 'tokens')"
            )
        if render not in ("none", "compact-v1"):
            raise ValueError(
                f"render={render!r} не из ('none', 'compact-v1')"
            )
        decode_guard = str(decode_guard)
        if decode_guard not in GUARD_ROLES:
            raise ValueError(
                f"decode_guard={decode_guard!r} не из {list(GUARD_ROLES)}"
            )
        if no_repeat_ngram is None:
            no_repeat_ngram = (
                DEFAULT_NO_REPEAT_NGRAM if decode_guard != "none" else 0
            )
        no_repeat_ngram = int(no_repeat_ngram)
        if no_repeat_ngram < 0:
            raise ValueError("no_repeat_ngram должен быть >= 0")
        if role_max_tokens is None:
            role_max_tokens = DEFAULT_ROLE_MAX_TOKENS
        role_max_tokens = int(role_max_tokens)
        if role_max_tokens <= 0:
            raise ValueError("role_max_tokens должен быть > 0")
        self.seed = int(seed)
        self.max_len = int(max_len)
        self.stub = bool(stub)
        self.config_path = config_path
        self.ckpt = ckpt
        self.tokenizer_dir = tokenizer_dir
        #: ``--stub`` не кодирует промпт: токенная раскладка вырождается в text.
        self.prompt_format = "text" if self.stub else prompt_format
        self.render = "none" if self.stub else render
        self.render_max_chars = int(render_max_chars)
        self.decode_guard = decode_guard
        self.no_repeat_ngram = no_repeat_ngram
        self.role_max_tokens = role_max_tokens
        self.schema = schema

        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._loaded = self.stub
        self._load_error: Optional[str] = None
        self._cfg: Any = None
        self._params: Any = None
        self._tokenizer: Optional[_TokenizerAdapter] = None
        self._generate_fast: Any = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _load(self) -> None:
        if self._loaded:
            return
        if self._load_error is not None:
            raise PocketError(503, "model_not_loaded", self._load_error)
        if self.config_path is None or self.ckpt is None or self.tokenizer_dir is None:
            self._load_error = (
                "не заданы --config-path/--ckpt/--tokenizer-dir "
                "(без --stub загрузка невозможна)"
            )
            raise PocketError(503, "model_not_loaded", self._load_error)
        try:
            # Импорт JAX/Orbax — только здесь (лениво, после старта сервера).
            import jax.random as jr

            from net import checkpoint as checkpoint_mod
            from net import infer as infer_mod
            from net import model as model_mod
            from net.config import load_config

            cfg = load_config(self.config_path)
            tokenizer = _load_tokenizer(self.tokenizer_dir, self.config_path, cfg)
            target = model_mod.init_params(jr.PRNGKey(self.seed), cfg)
            params = checkpoint_mod.load_checkpoint(
                _resolve_params_dir(self.ckpt), target=target
            )
        except PocketError:
            raise
        except Exception as exc:  # noqa: BLE001 — любой отказ загрузки = 503
            self._load_error = f"{type(exc).__name__}: {exc}"
            raise PocketError(503, "model_not_loaded", self._load_error) from exc

        self._cfg = cfg
        self._tokenizer = tokenizer
        self._params = params
        self._generate_fast = infer_mod.generate_fast
        self._loaded = True

    def ensure_loaded(self) -> None:
        with self._load_lock:
            self._load()

    # -- генерация ----------------------------------------------------------

    @staticmethod
    def _stub_text(messages: list[dict[str, Any]], tools: Any) -> str:
        """Детерминированная заглушка: эхо user + tool_call при наличии tools."""
        echo = str(messages[-1]["content"])
        for message in messages:
            if message.get("role") == "user":
                echo = str(message["content"])
        normalized = normalize_tools(tools)
        if not normalized:
            return echo
        name = str(normalized[0]["function"]["name"])
        payload = json.dumps(
            {"name": name, "args": {"input": echo}},
            ensure_ascii=False,
            sort_keys=True,
        )
        return f"{echo}\n<tool_call>{payload}</tool_call>"

    def _make_guard(
        self, *, prompt_len: int, eos_id: int, tools: Any
    ) -> RoleGuard:
        """Guard контракта выхода для одного запроса (новое состояние)."""
        tokenizer = self._tokenizer
        assert tokenizer is not None
        cfg_vocab = int(getattr(self._cfg, "vocab_size", 0) or 0)
        vocab_size = cfg_vocab or int(getattr(tokenizer, "vocab_size", 0) or 0)
        grammar = RoleJsonGrammar(
            role=self.decode_guard,
            token_bytes=tokenizer.token_bytes,
            vocab_size=vocab_size,
            eos_id=eos_id,
            tools=bool(tools),
            schema=self.schema,
        )
        return RoleGuard(
            grammar=grammar,
            no_repeat_ngram=self.no_repeat_ngram,
            vocab_size=vocab_size,
            prompt_len=int(prompt_len),
            eos_id=eos_id,
        )

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: Any,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int,
    ) -> tuple[str, int, int, bool]:
        """Вернуть ``(текст, prompt_tokens, completion_tokens, truncated)``.

        Порядок (ADR-082 §2): сначала строится промпт (``tokens``|``text``),
        затем к выходу применяется guard; длина входа и ``context_overflow``
        считаются по итоговому списку id.
        """
        if self.render != "none":
            renderer = _load_role_renderer()
            messages = renderer.render_compact(messages, max_chars=self.render_max_chars)
        if self.stub:
            prompt = build_prompt(messages, tools)
            prompt_tokens = approx_tokens(prompt)
            if prompt_tokens > self.max_len:
                raise PocketError(
                    400,
                    "context_overflow",
                    f"вход {prompt_tokens} > max_len={self.max_len}",
                )
            text = self._stub_text(messages, tools)
            return text, prompt_tokens, approx_tokens(text), False

        self.ensure_loaded()
        tokenizer = self._tokenizer
        assert tokenizer is not None
        _, bos_id, eos_id = tokenizer_special_ids(tokenizer)
        if self.prompt_format == "tokens":
            prepared = prepare_messages(messages, normalize_tools(tools))
            prompt_ids = build_prompt_ids(
                tokenizer, prepared, bos_id=bos_id, eos_id=eos_id
            )
        else:
            prompt_ids = tokenizer.encode(build_prompt(messages, tools))
        if len(prompt_ids) > self.max_len:
            raise PocketError(
                400,
                "context_overflow",
                f"вход {len(prompt_ids)} > max_len={self.max_len}",
            )
        room = self.max_len - len(prompt_ids)
        new_tokens = min(int(max_tokens), room)
        if new_tokens <= 0:
            return "", len(prompt_ids), 0, False
        ban_fn: Optional[Callable[[Sequence[int]], Iterable[int]]] = None
        if self.decode_guard != "none":
            guard = self._make_guard(
                prompt_len=len(prompt_ids), eos_id=eos_id, tools=tools
            )
            ban_fn = guard.ban_fn
        with self._generate_lock:
            out_ids = self._generate_fast(
                self._params,
                self._cfg,
                prompt_ids,
                new_tokens,
                float(temperature),
                int(seed),
                top_p=float(top_p),
                eos_token_id=int(eos_id),
                max_len=self.max_len,
                ban_fn=ban_fn,
            )
        text = tokenizer.decode([int(token) for token in out_ids])
        truncated = len(out_ids) >= new_tokens
        return text, len(prompt_ids), len(out_ids), truncated


# ---------------------------------------------------------------------------
# HTTP-приложение
# ---------------------------------------------------------------------------


def _validate_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise PocketError(400, "invalid_request", "messages[] пуст или не список")
    validated: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise PocketError(
                400, "invalid_request", f"messages[{index}] должен быть объектом"
            )
        role = message.get("role")
        if role not in _ALLOWED_ROLES:
            raise PocketError(
                400,
                "invalid_request",
                f"messages[{index}].role={role!r} не из {list(_ALLOWED_ROLES)}",
            )
        content = message.get("content")
        if not isinstance(content, str):
            raise PocketError(
                400, "invalid_request", f"messages[{index}].content не строка"
            )
        validated.append({"role": role, "content": content})
    return validated


def _number(payload: dict[str, Any], key: str, default: float) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PocketError(400, "invalid_request", f"{key} должен быть числом")
    value = float(value)
    if not math.isfinite(value):
        raise PocketError(400, "invalid_request", f"{key} должен быть конечным")
    return value


def _positive_int(payload: dict[str, Any], key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PocketError(
            400, "invalid_request", f"{key} должен быть целым > 0"
        )
    return int(value)


class PocketApp:
    """Политика чата: валидация запроса → генерация → JSON- или SSE-ответ."""

    def __init__(self, model: PocketModel, default_seed: int) -> None:
        self.model = model
        self.default_seed = int(default_seed)

    def _complete(self, payload: Any) -> dict[str, Any]:
        """Общий путь JSON/SSE: валидация, генерация и поля ответа."""
        if not isinstance(payload, dict):
            raise PocketError(400, "invalid_request", "тело запроса — не объект")
        messages = _validate_messages(payload.get("messages"))

        raw_seed = payload.get("seed", self.default_seed)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise PocketError(400, "invalid_request", "seed должен быть целым")
        seed = int(raw_seed)

        temperature = _number(payload, "temperature", 0.0)
        top_p = _number(payload, "top_p", 1.0)
        if not 0.0 <= top_p <= 1.0:
            raise PocketError(400, "invalid_request", "top_p вне [0, 1]")
        max_tokens = _positive_int(
            payload,
            "max_tokens" if "max_tokens" in payload else "max_completion_tokens",
            DEFAULT_MAX_TOKENS,
        )

        if self.model.decode_guard != "none":
            if self.model.stub:
                raise PocketError(
                    400,
                    "invalid_request",
                    "--decode-guard несовместим с --stub: "
                    "грамматика проверяется на модели, не на заглушке",
                )
            # Роли детерминированы (AD-11): guard работает только с argmax.
            temperature = 0.0
            max_tokens = min(int(max_tokens), int(self.model.role_max_tokens))

        tools = normalize_tools(payload.get("tools"))
        text, prompt_tokens, completion_tokens, truncated = self.model.generate(
            messages,
            tools,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )

        message, finish_reason = compose_message(text, had_tools=bool(tools))
        if finish_reason == "stop" and truncated:
            finish_reason = "length"
        created = int(time.time())
        completion_id = "chatcmpl-" + hashlib.sha256(
            f"{seed}|{prompt_tokens}|{created}|{text}".encode("utf-8")
        ).hexdigest()[:24]
        return {
            "id": completion_id,
            "created": created,
            "seed": seed,
            "message": message,
            "finish_reason": finish_reason,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "prompt_format": self.model.prompt_format,
            "decode_guard": self.model.decode_guard,
        }

    def chat(self, payload: Any) -> dict[str, Any]:
        """Полный JSON-ответ ``chat.completion`` (non-stream путь)."""
        result = self._complete(payload)
        return {
            "id": result["id"],
            "object": "chat.completion",
            "created": result["created"],
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": result["message"],
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
            "x_axiom_seed": result["seed"],
            "x_axiom_prompt_format": result["prompt_format"],
            "x_axiom_decode_guard": result["decode_guard"],
        }

    def chat_stream(self, payload: Any) -> tuple[int, list[dict[str, Any]]]:
        """Одноразовая SSE-лента: ``(seed, чанки)``; ``[DONE]`` пишет транспорт."""
        result = self._complete(payload)
        options = payload.get("stream_options")
        include_usage = (
            isinstance(options, dict) and options.get("include_usage") is True
        )

        def chunk(choices: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "id": result["id"],
                "object": "chat.completion.chunk",
                "created": result["created"],
                "model": MODEL_NAME,
                "choices": choices,
                "x_axiom_seed": result["seed"],
                "x_axiom_prompt_format": result["prompt_format"],
                "x_axiom_decode_guard": result["decode_guard"],
            }

        message = result["message"]
        delta: dict[str, Any] = {}
        content = message.get("content")
        if isinstance(content, str) and content:
            delta["content"] = content
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            delta["tool_calls"] = [
                {
                    "index": index,
                    "id": call["id"],
                    "type": call["type"],
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    },
                }
                for index, call in enumerate(tool_calls)
            ]

        chunks = [
            chunk([{"index": 0, "delta": delta}]),
            chunk(
                [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": result["finish_reason"],
                    }
                ]
            ),
        ]
        if include_usage:
            usage_chunk = chunk([])
            usage_chunk["usage"] = {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            }
            chunks.append(usage_chunk)
        return int(result["seed"]), chunks


class _Handler(BaseHTTPRequestHandler):
    """HTTP-обработчик фасада (health, models, chat completions)."""

    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> PocketApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), fmt % args)
        )

    # -- отправка -----------------------------------------------------------

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_stream(self, seed: int, chunks: list[dict[str, Any]]) -> None:
        """SSE-ответ: ``data: <json>`` на чанк и терминатор ``data: [DONE]``.

        Лента одноразовая, поэтому тело собирается целиком в одну строку и
        уходит одним ``write`` с ``Content-Length``: поштучные записи без
        длины оставляли клиенту гонку с ``Connection: close`` (ConnectionReset
        во флейках полного прогона).
        """
        body = "".join(
            "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
            for item in chunks
        ) + "data: [DONE]\n\n"
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.send_header("X-Axiom-Seed", str(seed))
        self.send_header("x_axiom_seed", str(seed))
        model = self.app.model
        self.send_header("x_axiom_prompt_format", model.prompt_format)
        if model.decode_guard != "none":
            self.send_header("x-axiom-decode-guard", model.decode_guard)
        finish_reason = self._stream_finish_reason(chunks)
        if finish_reason:
            self.send_header("x-axiom-finish-reason", finish_reason)
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True

    @staticmethod
    def _stream_finish_reason(chunks: list[dict[str, Any]]) -> str:
        for item in chunks:
            for choice in item.get("choices") or []:
                if choice.get("finish_reason") is not None:
                    return str(choice["finish_reason"])
        return ""

    def _send_error(self, error: PocketError) -> None:
        self._send_json(
            error.status,
            {"error": {"code": error.code, "message": error.message}},
        )

    def _not_found(self) -> None:
        self._send_error(PocketError(404, "not_found", f"нет маршрута {self.path}"))

    def _read_body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise PocketError(400, "invalid_request", "битый Content-Length") from exc
        if length <= 0:
            raise PocketError(400, "invalid_request", "пустое тело запроса")
        if length > 64 * 1024 * 1024:
            raise PocketError(400, "invalid_request", "тело запроса слишком велико")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PocketError(400, "invalid_request", f"битый JSON: {exc}") from exc

    # -- маршруты -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 — имя метода HTTP
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": MODEL_NAME,
                    "loaded": bool(self.app.model.loaded),
                    "seed": int(self.app.default_seed),
                },
            )
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": MODEL_NAME, "object": "model"}],
                },
            )
            return
        self._not_found()

    def do_POST(self) -> None:  # noqa: N802 — имя метода HTTP
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._not_found()
            return
        try:
            payload = self._read_body()
            stream_mode = isinstance(payload, dict) and bool(payload.get("stream"))
            if stream_mode:
                seed, chunks = self.app.chat_stream(payload)
            else:
                response = self.app.chat(payload)
        except PocketError as error:
            self._send_error(error)
            return
        except Exception as exc:  # noqa: BLE001 — не ронять сервер из-за хода
            self._send_error(
                PocketError(500, "internal_error", f"{type(exc).__name__}: {exc}")
            )
            return
        if stream_mode:
            self._send_stream(seed, chunks)
            return
        seed = int(response["x_axiom_seed"])
        headers = {
            "X-Axiom-Seed": str(seed),
            "x_axiom_seed": str(seed),
            "x_axiom_prompt_format": str(response["x_axiom_prompt_format"]),
            "x-axiom-finish-reason": str(
                response["choices"][0]["finish_reason"]
            ),
        }
        if response["x_axiom_decode_guard"] != "none":
            headers["x-axiom-decode-guard"] = str(
                response["x_axiom_decode_guard"]
            )
        self._send_json(200, response, headers=headers)


class PocketHTTPServer(ThreadingHTTPServer):
    """Threading-сервер с генератором; ``daemon_threads`` — чистая остановка."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: PocketApp) -> None:
        self.app = app
        super().__init__(address, _Handler)


def create_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    seed: int = DEFAULT_SEED,
    max_len: int = DEFAULT_MAX_LEN,
    stub: bool = False,
    config_path: Optional[str | Path] = None,
    ckpt: Optional[str | Path] = None,
    tokenizer_dir: Optional[str | Path] = None,
    prompt_format: str = "text",
    decode_guard: str = "none",
    render: str = "none",
    render_max_chars: int = 1200,
    no_repeat_ngram: Optional[int] = None,
    role_max_tokens: Optional[int] = None,
    schema: Optional[Mapping[str, Any]] = None,
) -> PocketHTTPServer:
    """Собрать сервер без запуска (тесты поднимают его в потоке).

    Библиотечные умолчания — консервативные: ``prompt_format="text"`` и
    ``decode_guard="none"`` (прежнее поведение).  CLI задаёт канон отдельно:
    ``--prompt-format`` по умолчанию ``tokens`` (ADR-083, решение 4).
    """
    model = PocketModel(
        seed=seed,
        max_len=max_len,
        stub=stub,
        config_path=Path(config_path) if config_path is not None else None,
        ckpt=Path(ckpt) if ckpt is not None else None,
        tokenizer_dir=Path(tokenizer_dir) if tokenizer_dir is not None else None,
        prompt_format=prompt_format,
        decode_guard=decode_guard,
        no_repeat_ngram=no_repeat_ngram,
        role_max_tokens=role_max_tokens,
        schema=schema,
    )
    app = PocketApp(model, default_seed=seed)
    return PocketHTTPServer((host, port), app)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenAI-совместимый фасад pocket-модели AXIOM (ADR-075)"
    )
    parser.add_argument(
        "--config-path", default=None, help="конфиг модели (net/config-arch195m.json)"
    )
    parser.add_argument("--ckpt", default=None, help="каталог чекпоинта (Orbax)")
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="каталог tokenizer.model + tokenizer-manifest.json",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument(
        "--render",
        choices=RENDERS,
        default="none",
        help="рендер входа роли: compact-v1 — плоская таблица журнала (tools/role_render.py)",
    )
    parser.add_argument(
        "--render-max-chars",
        type=int,
        default=1200,
    )
    parser.add_argument(
        "--prompt-format",
        choices=("tokens", "text"),
        default="tokens",
        help="раскладка промпта: tokens — chat-v1 (ADR-083), text — legacy",
    )
    parser.add_argument(
        "--decode-guard",
        choices=GUARD_ROLES,
        default="none",
        help="контракт выхода роли: грамматика JSON по схеме (ADR-082 §2)",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=None,
        help=(
            "запрет повтора n-граммы "
            f"(по умолчанию {DEFAULT_NO_REPEAT_NGRAM} при --decode-guard != none)"
        ),
    )
    parser.add_argument(
        "--role-max-tokens",
        type=int,
        default=None,
        help=f"потолок max_tokens роли (по умолчанию {DEFAULT_ROLE_MAX_TOKENS})",
    )
    parser.add_argument(
        "--schema",
        default=None,
        help="путь к JSON-схеме ответа (по умолчанию встроенная схема роли)",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="детерминированная заглушка без JAX/чекпоинта (тесты)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_len <= 0:
        sys.stderr.write("pocket_server: --max-len должен быть > 0\n")
        return 2
    if args.no_repeat_ngram is not None and args.no_repeat_ngram < 0:
        sys.stderr.write("pocket_server: --no-repeat-ngram должен быть >= 0\n")
        return 2
    if args.role_max_tokens is not None and args.role_max_tokens <= 0:
        sys.stderr.write("pocket_server: --role-max-tokens должен быть > 0\n")
        return 2
    schema = None
    if args.schema is not None:
        try:
            schema = json.loads(
                Path(args.schema).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"pocket_server: --schema не читается: {exc}\n")
            return 2
        if not isinstance(schema, dict):
            sys.stderr.write("pocket_server: --schema должен быть JSON-объектом\n")
            return 2
    if not args.stub:
        missing = [
            flag
            for flag, value in (
                ("--config-path", args.config_path),
                ("--ckpt", args.ckpt),
                ("--tokenizer-dir", args.tokenizer_dir),
            )
            if value is None
        ]
        if missing:
            sys.stderr.write(
                "pocket_server: без --stub обязательны " + ", ".join(missing) + "\n"
            )
            return 2

    server = create_server(
        host=args.host,
        port=args.port,
        seed=args.seed,
        max_len=args.max_len,
        stub=args.stub,
        config_path=args.config_path,
        ckpt=args.ckpt,
        tokenizer_dir=args.tokenizer_dir,
        prompt_format=args.prompt_format,
        decode_guard=args.decode_guard,
        render=args.render,
        render_max_chars=args.render_max_chars,
        no_repeat_ngram=args.no_repeat_ngram,
        role_max_tokens=args.role_max_tokens,
        schema=schema,
    )
    host, port = server.server_address[0], server.server_address[1]
    sys.stderr.write(
        f"pocket_server: http://{host}:{port} model={MODEL_NAME} "
        f"seed={args.seed} stub={bool(args.stub)} "
        f"prompt_format={server.app.model.prompt_format} "
        f"decode_guard={server.app.model.decode_guard} "
        f"loaded={bool(server.app.model.loaded)}\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
