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
* промпт собирается детерминированно, без скрытых добавок; каталог
  инструментов — явная часть системного промпта.  Формат выбирается флагом
  ``--prompt-format``:

  - ``text`` (по умолчанию, прежнее поведение побайтово) — текст
    ``<|system|>…\\n<|user|>…\\n<|assistant|>`` (``build_prompt``,
    ``run_sft_smoke.document_text``);
  - ``tokens`` — ids в раскладке обучения ``net.data.message_token_mask``:
    ``<|system|>…<eos><|user|>…<eos><|assistant|>`` (``env.role_prompt``,
    ADR-082: SFT не видит переводов строк между ходами, а EOS-разделители
    видит).  Длина входа и ``context_overflow`` считаются по ``prompt_ids``,
    в JSON-ответ добавляется ``x_axiom_prompt_format``.

CLI::

    python3 env/pocket_server.py --config-path net/config-arch195m.json \\
        --ckpt PATH --tokenizer-dir DIR --host 127.0.0.1 --port 8099 \\
        --seed 1337 [--max-len 8192] [--prompt-format text|tokens] [--stub]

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

#: Сборщик промпта в токенах обучения (``env.role_prompt``): stdlib-only, на
#: импорте JAX не тянет — граница ADR-075 сохранена.  Корень репозитория в
#: ``sys.path`` нужен и при запуске скриптом (``python3 env/pocket_server.py``),
#: и при загрузке файла по пути (тесты H2): иначе пакет ``env`` не виден.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    from env.role_prompt import build_prompt_ids
except ImportError:  # pragma: no cover — запуск скриптом: sys.path[0] = env/
    from role_prompt import build_prompt_ids

#: Форматы промпта: ``text`` — прежний ``build_prompt`` побайтово; ``tokens`` —
#: ids в раскладке SFT (EOS-разделители ходов, ADR-082).
PROMPT_FORMATS = ("text", "tokens")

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


def tokenizer_special_ids(tokenizer: Any) -> tuple[int, int, int]:
    """``(pad, bos, eos)`` токенизатора — тот же источник, что у SFT.

    Зеркало ``tools/run_sft_smoke.tokenizer_special_ids`` (импортировать сам
    инструмент нельзя: он исполняет префлайт JAX уже при импорте): значения
    читаются из словаря (``TokenizerV2``/``_TokenizerAdapter``) с теми же
    дефолтами, что у стадии SFT.  ``2`` не хардкодится для реального словаря:
    у корпусного BPE свои pad/bos/eos из ``added_tokens``.
    """
    return (
        int(getattr(tokenizer, "pad_id", 0)),
        int(getattr(tokenizer, "bos_id", 1)),
        int(getattr(tokenizer, "eos_id", 2)),
    )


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


def render_tool_catalog(tools: list[dict[str, Any]]) -> str:
    """Каталог инструментов для системного промпта (детерминированный JSON)."""
    if not tools:
        return ""
    rendered = json.dumps(
        tools, ensure_ascii=False, sort_keys=True, indent=2
    )
    return (
        "\n\n# tools[]\n"
        + rendered
        + "\nВызов инструмента — ровно один блок "
        '<tool_call>{"name": "...", "args": {...}}</tool_call>.'
    )


def prepare_messages(
    messages: list[dict[str, Any]], tools: Any = None
) -> list[dict[str, str]]:
    """Сообщения запроса с каталогом ``tools[]`` в системном сообщении.

    Каталог (``render_tool_catalog``) дописывается в системное сообщение
    (первое, если оно есть; иначе вставляется синтетическое system-сообщение в
    начало).  Это единственная добавка к сообщениям запроса — фиксированная и
    проверяемая.  Общий путь ``text`` (``build_prompt``) и ``tokens``
    (``build_prompt_ids``): в ``tokens`` каталог оказывается в system-ходе
    **до** токенизации, поэтому R2 не теряет схемы инструментов.
    """
    normalized = normalize_tools(tools)
    catalog = render_tool_catalog(normalized)

    prepared: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        item = {
            "role": str(message["role"]),
            "content": str(message["content"]),
        }
        if index == 0 and item["role"] == "system" and catalog:
            item["content"] += catalog
            catalog = ""
        prepared.append(item)
    if catalog:
        prepared.insert(0, {"role": "system", "content": catalog.lstrip("\n")})
    return prepared


def build_prompt(messages: list[dict[str, Any]], tools: Any = None) -> str:
    """Детерминированный промпт ``<|role|>content`` + завершающий assistant-тег.

    Формат ``text`` (прежнее поведение побайтово): ходы разделены ``\\n``, EOS
    между ходами нет.  Каталог ``tools[]`` — часть системного сообщения
    (``prepare_messages``).
    """
    prepared = prepare_messages(messages, tools)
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

    def decode(self, ids: list[int]) -> str:
        chunks: list[bytes] = []
        for raw_id in ids:
            token_id = int(raw_id)
            added = self._added_tokens.get(token_id)
            if added is not None:
                chunks.append(added.encode("utf-8"))
                continue
            token = self._id_to_token.get(token_id, "")
            data = bytearray()
            for char in token:
                byte = self._unicode_to_byte.get(char)
                if byte is None:
                    # Не ByteLevel-символ (спецтокен в vocab) — как есть.
                    data.extend(char.encode("utf-8"))
                else:
                    data.append(byte)
            chunks.append(bytes(data))
        return b"".join(chunks).decode("utf-8", errors="replace")

    # Спецтокены словаря — только чтение для ``tokenizer_special_ids``: адаптер
    # не меняет словарь, а отдаёт те же pad/bos/eos, которыми размечен SFT.
    @property
    def pad_id(self) -> int:
        return int(getattr(self.tokenizer, "pad_id", 0))

    @property
    def bos_id(self) -> int:
        return int(getattr(self.tokenizer, "bos_id", 1))

    @property
    def eos_id(self) -> int:
        return int(getattr(self.tokenizer, "eos_id", 2))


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
        prompt_format: str = "text",
        config_path: Optional[Path] = None,
        ckpt: Optional[Path] = None,
        tokenizer_dir: Optional[Path] = None,
    ) -> None:
        if prompt_format not in PROMPT_FORMATS:
            raise ValueError(
                f"prompt_format={prompt_format!r}: ожидается {'|'.join(PROMPT_FORMATS)}"
            )
        if prompt_format == "tokens" and stub:
            # Раскладку токенов задаёт словарь; у заглушки его нет, и выдавать
            # приближение под именем «tokens» значило бы мерить не то.
            raise ValueError(
                "prompt_format=tokens требует tokenizer.model: с --stub "
                "раскладка обучения не собирается"
            )
        self.seed = int(seed)
        self.max_len = int(max_len)
        self.stub = bool(stub)
        self.prompt_format = prompt_format
        self.config_path = config_path
        self.ckpt = ckpt
        self.tokenizer_dir = tokenizer_dir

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

        В ``tokens`` ``prompt_tokens`` — длина ``prompt_ids`` (ровно токены
        обучения, ADR-082); в ``text``/``--stub`` — прежняя мера.
        """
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
        if self.prompt_format == "tokens":
            # Каталог tools[] уже в system-сообщении (prepare_messages) — он
            # токенизируется вместе с ходом, как в SFT, и R2 не теряет схемы.
            _pad_id, _bos_id, eos_id = tokenizer_special_ids(tokenizer)
            prompt_ids = build_prompt_ids(
                tokenizer, prepare_messages(messages, tools), eos_id=eos_id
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
        with self._generate_lock:
            out_ids = self._generate_fast(
                self._params,
                self._cfg,
                prompt_ids,
                new_tokens,
                float(temperature),
                int(seed),
                top_p=float(top_p),
                max_len=self.max_len,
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
            "prompt_format": self.model.prompt_format,
            "message": message,
            "finish_reason": finish_reason,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
        }

    def chat(self, payload: Any) -> dict[str, Any]:
        """Полный JSON-ответ ``chat.completion`` (non-stream путь)."""
        result = self._complete(payload)
        response = {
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
        }
        if result["prompt_format"] == "tokens":
            # Поле появляется только на новом пути: ``text`` остаётся
            # побайтово прежним ответом.
            response["x_axiom_prompt_format"] = result["prompt_format"]
        return response

    def chat_stream(self, payload: Any) -> tuple[int, list[dict[str, Any]]]:
        """Одноразовая SSE-лента: ``(seed, чанки)``; ``[DONE]`` пишет транспорт."""
        result = self._complete(payload)
        options = payload.get("stream_options")
        include_usage = (
            isinstance(options, dict) and options.get("include_usage") is True
        )

        def chunk(choices: list[dict[str, Any]]) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "id": result["id"],
                "object": "chat.completion.chunk",
                "created": result["created"],
                "model": MODEL_NAME,
                "choices": choices,
                "x_axiom_seed": result["seed"],
            }
            if result["prompt_format"] == "tokens":
                payload["x_axiom_prompt_format"] = result["prompt_format"]
            return payload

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
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True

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
        self._send_json(
            200,
            response,
            headers={
                "X-Axiom-Seed": str(seed),
                "x_axiom_seed": str(seed),
            },
        )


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
    prompt_format: str = "text",
    config_path: Optional[str | Path] = None,
    ckpt: Optional[str | Path] = None,
    tokenizer_dir: Optional[str | Path] = None,
) -> PocketHTTPServer:
    """Собрать сервер без запуска (тесты поднимают его в потоке)."""
    model = PocketModel(
        seed=seed,
        max_len=max_len,
        stub=stub,
        prompt_format=prompt_format,
        config_path=Path(config_path) if config_path is not None else None,
        ckpt=Path(ckpt) if ckpt is not None else None,
        tokenizer_dir=Path(tokenizer_dir) if tokenizer_dir is not None else None,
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
        "--prompt-format",
        choices=PROMPT_FORMATS,
        default="tokens",
        help=(
            "раскладка промпта: text — build_prompt (прежнее поведение); "
            "tokens — ids обучения с EOS-разделителями ходов (ADR-082)"
        ),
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
    if args.prompt_format == "tokens" and args.stub:
        # Заглушка не токенизирует: для --stub раскладка всегда текстовая.
        args.prompt_format = "text"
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
        prompt_format=args.prompt_format,
        config_path=args.config_path,
        ckpt=args.ckpt,
        tokenizer_dir=args.tokenizer_dir,
    )
    host, port = server.server_address[0], server.server_address[1]
    sys.stderr.write(
        f"pocket_server: http://{host}:{port} model={MODEL_NAME} "
        f"seed={args.seed} stub={bool(args.stub)} "
        f"prompt_format={args.prompt_format} "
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
