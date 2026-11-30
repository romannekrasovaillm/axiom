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
* промпт собирается детерминированно в формате
  ``<|system|>…<|user|>…<|assistant|>`` (``run_sft_smoke.document_text``), без
  скрытых добавок; каталог инструментов — явная часть системного промпта.

CLI::

    python3 env/pocket_server.py --config-path net/config-arch195m.json \\
        --ckpt PATH --tokenizer-dir DIR --host 127.0.0.1 --port 8099 \\
        --seed 1337 [--max-len 8192] [--stub]

``--stub`` подменяет генератор детерминированной заглушкой: эхо последнего
user-сообщения и ``<tool_call>`` при наличии ``tools[]``.  Тесты пакета H2
используют только этот режим (без JAX/чекпоинта).

Контракт выхода роли (ADR-082 §2; флаги по умолчанию выключены — прежнее
поведение побайтово):

* ``--decode-guard {none,r9,r4,r2}`` — детерминированное ограниченное
  декодирование: байтовый автомат JSON по схеме роли
  (``docs/specs/role-sft-v1.schema.json``, ``$defs`` r9_contract/r4_findings/
  r2_call) маскирует токены, выходящие за грамматику; на принимающем
  состоянии (корень закрыт) разрешён только ``eos`` — генерация
  останавливается сама, пост-обрезка не нужна; ``temperature=0`` (AD-11)
  по умолчанию, см. ``--guard-temperature``; ``seed`` запроса сохраняется
  как есть; при ``tools[]`` (R2) грамматика
  переключается на конверт ``<tool_call>{...}</tool_call>``;
  **грамматика компактная**: незначащий whitespace (пробел/\t/\r/\n) вне
  строковых значений не допускается, поэтому ответ не несёт ``": "`` и
  ``", "`` (цель 60–90 токенов вместо 512); внутри строк текст свободен;
* ``--no-repeat-ngram N`` (0 — выключено, 2..8) — бан повтора N-граммы
  токенов по префиксу prompt+out (то же правило, что в
  ``env/jaxlm_adapter``); композиция «грамматика + no-repeat» передаётся
  декодеру через ``ban_fn``; **приоритет у грамматики**: no-repeat действует
  только в свободном строковом состоянии и никогда не снимает последний
  грамматически допустимый токен (иначе — ``grammar_deadlock``);
* ``--role-max-tokens N`` (по умолчанию 512) — потолок выхода ролей;
  ``--schema PATH`` — схема контракта (по умолчанию репо-относительный путь);
* наблюдаемость: поля ``x_axiom_decode_guard``/``x_axiom_finish_reason``
  (``eos|grammar_accept|max_tokens|guard_deadlock``) в JSON-теле и заголовки
  ``x-axiom-decode-guard``/``x-axiom-finish-reason``; добавляются только при
  включённом guard, при ``none`` ответ прежний побайтово; лог вызова
  (``role``, ``guard``, ``finish_reason``, ``completion_tokens``) — в stderr;
* ``--decode-guard != none`` вместе с ``--stub`` — 400 ``invalid_request``
  с текстом «guard требует реальной модели»: заглушка не маскирует
  отсутствие грамматики;
* ``--return-ids`` — в non-stream JSON-ответе верхнего уровня отдаются
  ``prompt_ids``/``response_ids``: ровно те id, что поданы в модель и выданы
  моделью (пустые id — поля не добавляются); ``/health`` получает
  ``"return_ids": true``.  Без флага тело ответа и health прежние побайтово.
* ``/health`` отдаёт идентификатор весов для сверки on-policy перезагрузки:
  ``tree_hash`` — 16-символьный префикс ``net.checkpoint.tree_hash(params)``
  (считается один раз при загрузке, до загрузки — ``null``), а также
  ``no_repeat_ngram`` и ``role_max_tokens`` (``null`` до загрузки) и ``ckpt``
  — каталог ``--ckpt`` без домашнего префикса (поле отсутствует, если
  ``--ckpt`` не задан).  Генерация от этих полей не меняется.
* ``--guard-temperature {zero,request}`` (по умолчанию ``zero``) —
  температура при включённой грамматике: ``zero`` — принудительный 0
  (AD-11, прежнее поведение побайтово); ``request`` — температура и top_p
  из запроса (сэмплированные роллауты RLVR, ADR-084 §3a); маска грамматики,
  no-repeat и стоп по принимающему состоянию не меняются.  ``/health`` в
  режиме ``request`` отдаёт ``"guard_temperature": "request"``; в режиме
  по умолчанию поле не добавляется.
* ``--think-budget N`` (ADR-086 п. 4; 0 — выключено) — блок мысли перед
  контрактом: ``N`` из {32, 64, …, 256}.  До ``</think>`` маски грамматики
  не действуют (свободный текст), после маркера — прежняя маска роли;
  бездумный ход (сразу контракт) валиден.  При исчерпании бюджета без
  закрывающего маркера фасад принудительно дописывает ``</think>`` и
  продолжает декод под грамматикой контракта.  Маркеры — обычный текст,
  словарь не меняется.  ``/health`` в этом режиме отдаёт ``think_budget``;
  при 0 ответ и health прежние побайтово.
* ``--role-render {none,compact-v1}`` (по умолчанию ``none`` — прежнее
  поведение побайтово) — рендер входа ролей **до** сериализации chat-v1:
  к входным ``messages`` применяется ``tools/role_render.py::render_compact``
  (та же функция и тот же ``max_chars``, что у клиента эвала и сборщика
  данных; ADR-082 §3, находка train/serve skew 29.11).  Раскладка чата
  (``--prompt-format tokens``, ADR-083) не меняется: рендерятся только
  содержимые ходов, порядок/EOS/BOS — прежние.  ``/health`` всегда отдаёт
  ``role_render`` — по нему оператор приёмки сверяет фактический режим
  фасада (пин значением, а не декларацией).
* ``--role-verify {off,report,enforce}`` (по умолчанию ``off`` — прежний
  ответ побайтово) — верификатор R9 (ADR-088 с поправкой от 29.11,
  ``env/role_verify.py``): журнал шагов читается из исходных ``messages``
  **до** ``generate`` (внутри него журнал уже отрендерен), ответ модели
  сверяется с оракулом после ``compose_message``.  ``report`` — ответ не
  меняется, в тело пишется ``x_axiom_verifier``; ``enforce`` — обслуживаемый
  контракт: ``status`` := оракул только при ``status_mismatch``
  (``status_model`` сохраняется), при ``journal_truncated`` статус — из
  полного журнала, при ``journal_absent``/``journal_ambiguous``/
  ``journal_malformed`` статус не трогается, ссылки ``step:<id>`` вне журнала
  заменяются маркером (``ref_masked_count``).  Тело: ``x_axiom_verifier
  {mode, codes[], status_model, status_served, overridden, journal_found,
  ref_masked_count}`` (+ диагностика); только при включённом верификаторе —
  схема ``role-sft-v1`` и грамматика не меняются.  ``/health`` всегда отдаёт
  ``role_verify``.  Пределы длины и вложенности user-текста (любой
  сканирующий путь — верификатор или рендер ``compact-v1``) — 400
  ``invalid_request``, а не 500.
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
from typing import Any, Mapping, NamedTuple, Optional, Sequence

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

#: Ровно один блок вызова; DOTALL — JSON может занимать несколько строк.
#: Раскладка входа (ADR-083): ``env.role_prompt`` — канон ``chat-v1``.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    from env.role_prompt import build_prompt_ids
except ImportError:  # pragma: no cover — запуск скриптом: sys.path[0] = env/
    from role_prompt import build_prompt_ids

#: Общие stdlib-only модули ``tools/`` фасада: блок мысли (ADR-086,
#: ``role_think`` — одна реализация среза для фасада, эвала и RL) и
#: единственный рендерер входа ролей (ADR-082 §3, ``role_render`` — тот же
#: модуль, что у клиента эвала и сборщика данных).  Путь ``tools/``
#: добавляется так же, как для ``build_sft_mix`` при загрузке чекпойнта;
#: на уровне модуля эти импорты не тянут JAX/Orbax.
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import role_think  # noqa: E402  (путь добавлен выше)
import role_render as role_render_mod  # noqa: E402
try:
    from env import role_verify as role_verify_mod
except ImportError:  # pragma: no cover — запуск скриптом: sys.path[0] = env/
    import role_verify as role_verify_mod

strip_think = role_think.strip_think
THINK_OPEN = role_think.THINK_OPEN
THINK_CLOSE = role_think.THINK_CLOSE

#: Форматы промпта: ``text`` — прежний ``build_prompt`` побайтово; ``tokens`` —
#: ids в раскладке SFT (BOS, EOS-разделители ходов, ADR-083).
PROMPT_FORMATS = ("text", "tokens")

#: Режимы рендера входа ролей до сериализации (ADR-082 §3).
ROLE_RENDERS = ("none", role_render_mod.RENDER_ID)

#: Режимы верификатора R9 (ADR-088): ``off`` — прежний ответ побайтово.
ROLE_VERIFY_MODES = role_verify_mod.MODES

#: Контракт выхода роли (ADR-082 §2): режимы --decode-guard, потолок выхода,
#: схема роли и наблюдаемые причины остановки guard-декода.
DECODE_GUARDS = ("none", "r9", "r4", "r2")

#: Режимы температуры под грамматикой (ADR-084 §3a): zero — принудительный 0
#: (AD-11), request — температура/top_p запроса (сэмплированные роллауты).
GUARD_TEMPERATURES = ("zero", "request")
DEFAULT_ROLE_MAX_TOKENS = 512
DEFAULT_SCHEMA_PATH = "docs/specs/role-sft-v1.schema.json"
FINISH_EOS = "eos"
FINISH_GRAMMAR_ACCEPT = "grammar_accept"
FINISH_MAX_TOKENS = "max_tokens"
FINISH_GUARD_DEADLOCK = "guard_deadlock"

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


def apply_role_render(
    messages: list[dict[str, Any]], role_render: str = "none"
) -> list[dict[str, Any]]:
    """Рендер входа ролей до сериализации: ``none`` — identity (ADR-082 §3).

    Вызывается **до** ``prepare_messages``/``build_prompt_ids`` — форма входа
    в модель та же, что у клиента эвала и сборщика данных: одна функция
    (``tools/role_render.render_compact``) и один ``max_chars`` по умолчанию.
    Неизвестный идентификатор — ошибка конфигурации, а не тихий ``none``.
    """
    if role_render not in ROLE_RENDERS:
        raise ValueError(
            f"role_render={role_render!r}: ожидается {'|'.join(ROLE_RENDERS)}"
        )
    if role_render == "none":
        return messages
    return role_render_mod.render_compact(messages)


def prepare_messages(
    messages: list[dict[str, Any]],
    tools: Any = None,
    role_render: str = "none",
) -> list[dict[str, str]]:
    """Сообщения запроса с каталогом ``tools[]`` в системном сообщении.

    Общий путь для ``text`` (``build_prompt``) и ``tokens``
    (``build_prompt_ids``): в ``tokens`` каталог оказывается в system-ходе
    **до** токенизации, поэтому R2 не теряет схемы инструментов.

    Рендер ``compact-v1`` применяется к входным ``messages`` до каталога
    инструментов и до токенизации; ``none`` — прежний путь побайтово.
    """
    messages = apply_role_render(messages, role_render)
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


def build_prompt(
    messages: list[dict[str, Any]],
    tools: Any = None,
    role_render: str = "none",
) -> str:
    """Детерминированный промпт ``<|role|>content`` + завершающий assistant-тег.

    Каталог ``tools[]`` дописывается в системное сообщение (первое, если оно
    есть; иначе вставляется синтетическое system-сообщение в начало).  Это
    единственная добавка к сообщениям запроса — фиксированная и проверяемая.

    ``role_render`` — тот же рендер входа, что у ``prepare_messages``:
    применяется до сборки текста, поэтому ``--role-render compact-v1``
    меняет только содержимое user-ходов, а не раскладку чата.
    """
    prepared = prepare_messages(messages, tools, role_render=role_render)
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
        #: id eos в словаре модели: им останавливается и guard-декод.
        self.eos_id = int(getattr(tokenizer, "eos_id", 2))
        #: Спецтокены словаря для раскладки chat-v1 (ADR-083) — только чтение.
        self.pad_id = int(getattr(tokenizer, "pad_id", 0))
        self.bos_id = int(getattr(tokenizer, "bos_id", 1))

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

    def token_bytes(self) -> dict[int, bytes]:
        """Таблица ``id → байты`` токена — ровно то, что склеивает ``decode``.

        ByteLevel-глифы переводятся обратным отображением, added-токены —
        своей UTF-8-строкой (порядок тот же, что в :meth:`decode`).  Маска
        грамматики считает допустимость токена по этим байтам.
        """
        table: dict[int, bytes] = {}
        for token_id, token in self._id_to_token.items():
            data = bytearray()
            for char in token:
                byte = self._unicode_to_byte.get(char)
                if byte is None:
                    data.extend(char.encode("utf-8"))
                else:
                    data.append(byte)
            table[int(token_id)] = bytes(data)
        for token_id, added in self._added_tokens.items():
            table[int(token_id)] = str(added).encode("utf-8")
        return table


# ---------------------------------------------------------------------------
# Контракт выхода роли: байтовый автомат JSON по схеме (ADR-082 §2)
# ---------------------------------------------------------------------------

#: $defs схемы role-sft-v1: корень выхода каждой роли.
_ROLE_SCHEMA_DEFS = {"r9": "r9_contract", "r4": "r4_findings", "r2": "r2_call"}

#: Конверт R2 при наличии ``tools[]`` в запросе (ADR-082 §2).
_R2_TOOL_CALL_OPEN = b"<tool_call>"
_R2_TOOL_CALL_CLOSE = b"</tool_call>"

_WS_BYTES = frozenset(b" \t\r\n")
_DIGITS = frozenset(b"0123456789")
_DIGITS_19 = frozenset(b"123456789")
_HEX = frozenset(b"0123456789abcdefABCDEF")
_STRING_ESCAPES = frozenset(b'"\\/bfnrt')
_ANY_FIRST = frozenset(b'"-0123456789ntf{[')
_NUMBER_FIRST = frozenset(b"-0123456789")

_LBRACE = ord("{")
_RBRACE = ord("}")
_LBRACKET = ord("[")
_RBRACKET = ord("]")
_COMMA = ord(",")
_COLON = ord(":")
_QUOTE = ord('"')
_BACKSLASH = ord("\\")
_MINUS = ord("-")
_PLUS = ord("+")
_DOT = ord(".")
_ZERO = ord("0")
_CHAR_T = ord("t")
_CHAR_F = ord("f")
_CHAR_N = ord("n")
_CHAR_E = ord("e")
_CHAR_U = ord("u")

#: Отказ шага автомата: ``(stack, lex, consumed) == _REJECT``.
_REJECT: tuple = (None, None, False)


class _UnsupportedSchema(ValueError):
    """Схема роли вне поддержанного грамматикой подмножества JSON Schema."""


class _SchemaNode(NamedTuple):
    """Узел скомпилированной схемы (ссылки на детей — индексы ``_nodes``)."""

    kind: str
    props: tuple = ()
    required: frozenset = frozenset()
    additional: Optional[int] = None
    items: Optional[int] = None
    values: tuple = ()
    alternatives: tuple = ()


class _SchemaCompiler:
    """Компилятор подмножества JSON Schema в таблицу узлов `_SchemaNode`.

    Поддержано: ``type`` (object/array/string/integer/number/boolean/null),
    ``properties``/``required``/``additionalProperties``, ``items``,
    ``enum`` строк, ``const`` строки или null, ``anyOf``, локальные ``$ref``
    (``#/...``).  Вне поддержки — честный fail-closed `_UnsupportedSchema`:
    ``minItems > 0``, строковые/числовые ограничения (``pattern``,
    ``minLength``, ``minimum`` — это работа механического оракула, не
    грамматики), внешние и рекурсивные ``$ref``.
    """

    def __init__(self, document: dict[str, Any]) -> None:
        self.document = document
        self.nodes: list[_SchemaNode] = [_SchemaNode("any")]
        self._cache: dict[str, int] = {}
        self._refs_in_progress: set[str] = set()

    def node(self, schema: Any, where: str = "#") -> int:
        if not isinstance(schema, dict):
            raise _UnsupportedSchema(f"{where}: узел схемы не объект")
        try:
            key = json.dumps(schema, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise _UnsupportedSchema(f"{where}: узел не сериализуется: {exc}") from exc
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        index = self._compile(schema, where)
        self._cache[key] = index
        return index

    def _add(self, node: _SchemaNode) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _compile(self, schema: dict[str, Any], where: str) -> int:
        if "$ref" in schema:
            ref = str(schema["$ref"])
            if ref in self._refs_in_progress:
                raise _UnsupportedSchema(
                    f"{where}: рекурсивный $ref {ref!r} не поддержан"
                )
            target = self._resolve_ref(ref, where)
            self._refs_in_progress.add(ref)
            try:
                return self.node(target, f"$ref {ref}")
            finally:
                self._refs_in_progress.discard(ref)
        if "anyOf" in schema:
            branches = schema["anyOf"]
            if not isinstance(branches, list) or not branches:
                raise _UnsupportedSchema(f"{where}: пустой anyOf")
            alternatives = tuple(
                self.node(branch, f"{where}.anyOf[{i}]")
                for i, branch in enumerate(branches)
            )
            return self._add(_SchemaNode("choice", alternatives=alternatives))
        if "const" in schema:
            value = schema["const"]
            if value is None:
                return self._add(_SchemaNode("null"))
            if isinstance(value, str):
                return self._add(
                    _SchemaNode("enum", values=(value.encode("utf-8"),))
                )
            raise _UnsupportedSchema(f"{where}: const {value!r} не поддержан")
        if "enum" in schema:
            values = schema["enum"]
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(item, str) for item in values)
            ):
                raise _UnsupportedSchema(
                    f"{where}: enum поддержан только для непустых строк"
                )
            return self._add(
                _SchemaNode(
                    "enum",
                    values=tuple(sorted({item.encode("utf-8") for item in values})),
                )
            )
        type_name = schema.get("type")
        if type_name is None:
            if "properties" in schema or "required" in schema:
                type_name = "object"
            elif "items" in schema:
                type_name = "array"
            else:
                return 0  # any JSON value
        if type_name == "object":
            properties = schema.get("properties") or {}
            if not isinstance(properties, dict):
                raise _UnsupportedSchema(f"{where}: properties не объект")
            props = tuple(
                sorted(
                    (str(name), self.node(sub, f"{where}.properties.{name}"))
                    for name, sub in properties.items()
                )
            )
            required = frozenset(str(name) for name in (schema.get("required") or []))
            extra = schema.get("additionalProperties", True)
            if extra is False:
                additional: Optional[int] = None
            elif extra is True or extra is None:
                additional = 0
            else:
                additional = self.node(extra, f"{where}.additionalProperties")
            return self._add(
                _SchemaNode(
                    "object",
                    props=props,
                    required=required,
                    additional=additional,
                )
            )
        if type_name == "array":
            min_items = schema.get("minItems") or 0
            if (
                isinstance(min_items, int)
                and not isinstance(min_items, bool)
                and min_items > 0
            ):
                raise _UnsupportedSchema(f"{where}: minItems > 0 не поддержан")
            items = (
                self.node(schema["items"], f"{where}.items")
                if "items" in schema
                else 0
            )
            return self._add(_SchemaNode("array", items=items))
        if type_name in ("string", "integer", "number", "boolean", "null"):
            return self._add(_SchemaNode(str(type_name)))
        raise _UnsupportedSchema(f"{where}: тип {type_name!r} не поддержан")

    def _resolve_ref(self, ref: str, where: str) -> Any:
        if not ref.startswith("#/"):
            raise _UnsupportedSchema(f"{where}: внешний $ref {ref!r} не поддержан")
        target: Any = self.document
        for part in ref[2:].split("/"):
            if not isinstance(target, dict) or part not in target:
                raise _UnsupportedSchema(f"{where}: $ref {ref!r} не разрешён")
            target = target[part]
        return target


class RoleJsonGrammar:
    """Байтовый автомат выхода роли по схеме `role-sft-v1` (ADR-082 §2).

    Состояние — ``(stack, lex)`` из hashable tuple: стек контейнеров и
    лексический режим.  Внутри строк алфавит свободный (русский текст не
    ограничивается — ``"`` закрывает строку, ``\\`` открывает escape); вне
    строк допустимы только структурные байты JSON.  Ключи и enum-строки
    собираются с проверкой префикса, дубликаты ключей запрещены, на закрытии
    объекта проверяется полнота ``required``.

    * ``allowed(token_bytes)`` — пробное продолжение из текущего состояния
      (на принимающем состоянии ложно для любого непустого входа: разрешён
      только ``eos``);
    * ``accepting`` — корень закрыт;
    * ``allowed_ids(table)`` — frozenset разрешённых id словаря, кэшируется
      по состоянию автомата (внутри свободной строки состояние не зависит от
      накопленного текста, поэтому кэш реально попадает).
    * ``compact`` (по умолчанию True) — компактный JSON: незначащий
      whitespace вне строковых значений не допускается (``"status": "``
      запрещено, только ``"status":"``); ``compact=False`` возвращает
      прежнюю whitespace-терпимую грамматику для A/B и регрессии.
    """

    def __init__(
        self,
        role: str,
        document: dict[str, Any],
        *,
        has_tools: bool = False,
        compact: bool = True,
    ) -> None:
        if role not in _ROLE_SCHEMA_DEFS:
            raise _UnsupportedSchema(
                f"роль {role!r} не из {sorted(_ROLE_SCHEMA_DEFS)}"
            )
        def_name = _ROLE_SCHEMA_DEFS[role]
        defs = document.get("$defs")
        if not isinstance(defs, dict) or def_name not in defs:
            raise _UnsupportedSchema(f"в схеме нет $defs/{def_name} (роль {role})")
        compiler = _SchemaCompiler(document)
        root = compiler.node(defs[def_name], f"$defs.{def_name}")
        nodes = list(compiler.nodes)
        self.role = role
        self.compact = bool(compact)
        self.prefix = b""
        self.suffix = b""
        if role == "r2" and has_tools:
            branch = nodes[root]
            if branch.kind != "choice":
                raise _UnsupportedSchema("R2+tools: корень схемы не anyOf")
            object_branches = [
                alt for alt in branch.alternatives if nodes[alt].kind == "object"
            ]
            if len(object_branches) != 1:
                raise _UnsupportedSchema(
                    "R2+tools: нужна ровно одна объектная ветвь r2_call"
                )
            root = object_branches[0]
            self.prefix = _R2_TOOL_CALL_OPEN
            self.suffix = _R2_TOOL_CALL_CLOSE
        # Служебные узлы для рекурсивного «any»: открытый объект и массив.
        self._any_object = len(nodes)
        nodes.append(_SchemaNode("object", additional=0))
        self._any_array = len(nodes)
        nodes.append(_SchemaNode("array", items=0))
        self._nodes = tuple(nodes)
        self._root = root
        self._first_cache: dict[int, frozenset] = {}
        # Различимость ветвей anyOf проверяется на сборке (fail-closed).
        self._first_bytes(self._root)
        self._state_cache: dict[tuple, frozenset] = {}
        self._first_state_cache: dict[tuple, frozenset] = {}
        self.reset()

    # -- состояние ---------------------------------------------------------

    def reset(self) -> None:
        if self.prefix:
            self._state: tuple = ((), ("prefix", 0))
        else:
            self._state = ((), ("value", self._root))

    @property
    def accepting(self) -> bool:
        return self._state[1][0] == "done"

    @property
    def in_free_string(self) -> bool:
        """Внутри свободного строкового значения (не enum и не ключ).

        Только в этом состоянии no-repeat-бан безопасен: алфавит строки
        свободный (русский текст), грамматика не сужает его до пары токенов.
        """
        return self._state[1][0] == "string"

    def _ws(self, byte: int) -> bool:
        """Незначащий whitespace вне значения: только в legacy-грамматике."""
        return byte in _WS_BYTES and not self.compact

    @property
    def state_key(self) -> tuple:
        """Канонический ключ состояния для кэшей масок (hashable tuple)."""
        return self._state

    def feed(self, data: bytes) -> bool:
        new_state = self._feed(self._state, data)
        if new_state is None:
            return False
        self._state = new_state
        return True

    def allowed(self, token_bytes: bytes) -> bool:
        if not token_bytes:
            return True
        return self._feed(self._state, bytes(token_bytes)) is not None

    # -- маска словаря -----------------------------------------------------

    def allowed_ids(self, table: "_TokenIndex") -> frozenset:
        """Разрешённые id словаря из текущего состояния (кэш по состоянию)."""
        if self.accepting:
            eos = int(table.eos_id)
            if 0 <= eos < int(table.vocab_size):
                return frozenset((eos,))
            return frozenset()
        cached = self._state_cache.get(self._state)
        if cached is not None:
            return cached
        if self._state[1][0] == "string":
            # Свободная строка: все токены без кавычки/слэша допустимы всегда.
            allowed = set(table.string_safe_ids)
            candidates: tuple[int, ...] = table.string_unsafe_ids
        else:
            allowed = set()
            candidates = ()
            for byte in self._allowed_first_bytes():
                candidates = candidates + table.ids_by_first.get(byte, ())
        for token_id in candidates:
            data = table.bytes_by_id.get(token_id)
            if not data:
                continue  # пустой токен не продвигает выход
            if self._feed(self._state, data) is not None:
                allowed.add(token_id)
        result = frozenset(allowed)
        self._state_cache[self._state] = result
        return result

    def _allowed_first_bytes(self) -> frozenset:
        """Байты, которыми можно продолжить выход (пробы по одному байту)."""
        cached = self._first_state_cache.get(self._state)
        if cached is not None:
            return cached
        result = frozenset(
            byte
            for byte in range(256)
            if self._feed(self._state, bytes((byte,))) is not None
        )
        self._first_state_cache[self._state] = result
        return result

    def _first_bytes(self, node_index: int) -> frozenset:
        cached = self._first_cache.get(node_index)
        if cached is not None:
            return cached
        node = self._nodes[node_index]
        if node.kind == "any":
            result = _ANY_FIRST
        elif node.kind in ("string", "enum"):
            result = frozenset((_QUOTE,))
        elif node.kind in ("integer", "number"):
            result = _NUMBER_FIRST
        elif node.kind == "boolean":
            result = frozenset((_CHAR_T, _CHAR_F))
        elif node.kind == "null":
            result = frozenset((_CHAR_N,))
        elif node.kind == "object":
            result = frozenset((_LBRACE,))
        elif node.kind == "array":
            result = frozenset((_LBRACKET,))
        elif node.kind == "choice":
            result = frozenset()
            for alternative in node.alternatives:
                branch = self._first_bytes(alternative)
                if result & branch:
                    raise _UnsupportedSchema(
                        "anyOf: ветви неразличимы по первому байту"
                    )
                result = result | branch
        else:  # pragma: no cover — kind закрыт компилятором
            raise _UnsupportedSchema(f"узел {node.kind!r} без первых байтов")
        self._first_cache[node_index] = result
        return result

    # -- шаги автомата -----------------------------------------------------

    def _feed(self, state: tuple, data: bytes) -> Optional[tuple]:
        stack, lex = state
        for byte in data:
            while True:
                stack, lex, consumed = self._step(stack, lex, byte)
                if stack is None:
                    return None
                if consumed:
                    break
        return (stack, lex)

    def _step(self, stack: tuple, lex: tuple, byte: int) -> tuple:
        mode = lex[0]

        if mode == "done":
            # Принимающее состояние: разрешён только eos (его здесь нет).
            return _REJECT

        if mode == "value":
            if self._ws(byte):
                return (stack, lex, True)
            return self._start_value(stack, lex[1], byte)

        if mode == "between":
            _, kind, node_index = lex
            if self._ws(byte):
                return (stack, lex, True)
            if byte == _COMMA:
                if kind == "object":
                    # all properties used && additional запрещён → запятая
                    # ведёт в «ключ невозможен» (дедлок всей грамматики).
                    if not self._has_next_property(node_index, stack[-1][2]):
                        return _REJECT
                    return (stack, ("key", node_index, False), True)
                return (stack, ("array_value", node_index), True)
            if kind == "object" and byte == _RBRACE:
                return self._close_object(stack)
            if kind == "array" and byte == _RBRACKET:
                return self._close_array(stack)
            return _REJECT

        if mode == "key":
            _, node_index, allow_close = lex
            if self._ws(byte):
                return (stack, lex, True)
            if byte == _RBRACE and allow_close:
                return self._close_object(stack)
            if byte == _QUOTE:
                return (stack, ("key_string", node_index, b""), True)
            return _REJECT

        if mode == "key_string":
            _, node_index, buf = lex
            if byte == _QUOTE:
                return self._finish_key(stack, node_index, buf)
            if byte == _BACKSLASH:
                return _REJECT  # ключи контракта — сырые байты имени
            if byte < 0x20:
                return _REJECT
            buf = buf + bytes((byte,))
            if not self._key_can_extend(node_index, buf):
                return _REJECT
            return (stack, ("key_string", node_index, buf), True)

        if mode == "colon":
            if self._ws(byte):
                return (stack, lex, True)
            if byte != _COLON:
                return _REJECT
            _, node_index = lex
            pending = stack[-1][3]
            return (stack, ("value", pending[1]), True)

        if mode in ("array_first", "array_value"):
            _, node_index = lex
            if self._ws(byte):
                return (stack, lex, True)
            if mode == "array_first" and byte == _RBRACKET:
                return self._close_array(stack)
            return self._start_value(stack, self._nodes[node_index].items, byte)

        if mode == "string":
            if byte == _QUOTE:
                new_stack, new_lex = self._complete_value(stack)
                return (new_stack, new_lex, True)
            if byte == _BACKSLASH:
                return (stack, ("string_escape",), True)
            if byte < 0x20:
                # Сырые control-байты JSON запрещает: только через \u00XX.
                return _REJECT
            return (stack, lex, True)

        if mode == "string_escape":
            if byte in _STRING_ESCAPES:
                return (stack, ("string",), True)
            if byte == _CHAR_U:
                return (stack, ("string_unicode", 4), True)
            return _REJECT

        if mode == "string_unicode":
            _, remaining = lex
            if byte not in _HEX:
                return _REJECT
            if remaining <= 1:
                return (stack, ("string",), True)
            return (stack, ("string_unicode", remaining - 1), True)

        if mode == "enum_string":
            _, node_index, buf = lex
            values = self._nodes[node_index].values
            if byte == _QUOTE:
                if buf not in values:
                    return _REJECT
                new_stack, new_lex = self._complete_value(stack)
                return (new_stack, new_lex, True)
            if byte == _BACKSLASH:
                return _REJECT
            buf = buf + bytes((byte,))
            if not any(value.startswith(buf) for value in values):
                return _REJECT
            return (stack, ("enum_string", node_index, buf), True)

        if mode == "literal":
            _, node_index, remaining = lex
            if not remaining or byte != remaining[0]:
                return _REJECT
            remaining = remaining[1:]
            if not remaining:
                new_stack, new_lex = self._complete_value(stack)
                return (new_stack, new_lex, True)
            return (stack, ("literal", node_index, remaining), True)

        if mode == "number":
            return self._step_number(stack, lex, byte)

        if mode == "prefix":
            _, position = lex
            if byte != self.prefix[position]:
                return _REJECT
            position += 1
            if position >= len(self.prefix):
                return (stack, ("value", self._root), True)
            return (stack, ("prefix", position), True)

        if mode == "suffix":
            _, position = lex
            if byte != self.suffix[position]:
                return _REJECT
            position += 1
            if position >= len(self.suffix):
                return (stack, ("done",), True)
            return (stack, ("suffix", position), True)

        return _REJECT  # pragma: no cover — режимы закрыты

    def _start_value(self, stack: tuple, node_index: int, byte: int) -> tuple:
        node = self._nodes[node_index]
        kind = node.kind
        if kind == "choice":
            chosen: Optional[int] = None
            for alternative in node.alternatives:
                if byte in self._first_bytes(alternative):
                    if chosen is not None:
                        return _REJECT  # сборка отвергает такие схемы
                    chosen = alternative
            if chosen is None:
                return _REJECT
            return self._start_value(stack, chosen, byte)
        if kind == "any":
            return self._start_any_value(stack, byte)
        if kind == "object":
            if byte != _LBRACE:
                return _REJECT
            frame = ("object", node_index, frozenset(), None)
            return (stack + (frame,), ("key", node_index, True), True)
        if kind == "array":
            if byte != _LBRACKET:
                return _REJECT
            return (
                stack + (("array", node_index),),
                ("array_first", node_index),
                True,
            )
        if kind == "string":
            if byte != _QUOTE:
                return _REJECT
            return (stack, ("string",), True)
        if kind == "enum":
            if byte != _QUOTE:
                return _REJECT
            return (stack, ("enum_string", node_index, b""), True)
        if kind in ("integer", "number"):
            return self._start_number(stack, node_index, byte)
        if kind == "boolean":
            if byte == _CHAR_T:
                return (stack, ("literal", node_index, b"rue"), True)
            if byte == _CHAR_F:
                return (stack, ("literal", node_index, b"alse"), True)
            return _REJECT
        if kind == "null":
            if byte == _CHAR_N:
                return (stack, ("literal", node_index, b"ull"), True)
            return _REJECT
        return _REJECT

    def _start_any_value(self, stack: tuple, byte: int) -> tuple:
        if byte == _LBRACE:
            return (
                stack + (("object", self._any_object, frozenset(), None),),
                ("key", self._any_object, True),
                True,
            )
        if byte == _LBRACKET:
            return (
                stack + (("array", self._any_array),),
                ("array_first", self._any_array),
                True,
            )
        if byte == _QUOTE:
            return (stack, ("string",), True)
        if byte == _CHAR_T:
            return (stack, ("literal", 0, b"rue"), True)
        if byte == _CHAR_F:
            return (stack, ("literal", 0, b"alse"), True)
        if byte == _CHAR_N:
            return (stack, ("literal", 0, b"ull"), True)
        return self._start_number(stack, 0, byte)

    def _complete_value(self, stack: tuple) -> tuple:
        """Значение закрыто: обновить родительский контейнер/приём."""
        if not stack:
            if self.suffix:
                return ((), ("suffix", 0))
            return ((), ("done",))
        top = stack[-1]
        if top[0] == "object":
            _, node_index, seen, pending = top
            new_top = ("object", node_index, seen | {pending[0]}, None)
            return (
                stack[:-1] + (new_top,),
                ("between", "object", node_index),
            )
        return (stack, ("between", "array", top[1]))

    def _close_object(self, stack: tuple) -> tuple:
        _, node_index, seen, _pending = stack[-1]
        if not self._nodes[node_index].required.issubset(seen):
            return _REJECT
        new_stack, new_lex = self._complete_value(stack[:-1])
        return (new_stack, new_lex, True)

    def _close_array(self, stack: tuple) -> tuple:
        new_stack, new_lex = self._complete_value(stack[:-1])
        return (new_stack, new_lex, True)

    def _finish_key(self, stack: tuple, node_index: int, buf: bytes) -> tuple:
        try:
            name = buf.decode("utf-8")
        except UnicodeDecodeError:
            return _REJECT
        node = self._nodes[node_index]
        seen = stack[-1][2]
        if name in seen:
            return _REJECT
        child: Optional[int] = None
        for prop_name, prop_node in node.props:
            if prop_name == name:
                child = prop_node
                break
        if child is None:
            child = node.additional
        if child is None:
            return _REJECT
        new_top = ("object", node_index, seen, (name, child))
        return (stack[:-1] + (new_top,), ("colon", node_index), True)

    def _has_next_property(self, node_index: int, seen: frozenset | set) -> bool:
        """Есть ли в объекте ещё допустимый ключ (незанятый или additional)."""
        node = self._nodes[node_index]
        if node.additional is not None:
            return True
        return any(prop_name not in seen for prop_name, _ in node.props)

    def _key_can_extend(self, node_index: int, buf: bytes) -> bool:
        node = self._nodes[node_index]
        if node.additional is not None:
            return True
        return any(
            prop_name.encode("utf-8").startswith(buf)
            for prop_name, _prop_node in node.props
        )

    def _start_number(self, stack: tuple, node_index: int, byte: int) -> tuple:
        if byte == _MINUS:
            return (stack, ("number", node_index, 1), True)
        if byte == _ZERO:
            return (stack, ("number", node_index, 2), True)
        if byte in _DIGITS_19:
            return (stack, ("number", node_index, 3), True)
        return _REJECT

    def _step_number(self, stack: tuple, lex: tuple, byte: int) -> tuple:
        _, node_index, sub = lex
        is_integer = self._nodes[node_index].kind == "integer"
        # Завершённое число окончено структурным байтом: значение закрыто,
        # байт обрабатывается заново в родительском контексте.
        if sub in (2, 3, 5, 8) and (
            byte in _WS_BYTES or byte in (_COMMA, _RBRACE, _RBRACKET)
        ):
            new_stack, new_lex = self._complete_value(stack)
            return (new_stack, new_lex, False)
        if sub == 1:  # после '-'
            if byte == _ZERO:
                return (stack, ("number", node_index, 2), True)
            if byte in _DIGITS_19:
                return (stack, ("number", node_index, 3), True)
            return _REJECT
        if sub in (2, 3):  # 0 или целая часть
            if byte in _DIGITS:
                if sub == 2:
                    return _REJECT  # ведущий ноль запрещён JSON
                return (stack, lex, True)
            if byte == _DOT and not is_integer:
                return (stack, ("number", node_index, 4), True)
            if byte in (_CHAR_E, ord("E")) and not is_integer:
                return (stack, ("number", node_index, 6), True)
            return _REJECT
        if sub == 4:  # сразу после '.'
            if byte in _DIGITS:
                return (stack, ("number", node_index, 5), True)
            return _REJECT
        if sub == 5:  # дробная часть
            if byte in _DIGITS:
                return (stack, lex, True)
            if byte in (_CHAR_E, ord("E")):
                return (stack, ("number", node_index, 6), True)
            return _REJECT
        if sub == 6:  # после e/E
            if byte in (_PLUS, _MINUS):
                return (stack, ("number", node_index, 7), True)
            if byte in _DIGITS:
                return (stack, ("number", node_index, 8), True)
            return _REJECT
        if sub == 7:  # после знака экспоненты
            if byte in _DIGITS:
                return (stack, ("number", node_index, 8), True)
            return _REJECT
        if sub == 8:  # экспонента
            if byte in _DIGITS:
                return (stack, lex, True)
            return _REJECT
        return _REJECT


class _TokenIndex:
    """Таблица ``id → байты`` для маски грамматики (строится раз на процесс).

    ``exclude_ids`` — спецтокены и eos: это не контент выхода, в маску они
    попадают только как eos на принимающем состоянии.  ``string_safe_ids`` —
    токены без ``"`` и ``\\`` (внутри свободной строки всегда допустимы);
    ``string_unsafe_ids`` симулируются автоматом.
    """

    def __init__(
        self,
        token_bytes_by_id: Mapping[int, bytes],
        vocab_size: int,
        eos_id: int,
        exclude_ids: frozenset = frozenset(),
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_id = int(eos_id)
        self.bytes_by_id: dict[int, bytes] = {}
        for raw_id, raw_bytes in token_bytes_by_id.items():
            token_id = int(raw_id)
            if token_id < 0 or token_id >= self.vocab_size:
                continue
            if token_id in exclude_ids:
                continue
            self.bytes_by_id[token_id] = bytes(raw_bytes)
        by_first: dict[int, list[int]] = {}
        safe: set[int] = set()
        unsafe: list[int] = []
        for token_id in sorted(self.bytes_by_id):
            data = self.bytes_by_id[token_id]
            if not data:
                continue  # пустой токен не продвигает выход — не разрешаем
            by_first.setdefault(data[0], []).append(token_id)
            if (
                b'"' in data
                or b"\\" in data
                or any(byte < 0x20 for byte in data)
            ):
                unsafe.append(token_id)
            else:
                safe.add(token_id)
        self.ids_by_first = {
            byte: tuple(ids) for byte, ids in by_first.items()
        }
        self.string_safe_ids = frozenset(safe)
        self.string_unsafe_ids = tuple(unsafe)


def _banned_next_tokens(ids: Sequence[int], n: int, vocab_size: int) -> set[int]:
    """Токены, дописывание которых создаёт повтор ``n``-граммы.

    Правило то же, что ``env.jaxlm_adapter._banned_next_tokens`` (§8.6,
    LAG-ADR-040): если ``ids[-(n-1):] + [t]`` уже встречалась в ``ids`` —
    ``t`` запрещён.  Здесь — компактная копия, чтобы фасад оставался
    stdlib-only на импорте (адаптер тянет окружение через свои модули).
    """
    if n < 2 or len(ids) < n - 1:
        return set()
    prefix = tuple(int(token) for token in ids[-(n - 1):])
    banned: set[int] = set()
    for start in range(0, len(ids) - n + 1):
        gram = tuple(int(token) for token in ids[start:start + n])
        if gram[: n - 1] == prefix:
            banned.add(gram[-1])
    return {token for token in banned if 0 <= token < vocab_size}


class _GuardDeadlock(RuntimeError):
    """Истинный дедлок грамматики: ни один токен словаря не продолжает выход.

    Возникает только когда ``allowed_ids`` пуст — то есть в словаре нет байта,
    который требует схема следующего состояния (неполный/чужой словарь).
    Это не ошибка запроса и не следствие no-repeat: декодер обязан
    остановиться и отдать уже сгенерированный префикс (HTTP 200,
    ``finish_reason=guard_deadlock``), а не 500.
    """

    def __init__(self, out_ids: Sequence[int]) -> None:
        super().__init__("грамматика не допускает ни одного токена словаря")
        self.out_ids = tuple(int(token) for token in out_ids)


class _ThinkBudgetReached(RuntimeError):
    """Бюджет мысли исчерпан без ``</think>``: мысли нужно принудительное закрытие.

    Это не дедлок грамматики и не ошибка запроса: фасад дописывает маркер
    ``</think>`` (обычный текст, ADR-086 п. 1) и продолжает декод под
    грамматикой контракта.  Исключение несёт уже сгенерированные id, чтобы
    префикс не потерялся.
    """

    def __init__(self, out_ids: Sequence[int]) -> None:
        super().__init__("бюджет мысли исчерпан: принудительное закрытие")
        self.out_ids = tuple(int(token) for token in out_ids)


class ThinkRoleGuard:
    """Маска роли с блоком мысли: свободный текст до ``</think>`` (ADR-086).

    Контракт интерфейса совпадает с :class:`RoleJsonGrammar`, поэтому
    композиция с :class:`_RoleGuardDecoder` (no-repeat, кэш банов) не
    меняется:

    * ``start`` — допустим либо открывающий маркер ``<think>``, либо первый
      байт контракта роли (бездумный ход по-прежнему валиден);
    * ``think`` — маски грамматики **не действуют**: разрешены все
      содержательные токены словаря, кроме ``eos``; ``</think>`` —
      обычный текст и распознаётся по байтам, в том числе на границе
      токенов;
    * после закрывающего маркера необязательный whitespace (сборщик SFT
      пишет ``</think>\\n{контракт}``) пропускается, затем действует
      прежняя маска роли;
    * при достижении бюджета без закрывающего маркера
      :attr:`think_budget_reached` поднимает принудительное закрытие в
      декодере — фасад допишет маркер и продолжит под грамматикой.

    Словарь не меняется: маркеры — обычные BPE-байты.
    """

    _WS = b" \t\r\n"

    def __init__(
        self,
        grammar: RoleJsonGrammar,
        table: "_TokenIndex",
        budget: int,
    ) -> None:
        budget = int(budget)
        if budget <= 0:
            raise ValueError("ThinkRoleGuard требует бюджет мысли > 0")
        self._grammar = grammar
        self._table = table
        self._budget = budget
        self.role = grammar.role
        self._open_bytes = THINK_OPEN.encode("utf-8")
        self._close_bytes = THINK_CLOSE.encode("utf-8")
        self._start_cache: dict[int, frozenset] = {}
        self._continue_cache: dict[int, frozenset] = {}
        self._free_ids = frozenset(
            int(token_id)
            for token_id, data in table.bytes_by_id.items()
            if data and int(token_id) != int(table.eos_id)
        )
        self._ws_ids = frozenset(
            int(token_id)
            for token_id, data in table.bytes_by_id.items()
            if data and all(byte in self._WS for byte in data)
        )
        self.reset()

    # -- состояние ---------------------------------------------------------

    def reset(self) -> None:
        self._grammar.reset()
        self._phase = "start"
        self._open_buf = bytearray()
        self._close_len = 0
        self._think_tokens = 0

    @property
    def phase(self) -> str:
        """``start|think|contract_ws|contract`` — для тестов и наблюдаемости."""
        return self._phase

    @property
    def think_tokens(self) -> int:
        """Сколько токенов ушло в блок мысли (маркеры открытия не считаются)."""
        return int(self._think_tokens)

    @property
    def think_budget_reached(self) -> bool:
        """Бюджет исчерпан, а ``</think>`` так и не встретился."""
        return bool(
            self._phase == "think"
            and self._budget > 0
            and self._think_tokens >= self._budget
        )

    @property
    def accepting(self) -> bool:
        return bool(self._phase == "contract" and self._grammar.accepting)

    @property
    def in_free_string(self) -> bool:
        """Свободный текст мысли и строковые значения контракта — оба true."""
        if self._phase == "think":
            return True
        if self._phase == "contract":
            return bool(self._grammar.in_free_string)
        return False

    @property
    def state_key(self) -> tuple:
        if self._phase == "start":
            return ("start", len(self._open_buf))
        if self._phase == "think":
            return ("think",)
        if self._phase == "contract_ws":
            return ("contract_ws", self._grammar.state_key)
        return ("contract", self._grammar.state_key)

    # -- поток байтов ------------------------------------------------------

    def feed(self, data: bytes) -> bool:
        if not data:
            return True
        if self._phase == "start":
            return self._feed_start(data)
        if self._phase == "think":
            # Считаем токены блока мысли: маркер открытия сюда не попадает
            # (фаза start), маркер закрытия — попадает, но он входит в бюджет:
            # так фактическая длина мысли никогда не превышает бюджет.
            self._think_tokens += 1
            return self._feed_think(data)
        if self._phase == "contract_ws":
            return self._feed_contract_ws(data)
        return self._grammar.feed(data)

    def _feed_start(self, data: bytes) -> bool:
        while data:
            if not self._open_buf:
                if data[0] == ord("<"):
                    self._open_buf = bytearray(b"<")
                    data = data[1:]
                    continue
                if not self._grammar.feed(data):
                    return False
                self._phase = "contract"
                return True
            expected = self._open_bytes[len(self._open_buf)]
            if data[0] == expected:
                self._open_buf.append(data[0])
                data = data[1:]
                if len(self._open_buf) == len(self._open_bytes):
                    self._phase = "think"
                    self._open_buf = bytearray()
                    if data:
                        # Токен содержит и маркер, и начало мысли: считаем
                        # его токеном мысли и продолжаем в фазе think.
                        self._think_tokens += 1
                        return self._feed_think(data)
                continue
            # Маркер не сложился: это не контракт роли и не мысль.  Отдаём
            # накопленное грамматике — она отвергнет вход (fail-closed).
            payload = bytes(self._open_buf) + data
            self._open_buf = bytearray()
            if not self._grammar.feed(payload):
                return False
            self._phase = "contract"
            return True
        return True

    def _feed_think(self, data: bytes) -> bool:
        while data:
            if data[0] == self._close_bytes[self._close_len]:
                self._close_len += 1
                data = data[1:]
                if self._close_len == len(self._close_bytes):
                    self._phase = "contract_ws"
                    self._close_len = 0
                    return self._feed_contract_ws(data) if data else True
                continue
            # Префикс закрывающего маркера оборвался — это обычный текст
            # мысли; байт может сам начать новый маркер.
            self._close_len = 0
            if data[0] == self._close_bytes[0]:
                self._close_len = 1
            data = data[1:]
        return True

    def _feed_contract_ws(self, data: bytes) -> bool:
        index = 0
        while index < len(data) and data[index] in self._WS:
            index += 1
        if index >= len(data):
            return True
        self._phase = "contract"
        return self._grammar.feed(data[index:])

    # -- маска словаря -----------------------------------------------------

    def allowed_ids(self, table: "_TokenIndex") -> frozenset:
        if self._phase == "think":
            return self._free_ids
        if self._phase == "contract_ws":
            return frozenset(
                set(self._ws_ids) | set(self._grammar.allowed_ids(table))
            )
        if self._phase == "start":
            if self._open_buf:
                return self._continue_ids(len(self._open_buf))
            cached = self._start_cache.get(0)
            if cached is None:
                cached = frozenset(
                    set(self._marker_start_ids()) | set(self._grammar.allowed_ids(table))
                )
                self._start_cache[0] = cached
            return cached
        return self._grammar.allowed_ids(table)

    def _marker_start_ids(self) -> frozenset:
        """Токены, начинающие ``<think>`` (префикс или полный маркер с хвостом)."""
        ids: set[int] = set()
        for token_id, data in self._table.bytes_by_id.items():
            if not data:
                continue
            if self._open_bytes.startswith(data) or data.startswith(
                self._open_bytes
            ):
                ids.add(int(token_id))
        return frozenset(ids)

    def _continue_ids(self, progress: int) -> frozenset:
        """Токены, продолжающие частично прочитанный ``<think>``."""
        cached = self._continue_cache.get(progress)
        if cached is not None:
            return cached
        remaining = self._open_bytes[progress:]
        ids: set[int] = set()
        for token_id, data in self._table.bytes_by_id.items():
            if not data:
                continue
            if remaining.startswith(data) or data.startswith(remaining):
                ids.add(int(token_id))
        result = frozenset(ids)
        self._continue_cache[progress] = result
        return result


class _RoleGuardDecoder:
    """Композиция «грамматика роли + no-repeat-ngram» для ``ban_fn``.

    ``generate_fast`` зовёт ``ban_fn`` с префиксом prompt+out на каждом шаге:
    грамматика ведётся только по out (prompt в неё не входит), no-repeat —
    по всему префиксу (prompt + out), как в ``env/jaxlm_adapter``.

    Приоритет масок (ADR-082 §2, миссия 2026-11-28):

    * базовая маска — грамматика: ``all \\ allowed``;
    * no-repeat действует **только в свободном строковом состоянии**
      (вне строк допустимых токенов всего 1–4, и бан повторявшегося
      структурного токена — например ``"`` перед вторым значением —
      опустошал словарь → ``grammar_deadlock``);
    * внутри строки бан — пересечение с ``allowed`` и только пока остаётся
      хоть один другой грамматически допустимый токен: если грамматика
      допускает токен, n-граммный бан его не отменяет в пределе (иначе
      грамматика ниже бана, и дедлок снова возможен).
    """

    def __init__(
        self,
        grammar: RoleJsonGrammar,
        table: _TokenIndex,
        no_repeat_ngram: int = 0,
    ) -> None:
        self.grammar = grammar
        self.table = table
        self.no_repeat_ngram = int(no_repeat_ngram)
        self._fed = 0
        self._all_ids = frozenset(range(int(table.vocab_size)))
        #: Кэш «состояние → баны грамматики»: снятие дополнения словаря
        #: (до 48 000 id) не повторяется на каждом токене.
        self._ban_cache: dict[tuple, frozenset] = {}

    def ban_fn(self, prompt_len: int):
        """Хук ``ban_fn(prefix) -> banned ids`` для ``net.infer.generate_fast``."""

        def ban(prefix_ids: list[int]) -> frozenset:
            return self._banned(prefix_ids, int(prompt_len))

        return ban

    def _banned(self, prefix_ids: Sequence[int], prompt_len: int) -> frozenset:
        out_ids = [int(token) for token in prefix_ids[prompt_len:]]
        if len(out_ids) < self._fed:  # новый вызов генерации тем же guard'ом
            self.grammar.reset()
            self._fed = 0
        for token_id in out_ids[self._fed:]:
            data = self.table.bytes_by_id.get(token_id)
            if data is None:
                raise PocketError(
                    500,
                    "guard_violation",
                    f"токен {token_id} вне словаря грамматики роли",
                )
            if not self.grammar.feed(data):
                raise PocketError(
                    500,
                    "guard_violation",
                    f"токен {token_id} нарушил грамматику роли {self.grammar.role}",
                )
        self._fed = len(out_ids)
        if getattr(self.grammar, "think_budget_reached", False):
            # ADR-086: бюджет мысли исчерпан без </think> — принудительное
            # закрытие.  Это не дедлок: фасад допишет маркер и продолжит
            # декод под грамматикой контракта.
            raise _ThinkBudgetReached(out_ids)
        state_key = self.grammar.state_key
        allowed = self.grammar.allowed_ids(self.table)
        banned = self._ban_cache.get(state_key)
        if banned is None:
            banned = self._all_ids - allowed
            self._ban_cache[state_key] = banned
        if not allowed:
            # Истинный дедлок: словарь не содержит ни одного допустимого
            # продолжения. No-repeat тут ни при чём — останавливаем генерацию
            # с сохранением уже сгенерированного префикса.
            raise _GuardDeadlock(out_ids)
        if self.no_repeat_ngram >= 2 and self.grammar.in_free_string:
            repeated = _banned_next_tokens(
                list(prefix_ids), self.no_repeat_ngram, self.table.vocab_size
            )
            if repeated:
                extra = frozenset(repeated) & allowed
                # Грамматика выше бана: не снимаем последний допустимый токен.
                if extra and (allowed - extra):
                    banned = banned | extra
        return banned


def tokenizer_special_ids(tokenizer: Any) -> tuple[int, int, int]:
    """``(pad, bos, eos)`` из токенизатора; дефолты — как у SFT-стадии."""
    return (
        int(getattr(tokenizer, "pad_id", 0)),
        int(getattr(tokenizer, "bos_id", 1)),
        int(getattr(tokenizer, "eos_id", 2)),
    )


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


#: Домашний префикс любого пользователя — как в журналах стадий (C-054).
_HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9_.-]+/")


def _sanitize_health_path(path: Path) -> str:
    """Путь чекпойнта для ``/health`` без абсолютного домашнего префикса.

    Артефакт наблюдаемости не должен нести локальную фактуру контура
    (C-054): путь под ``$HOME`` показывается как ``~/…``; путь под чужим
    домашним префиксом теряет его; остальные пути — как есть.
    """
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError:  # pragma: no cover — битый путь
        resolved = candidate
    try:
        return "~/" + resolved.relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return _HOME_PATH_RE.sub("~/", resolved.as_posix())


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


class _Generation(NamedTuple):
    """Результат генерации: текст, токены, усечение, причина стопа и id.

    ``prompt_ids``/``response_ids`` — ровно те id, что поданы в модель и
    выданы моделью (для ``--stub`` id не считаются — пустые кортежи).
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    truncated: bool
    finish_reason: str
    prompt_ids: tuple[int, ...] = ()
    response_ids: tuple[int, ...] = ()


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
        decode_guard: str = "none",
        prompt_format: str = "text",
        role_render: str = "none",
        role_verify: str = "off",
        role_max_tokens: int = DEFAULT_ROLE_MAX_TOKENS,
        no_repeat_ngram: int = 0,
        schema_path: Optional[str | Path] = None,
        return_ids: bool = False,
        guard_temperature: str = "zero",
        think_budget: int = 0,
    ) -> None:
        self.seed = int(seed)
        self.max_len = int(max_len)
        self.stub = bool(stub)
        self.config_path = config_path
        self.ckpt = ckpt
        self.tokenizer_dir = tokenizer_dir
        self.decode_guard = str(decode_guard)
        #: ``--guard-temperature``: температура под грамматикой (ADR-084 §3a).
        if guard_temperature not in GUARD_TEMPERATURES:
            raise ValueError(
                f"guard_temperature={guard_temperature!r}: ожидается "
                f"{'|'.join(GUARD_TEMPERATURES)}"
            )
        self.guard_temperature = str(guard_temperature)
        #: ``--think-budget``: блок мысли «<think>…</think>» (ADR-086).
        #: 0 — блок запрещён, прежнее поведение побайтово; 32..256 кратное 32.
        try:
            self.think_budget = role_think.validate_think_budget(think_budget)
        except ValueError as exc:
            raise ValueError(f"think_budget={think_budget!r}: {exc}") from exc
        #: ``--return-ids``: отдавать токенные id в non-stream теле и health.
        self.return_ids = bool(return_ids)
        if prompt_format not in PROMPT_FORMATS:
            raise ValueError(
                f"prompt_format={prompt_format!r}: ожидается {'|'.join(PROMPT_FORMATS)}"
            )
        if prompt_format == "tokens" and self.stub:
            raise ValueError(
                "prompt_format=tokens требует реальной модели: с --stub "
                "доступен только text (заглушка не токенизирует канон)"
            )
        self.prompt_format = str(prompt_format)
        #: ``--role-render``: рендер входа ролей до сериализации (ADR-082 §3).
        if role_render not in ROLE_RENDERS:
            raise ValueError(
                f"role_render={role_render!r}: ожидается {'|'.join(ROLE_RENDERS)}"
            )
        self.role_render = str(role_render)
        #: ``--role-verify``: верификатор R9 (ADR-088); off — прежний ответ.
        if role_verify not in ROLE_VERIFY_MODES:
            raise ValueError(
                f"role_verify={role_verify!r}: ожидается "
                f"{'|'.join(ROLE_VERIFY_MODES)}"
            )
        self.role_verify = str(role_verify)
        self.role_max_tokens = int(role_max_tokens)
        self.no_repeat_ngram = int(no_repeat_ngram)
        if schema_path is None:
            self.schema_path = REPO_ROOT / DEFAULT_SCHEMA_PATH
        else:
            path = Path(schema_path).expanduser()
            self.schema_path = path if path.is_absolute() else REPO_ROOT / path

        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._loaded = self.stub
        self._load_error: Optional[str] = None
        self._cfg: Any = None
        self._params: Any = None
        self._tokenizer: Optional[_TokenizerAdapter] = None
        self._generate_fast: Any = None
        self._eos_id: Optional[int] = None
        self._token_index: Optional[_TokenIndex] = None
        self._schema_doc: Optional[dict[str, Any]] = None
        #: 16-символьный префикс ``net.checkpoint.tree_hash(params)``:
        #: считается один раз при загрузке и кэшируется для ``/health``.
        self._tree_hash: Optional[str] = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def tree_hash(self) -> Optional[str]:
        """Идентификатор весов для ``/health`` (``None`` до загрузки)."""
        return self._tree_hash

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
            eos_id = int(tokenizer.eos_id)
            if not 0 <= eos_id < tokenizer.vocab_size:
                raise RuntimeError(
                    f"eos_id={eos_id} вне словаря {tokenizer.vocab_size}"
                )
            # Маска грамматики: таблица id → байты; спецтокены — не контент.
            token_index = _TokenIndex(
                tokenizer.token_bytes(),
                tokenizer.vocab_size,
                eos_id,
                exclude_ids=frozenset(tokenizer._added_tokens) | {eos_id},
            )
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
        self._eos_id = eos_id
        self._token_index = token_index
        self._generate_fast = infer_mod.generate_fast
        # Идентификатор весов — один раз при загрузке (кэш для /health).
        self._tree_hash = str(checkpoint_mod.tree_hash(params))[:16]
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

    def _schema_document(self) -> dict[str, Any]:
        """Прочитать схему контракта ролей (кэш на процесс, fail-closed)."""
        if self._schema_doc is None:
            path = self.schema_path
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PocketError(
                    500,
                    "schema_unavailable",
                    f"схема роли не читается: {path}: {exc}",
                ) from exc
            if not isinstance(document, dict):
                raise PocketError(
                    500,
                    "schema_unavailable",
                    f"схема роли — не JSON-объект: {path}",
                )
            self._schema_doc = document
        return self._schema_doc

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: Any,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int,
    ) -> _Generation:
        """Сгенерировать ход: guard-грамматика, no-repeat и причина стопа.

        При ``decode_guard != none`` температура принудительно 0 (AD-11),
        если ``--guard-temperature zero`` (по умолчанию); в режиме
        ``request`` под грамматикой используются температура и top_p из
        запроса (ADR-084 §3a).  Выход ограничен ``role_max_tokens``, а
        композиция «грамматика роли + no-repeat» уходит в ``generate_fast``
        хуком ``ban_fn``; на принимающем состоянии грамматики маска
        разрешает только ``eos``.
        """
        guard = self.decode_guard
        prompt = build_prompt(messages, tools, role_render=self.role_render)
        if self.stub:
            if guard != "none":
                raise PocketError(
                    400,
                    "invalid_request",
                    "guard требует реальной модели: --decode-guard != none "
                    "несовместим со --stub",
                )
            prompt_tokens = approx_tokens(prompt)
            if prompt_tokens > self.max_len:
                raise PocketError(
                    400,
                    "context_overflow",
                    f"вход {prompt_tokens} > max_len={self.max_len}",
                )
            text = self._stub_text(messages, tools)
            return _Generation(
                text, prompt_tokens, approx_tokens(text), False, FINISH_EOS
            )

        self.ensure_loaded()
        tokenizer = self._tokenizer
        assert tokenizer is not None
        if self.prompt_format == "tokens":
            _eos = int(getattr(tokenizer, "eos_id", 2))
            prompt_ids = build_prompt_ids(
                tokenizer,
                prepare_messages(messages, tools, role_render=self.role_render),
                eos_id=_eos,
            )
        else:
            prompt_ids = tokenizer.encode(prompt)
        if len(prompt_ids) > self.max_len:
            raise PocketError(
                400,
                "context_overflow",
                f"вход {len(prompt_ids)} > max_len={self.max_len}",
            )
        room = self.max_len - len(prompt_ids)
        new_tokens = min(int(max_tokens), room)
        if guard != "none":
            new_tokens = min(new_tokens, int(self.role_max_tokens))
        if new_tokens <= 0:
            return _Generation(
                "",
                len(prompt_ids),
                0,
                False,
                FINISH_MAX_TOKENS,
                prompt_ids=tuple(int(token) for token in prompt_ids),
            )

        grammar: Optional[RoleJsonGrammar] = None
        guard_grammar: Any = None
        ban_fn: Any = None
        extra: dict[str, Any] = {}
        think_enabled = guard != "none" and int(self.think_budget) > 0
        if guard != "none":
            assert self._token_index is not None and self._eos_id is not None
            try:
                grammar = RoleJsonGrammar(
                    guard, self._schema_document(), has_tools=bool(tools)
                )
            except _UnsupportedSchema as exc:
                raise PocketError(
                    500,
                    "schema_unsupported",
                    f"схема роли не поддержана грамматикой: {exc}",
                ) from exc
            guard_grammar = (
                ThinkRoleGuard(grammar, self._token_index, self.think_budget)
                if think_enabled
                else grammar
            )
            decoder = _RoleGuardDecoder(
                guard_grammar, self._token_index, self.no_repeat_ngram
            )
            ban_fn = decoder.ban_fn(len(prompt_ids))
            # EOS маски и EOS остановки декодера — один и тот же id словаря.
            extra["eos_token_id"] = int(self._eos_id)
        elif self.no_repeat_ngram >= 2:
            ngram = int(self.no_repeat_ngram)
            vocab_size = int(self._cfg.vocab_size)

            def ban_fn(prefix_ids: list[int]) -> set[int]:
                return _banned_next_tokens(prefix_ids, ngram, vocab_size)

        if guard != "none" and self.guard_temperature != "request":
            # AD-11: детерминированный guard-декод (прежнее поведение).
            effective_temperature = 0.0
        else:
            # ``request``/без грамматики: температура запроса как есть.
            effective_temperature = float(temperature)
        out_ids: list[int] = []
        deadlocked = False
        think_forced = False
        try:
            with self._generate_lock:
                out_ids = [
                    int(token)
                    for token in self._generate_fast(
                        self._params,
                        self._cfg,
                        prompt_ids,
                        new_tokens,
                        effective_temperature,
                        int(seed),
                        top_p=float(top_p),
                        max_len=self.max_len,
                        **({"ban_fn": ban_fn} if ban_fn is not None else {}),
                        **extra,
                    )
                ]
        except _ThinkBudgetReached as exc:
            # ADR-086: бюджет мысли исчерпан без </think> — принудительное
            # закрытие обычным текстовым маркером и переход к грамматике
            # контракта (второй проход с расширенным префиксом).
            think_forced = True
            out_ids = [int(token) for token in exc.out_ids]
            force_ids = [
                int(token) for token in tokenizer.encode(THINK_CLOSE + "\n")
            ]
            if len(out_ids) + len(force_ids) > new_tokens:
                # Маркер обязан быть полным; при нехватке места режем мысль,
                # а не оставляем незакрытый блок.
                out_ids = out_ids[: max(0, new_tokens - len(force_ids))]
            out_ids.extend(force_ids)
            remaining = new_tokens - len(out_ids)
            if remaining > 0:
                contract_grammar = RoleJsonGrammar(
                    guard, self._schema_document(), has_tools=bool(tools)
                )
                contract_decoder = _RoleGuardDecoder(
                    contract_grammar,
                    self._token_index,
                    self.no_repeat_ngram,
                )
                contract_ban = contract_decoder.ban_fn(
                    len(prompt_ids) + len(out_ids)
                )
                try:
                    with self._generate_lock:
                        out_ids.extend(
                            int(token)
                            for token in self._generate_fast(
                                self._params,
                                self._cfg,
                                list(prompt_ids) + out_ids,
                                remaining,
                                effective_temperature,
                                int(seed),
                                top_p=float(top_p),
                                max_len=self.max_len,
                                ban_fn=contract_ban,
                                **extra,
                            )
                        )
                except _GuardDeadlock as exc2:
                    out_ids.extend(int(token) for token in exc2.out_ids)
                    deadlocked = True
                grammar = contract_grammar
                guard_grammar = contract_grammar
        except _GuardDeadlock as exc:
            # Истинный дедлок — не 500: отдаём частичный ответ, клиент видит
            # причину в finish_reason=guard_deadlock (HTTP 200).
            out_ids = [int(token) for token in exc.out_ids]
            deadlocked = True
        text = tokenizer.decode(out_ids)
        truncated = (not deadlocked) and len(out_ids) >= new_tokens
        if deadlocked:
            finish_reason = FINISH_GUARD_DEADLOCK
        elif truncated:
            finish_reason = FINISH_MAX_TOKENS
        elif guard != "none" and guard_grammar is not None and guard_grammar.accepting:
            finish_reason = FINISH_GRAMMAR_ACCEPT
        else:
            finish_reason = FINISH_EOS
        if guard != "none":
            if think_enabled:
                sys.stderr.write(
                    "pocket_server: role=%s guard=%s finish_reason=%s "
                    "completion_tokens=%d think_budget=%d think_forced=%d\n"
                    % (
                        guard,
                        guard,
                        finish_reason,
                        len(out_ids),
                        int(self.think_budget),
                        1 if think_forced else 0,
                    )
                )
            else:
                sys.stderr.write(
                    "pocket_server: role=%s guard=%s finish_reason=%s "
                    "completion_tokens=%d\n"
                    % (guard, guard, finish_reason, len(out_ids))
                )
        return _Generation(
            text,
            len(prompt_ids),
            len(out_ids),
            truncated,
            finish_reason,
            prompt_ids=tuple(int(token) for token in prompt_ids),
            response_ids=tuple(int(token) for token in out_ids),
        )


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
        guard = getattr(self.model, "decode_guard", "none")
        if guard not in DECODE_GUARDS:
            raise PocketError(
                400,
                "invalid_request",
                f"неизвестный decode-guard {guard!r}: {list(DECODE_GUARDS)}",
            )
        if guard != "none" and self.model.stub:
            raise PocketError(
                400,
                "invalid_request",
                "guard требует реальной модели: --decode-guard != none "
                "несовместим со --stub",
            )
        messages = _validate_messages(payload.get("messages"))

        role_render = str(getattr(self.model, "role_render", "none"))
        verify_mode = str(getattr(self.model, "role_verify", "off"))
        if verify_mode not in ROLE_VERIFY_MODES:
            raise PocketError(
                400,
                "invalid_request",
                f"неизвестный role-verify {verify_mode!r}: {list(ROLE_VERIFY_MODES)}",
            )
        request_view = None
        if verify_mode != "off" or role_render != "none":
            # Пределы вложенности и длины user-текста — до любого сканирования
            # (верификатор, рендер compact-v1): 400, а не RecursionError/500.
            try:
                role_verify_mod.check_limits(messages)
            except role_verify_mod.LimitsExceeded as exc:
                raise PocketError(400, "invalid_request", str(exc)) from exc
        if verify_mode != "off":
            # Журнал читается из исходных messages ДО generate: внутри него
            # журнал уже отрендерен (finding-43, ADR-088 поправка (б)).
            request_view = role_verify_mod.prepare(messages, render=role_render)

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
        generation = self.model.generate(
            messages,
            tools,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )
        text = generation.text
        prompt_tokens = generation.prompt_tokens
        completion_tokens = generation.completion_tokens
        truncated = generation.truncated

        message, finish_reason = compose_message(text, had_tools=bool(tools))
        if finish_reason == "stop" and truncated:
            finish_reason = "length"
        verifier = None
        if request_view is not None:
            verdict = role_verify_mod.verify(
                request_view, message["content"], mode=verify_mode
            )
            if verdict.content is not None:
                message["content"] = verdict.content
            verifier = verdict.extension()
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
            "decode_guard": guard,
            "guard_finish_reason": generation.finish_reason,
            "prompt_format": getattr(self.model, "prompt_format", "text"),
            "prompt_ids": tuple(generation.prompt_ids),
            "response_ids": tuple(generation.response_ids),
            "verifier": verifier,
        }

    def chat(self, payload: Any) -> dict[str, Any]:
        """Полный JSON-ответ ``chat.completion`` (non-stream путь).

        Поля ``x_axiom_decode_guard``/``x_axiom_finish_reason`` добавляются
        только при включённом guard: при ``none`` ответ прежний побайтово.
        """
        result = self._complete(payload)
        body: dict[str, Any] = {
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
        if result["decode_guard"] != "none":
            body["x_axiom_decode_guard"] = result["decode_guard"]
            body["x_axiom_finish_reason"] = result["guard_finish_reason"]
        if result["prompt_format"] == "tokens":
            body["x_axiom_prompt_format"] = result["prompt_format"]
        if result.get("verifier") is not None:
            # ADR-088: расширение — только в теле и только при включённом
            # верификаторе; при off ответ прежний побайтово.
            body[role_verify_mod.EXTENSION_KEY] = result["verifier"]
        if getattr(self.model, "return_ids", False):
            # ``--return-ids``: id — верхний уровень тела; пустые не добавляются.
            if result["prompt_ids"]:
                body["prompt_ids"] = [
                    int(token) for token in result["prompt_ids"]
                ]
            if result["response_ids"]:
                body["response_ids"] = [
                    int(token) for token in result["response_ids"]
                ]
        return body

    def chat_stream(
        self, payload: Any
    ) -> tuple[int, list[dict[str, Any]], dict[str, str]]:
        """Одноразовая SSE-лента: ``(seed, чанки, meta)``; ``[DONE]`` — транспорт.

        ``meta`` называет guard и причину стопа — из него транспорт строит
        заголовки ``x-axiom-decode-guard``/``x-axiom-finish-reason``.
        """
        result = self._complete(payload)
        options = payload.get("stream_options")
        include_usage = (
            isinstance(options, dict) and options.get("include_usage") is True
        )

        def chunk(choices: list[dict[str, Any]]) -> dict[str, Any]:
            body: dict[str, Any] = {
                "id": result["id"],
                "object": "chat.completion.chunk",
                "created": result["created"],
                "model": MODEL_NAME,
                "choices": choices,
                "x_axiom_seed": result["seed"],
            }
            if result["prompt_format"] == "tokens":
                body["x_axiom_prompt_format"] = result["prompt_format"]
            return body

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
        ]
        finish_chunk = chunk(
            [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": result["finish_reason"],
                }
            ]
        )
        if result.get("verifier") is not None:
            # ADR-088: решение верификатора едет один раз — в чанке finish.
            finish_chunk[role_verify_mod.EXTENSION_KEY] = result["verifier"]
        chunks.append(finish_chunk)
        if include_usage:
            usage_chunk = chunk([])
            usage_chunk["usage"] = {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            }
            chunks.append(usage_chunk)
        meta = {
            "decode_guard": str(result["decode_guard"]),
            "finish_reason": str(result["guard_finish_reason"]),
            "prompt_format": str(result["prompt_format"]),
        }
        return int(result["seed"]), chunks, meta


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

    def _send_stream(
        self,
        seed: int,
        chunks: list[dict[str, Any]],
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        """SSE-ответ: ``data: <json>`` на чанк и терминатор ``data: [DONE]``.

        Лента одноразовая, поэтому тело собирается целиком в одну строку и
        уходит одним ``write`` с ``Content-Length``: поштучные записи без
        длины оставляли клиенту гонку с ``Connection: close`` (ConnectionReset
        во флейках полного прогона).  ``headers`` — наблюдаемость guard'а
        (при ``--decode-guard none`` словарь пуст и лента прежняя побайтово).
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
        for name, value in (headers or {}).items():
            self.send_header(name, value)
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
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            # Глубокая вложенность тела — отказ входа (400), не 500.
            raise PocketError(400, "invalid_request", f"битый JSON: {exc}") from exc

    # -- маршруты -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 — имя метода HTTP
        path = self.path.split("?", 1)[0]
        if path == "/health":
            model = self.app.model
            loaded = bool(model.loaded)
            health: dict[str, Any] = {
                "status": "ok",
                "model": MODEL_NAME,
                "loaded": loaded,
                "seed": int(self.app.default_seed),
            }
            if getattr(model, "return_ids", False):
                health["return_ids"] = True
            if getattr(model, "guard_temperature", "zero") == "request":
                health["guard_temperature"] = "request"
            # Фактический режим рендера входа ролей (ADR-082 §3): по нему
            # эвал сверяет заявленный режим и пишет значение в отчёт.
            health["role_render"] = str(
                getattr(model, "role_render", "none")
            )
            # Фактический режим верификатора R9 (ADR-088): пин значением —
            # эвал сверяет с ним режим из x_axiom_verifier ответов.
            health["role_verify"] = str(getattr(model, "role_verify", "off"))
            # Идентификатор весов и параметры сэмплера: до загрузки — null,
            # после — фактические значения (проверка on-policy перезагрузки).
            ckpt = getattr(model, "ckpt", None)
            if ckpt is not None:
                health["ckpt"] = _sanitize_health_path(ckpt) if loaded else None
            health["tree_hash"] = model.tree_hash if loaded else None
            health["no_repeat_ngram"] = (
                int(model.no_repeat_ngram) if loaded else None
            )
            health["role_max_tokens"] = int(model.role_max_tokens) if loaded else None
            if int(getattr(model, "think_budget", 0)) > 0:
                # ADR-086: поле появляется только в режиме мысли — при
                # think_budget=0 health прежний побайтово.
                health["think_budget"] = int(model.think_budget)
            self._send_json(200, health)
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
        stream_headers: dict[str, str] = {}
        try:
            payload = self._read_body()
            stream_mode = isinstance(payload, dict) and bool(payload.get("stream"))
            if stream_mode:
                seed, chunks, meta = self.app.chat_stream(payload)
                if meta["decode_guard"] != "none":
                    stream_headers = {
                        "x-axiom-decode-guard": meta["decode_guard"],
                        "x-axiom-finish-reason": meta["finish_reason"],
                    }
                if meta.get("prompt_format") == "tokens":
                    stream_headers["x-axiom-prompt-format"] = "tokens"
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
            self._send_stream(seed, chunks, stream_headers)
            return
        seed = int(response["x_axiom_seed"])
        headers = {
            "X-Axiom-Seed": str(seed),
            "x_axiom_seed": str(seed),
        }
        if "x_axiom_decode_guard" in response:
            headers["x-axiom-decode-guard"] = str(response["x_axiom_decode_guard"])
            headers["x-axiom-finish-reason"] = str(
                response["x_axiom_finish_reason"]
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
    decode_guard: str = "none",
    prompt_format: str = "text",
    role_render: str = "none",
    role_verify: str = "off",
    role_max_tokens: int = DEFAULT_ROLE_MAX_TOKENS,
    no_repeat_ngram: int = 0,
    schema_path: Optional[str | Path] = None,
    return_ids: bool = False,
    guard_temperature: str = "zero",
    think_budget: int = 0,
) -> PocketHTTPServer:
    """Собрать сервер без запуска (тесты поднимают его в потоке)."""
    model = PocketModel(
        seed=seed,
        max_len=max_len,
        stub=stub,
        config_path=Path(config_path) if config_path is not None else None,
        ckpt=Path(ckpt) if ckpt is not None else None,
        tokenizer_dir=Path(tokenizer_dir) if tokenizer_dir is not None else None,
        decode_guard=decode_guard,
        prompt_format=prompt_format,
        role_render=role_render,
        role_verify=role_verify,
        role_max_tokens=role_max_tokens,
        no_repeat_ngram=no_repeat_ngram,
        schema_path=schema_path,
        return_ids=return_ids,
        guard_temperature=guard_temperature,
        think_budget=think_budget,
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
    parser.add_argument(
        "--prompt-format", choices=PROMPT_FORMATS, default="tokens",
        help="раскладка входа: tokens — канон chat-v1 (BOS, EOS-разделители "
             "ходов, ADR-083); text — прежний build_prompt побайтово",
    )
    parser.add_argument(
        "--role-render",
        choices=ROLE_RENDERS,
        default="none",
        help="рендер входа ролей до сериализации: none — прежнее поведение "
             "побайтово (по умолчанию); compact-v1 — плоская таблица журнала "
             "той же функцией role_render.render_compact (ADR-082 §3)",
    )
    parser.add_argument(
        "--role-verify",
        choices=ROLE_VERIFY_MODES,
        default="off",
        help="верификатор R9 (ADR-088): off — прежний ответ побайтово "
             "(по умолчанию); report — ответ не меняется, в тело пишется "
             "x_axiom_verifier; enforce — статус := оракул при "
             "status_mismatch, ссылки вне журнала заменяются маркером",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument(
        "--stub",
        action="store_true",
        help="детерминированная заглушка без JAX/чекпоинта (тесты)",
    )
    parser.add_argument(
        "--decode-guard",
        choices=DECODE_GUARDS,
        default="none",
        help="грамматика роли: none|r9|r4|r2 (по умолчанию none — прежний путь)",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=0,
        help="бан повтора N-граммы токенов: 0 выключено, допускается 2..8",
    )
    parser.add_argument(
        "--role-max-tokens",
        type=int,
        default=DEFAULT_ROLE_MAX_TOKENS,
        help="потолок выхода ролей (действует при включённом --decode-guard)",
    )
    parser.add_argument(
        "--schema",
        default=DEFAULT_SCHEMA_PATH,
        help="схема контракта ролей ($defs r9_contract/r4_findings/r2_call)",
    )
    parser.add_argument(
        "--return-ids",
        action="store_true",
        help="отдавать prompt_ids/response_ids в non-stream теле ответа и "
             "return_ids в /health (по умолчанию выключено — прежнее тело)",
    )
    parser.add_argument(
        "--guard-temperature",
        choices=GUARD_TEMPERATURES,
        default="zero",
        help="температура под грамматикой: zero — принудительный 0 (AD-11, "
             "прежнее поведение); request — температура/top_p запроса "
             "(сэмплированные роллауты RLVR, ADR-084 §3a)",
    )
    parser.add_argument(
        "--think-budget",
        type=int,
        default=0,
        help="бюджет блока мысли «<think>…</think>» перед контрактом "
             "(ADR-086 п. 4; действует при --decode-guard != none): "
             "0 — блок запрещён, прежнее поведение; "
             "32, 64, …, 256 (кратное 32) — свободный текст до </think>, "
             "при исчерпании — принудительное закрытие и грамматика роли",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_len <= 0:
        sys.stderr.write("pocket_server: --max-len должен быть > 0\n")
        return 2
    if args.no_repeat_ngram != 0 and not 2 <= args.no_repeat_ngram <= 8:
        sys.stderr.write(
            "pocket_server: --no-repeat-ngram допускает 0 или 2..8\n"
        )
        return 2
    if args.role_max_tokens <= 0:
        sys.stderr.write("pocket_server: --role-max-tokens должен быть > 0\n")
        return 2
    try:
        role_think.validate_think_budget(args.think_budget)
    except ValueError as exc:
        sys.stderr.write(f"pocket_server: --think-budget: {exc}\n")
        return 2
    if args.prompt_format == "tokens" and args.stub:
        # Заглушка не токенизирует канон: --stub обслуживает прежний text-путь.
        args.prompt_format = "text"
    if args.decode_guard != "none" and not args.stub:
        # При --stub сервер поднимается и отвечает 400 на каждый запрос
        # («guard требует реальной модели») — схема для этого не нужна.
        schema = Path(args.schema).expanduser()
        schema = schema if schema.is_absolute() else REPO_ROOT / schema
        if not schema.is_file():
            sys.stderr.write(
                f"pocket_server: схема роли не найдена: {schema}; "
                "guard не может работать без схемы\n"
            )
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
        decode_guard=args.decode_guard,
        prompt_format=args.prompt_format,
        role_render=args.role_render,
        role_verify=args.role_verify,
        role_max_tokens=args.role_max_tokens,
        no_repeat_ngram=args.no_repeat_ngram,
        schema_path=args.schema,
        return_ids=bool(args.return_ids),
        guard_temperature=args.guard_temperature,
        think_budget=args.think_budget,
    )
    host, port = server.server_address[0], server.server_address[1]
    log_line = (
        f"pocket_server: http://{host}:{port} model={MODEL_NAME} "
        f"seed={args.seed} stub={bool(args.stub)} "
        f"prompt_format={args.prompt_format} "
        f"role_render={args.role_render} "
        f"loaded={bool(server.app.model.loaded)}"
    )
    if args.decode_guard != "none" or args.no_repeat_ngram:
        log_line += (
            f" guard={args.decode_guard}"
            f" no_repeat_ngram={args.no_repeat_ngram}"
        )
    if args.think_budget > 0:
        log_line += f" think_budget={args.think_budget}"
    if args.role_verify != "off":
        log_line += f" role_verify={args.role_verify}"
    sys.stderr.write(log_line + "\n")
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
