#!/usr/bin/env python3
"""OpenAI-совместимый локальный шлюз к сессиям инстанса ArchSpine UI (ADR-086).

Учитель ``tools/teacher_think.py`` умеет ходить на любой OpenAI-совместимый
адрес (``--base-url``).  Этот инструмент поднимает такой адрес на
``127.0.0.1:--port`` и переводит ``POST /v1/chat/completions`` в ход сессии
другого инстанса ArchSpine UI: билет SSE → подписка на ``events`` → сообщение
→ ожидание ``turn_done``.

Протокол инстанса (снят с JavaScript интерфейса 29.11.2026):

* авторизация — заголовок ``X-Spine-Token``; токен читается из файла
  ``--token-file`` (по умолчанию ``~/.arch-harness/state/spine-ui-39937.token``,
  права 600) и не попадает ни в код, ни в логи, ни в ответы шлюза, ни в тесты;
* ``GET /api/state`` → ``{default_workspace, models: {default, models}}``;
* ``POST /api/sessions`` ``{workspace}`` — точный состав полей сервер
  подсказывает текстом ошибки 400 (пробрасывается в отчёт ``--probe``);
* ``POST /api/sessions/{id}/model`` ``{name}``;
  ``POST /api/sessions/{id}/messages`` ``{text}`` — принимает сообщение и
  отвечает ``{"accepted": true, "item": {"id": "turn-N", …}}``;
  ``POST /api/sessions/{id}/cancel``;
* ``GET /api/sse-ticket`` → билет; ``GET /api/sessions/{id}/events?ticket=…`` —
  SSE; ``data:``-строки — JSON с полем ``type`` (``hello``,
  ``scheduler_state``, ``tool_start``, ``tool_end``, ``turn_done``,
  ``gate_check``, …); ``turn_done`` несёт ``answer``, ``status`` и
  идентификатор хода (``item_id``, в части версий — ``turn``);
  ``status == "cancelled"`` — не ответ.

Поведение шлюза:

* текст запроса — конкатенация ``messages`` (system, затем остальные;
  разделитель — пустая строка);
* пул из ``--sessions`` сессий, каждая создаётся лениво; при создании
  отправляется ``--mode-command`` (по умолчанию ``/mode free``) обычным
  сообщением; модель — поле ``model`` запроса, иначе ``--model``, иначе
  ``models.default`` из ``/api/state`` (смена — ``POST /model``);
* ответ — ``answer`` из ``turn_done`` принятого хода: событие сверяется с
  ``item.id`` из ответа ``POST /messages`` (допустим и ``item_id`` верхнего
  уровня); SSE реплеит историю сессии с начала, поэтому ``turn_done``
  прошлых ходов игнорируются; нет ``item.id`` в ответе на сообщение —
  fail-closed (ошибка), нет совпадающего ``turn_done`` до дедлайна —
  таймаут хода; ``turn_done`` со ``status: failed`` (провайдер отказал,
  например HTTP 402) — ошибка хода, а не пустой ответ;
* ``usage`` — реальные токены хода из события ``stats`` инстанса (следует
  сразу за ``turn_done``: ``x_usage_estimated: false``); нет ``stats`` за
  короткое ожидание — оценка по символам/4 с пометкой
  ``x_usage_estimated: true``;
* по умолчанию новая сессия на каждый запрос (``--fresh-session-each``):
  история не накапливается, сессия удаляется на инстансе
  (``DELETE /api/sessions/{id}``).  ``--reuse-session`` переиспользует
  сессии пула — только для диалогов; при ``--reuse-session`` сессия, чей
  контекст превысил ``--max-context-tokens``, пересоздаётся (29.11.2026:
  накопление истории в переиспользуемой сессии стоило ~769 млн токенов за
  один прогон учителя);
* предохранитель: ``--max-consecutive-failures`` неудачных ходов подряд
  (таймаут, отмена, ``status: failed``, отказ инстанса) размыкают цепь —
  запросы получают HTTP 503 ``circuit_open`` без обращения к инстансу; одна
  проба пропускается после ``--circuit-cooldown`` секунд;
* ``--timeout`` — на ход: при таймауте сессия отменяется (``/cancel``) и
  пересоздаётся; ошибки инстанса → HTTP 502 с текстом причины без токена;
* лог — без тел сообщений и без токена.

CLI::

    python3 tools/teacher_spine_ui.py serve [--port 8766] [--spine-url URL] …
    python3 tools/teacher_spine_ui.py --probe [--model ИМЯ]
    python3 tools/teacher_spine_ui.py --selftest   # без сети: SSE и корреляция

Зависимости — только stdlib (urllib/http.server/threading).  GPU не нужен.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

#: Адрес прослушивания шлюза (наружу не выставляется).
DEFAULT_HOST = "127.0.0.1"
#: Порт шлюза по умолчанию.
DEFAULT_PORT = 8766
#: Базовый URL инстанса ArchSpine UI (без ключей в адресе).
DEFAULT_SPINE_URL = "http://127.0.0.1:39937"
#: Файл токена инстанса; права 600, в репозиторий не попадает.
DEFAULT_TOKEN_FILE = "~/.arch-harness/state/spine-ui-39937.token"
#: Workspace сессий по умолчанию.
DEFAULT_WORKSPACE = "/tmp/spine-teacher"
#: Слеш-команда режима; отправляется обычным сообщением при создании сессии.
DEFAULT_MODE_COMMAND = "/mode free"
#: Размер пула сессий по умолчанию.
DEFAULT_SESSIONS = 2
#: Таймаут одного хода, секунды.
DEFAULT_TIMEOUT = 300.0
#: Потолок контекста сессии в режиме ``--reuse-session``, токены (по ``stats``);
#: превысившая сессия пересоздаётся.  Промпт учителя — единицы тысяч токенов.
DEFAULT_MAX_CONTEXT_TOKENS = 131072
#: Неудачных ходов подряд до размыкания цепи (0 — предохранитель выключен).
DEFAULT_MAX_CONSECUTIVE_FAILURES = 5
#: Пауза после размыкания, за которую инстанс/провайдер успевают восстановиться, с.
DEFAULT_CIRCUIT_COOLDOWN = 60.0
#: Ожидание события ``stats`` после ``turn_done``, с (инстанс шлёт его сразу).
STATS_WAIT_S = 5.0
#: Заголовок авторизации инстанса.
TOKEN_HEADER = "X-Spine-Token"
#: Путь OpenAI-совместимого чата.
CHAT_PATH = "/v1/chat/completions"
#: Пробный запрос для ``--probe``.
PROBE_PROMPT = "Ответь ровно: ОК"
#: Потолок тела запроса шлюза (сообщения учителя короткие).
MAX_REQUEST_BYTES = 8 * 1024 * 1024
#: Сколько символов тела ошибки инстанса сохранять в причине.
ERROR_BODY_LIMIT = 2000
#: Размер порции чтения SSE.
SSE_READ_SIZE = 4096

#: Фикстура ``--selftest``: полный ход (hello → tool_start → tool_end → answer).
SELFTEST_FIXTURE = (
    b'data: {"type":"hello","session":"selftest"}\n\n'
    b'data: {"type":"tool_start","tool":"probe"}\n\n'
    b'data: {"type":"tool_end","tool":"probe","status":"ok"}\n\n'
    b'data: {"type":"turn_done","item_id":"turn-1",'
    b'"answer":"\xd0\x9e\xd0\x9a","status":"ok"}\n\n'
)
#: Фикстура ``--selftest``: отменённый ход не является ответом.
SELFTEST_CANCELLED = (
    b'data: {"type":"turn_done","item_id":"turn-2",'
    b'"answer":"","status":"cancelled"}\n\n'
)
#: Фикстура ``--selftest``: реплей прошлого хода перед ответом текущего.
SELFTEST_REPLAY = (
    b'data: {"type":"turn_done","item_id":"turn-1",'
    b'"answer":"\xd0\x9e\xd0\x9a","status":"ok"}\n\n'
    b'data: {"type":"turn_done","item_id":"turn-2",'
    b'"answer":"\xd0\x9f\xd0\xb0\xd1\x80\xd0\xb8\xd0\xb6","status":"ok"}\n\n'
)

_LOG_LOCK = threading.Lock()


def _default_log(message: str) -> None:
    """Журнал шлюза: только служебные сообщения, без тел и токена."""
    with _LOG_LOCK:
        print(f"[teacher-spine-ui] {message}", file=sys.stderr, flush=True)


class SpineUIError(RuntimeError):
    """Базовая ошибка шлюза (внешний контракт — HTTP 502/400)."""


class ConfigError(SpineUIError):
    """Отказ конфигурации (токен-файл, аргументы) — шлюз не стартует."""


class SpineError(SpineUIError):
    """Ошибка инстанса или протокола: ответ шлюза — HTTP 502."""


class TurnTimeout(SpineError):
    """Ход не завершился за ``--timeout``; сессия отменяется и пересоздаётся."""


class TurnCancelled(SpineError):
    """``turn_done`` со ``status == "cancelled"`` — ответа нет."""


class TurnFailed(SpineError):
    """``turn_done`` со ``status == "failed"``: инстанс не получил ответ модели.

    Например, провайдер вернул HTTP 402 (Insufficient Balance).  Это не
    «пустой ответ»: вызов не удался, и заказчик обязан увидеть отказ.
    """


class CircuitOpenError(SpineUIError):
    """Цепь разомкнута: слишком много неудачных ходов подряд (HTTP 503)."""


# ---------------------------------------------------------------------------
# Токен, редактирование, оценка
# ---------------------------------------------------------------------------


def redact(text: str, token: str) -> str:
    """Убрать значение токена из произвольного текста (лог/ответ/причина)."""
    if token:
        return text.replace(token, "***")
    return text


def read_token(token_file: str) -> str:
    """Прочитать ``X-Spine-Token`` из файла; значение не логируется."""
    expanded = os.path.expanduser(str(token_file))
    try:
        token = Path(expanded).read_text(encoding="utf-8").strip()
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise ConfigError(f"токен-файл не читается: {token_file}: {reason}") from exc
    if not token:
        raise ConfigError(f"токен-файл пуст: {token_file}")
    return token


def warn_token_permissions(
    token_file: str, log: Callable[[str], None] = _default_log
) -> None:
    """Предупреждение, если токен-файл читается группой/другими (ожидаются 600)."""
    try:
        mode = stat.S_IMODE(os.stat(os.path.expanduser(str(token_file))).st_mode)
    except OSError:
        return
    if mode & 0o077:
        log(f"warning: {token_file}: права {mode:04o}, ожидаются 600")


def estimate_tokens(text: str) -> int:
    """Оценка токенов по символам/4 (без токенизатора, помечается в ответе)."""
    return len(text) // 4


def models_from_state(state: Any) -> tuple[Optional[str], list[str]]:
    """``(models.default, models.models)`` из ``/api/state``; терпимо к форме."""
    if not isinstance(state, dict):
        return None, []
    models = state.get("models")
    if isinstance(models, dict):
        default = models.get("default")
        names = models.get("models")
        listed = (
            [str(name) for name in names if isinstance(name, str)]
            if isinstance(names, list)
            else []
        )
        text = default.strip() if isinstance(default, str) else ""
        return (text or None), listed
    if isinstance(models, list):
        listed = [str(name) for name in models if isinstance(name, str)]
        return (listed[0] if listed else None), listed
    return None, []


def render_messages(messages: Any) -> str:
    """Текст запроса: system-сообщения, затем остальные, через пустую строку."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages обязателен и должен быть непустым списком")
    system: list[str] = []
    rest: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] должен быть объектом")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError(f"messages[{index}].content должен быть строкой")
        if str(message.get("role") or "") == "system":
            system.append(content)
        else:
            rest.append(content)
    return "\n\n".join(system + rest)


# ---------------------------------------------------------------------------
# SSE: разбор потока и извлечение ответа хода
# ---------------------------------------------------------------------------


def iter_sse_data(chunks: Iterable[bytes]) -> Iterator[str]:
    """Собрать ``data:``-блоки SSE из произвольных байтовых порций.

    Событие завершается пустой строкой; несколько ``data:``-строк склеиваются
    переводом строки; комментарии (``:``) и прочие поля пропускаются; порции
    могут резать поток где угодно, включая многобайтные символы.
    """
    data_lines: list[str] = []
    buffer = b""
    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            raw, buffer = buffer[:newline], buffer[newline + 1 :]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            line = raw.decode("utf-8", errors="replace")
            if not line:
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines = []
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data_lines.append(value)
    if data_lines:
        yield "\n".join(data_lines)


def parse_sse_event(data: str) -> Optional[dict[str, Any]]:
    """JSON-событие инстанса; не-JSON и объекты без строкового ``type`` — None."""
    try:
        value = json.loads(data)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and isinstance(value.get("type"), str):
        return value
    return None


def turn_id_text(value: Any) -> Optional[str]:
    """Строковая форма идентификатора хода; ``bool``/пустое значение — None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def accepted_turn_id(response: Any) -> str:
    """Идентификатор принятого хода из ответа ``POST /messages``.

    Контракт инстанса — ``{"accepted": true, "item": {"id": "turn-N", …}}``.
    Без идентификатора нельзя отличить ``turn_done`` своего хода от реплея
    истории: это fail-closed, а не «первый попавшийся turn_done».
    """
    if isinstance(response, dict):
        item = response.get("item")
        candidates = (
            item.get("id") if isinstance(item, dict) else None,
            response.get("item_id"),
        )
        for candidate in candidates:
            turn_id = turn_id_text(candidate)
            if turn_id is not None:
                return turn_id
        if response.get("accepted") is False:
            raise SpineError(
                "POST /api/sessions/{id}/messages: сообщение не принято "
                "(accepted=false)"
            )
    raise SpineError(
        "POST /api/sessions/{id}/messages: в ответе нет item.id — "
        "ход нельзя сопоставить с turn_done (fail-closed)"
    )


def event_turn_id(event: dict[str, Any]) -> Optional[str]:
    """Идентификатор хода в ``turn_done``: ``item_id``, ``item.id`` или ``turn``."""
    for key in ("item_id", "turn"):
        turn_id = turn_id_text(event.get(key))
        if turn_id is not None:
            return turn_id
    item = event.get("item")
    if isinstance(item, dict):
        return turn_id_text(item.get("id"))
    return None


def _bare_turn_id(turn_id: str) -> str:
    """``turn-N`` → ``N``: поле ``turn`` бывает числом, ``item.id`` — строкой."""
    prefix = "turn-"
    return turn_id[len(prefix) :] if turn_id.startswith(prefix) else turn_id


def turns_match(expected: str, actual: Optional[str]) -> bool:
    """Совпадает ли идентификатор ``turn_done`` с принятым ходом."""
    if actual is None:
        return False
    return expected == actual or _bare_turn_id(expected) == _bare_turn_id(actual)


class _Deadline:
    """Изменяемый дедлайн чтения SSE: после ``turn_done`` укорачивается до ``stats_wait``."""

    __slots__ = ("value",)

    def __init__(self, value: float) -> None:
        self.value = float(value)


@dataclass
class TurnResult:
    """Ответ хода и реальные токены из ``stats`` (``usage is None`` — инстанс не прислал)."""

    answer: str
    usage: Optional[dict[str, Any]] = None


def _await_turn_done(
    events: Iterable[dict[str, Any]], expected_turn: Optional[str]
) -> dict[str, Any]:
    """Событие ``turn_done`` ожидаемого хода; чужие ходы (реплей) пропускаются.

    ``cancelled`` и ``failed`` у ожидаемого хода — не ответ, а исключение:
    инстанс не получил ответ модели (например, провайдер вернул HTTP 402).
    """
    for event in events:
        if event.get("type") != "turn_done":
            continue
        if expected_turn is not None and not turns_match(
            expected_turn, event_turn_id(event)
        ):
            continue
        status = str(event.get("status") or "")
        if status == "cancelled":
            raise TurnCancelled("turn_done: status=cancelled")
        if status == "failed":
            detail = str(event.get("error") or "").strip()
            raise TurnFailed(
                "инстанс: ход не исполнен (turn_done status=failed)"
                + (f": {detail}" if detail else " (без текста ошибки)")
            )
        return event
    if expected_turn is not None:
        raise SpineError(
            f"SSE-поток завершился без turn_done принятого хода {expected_turn}"
        )
    raise SpineError("SSE-поток завершился без turn_done")


def turn_answer(
    events: Iterable[dict[str, Any]], expected_turn: Optional[str] = None
) -> str:
    """Дождаться ``turn_done`` ожидаемого хода и вернуть ``answer``.

    ``turn_done`` чужих ходов (реплей истории при подписке на SSE) и события
    без идентификатора пропускаются; cancelled и failed у ожидаемого хода —
    не ответ (исключение).  ``expected_turn is None`` — без корреляции
    (только для фикстур selftest).
    """
    answer = _await_turn_done(events, expected_turn).get("answer")
    return "" if answer is None else str(answer)


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def usage_from_stats(stats: Any) -> Optional[dict[str, Any]]:
    """Токены хода из ``stats`` инстанса; ``None`` — чисел нет.

    ``turn_cost`` — сумма по всем запросам модели в ходе (то, что оплачено);
    ``prompt_tokens_last`` — размер последнего запроса (текущий контекст);
    ``cached_tokens_last`` — часть промпта из KV-кэша (``None`` — провайдер
    не сообщил).
    """
    if not isinstance(stats, dict):
        return None
    cost = stats.get("turn_cost")
    cost = cost if isinstance(cost, dict) else {}
    prompt = _int_or_none(cost.get("prompt_tokens"))
    completion = _int_or_none(cost.get("completion_tokens"))
    if prompt is None and completion is None:
        return None
    return {
        "prompt_tokens": int(prompt or 0),
        "completion_tokens": int(completion or 0),
        "llm_calls": int(_int_or_none(cost.get("llm_calls")) or 0),
        "context_tokens": _int_or_none(stats.get("prompt_tokens_last")),
        "cached_tokens": _int_or_none(stats.get("cached_tokens_last")),
    }


def turn_usage(events: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Первое событие ``stats`` после ``turn_done`` → токены хода; ``None`` — нет."""
    for event in events:
        if event.get("type") == "stats":
            return usage_from_stats(event.get("stats"))
    return None


def _read_available(response: Any, size: int = SSE_READ_SIZE) -> bytes:
    """Прочитать доступные байты, не дожидаясь заполнения буфера.

    ``HTTPResponse.read(n)`` ждёт n байт, поэтому для SSE нужен ``read1``
    (одно чтение из сокета); ``read`` — запасной путь для иных потоков.
    """
    read1 = getattr(response, "read1", None)
    if callable(read1):
        return read1(size)
    return response.read(size)


def _response_chunks(response: Any, deadline: _Deadline) -> Iterator[bytes]:
    """Порции SSE до закрытия потока; изменяемый дедлайн проверяется перед чтением."""
    while True:
        if time.monotonic() >= deadline.value:
            raise TurnTimeout("дедлайн чтения SSE истёк")
        chunk = _read_available(response)
        if not chunk:
            return
        yield chunk


def _set_read_timeout(response: Any, seconds: float) -> None:
    """Сокетное ожидание чтения SSE (объекты ``http.client`` CPython).

    После ``turn_done`` ожидание ``stats`` должно быть коротким и не зависеть
    от полного таймаута хода; иной объект потока — без изменений.
    """
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    setter = getattr(sock, "settimeout", None)
    if callable(setter):
        try:
            setter(max(0.1, float(seconds)))
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Клиент инстанса ArchSpine UI
# ---------------------------------------------------------------------------


class SpineClient:
    """Тонкий HTTP-клиент инстанса; токен живёт только в памяти процесса."""

    def __init__(
        self, base_url: str, token: str, timeout: float = DEFAULT_TIMEOUT
    ) -> None:
        if not token:
            raise ConfigError("пустой токен инстанса")
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self._token = token

    def redact(self, text: str) -> str:
        return redact(text, self._token)

    def _headers(self, accept: str = "application/json") -> dict[str, str]:
        return {TOKEN_HEADER: self._token, "Accept": accept}

    @staticmethod
    def _opener() -> urllib.request.OpenerDirector:
        # Прокси-переменные окружения не наследуются (C-011): ходим только
        # на явно заданный адрес инстанса.
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _url(self, path: str) -> str:
        return self.base_url + path

    @staticmethod
    def _read_error_body(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read(ERROR_BODY_LIMIT)
        except OSError:
            return str(exc.reason)
        text = raw.decode("utf-8", errors="replace").strip()
        return text or str(exc.reason)

    def _request_json(
        self, method: str, path: str, payload: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        headers = self._headers()
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        request = urllib.request.Request(
            self._url(path), data=data, headers=headers, method=method
        )
        try:
            with self._opener().open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = self._read_error_body(exc)
            raise SpineError(
                self.redact(f"инстанс: HTTP {exc.code} на {path}: {detail}")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SpineError(
                self.redact(
                    f"инстанс недоступен ({path}): {_transport_reason(exc)}"
                )
            ) from exc
        if not raw.strip():
            return {}
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SpineError(
                self.redact(f"инстанс: не JSON в ответе {path}: {exc}")
            ) from exc
        if not isinstance(value, dict):
            raise SpineError(self.redact(f"инстанс: ответ {path} не объект JSON"))
        return value

    def state(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/state")

    def create_session(self, workspace: str) -> str:
        value = self._request_json(
            "POST", "/api/sessions", {"workspace": workspace}
        )
        for container in (value, value.get("session")):
            if not isinstance(container, dict):
                continue
            for key in ("id", "session_id"):
                candidate = container.get(key)
                if isinstance(candidate, str) and candidate:
                    return candidate
        raise SpineError(
            "POST /api/sessions: в ответе нет идентификатора сессии (id/session_id)"
        )

    @staticmethod
    def _session_path(session_id: str, suffix: str) -> str:
        quoted = urllib.parse.quote(str(session_id), safe="")
        return f"/api/sessions/{quoted}/{suffix}"

    def set_model(self, session_id: str, name: str) -> None:
        self._request_json(
            "POST", self._session_path(session_id, "model"), {"name": name}
        )

    def send_message(self, session_id: str, text: str) -> str:
        """Отправить сообщение; вернуть id принятого хода для корреляции SSE."""
        value = self._request_json(
            "POST", self._session_path(session_id, "messages"), {"text": text}
        )
        return accepted_turn_id(value)

    def cancel(self, session_id: str) -> None:
        self._request_json("POST", self._session_path(session_id, "cancel"), {})

    def delete_session(self, session_id: str) -> None:
        """``DELETE /api/sessions/{id}``: закрыть сессию на инстансе (409 — ход активен)."""
        quoted = urllib.parse.quote(str(session_id), safe="")
        self._request_json("DELETE", f"/api/sessions/{quoted}", {})

    def sse_ticket(self) -> str:
        value = self._request_json("GET", "/api/sse-ticket")
        ticket = value.get("ticket")
        if not isinstance(ticket, str) or not ticket:
            raise SpineError("GET /api/sse-ticket: в ответе нет ticket")
        return ticket

    def open_events(self, session_id: str, ticket: str) -> Any:
        """Открыть SSE-поток сессии; вызывающий обязан закрыть ответ."""
        path = (
            self._session_path(session_id, "events")
            + "?ticket="
            + urllib.parse.quote(str(ticket), safe="")
        )
        request = urllib.request.Request(
            self._url(path), headers=self._headers("text/event-stream"), method="GET"
        )
        try:
            return self._opener().open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            detail = self._read_error_body(exc)
            raise SpineError(
                self.redact(f"инстанс: HTTP {exc.code} на events: {detail}")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SpineError(
                self.redact(f"инстанс: SSE недоступен: {_transport_reason(exc)}")
            ) from exc


def _transport_reason(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)
    if isinstance(exc, TimeoutError):
        return "timeout"
    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Шлюз: пул сессий, ход, OpenAI-ответ
# ---------------------------------------------------------------------------


@dataclass
class GatewayConfig:
    """Параметры шлюза (без токена: он передаётся отдельно и не хранится)."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    spine_url: str = DEFAULT_SPINE_URL
    token_file: str = DEFAULT_TOKEN_FILE
    workspace: str = DEFAULT_WORKSPACE
    mode_command: str = DEFAULT_MODE_COMMAND
    model: Optional[str] = None
    sessions: int = DEFAULT_SESSIONS
    timeout: float = DEFAULT_TIMEOUT
    #: Новая сессия на каждый запрос (история не накапливается).  По умолчанию:
    #: переиспользование сессии в пакетном учителе стоило ~769 млн токенов
    #: за прогон 29.11.2026 (контекст рос с 12K до 518K токенов на сессию).
    fresh_session_each: bool = True
    #: Потолок контекста сессии для ``fresh_session_each=False``, токены.
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    #: Неудачных ходов подряд до размыкания цепи (0 — выключено).
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES
    #: Пауза до пробного запроса после размыкания, с.
    circuit_cooldown: float = DEFAULT_CIRCUIT_COOLDOWN
    #: Ожидание ``stats`` после ``turn_done``, с (0 — только оценка).
    stats_wait: float = STATS_WAIT_S


@dataclass
class Session:
    """Сессия инстанса и последняя выставленная в ней модель."""

    session_id: str
    model: Optional[str] = None


class _Slot:
    """Ячейка пула: пустая (``session is None``) или занятая сессией."""

    __slots__ = ("session",)

    def __init__(self) -> None:
        self.session: Optional[Session] = None


class SpineGateway:
    """Перевод ``chat/completions`` в ход сессии инстанса ArchSpine UI."""

    def __init__(
        self,
        config: GatewayConfig,
        token: str,
        *,
        client: Optional[SpineClient] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        if int(config.sessions) < 1:
            raise ConfigError("--sessions должен быть >= 1")
        self.config = config
        self._token = token
        self._log_sink = log if log is not None else _default_log
        self._client = (
            client
            if client is not None
            else SpineClient(config.spine_url, token, config.timeout)
        )
        self._slots: queue.Queue[_Slot] = queue.Queue()
        for _ in range(int(config.sessions)):
            self._slots.put(_Slot())
        self._default_model: Optional[str] = None
        self._model_lock = threading.Lock()
        self._circuit_lock = threading.Lock()
        self._circuit_failures = 0
        self._circuit_opened_at: Optional[float] = None
        self._circuit_probe = False
        self._circuit_last_error = ""

    def log(self, message: str) -> None:
        """Служебная строка журнала; токен вырезается даже из чужих текстов."""
        self._log_sink(redact(message, self._token))

    # -- предохранитель ------------------------------------------------------

    def _circuit_allow(self) -> None:
        """Пропустить запрос или отказать (503), пока цепь разомкнута.

        После ``circuit_cooldown`` пропускается ровно одна проба: пока она
        летит, остальные запросы получают отказ.
        """
        limit = int(self.config.max_consecutive_failures)
        if limit <= 0:
            return
        with self._circuit_lock:
            if self._circuit_opened_at is None:
                return
            wait = (
                self._circuit_opened_at
                + float(self.config.circuit_cooldown)
                - time.monotonic()
            )
            if wait > 0 or self._circuit_probe:
                raise CircuitOpenError(
                    f"circuit open: {self._circuit_failures} неудачных ходов подряд "
                    f"(порог {limit}); "
                    + ("проба уже выполняется" if self._circuit_probe else f"следующая проба через {wait:.0f} с")
                    + f"; последняя ошибка: {self._circuit_last_error}"
                )
            self._circuit_probe = True
            notice = "circuit half-open: пропускаю пробный запрос"
        self.log(notice)

    def _circuit_success(self) -> None:
        with self._circuit_lock:
            self._circuit_failures = 0
            self._circuit_opened_at = None
            self._circuit_probe = False

    def _circuit_failure(self, message: str) -> None:
        """Учесть неудачный ход; при достижении порога — разомкнуть цепь."""
        limit = int(self.config.max_consecutive_failures)
        if limit <= 0:
            return
        with self._circuit_lock:
            self._circuit_failures += 1
            self._circuit_last_error = message[:300]
            probe = self._circuit_probe
            self._circuit_probe = False
            if self._circuit_failures < limit:
                return
            first = self._circuit_opened_at is None
            self._circuit_opened_at = time.monotonic()
            notice = (
                f"circuit open после {self._circuit_failures} неудачных ходов подряд: "
                f"{self._circuit_last_error}"
                if first or not probe
                else f"circuit open: проба неудачна ({self._circuit_last_error})"
            )
        self.log(notice)

    # -- сессии ------------------------------------------------------------

    def _resolve_model(self, requested: Any) -> str:
        """Поле ``model`` запроса → ``--model`` → ``models.default``."""
        if isinstance(requested, str) and requested.strip():
            return requested.strip()
        if self.config.model:
            return self.config.model
        with self._model_lock:
            if self._default_model is None:
                default, _ = models_from_state(self._client.state())
                if not default:
                    raise SpineError(
                        "/api/state: models.default пуст — укажите --model"
                    )
                self._default_model = default
            return self._default_model

    def _run_turn(self, session: Session, text: str) -> TurnResult:
        """Один ход: билет → SSE → сообщение → ``turn_done`` своего хода → ``stats``."""
        deadline = time.monotonic() + float(self.config.timeout)
        ticket = self._client.sse_ticket()
        response = self._client.open_events(session.session_id, ticket)
        try:
            turn_id = self._client.send_message(session.session_id, text)
            return self._read_turn(response, deadline, turn_id)
        finally:
            try:
                response.close()
            except OSError:
                pass

    def _read_turn(self, response: Any, deadline: float, turn_id: str) -> TurnResult:
        limit = _Deadline(deadline)
        try:
            events = (
                event
                for event in (
                    parse_sse_event(data)
                    for data in iter_sse_data(_response_chunks(response, limit))
                )
                if event is not None
            )
            done = _await_turn_done(events, turn_id)
            answer = done.get("answer")
            answer = "" if answer is None else str(answer)
            # ``stats`` идёт сразу за ``turn_done``; ждём недолго и не роняем
            # ответ, если инстанс его не прислал (остаётся оценка).
            if float(self.config.stats_wait) > 0.0:
                limit.value = min(deadline, time.monotonic() + float(self.config.stats_wait))
                _set_read_timeout(response, limit.value - time.monotonic())
                try:
                    usage = turn_usage(events)
                except (TurnTimeout, TimeoutError, OSError):
                    usage = None
            else:
                usage = None
            return TurnResult(answer, usage)
        except TurnTimeout:
            raise
        except TimeoutError as exc:
            raise TurnTimeout(
                f"нет turn_done хода {turn_id} за {float(self.config.timeout):g} с"
            ) from exc
        except OSError as exc:
            raise SpineError(
                f"SSE-поток оборван без turn_done хода {turn_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _cancel_and_drop(self, slot: _Slot, session: Optional[Session]) -> None:
        """Таймаут: отменить ход на инстансе и вернуть ячейку пула пустой."""
        if session is not None:
            try:
                self._client.cancel(session.session_id)
            except SpineUIError as exc:
                self.log(f"cancel failed for session {session.session_id}: {exc}")
        slot.session = None

    def _delete_session(self, session: Optional[Session]) -> None:
        """Закрыть сессию на инстансе (best effort): свежие сессии не копятся."""
        if session is None:
            return
        try:
            self._client.delete_session(session.session_id)
        except SpineUIError as exc:
            self.log(f"delete failed for session {session.session_id}: {exc}")

    def _context_over(self, usage: Optional[dict[str, Any]]) -> Optional[int]:
        """Контекст сессии превысил ``max_context_tokens`` — вернуть его размер."""
        cap = int(self.config.max_context_tokens)
        if cap <= 0 or not usage:
            return None
        context = usage.get("context_tokens")
        if context is None:
            context = usage.get("prompt_tokens")
        context = _int_or_none(context)
        if context is not None and context > cap:
            return context
        return None

    # -- запрос ------------------------------------------------------------

    def complete(self, payload: Any) -> dict[str, Any]:
        """Обработать один ``chat/completions``; ошибки — исключениями шлюза."""
        if not isinstance(payload, dict):
            raise ValueError("тело запроса должно быть JSON-объектом")
        prompt = render_messages(payload.get("messages"))
        started = time.monotonic()
        self._circuit_allow()
        slot: Optional[_Slot] = None
        session: Optional[Session] = None
        drop_session = self.config.fresh_session_each
        try:
            model = self._resolve_model(payload.get("model"))
            slot = self._slots.get()
            session = slot.session
            if session is None:
                session = Session(
                    self._client.create_session(self.config.workspace)
                )
                slot.session = session  # видна обработчику таймаута
                if self.config.mode_command:
                    self._run_turn(session, self.config.mode_command)
            if session.model != model:
                self._client.set_model(session.session_id, model)
                session.model = model
            result = self._run_turn(session, prompt)
            over = self._context_over(result.usage)
            if over is not None:
                drop_session = True
                self.log(
                    f"session {session.session_id} dropped: контекст {over} > "
                    f"--max-context-tokens {int(self.config.max_context_tokens)}"
                )
        except TurnTimeout as exc:
            drop_session = True
            if slot is not None:
                self._cancel_and_drop(slot, session)
            self._circuit_failure(f"timeout: {exc}")
            self.log(f"chat timeout ({float(self.config.timeout):g}s): {exc}")
            raise SpineError(
                f"таймаут хода {float(self.config.timeout):g} с: "
                "сессия отменена и будет пересоздана"
            ) from exc
        except TurnCancelled as exc:
            drop_session = True
            self._circuit_failure(f"cancelled: {exc}")
            self.log(f"chat cancelled: {exc}")
            raise SpineError(
                "инстанс вернул turn_done со status=cancelled: ответа нет"
            ) from exc
        except TurnFailed as exc:
            self._circuit_failure(f"failed: {exc}")
            self.log(f"chat failed: {exc}")
            raise
        except SpineUIError as exc:
            drop_session = True
            self._circuit_failure(f"instance: {exc}")
            self.log(f"chat error: {exc}")
            raise
        finally:
            if slot is not None:
                if drop_session:
                    self._delete_session(session)
                    slot.session = None
                self._slots.put(slot)
        self._circuit_success()
        elapsed = time.monotonic() - started
        usage = result.usage
        self.log(
            f"chat {'ok' if result.answer else 'empty'} model={model} "
            f"prompt_chars={len(prompt)} answer_chars={len(result.answer)} "
            f"elapsed={elapsed:.2f}s "
            + (
                f"prompt_tokens={usage['prompt_tokens']} "
                f"completion_tokens={usage['completion_tokens']} "
                f"llm_calls={usage['llm_calls']} usage=real"
                if usage
                else "usage=estimated"
            )
        )
        return self._completion(model, result.answer, prompt, usage)

    @staticmethod
    def _completion(
        model: str,
        answer: str,
        prompt: str,
        usage: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if usage:
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage["completion_tokens"])
            cached = usage.get("cached_tokens")
            estimated = False
        else:
            prompt_tokens = estimate_tokens(prompt)
            completion_tokens = estimate_tokens(answer)
            cached = None
            estimated = True
        usage_block: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if usage:
            usage_block["completion_tokens_details"] = {
                "llm_calls": int(usage["llm_calls"])
            }
        if cached is not None:
            usage_block["prompt_tokens_details"] = {"cached_tokens": int(cached)}
            usage_block["prompt_cache_hit_tokens"] = int(cached)
            usage_block["prompt_cache_miss_tokens"] = max(
                0, prompt_tokens - int(cached)
            )
        return {
            "id": f"chatcmpl-spine-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage_block,
            "x_usage_estimated": estimated,
            "x_context_tokens": (
                usage.get("context_tokens") if usage else prompt_tokens
            ),
        }


# ---------------------------------------------------------------------------
# HTTP-сервер шлюза
# ---------------------------------------------------------------------------


def _error_body(message: str, kind: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind}}


def make_http_server(
    gateway: SpineGateway, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> ThreadingHTTPServer:
    """Поднять ``ThreadingHTTPServer`` шлюза (``port=0`` — эфемерный порт)."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "teacher-spine-ui/1"
        sys_version = ""
        protocol_version = "HTTP/1.0"

        def do_POST(self) -> None:  # noqa: N802 — контракт http.server
            path = urllib.parse.urlsplit(self.path).path
            if path != CHAT_PATH:
                self._send_json(
                    404,
                    _error_body(
                        f"неизвестный путь {path}; ожидается {CHAT_PATH}",
                        "invalid_request_error",
                    ),
                )
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(
                    400,
                    _error_body("некорректный Content-Length", "invalid_request_error"),
                )
                return
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    400,
                    _error_body(f"тело не JSON: {exc}", "invalid_request_error"),
                )
                return
            try:
                result = gateway.complete(payload)
            except ValueError as exc:
                self._send_json(
                    400, _error_body(str(exc), "invalid_request_error")
                )
            except CircuitOpenError as exc:
                gateway.log(f"http 503: {exc}")
                self._send_json(503, _error_body(str(exc), "circuit_open"))
            except SpineUIError as exc:
                gateway.log(f"http 502: {exc}")
                self._send_json(502, _error_body(str(exc), "spine_ui_error"))
            except Exception as exc:  # noqa: BLE001 — граница HTTP-сервера
                gateway.log(f"http 500: {type(exc).__name__}: {exc}")
                self._send_json(
                    500, _error_body("внутренняя ошибка шлюза", "internal_error")
                )
            else:
                self._send_json(200, result)

        def do_GET(self) -> None:  # noqa: N802 — контракт http.server
            self._send_json(
                404,
                _error_body(
                    f"шлюз принимает только POST {CHAT_PATH}",
                    "invalid_request_error",
                ),
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Журнал ведёт шлюз; стандартный access-log выключен (пути с
            # query, например ticket, в лог не попадают).
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = ThreadingHTTPServer((host, int(port)), Handler)
    httpd.daemon_threads = True
    return httpd


# ---------------------------------------------------------------------------
# CLI: serve / --probe / --selftest
# ---------------------------------------------------------------------------


def _config_from_args(args: argparse.Namespace) -> GatewayConfig:
    return GatewayConfig(
        host=args.host,
        port=args.port,
        spine_url=args.spine_url,
        token_file=args.token_file,
        workspace=args.workspace,
        mode_command=args.mode_command,
        model=args.model,
        sessions=args.sessions,
        timeout=args.timeout,
        fresh_session_each=args.fresh_session_each,
        max_context_tokens=args.max_context_tokens,
        max_consecutive_failures=args.max_consecutive_failures,
        circuit_cooldown=args.circuit_cooldown,
        stats_wait=args.stats_wait,
    )


def serve(args: argparse.Namespace) -> int:
    """Поднять шлюз и обслуживать запросы до Ctrl+C."""
    try:
        token = read_token(args.token_file)
    except ConfigError as exc:
        print(f"[teacher-spine-ui] error: {exc}", file=sys.stderr)
        return 2
    warn_token_permissions(args.token_file)
    config = _config_from_args(args)
    gateway = SpineGateway(config, token)
    try:
        httpd = make_http_server(gateway, config.host, config.port)
    except OSError as exc:
        print(
            f"[teacher-spine-ui] error: не удалось занять "
            f"{config.host}:{config.port}: {exc}",
            file=sys.stderr,
        )
        return 2
    host, port = httpd.server_address[:2]
    gateway.log(
        f"слушает http://{host}:{port}{CHAT_PATH} → инстанс {config.spine_url}; "
        f"сессий {int(config.sessions)}, таймаут {float(config.timeout):g} с, "
        f"{'свежая сессия на запрос' if config.fresh_session_each else 'переиспользование сессий (потолок контекста ' + str(int(config.max_context_tokens)) + ')'}, "
        f"предохранитель {int(config.max_consecutive_failures)} неудачных ходов / "
        f"пауза {float(config.circuit_cooldown):g} с, mode-command {config.mode_command!r}"
    )
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        gateway.log("остановлен по сигналу")
    finally:
        httpd.server_close()
    return 0


def probe(args: argparse.Namespace) -> int:
    """Напечатать ``models`` из ``/api/state`` и пробный ответ инстанса."""
    try:
        token = read_token(args.token_file)
        warn_token_permissions(args.token_file)
        config = _config_from_args(args)
        client = SpineClient(config.spine_url, token, config.timeout)
        state = client.state()
        print(json.dumps({"models": state.get("models")}, ensure_ascii=False))
        default_model, _ = models_from_state(state)
        model = config.model or default_model
        gateway = SpineGateway(config, token, client=client)
        result = gateway.complete(
            {
                "model": model,
                "messages": [{"role": "user", "content": PROBE_PROMPT}],
            }
        )
        content = result["choices"][0]["message"]["content"]
        print(f"[probe] model={model}")
        print(f"[probe] answer={content}")
        return 0
    except (ConfigError, SpineUIError, ValueError) as exc:
        print(f"[teacher-spine-ui] probe error: {exc}", file=sys.stderr)
        return 1


def selftest() -> int:
    """Без сети: SSE-парсер и корреляция хода (включая реплей) на фикстурах."""
    try:
        events = [
            event
            for event in (
                parse_sse_event(data) for data in iter_sse_data([SELFTEST_FIXTURE])
            )
            if event is not None
        ]
        types = [str(event.get("type")) for event in events]
        if types != ["hello", "tool_start", "tool_end", "turn_done"]:
            raise AssertionError(f"порядок событий: {types}")
        if turn_answer(events, "turn-1") != "ОК":
            raise AssertionError("answer из turn_done не извлечён")
        pieces = [
            SELFTEST_FIXTURE[:17],
            SELFTEST_FIXTURE[17:64],
            SELFTEST_FIXTURE[64:],
        ]
        split_events = [
            event
            for event in (
                parse_sse_event(data) for data in iter_sse_data(pieces)
            )
            if event is not None
        ]
        if turn_answer(split_events, "turn-1") != "ОК":
            raise AssertionError("парсер неустойчив к разбиению потока на порции")
        replay = [
            event
            for event in (
                parse_sse_event(data) for data in iter_sse_data([SELFTEST_REPLAY])
            )
            if event is not None
        ]
        if turn_answer(replay, "turn-2") != "Париж":
            raise AssertionError(
                "turn_done прошлого хода принят как ответ текущего (реплей)"
            )
        numeric_turn = [
            {"type": "turn_done", "turn": 3, "answer": "три", "status": "ok"}
        ]
        if turn_answer(numeric_turn, "turn-3") != "три":
            raise AssertionError("поле turn не сопоставлено с item.id хода")
        cancelled = [
            event
            for event in (
                parse_sse_event(data) for data in iter_sse_data([SELFTEST_CANCELLED])
            )
            if event is not None
        ]
        try:
            turn_answer(cancelled, "turn-2")
        except TurnCancelled:
            pass
        else:
            raise AssertionError("turn_done со status=cancelled принят как ответ")
        if accepted_turn_id({"accepted": True, "item": {"id": "turn-7"}}) != "turn-7":
            raise AssertionError("item.id не извлечён из ответа POST /messages")
        try:
            accepted_turn_id({"accepted": True})
        except SpineError:
            pass
        else:
            raise AssertionError(
                "ответ POST /messages без item.id принят (нужен fail-closed)"
            )
        print(
            "selftest: ok (SSE hello → tool_start → tool_end → turn_done; "
            "ответ сопоставлен с item.id/turn, реплей прошлого хода пропущен; "
            "cancelled и ответ без item.id отклонены)"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 — selftest возвращает код, не стек
        print(f"selftest: FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="teacher_spine_ui.py",
        description=(
            "OpenAI-совместимый локальный шлюз к сессиям инстанса ArchSpine UI "
            "(учитель ADR-086)"
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=("serve",),
        help="режим работы (по умолчанию serve)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="напечатать models из /api/state и один пробный ответ",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="без сети: прогнать SSE-парсер и корреляцию хода на фикстурах",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="адрес прослушивания")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="порт шлюза (default 8766)"
    )
    parser.add_argument(
        "--spine-url",
        "--instance-url",
        dest="spine_url",
        default=DEFAULT_SPINE_URL,
        help="базовый URL инстанса ArchSpine UI",
    )
    parser.add_argument(
        "--token-file",
        default=DEFAULT_TOKEN_FILE,
        help=(
            "файл X-Spine-Token "
            "(по умолчанию ~/.arch-harness/state/spine-ui-39937.token, права 600)"
        ),
    )
    parser.add_argument(
        "--workspace", default=DEFAULT_WORKSPACE, help="workspace сессий инстанса"
    )
    parser.add_argument(
        "--mode-command",
        default=DEFAULT_MODE_COMMAND,
        help="слеш-команда режима при создании сессии (пусто — не отправлять)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="модель по умолчанию (иначе models.default из /api/state)",
    )
    parser.add_argument(
        "--sessions", type=int, default=DEFAULT_SESSIONS, help="размер пула сессий"
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="таймаут хода, с"
    )
    parser.add_argument(
        "--fresh-session-each",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="новая сессия на каждый запрос, история не накапливается (по умолчанию)",
    )
    parser.add_argument(
        "--reuse-session",
        dest="fresh_session_each",
        action="store_false",
        default=argparse.SUPPRESS,
        help="переиспользовать сессии пула (диалог); история накапливается "
        "до --max-context-tokens",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help="потолок контекста сессии при --reuse-session, токены (0 — без потолка)",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
        help="неудачных ходов подряд до размыкания цепи — HTTP 503 (0 — выключено)",
    )
    parser.add_argument(
        "--circuit-cooldown",
        type=float,
        default=DEFAULT_CIRCUIT_COOLDOWN,
        help="пауза до пробного запроса после размыкания, с",
    )
    parser.add_argument(
        "--stats-wait",
        type=float,
        default=STATS_WAIT_S,
        help="ожидание stats после turn_done для реального usage, с (0 — оценка)",
    )
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.probe and args.selftest:
        parser.error("--probe и --selftest взаимоисключающие")
    if not 0 <= args.port <= 65535:
        parser.error("--port должен быть в 0..65535")
    if args.sessions < 1:
        parser.error("--sessions должен быть >= 1")
    if args.timeout <= 0:
        parser.error("--timeout должен быть > 0")
    if args.max_context_tokens < 0:
        parser.error("--max-context-tokens должен быть >= 0")
    if args.max_consecutive_failures < 0:
        parser.error("--max-consecutive-failures должен быть >= 0")
    if args.circuit_cooldown < 0:
        parser.error("--circuit-cooldown должен быть >= 0")
    if args.stats_wait < 0:
        parser.error("--stats-wait должен быть >= 0")
    return args


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.probe:
        return probe(args)
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
