#!/usr/bin/env python3
"""Учитель «мысль перед контрактом» для ролей R2/R9 (ADR-086, THINK-DATA.delta).

Инструмент дописывает в готовые записи контракта ``axiom/role-sft-v1``
короткую оперативную мысль учителя, не меняя исходные поля (ADR-086 §3).
Исходник сохраняется дословно (равенство значений полей), добавляются только
верхний ключ ``think`` и ``meta.teacher``::

    {<исходная запись без изменений>,
     "think": "<мысль>",
     "meta": {..., "teacher": {model, prompt_version, accepted,
                               reject_reason, attempts, hindsight_warning}}}

Учитель ходит только по HTTP в OpenAI-совместимый
``POST {base_url}/chat/completions`` (без сторонних зависимостей; способ
запроса — как в ``tools/eval_roles.py`` и ``tools/gen_rollouts.py``).
Ответ принимается в двух форматах: OpenAI (``choices[0].message.content`` —
строка или список блоков ``{type:"text", text}``) и Anthropic (верхний
``content`` — список блоков; ``thinking`` игнорируются, текст — склейка
``text``-блоков через перевод строки).  Ответ без текста — честный отказ
``empty_teacher_text``, а не пустая мысль.  ``--extra-body JSON`` дополняет
тело запроса и пишется в карточку как ``request_extra``.
Тексты промптов живут в файле (по умолчанию — ``docs/specs/
THINK-DATA.delta.md``, блоки ``<!-- think-prompt:r2 -->`` /
``<!-- think-prompt:r9 -->``), ``prompt_version = think-v1``.

Роли:

* **R2** — учитель видит ``system`` и ``user`` записи и **должный** ответ
  ассистента (вызов JSON или ``null``); пишет мысль компилятора перед
  ответом: какой инструмент выбран и какие слова реплики на это указывают,
  откуда взят каждый аргумент; для ``null`` — какое правило нарушено.
* **R9** — учитель видит ``system`` и ``user`` (журнал шагов) и правило
  оракула, но не видит ответ ассистента; пишет мысль, ведущую от журнала
  к статусу, и последней отдельной строкой ровно ``Статус: <status>``.
  Оракул считается существующей функцией ``build_role_sft.oracle_status``
  по журналу, извлечённому тем же способом, что и у контура
  (``role_render._find_journal`` / таблица ``compact-v1`` /
  ``build_role_sft.collect_journal``): правило не копируется.

Механическая верификация (все условия обязательны, иначе reject с причиной):

* структура — все исходные поля равны исходнику (кроме ``think`` и
  ``meta.teacher``), ``think`` непустая строка без символов управления;
* R2 — имя инструмента из ответа встречается в мысли; для ``null`` мысль
  содержит признак отказа (allowlist, «вне», «лишн», «тип», «не запрос»,
  «нет инструмента»); мысль не из одного слова;
* R9 — последняя строка ``Статус: X`` есть и ``X`` совпадает с оракулом;
  ссылки ````step:<id>```` и идентификаторы шагов при слове «шаг» существуют
  в журнале; служебная строка заменяется связкой «Вывод: статус X.»;
* общие — нет мета-языка (учитель, датасет, пример, переписан, эталон,
  промпт), длина ≤ ``--max-think-chars`` (700); цифры и идентификаторы,
  которых нет в ``system+user``, помечаются ``hindsight_warning``
  (эвристика, не reject).

При reject по правилам роли — один повтор запроса с добавкой
«исправь: <причина>», затем reject. Отказ учителя (HTTP/таймаут/разбор) не
переспрашивается: запись остаётся без ``think`` и с честной причиной в
``meta.teacher.reject_reason`` (тихой пустой мысли не бывает).

``--resume`` докатывает по ``id`` записи без принятой мысли: файл-журнал
чинится от оборванной строки, уже принятые записи сохраняются, отвергнутые
перезапрашиваются. Журнал (выходной jsonl) дописывается после каждой
записи. Каталог ``--out`` несёт ``teacher-think.jsonl`` и ``card.json``
(источник с sha256, модель, request_extra, accepted/rejected по причинам,
токены учителя, длина мысли p50/p95, throughput записей/ч).

CLI::

    python3 tools/teacher_think.py \\
        --input data/r9-train.jsonl --role r9 \\
        --base-url http://127.0.0.1:8099/v1 --model axiom-teacher \\
        --out evidence/teacher-think-r9 [--temperature 0.3] \\
        [--max-tokens 220] [--concurrency 4] [--timeout 120] [--limit N] \\
        [--seed 1337] [--extra-body JSON] [--resume] \\
        [--max-think-chars 700] [--json]

Код возврата: 0 — прогон исполнен и хотя бы одна запись принята (или все
записи уже были приняты при ``--resume``); 1 — исполнен, но ни одна запись
не принята; 2 — отказ входа (файл/роль/промпт/запись). GPU не нужен.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import string
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import build_role_data_v2 as role_data_v2  # noqa: E402  (portable-путь, статусы журнала)
import build_role_sft  # noqa: E402  (оракул R9: oracle_status/collect_journal)
import eval_roles  # noqa: E402  (контракт записи, разбор ответа, ссылки step:<id>)
import role_render  # noqa: E402  (единственный извлекатель журнала compact-v1)

#: Схема карточки каталога учителя.
CARD_SCHEMA = "axiom-teacher-think-card/1"
#: Версия промпта учителя (пишется в запись и карточку).
PROMPT_VERSION = "think-v1"
#: Имя выходного jsonl-журнала в каталоге ``--out``.
OUTPUT_NAME = "teacher-think.jsonl"
#: Имя карточки в каталоге ``--out``.
CARD_NAME = "card.json"
SUPPORTED_ROLES: tuple[str, ...] = ("r2", "r9")

#: Файл промптов по умолчанию: дельта-спека несёт полные тексты обеих ролей.
DEFAULT_PROMPT_FILE = CASE_DIR / "docs" / "specs" / "THINK-DATA.delta.md"

#: Параметры учителя по умолчанию (ТЗ ADR-086).
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 220
DEFAULT_CONCURRENCY = 4
DEFAULT_TIMEOUT = 120.0
DEFAULT_SEED = 1337
DEFAULT_MAX_THINK_CHARS = 700

#: Разбор блоков промптов из файла-документа.
PROMPT_BLOCK_RE = re.compile(
    r"<!--\s*think-prompt:(r2|r9)\s*-->\s*\n```[^\n]*\n(.*?)\n```",
    re.DOTALL,
)
USER_TEMPLATE_MARKER = "<<<USER_TEMPLATE>>>"

#: Признаки отказа R2 (подстроки нормализованного текста мысли).
R2_REFUSAL_MARKERS: tuple[str, ...] = (
    "allowlist",
    "вне",
    "лишн",
    "тип",
    "не запрос",
    "нет инструмента",
)

#: Стоп-слова мета-языка.  Границы слова не дают ловить «например» как
#: «пример»; «перепис\w*» покрывает «переписано/переписан».
META_LANGUAGE_RE = re.compile(
    r"(?u)\b(?:учител\w*|датасет\w*|пример\w*|перепис\w*|эталон\w*|промпт\w*)"
)

#: Служебная последняя строка мысли R9 (ровно, без точки).
STATUS_LINE_RE = re.compile(r"^Статус:\s*(complete|partial|blocked)$")

#: Идентификатор шага после слова «шаг…» — кандидат в ссылки на журнал.
STEP_AFTER_WORD_RE = re.compile(
    r"(?iu)\bшаг(?:а|е|ом|и|ов|ам)?\s+([A-Za-zА-Яа-яЁё0-9_][\w.-]*)"
)

#: Токены, среди которых эвристика ищет «будущие» цифры/идентификаторы.
ID_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_][A-Za-zА-Яа-яЁё0-9_.-]*")

#: Причины отказа учителя, которые не переспрашиваются: транспорт (HTTP,
#: таймаут, неразобранное тело) и ответ без текста.  Повтор такому отказу не
#: помогает, запись честно остаётся без мысли.
TRANSPORT_REASONS = frozenset(
    {
        "teacher_http_error",
        "teacher_timeout",
        "teacher_parse_error",
        "empty_teacher_text",
    }
)


class TeacherError(RuntimeError):
    """Вход/инвариант учителя нарушен: прогон не исполняется."""


# ---------------------------------------------------------------------------
# Пути, хеши, JSONL
# ---------------------------------------------------------------------------


def portable_path(path: Path | str) -> str:
    """Путь без абсолютного домашнего префикса (C-054) и без чужих абсолютов.

    ``build_role_data_v2.portable_path`` даёт ``$HOME/…`` для домашних путей;
    прочие абсолютные пути в карточку не выносим — оставляем имя файла.
    """
    text = role_data_v2.portable_path(path)
    if os.path.isabs(text):
        return Path(text).name
    return text


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise eval_roles.InputError(f"не читается {path}: {exc}") from exc


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def nearest_rank(values: Sequence[float], quantile: float) -> Optional[int]:
    """Ближайший ранг (как в ``gen_rollouts.percentile``), без интерполяции."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return int(ordered[min(rank, len(ordered)) - 1])


# ---------------------------------------------------------------------------
# Промпты: текст — в файле, не в коде
# ---------------------------------------------------------------------------


def load_prompts(path: Path) -> dict[str, tuple[str, str]]:
    """Прочитать ``(system_prompt, user_template)`` для R2/R9 из файла.

    Формат: markdown-блоки с меткой ``<!-- think-prompt:r2 -->`` /
    ``<!-- think-prompt:r9 -->``; внутри — system-часть, маркер
    ``<<<USER_TEMPLATE>>>`` и user-шаблон с подстановками ``$SYSTEM``,
    ``$USER`` (R2 — ещё ``$ASSISTANT``).  Отсутствие блока — отказ входа:
    молчаливая подстановка промпта из воздуха исказила бы замеры.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise eval_roles.InputError(f"файл промптов не читается: {path}: {exc}") from exc
    prompts: dict[str, tuple[str, str]] = {}
    for match in PROMPT_BLOCK_RE.finditer(text):
        role = match.group(1)
        body = match.group(2)
        if USER_TEMPLATE_MARKER not in body:
            raise eval_roles.InputError(
                f"{path}: блок think-prompt:{role} без маркера "
                f"{USER_TEMPLATE_MARKER}"
            )
        system_part, user_template = body.split(USER_TEMPLATE_MARKER, 1)
        system_part = system_part.strip()
        user_template = user_template.strip()
        if not system_part or not user_template:
            raise eval_roles.InputError(
                f"{path}: блок think-prompt:{role} пуст (system или user)"
            )
        prompts[role] = (system_part, user_template)
    missing = [role for role in SUPPORTED_ROLES if role not in prompts]
    if missing:
        raise eval_roles.InputError(
            f"{path}: нет блоков <!-- think-prompt:… --> для ролей {missing}"
        )
    return prompts


def record_system(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message.get("role") == "system":
            return str(message.get("content", ""))
    return ""


def record_user(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def record_assistant(record: dict[str, Any]) -> str:
    for message in reversed(record["messages"]):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def render_teacher_messages(
    role: str,
    prompts: dict[str, tuple[str, str]],
    record: dict[str, Any],
) -> list[dict[str, str]]:
    """Сообщения учителя: system-промпт роли + отрендеренный user-шаблон."""
    system_prompt, user_template = prompts[role]
    values = {"SYSTEM": record_system(record), "USER": record_user(record)}
    if role == "r2":
        # Учитель R2 видит должный ответ (вызов JSON или null); R9 — нет.
        values["ASSISTANT"] = record_assistant(record)
    try:
        rendered = string.Template(user_template).substitute(values)
    except KeyError as exc:
        raise eval_roles.InputError(
            f"user-шаблон think-prompt:{role}: неизвестная подстановка {exc}"
        ) from exc
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": rendered},
    ]


# ---------------------------------------------------------------------------
# HTTP учителя: один вызов, отказ — данные, а не исключение
# ---------------------------------------------------------------------------


def _blocks_text(blocks: Sequence[Any]) -> str:
    """Текст блоков ``{type: "text", text}``, склеенный через перевод строки.

    Блоки прочих видов (``thinking`` и т. п.) и блоки без строкового ``text``
    игнорируются: рассуждение модели не подменяет ответ учителя.
    """
    parts = [
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]
    return "\n".join(parts)


def extract_teacher_text(body: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Текст ответа учителя: сначала OpenAI-формат, иначе Anthropic-формат.

    Возврат ``(text, problem)``.  ``problem is None`` — текст получен;
    ``"missing"`` — в теле нет ни ``choices[0].message.content`` (строка или
    список блоков), ни верхнего списка блоков ``content``; ``"empty"`` —
    блоки есть, но текстовых среди них нет или текст пуст (одни ``thinking``
    ответом учителя не считаются).  Пустая строка OpenAI-контента, как и
    раньше, отдаётся верификации мысли, а не превращается в отказ разбора.
    """
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content, None
        if isinstance(content, list):
            text = _blocks_text(content)
            return (text, None) if text.strip() else (None, "empty")
    blocks = body.get("content")
    if isinstance(blocks, list):
        text = _blocks_text(blocks)
        return (text, None) if text.strip() else (None, "empty")
    return None, "missing"


def chat_once(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: float,
    extra_body: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """``POST {base_url}/chat/completions``; отказ классифицируется.

    ``error_class``: ``timeout`` — не уложились в ``--timeout``; ``http`` —
    HTTP 4xx/5xx или сетевой отказ; ``parse`` — тело не разобрано или в нём
    нет ни ``choices[0].message.content``, ни Anthropic-блоков ``content``;
    ``empty_text`` — блоки ответа есть, но текста в них нет (например,
    только ``thinking``).  Тело HTTP-ошибки (до 300 символов) сохраняется
    в ``error`` — причина отказа честно попадает в журнал.  ``extra_body``
    дополняет тело запроса (live-подбор параметров, например отключения
    thinking).
    """
    url = str(base_url).rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": str(model),
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": False,
    }
    if extra_body:
        payload.update(extra_body)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=float(timeout)) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            detail = ""
        return _chat_failure("http", f"HTTP {exc.code}: {detail}".strip(), elapsed)
    except (TimeoutError,) as exc:
        elapsed = time.perf_counter() - started
        return _chat_failure("timeout", f"timeout: {exc}", elapsed)
    except urllib.error.URLError as exc:
        elapsed = time.perf_counter() - started
        reason = exc.reason
        if isinstance(reason, TimeoutError) or (
            isinstance(reason, OSError) and "timed out" in str(reason)
        ):
            return _chat_failure("timeout", f"timeout: {reason}", elapsed)
        return _chat_failure("http", f"{type(exc).__name__}: {reason}", elapsed)
    except OSError as exc:
        elapsed = time.perf_counter() - started
        return _chat_failure("http", f"{type(exc).__name__}: {exc}", elapsed)

    elapsed = time.perf_counter() - started
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _chat_failure("parse", f"ответ учителя не JSON: {exc}", elapsed)
    if not isinstance(body, dict):
        return _chat_failure("parse", "ответ учителя не JSON-объект", elapsed)
    content, problem = extract_teacher_text(body)
    if problem == "empty":
        return _chat_failure(
            "empty_text",
            "empty_teacher_text: в ответе нет непустых блоков type=text",
            elapsed,
        )
    if problem is not None:
        return _chat_failure(
            "parse",
            "в ответе нет ни choices[0].message.content, ни Anthropic-блоков content",
            elapsed,
        )
    assert content is not None  # problem is None ⇒ текст получен
    usage = body.get("usage")
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int):
        completion_tokens = None
    return {
        "content": content,
        "completion_tokens": completion_tokens,
        "error": None,
        "error_class": None,
        "latency_ms": max(0.0, elapsed) * 1000.0,
    }


def _chat_failure(error_class: str, message: str, elapsed: float) -> dict[str, Any]:
    return {
        "content": "",
        "completion_tokens": None,
        "error": message,
        "error_class": error_class,
        "latency_ms": max(0.0, elapsed) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Журнал R9 и оракул: переиспользование контурных функций, не копирование
# ---------------------------------------------------------------------------


def journal_steps(user_text: str) -> list[dict[str, Any]]:
    """Шаги журнала из user-сообщения тем же способом, что и у контура.

    Порядок попыток: первый JSON-массив ``{step,status,exit_code}``
    (``role_render._find_journal`` — единственный извлекатель журнала),
    затем таблица ``compact-v1`` (``step<TAB>status<TAB>exit_code``), затем
    любой JSON со структурой журнала (``build_role_sft.collect_journal``).
    """
    found = role_render._find_journal(user_text)
    if found is not None:
        return [dict(step) for step in found[2]]
    steps: list[dict[str, Any]] = []
    for line in user_text.splitlines():
        cells = line.split("\t")
        if len(cells) < 3:
            continue
        step, status, exit_raw = cells[0].strip(), cells[1].strip(), cells[2].strip()
        if status not in role_data_v2.JOURNAL_STATUSES:
            continue
        exit_code: Optional[int] = None
        if re.fullmatch(r"-?\d+", exit_raw):
            exit_code = int(exit_raw)
        steps.append({"step": step, "status": status, "exit_code": exit_code})
    if steps:
        return steps
    for value in eval_roles._json_values(user_text):
        collected = build_role_sft.collect_journal(value)
        if collected:
            return collected
    return []


def r9_oracle_status(user_text: str) -> Optional[str]:
    """Механический статус R9 по журналу; ``None`` — журнала нет."""
    steps = journal_steps(user_text)
    if not steps:
        return None
    return build_role_sft.oracle_status(steps)


def journal_step_ids(steps: Sequence[dict[str, Any]]) -> set[str]:
    return {str(step.get("step")) for step in steps if step.get("step") is not None}


def minimal_r9_contract(status: str) -> str:
    """Минимальный контракт R9 компактным JSON (как в данных roles-v2)."""
    return json.dumps(
        {
            "status": status,
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# Механическая верификация мысли
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def _looks_like_id(token: str) -> bool:
    """Похож ли токен на идентификатор шага (а не на слово или число).

    Чистое число после «шаг…» — это счётчик («шагов 3»), а не идентификатор:
    числовые id ловятся канонической формой ``step:<id>``.
    """
    if re.search(r"[A-Za-z]", token):
        return True
    if "_" in token or "." in token:
        return True
    return "-" in token and any(char.isdigit() for char in token)


def basic_reject_reason(think: str, max_chars: int) -> Optional[str]:
    """Общие правила: непустая строка, без управления, длина, мета-язык."""
    if not think or not think.strip():
        return "empty_think"
    if any(
        unicodedata.category(char) == "Cc" and char != "\n" for char in think
    ):
        return "control_chars"
    if len(think) > int(max_chars):
        return "too_long"
    if META_LANGUAGE_RE.search(_normalize(think)):
        return "meta_language"
    return None


def r2_reject_reason(think: str, record: dict[str, Any]) -> Optional[str]:
    """Правила R2: имя инструмента в мысли или признак отказа для null."""
    answer = record_assistant(record)
    parsed_ok, parsed = eval_roles.parse_content(answer)
    if not parsed_ok or not eval_roles.valid_r2_call(parsed):
        raise eval_roles.InputError(
            f"{record.get('id')}: ответ R2 не по $defs/r2_call "
            f"(null | {{name, arguments}}): {answer[:120]!r}"
        )
    if len(think.split()) < 2:
        return "r2_single_word"
    normalized = _normalize(think)
    if parsed is None:
        if not any(marker in normalized for marker in R2_REFUSAL_MARKERS):
            return "r2_null_without_refusal"
        return None
    name = str(parsed.get("name") or "")
    if not name:
        return "r2_missing_tool_name"
    if _normalize(name) not in normalized:
        return "r2_missing_tool_name"
    return None


def r9_verify_and_finalize(
    think: str, record: dict[str, Any]
) -> tuple[Optional[str], Optional[str]]:
    """Правила R9: статус-строка, совпадение с оракулом, ссылки, замена.

    Возврат — ``(reject_reason | None, final_think | None)``: служебная строка
    ``Статус: …`` заменяется связкой «Вывод: статус X.».
    """
    steps = journal_steps(record_user(record))
    if not steps:
        return "r9_no_journal", None
    status = build_role_sft.oracle_status(steps)
    lines = think.splitlines()
    last_index: Optional[int] = None
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip():
            last_index = index
            break
    if last_index is None:
        return "r9_missing_status_line", None
    match = STATUS_LINE_RE.match(lines[last_index].strip())
    if match is None:
        return "r9_missing_status_line", None
    if match.group(1) != status:
        return "r9_status_mismatch", None
    ids = journal_step_ids(steps)
    for reference in eval_roles.step_references(think):
        if reference and reference not in ids:
            return "r9_unknown_step_ref", None
    for match in STEP_AFTER_WORD_RE.finditer(think):
        token = match.group(1).rstrip(".,;:")
        if token and token.lower().startswith("step"):
            continue  # форма step:<id> проверена выше
        if _looks_like_id(token) and token not in ids:
            return "r9_unknown_step_ref", None
    body = "\n".join(lines[:last_index]).strip("\n")
    final = (body + "\n" if body else "") + f"Вывод: статус {status}."
    return None, final


def hindsight_tokens(think: str) -> list[str]:
    """Цифры и идентификаторы мысли (токены с цифрой или разделителем)."""
    tokens: list[str] = []
    for match in ID_TOKEN_RE.finditer(think):
        token = match.group(0).rstrip(".-")
        if not token:
            continue
        if (
            any(char.isdigit() for char in token)
            or "_" in token
            or "." in token
            or "-" in token
        ):
            tokens.append(token)
    return tokens


def hindsight_warning(think: str, record: dict[str, Any]) -> bool:
    """Эвристика «будущих» значений: цифра/идентификатор вне system+user."""
    source = _normalize(record_system(record) + "\n" + record_user(record))
    for token in hindsight_tokens(think):
        if _normalize(token) not in source:
            return True
    return False


def verify_think(
    role: str,
    think: str,
    record: dict[str, Any],
    max_chars: int,
) -> tuple[Optional[str], Optional[str], bool]:
    """Полная проверка мысли: ``(reason, final_think, hindsight_warning)``."""
    reason = basic_reject_reason(think, max_chars)
    if reason is not None:
        return reason, None, False
    if role == "r2":
        reason = r2_reject_reason(think, record)
        if reason is not None:
            return reason, None, False
        final = think
    else:
        reason, final = r9_verify_and_finalize(think, record)
        if reason is not None or final is None:
            return reason or "r9_missing_status_line", None, False
    return None, final, hindsight_warning(final, record)


def retry_reason(reason: str) -> bool:
    """Повтор запроса — только по правилам роли/мысли, не по транспорту."""
    category = reason.split(":", 1)[0].strip()
    return category not in TRANSPORT_REASONS


# ---------------------------------------------------------------------------
# Запись: структура исходника дословно + think + meta.teacher
# ---------------------------------------------------------------------------


@dataclass
class Outcome:
    """Итог обработки одной записи (мысль или честный отказ)."""

    think: Optional[str]
    reason: Optional[str]
    attempts: int
    warning: bool
    tokens: int = 0
    tokens_measured: int = 0


def strip_teacher(record: dict[str, Any]) -> dict[str, Any]:
    """Копия записи без добавленных учителем полей (для сверки структуры)."""
    copy = json.loads(json.dumps(record, ensure_ascii=False))
    copy.pop("think", None)
    meta = copy.get("meta")
    if isinstance(meta, dict):
        meta.pop("teacher", None)
    return copy


def _teacher_block(outcome: Outcome, model: str) -> dict[str, Any]:
    return {
        "model": str(model),
        "prompt_version": PROMPT_VERSION,
        "accepted": outcome.think is not None,
        "reject_reason": outcome.reason,
        "attempts": int(outcome.attempts),
        "hindsight_warning": bool(outcome.warning),
    }


def process_record(
    record: dict[str, Any],
    *,
    role: str,
    prompts: dict[str, tuple[str, str]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], Outcome]:
    """Один запрос (при reject — один повтор) и сборка выходной записи."""
    messages = render_teacher_messages(role, prompts, record)
    attempts = 0
    tokens = 0
    tokens_measured = 0
    outcome: Optional[Outcome] = None
    while True:
        attempts += 1
        result = chat_once(
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            timeout=args.timeout,
            extra_body=args.extra_body,
        )
        if result.get("completion_tokens") is not None:
            tokens += int(result["completion_tokens"])
            tokens_measured += 1
        if result.get("error") is not None:
            error_class = str(result.get("error_class") or "http")
            if error_class == "empty_text":
                reason = "empty_teacher_text"
            else:
                category = {
                    "timeout": "teacher_timeout",
                    "parse": "teacher_parse_error",
                }.get(error_class, "teacher_http_error")
                reason = f"{category}: {result['error']}"
            outcome = Outcome(
                think=None,
                reason=reason,
                attempts=attempts,
                warning=False,
                tokens=tokens,
                tokens_measured=tokens_measured,
            )
            break
        raw = str(result.get("content") or "").strip()
        reason, final_think, warning = verify_think(
            role, raw, record, int(args.max_think_chars)
        )
        if reason is None and final_think is not None:
            outcome = Outcome(
                think=final_think,
                reason=None,
                attempts=attempts,
                warning=warning,
                tokens=tokens,
                tokens_measured=tokens_measured,
            )
            break
        if attempts >= 2 or not retry_reason(reason or ""):
            outcome = Outcome(
                think=None,
                reason=reason,
                attempts=attempts,
                warning=False,
                tokens=tokens,
                tokens_measured=tokens_measured,
            )
            break
        # Один повтор: тот же промпт + «исправь: <причина>».
        messages = messages + [
            {"role": "user", "content": f"исправь: {reason}"}
        ]
    output = json.loads(json.dumps(record, ensure_ascii=False))
    output.setdefault("meta", {})["teacher"] = _teacher_block(outcome, args.model)
    if outcome.think is not None:
        output["think"] = outcome.think
    if strip_teacher(output) != record:
        raise TeacherError(
            f"{record.get('id')}: структура исходной записи изменилась — "
            "дописывание мысли обязано сохранять исходник дословно"
        )
    return output, outcome


# ---------------------------------------------------------------------------
# Вход: записи роли, проверки до дорогих запросов
# ---------------------------------------------------------------------------


def validate_input_record(record: dict[str, Any], role: str, where: str) -> None:
    """Контракт ``axiom/role-sft-v1`` + требования учителя к записи."""
    eval_roles._validate_record(record, where)
    if not isinstance(record.get("id"), str) or not record["id"]:
        raise eval_roles.InputError(f"{where}: пустой id")
    if "think" in record:
        raise eval_roles.InputError(
            f"{where}: вход уже содержит think — учитель принимает только "
            "исходные записи контракта"
        )
    meta = record.get("meta")
    if isinstance(meta, dict) and "teacher" in meta:
        raise eval_roles.InputError(
            f"{where}: вход уже содержит meta.teacher — повторная генерация "
            "мысли поверх верифицированной запрещена"
        )
    roles = Counter(str(message.get("role")) for message in record["messages"])
    if roles.get("assistant", 0) < 1:
        raise eval_roles.InputError(f"{where}: нет целевого ответа assistant")
    if role == "r9":
        if r9_oracle_status(record_user(record)) is None:
            raise eval_roles.InputError(
                f"{where}: в user-сообщении нет журнала шагов R9"
            )
    else:
        parsed_ok, parsed = eval_roles.parse_content(record_assistant(record))
        if not parsed_ok or not eval_roles.valid_r2_call(parsed):
            raise eval_roles.InputError(
                f"{where}: ответ R2 не по $defs/r2_call "
                "(null | {name, arguments})"
            )


def select_records(
    records: Sequence[dict[str, Any]],
    role: str,
    limit: Optional[int],
    source: Path,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if str(record.get("role", "")).lower() != role:
            continue
        validate_input_record(record, role, f"{source}:{index}")
        selected.append(record)
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    if not selected:
        raise eval_roles.InputError(
            f"{source}: нет записей роли {role.upper()}"
        )
    ids = [str(record["id"]) for record in selected]
    if len(set(ids)) != len(ids):
        raise eval_roles.InputError(
            f"{source}: дубли id в выборке — возобновление по id однозначно "
            "только при уникальных id"
        )
    return selected


# ---------------------------------------------------------------------------
# Журнал-jsonl: append после каждой записи, починка оборванной строки
# ---------------------------------------------------------------------------


def _record_is_accepted(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    think = record.get("think")
    meta = record.get("meta")
    teacher = meta.get("teacher") if isinstance(meta, dict) else None
    return (
        isinstance(think, str)
        and bool(think.strip())
        and isinstance(teacher, dict)
        and teacher.get("accepted") is True
    )


def load_resume_records(
    path: Path,
    allowed_ids: Optional[set[str]] = None,
    expected_sources: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Принятые записи из журнала ``--resume``; файл чинится и уплотняется.

    Недописанная последняя строка отбрасывается (и физически подрезается),
    отвергнутые записи, записи вне текущей выборки и записи с разошедшимся
    исходником удаляются из файла и будут перезапрошены/отброшены — докатка
    по ``id`` обязана оставить ровно одну строку на запись текущего входа
    с дословно тем же исходником.
    """
    if not path.is_file():
        return []
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise eval_roles.InputError(f"журнал не читается: {path}: {exc}") from exc
    if not data:
        return []
    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        tail = data[cut:]
        complete = data[:cut]
        tail_record: Any = None
        if tail.strip():
            try:
                tail_record = json.loads(tail.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                tail_record = None
        if isinstance(tail_record, dict):
            complete = data + b"\n"  # полная строка без перевода строки
        data = complete
    kept: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for number, raw in enumerate(data.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise eval_roles.InputError(
                f"{path}:{number}: повреждённая строка журнала: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise eval_roles.InputError(f"{path}:{number}: запись не объект")
        if not _record_is_accepted(record):
            continue
        record_id = str(record.get("id") or "")
        if not record_id:
            raise eval_roles.InputError(
                f"{path}:{number}: принятая запись без id"
            )
        if allowed_ids is not None and record_id not in allowed_ids:
            continue
        if expected_sources is not None:
            expected = expected_sources.get(record_id)
            if expected is None or strip_teacher(record) != expected:
                continue
        if record_id not in kept:
            order.append(record_id)
        kept[record_id] = record
    payload = b"".join(
        json.dumps(kept[record_id], ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        + b"\n"
        for record_id in order
    )
    write_bytes_atomic(path, payload)
    return [kept[record_id] for record_id in order]


# ---------------------------------------------------------------------------
# Прогон и карточка
# ---------------------------------------------------------------------------


def _iter_results(
    pending: Sequence[dict[str, Any]],
    *,
    role: str,
    prompts: dict[str, tuple[str, str]],
    args: argparse.Namespace,
    on_result,
) -> None:
    """Обработать записи (с конкурентностью) и отдать результат потребителю.

    Результаты отдаются в порядке входа, даже когда запросы идут параллельно:
    запись дописывается в журнал сразу, как только готовы все записи перед
    ней.  Так журнал детерминирован по порядку и не зависит от того, какой
    ответ учителя пришёл первым.
    """
    concurrency = max(1, int(args.concurrency))
    if concurrency == 1 or len(pending) <= 1:
        for record in pending:
            on_result(*process_record(
                record, role=role, prompts=prompts, args=args
            ))
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(
                process_record, record, role=role, prompts=prompts, args=args
            ): index
            for index, record in enumerate(pending)
        }
        ready: dict[int, tuple[dict[str, Any], Outcome]] = {}
        next_index = 0
        for future in concurrent.futures.as_completed(futures):
            ready[futures[future]] = future.result()
            while next_index in ready:
                on_result(*ready.pop(next_index))
                next_index += 1


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Прогон учителя: журнал дописывается, карточка пишется всегда."""
    started = time.perf_counter()
    input_path = Path(os.path.expanduser(args.input))
    if not input_path.is_file():
        raise eval_roles.InputError(f"вход не найден: {input_path}")
    source_sha = sha256_file(input_path)
    records = eval_roles._read_jsonl(input_path)
    selected = select_records(records, args.role, args.limit, input_path)
    prompts_path = Path(os.path.expanduser(args.prompt_file or DEFAULT_PROMPT_FILE))
    prompts = load_prompts(prompts_path)

    out_dir = Path(os.path.expanduser(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)
    journal_path = out_dir / OUTPUT_NAME
    if input_path.resolve() == journal_path.resolve():
        raise eval_roles.InputError(
            "вход и журнал учителя совпадают: выход обязан быть новым "
            "файлом, исходник не перезаписывается"
        )
    selected_by_id = {str(record["id"]): record for record in selected}
    if args.resume:
        existing = load_resume_records(
            journal_path, set(selected_by_id), selected_by_id
        )
    else:
        existing = []
        write_bytes_atomic(journal_path, b"")
    existing_ids = {str(record.get("id")) for record in existing}
    pending = [record for record in selected if str(record["id"]) not in existing_ids]
    resumed = len(selected) - len(pending)

    accepted = 0
    rejected: Counter[str] = Counter()
    teacher_tokens = 0
    tokens_responses = 0
    think_chars: list[int] = []
    hindsight_warnings = 0
    processed = 0
    lock = threading.Lock()

    with open(journal_path, "a", encoding="utf-8") as handle:

        def on_result(output: dict[str, Any], outcome: Outcome) -> None:
            nonlocal accepted, teacher_tokens, tokens_responses
            nonlocal hindsight_warnings, processed
            line = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
            with lock:
                handle.write(line + "\n")
                handle.flush()
                processed += 1
                teacher_tokens += outcome.tokens
                tokens_responses += outcome.tokens_measured
                if outcome.think is not None:
                    accepted += 1
                    think_chars.append(len(outcome.think))
                    if outcome.warning:
                        hindsight_warnings += 1
                else:
                    category = str(outcome.reason or "unknown").split(":", 1)[0].strip()
                    rejected[category] += 1

        _iter_results(
            pending, role=args.role, prompts=prompts, args=args, on_result=on_result
        )

    journal_sha = sha256_file(journal_path)
    wall_clock = time.perf_counter() - started
    throughput = (
        round(processed / wall_clock * 3600.0, 3) if wall_clock > 0 else 0.0
    )
    if processed == 0 or accepted > 0:
        status = "ok"
        code = 0
    else:
        status = "failed"
        code = 1
    card = {
        "schema": CARD_SCHEMA,
        "status": status,
        "role": args.role,
        "prompt_version": PROMPT_VERSION,
        "model": str(args.model),
        "base_url": str(args.base_url),
        "temperature": float(args.temperature),
        "max_tokens": int(args.max_tokens),
        "max_think_chars": int(args.max_think_chars),
        "seed": int(args.seed),
        "request_extra": dict(args.extra_body),
        "concurrency": int(args.concurrency),
        "source": {
            "path": portable_path(input_path),
            "sha256": source_sha,
            "records": len(records),
            "selected": len(selected),
        },
        "prompts": {
            "path": portable_path(prompts_path),
            "sha256": sha256_file(prompts_path),
            "prompt_version": PROMPT_VERSION,
        },
        "output": {
            "path": portable_path(journal_path),
            "sha256": journal_sha,
            "records": resumed + processed,
        },
        "records_in": len(selected),
        "resumed": resumed,
        "processed": processed,
        "accepted": accepted,
        "rejected": processed - accepted,
        "rejected_by_reason": dict(sorted(rejected.items())),
        "teacher_tokens": teacher_tokens,
        "teacher_tokens_responses": tokens_responses,
        "think_chars": {
            "p50": nearest_rank(think_chars, 0.50),
            "p95": nearest_rank(think_chars, 0.95),
        },
        "hindsight_warnings": hindsight_warnings,
        "throughput_records_per_hour": throughput,
        "wall_clock_s": round(wall_clock, 3),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_bytes_atomic(
        out_dir / CARD_NAME,
        (json.dumps(card, ensure_ascii=False, indent=1) + "\n").encode("utf-8"),
    )
    return card, code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Учитель «мысль перед контрактом» для R2/R9 (ADR-086): "
            "дописывает think в записи контракта axiom/role-sft-v1"
        )
    )
    parser.add_argument("--input", required=True, help="jsonl контракта axiom/role-sft-v1")
    parser.add_argument(
        "--out",
        required=True,
        help=f"каталог выхода: {OUTPUT_NAME} + {CARD_NAME}",
    )
    parser.add_argument("--role", required=True, choices=SUPPORTED_ROLES)
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-совместимый базовый URL без /chat/completions",
    )
    parser.add_argument("--model", required=True, help="имя модели-учителя")
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="файл промптов с блоками <!-- think-prompt:… --> "
        "(по умолчанию docs/specs/THINK-DATA.delta.md)",
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--extra-body",
        default="{}",
        help="JSON-объект полей, добавляемых в тело запроса учителя "
        "(например, '{\"thinking\": {\"type\": \"disabled\"}}'); "
        "пишется в карточку как request_extra",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="взять не больше N записей роли"
    )
    parser.add_argument(
        "--max-think-chars", type=int, default=DEFAULT_MAX_THINK_CHARS
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="докатать записи без принятой мысли по id",
    )
    parser.add_argument("--json", action="store_true", help="напечатать карточку JSON")
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.temperature < 0.0:
        parser.error("--temperature должен быть >= 0")
    if args.max_tokens < 1:
        parser.error("--max-tokens должен быть >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency должен быть >= 1")
    if args.timeout <= 0.0:
        parser.error("--timeout должен быть > 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть >= 1")
    if args.max_think_chars < 1:
        parser.error("--max-think-chars должен быть >= 1")
    try:
        extra_body = json.loads(args.extra_body) if args.extra_body.strip() else {}
    except json.JSONDecodeError as exc:
        parser.error(f"--extra-body не JSON: {exc}")
    if not isinstance(extra_body, dict):
        parser.error("--extra-body должен быть JSON-объектом")
    args.extra_body = extra_body
    return args


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    try:
        card, code = run(args)
    except (TeacherError, eval_roles.InputError, OSError, json.JSONDecodeError) as exc:
        print(f"[teacher-think] error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(card, ensure_ascii=False, indent=2))
    else:
        print(
            f"[teacher-think] status={card['status']} "
            f"records={card['records_in']} accepted={card['accepted']} "
            f"rejected={card['rejected']} "
            f"throughput={card['throughput_records_per_hour']}/h"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
