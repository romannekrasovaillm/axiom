#!/usr/bin/env python3
"""Генератор роллаутов «модель → кассета» для RLVR-стадии ролей (ROLLOUT-GEN, ADR-084/085).

Закрывает разрыв, зафиксированный в ADR-085 §«Результат реализации»:
алгоритмический слой ``tools/run_rl_roles.py`` уже потребляет кассету
роллаутов (``--rollouts``), но генератора кассеты не было.  Инструмент
ходит к модели **только по HTTP** через фасад (``POST {base_url}/chat/completions``,
формат промпта ``chat-v1``, ADR-083) и не импортирует ``jax``, ``net/`` и
чекпойнты — это условие исполнимости стадии без GPU-стека в процессе.

Промпт записи берётся из jsonl-контракта ``axiom/role-sft-v1`` тем же
``eval_roles.request_messages``, что использует стадия: все сообщения, кроме
целевого ``assistant`` (маска 1).  Повторной реализации раскладки нет.

Кассета — append-only jsonl, адресуемая читателем
``run_rl_roles.CassetteProvider`` по тройке ``(prompt_id, attempt,
sample_index)``.  ``attempt`` — номер групповой попытки (``--attempt``,
по умолчанию 0): пересэмплирование константной группы (ADR-085 §2) пишет
следующую попытку рядом, не затирая предыдущую.  ``sample_index``
перечисляет ``0..K-1`` сэмплов группы — без этого читатель не собрал бы
группу из K ответов.  Сид запроса детерминирован и различает сэмплы группы:
``seed = int(hashlib.sha256(f"{seed}|{prompt_id}|{sample_index}").hexdigest()[:8], 16)``
(ТЗ называет третий компонент ``attempt``; в кассете это номер сэмпла —
иначе все K запросов промпта имели бы один сид и группа была бы константной).
Ни ``random``, ни время в сид не входят (AD-11).

Ответ → запись кассеты::

    {prompt_id, attempt, sample_index, content, stop_reason, truncated,
     timed_out, context_tokens, latency_ms, completion_tokens,
     tokens_per_sec, seed, finish_reason, error[, prompt_ids, response_ids]}

Для хода с блоком мысли (ADR-086) добавляются ``thought``, ``think_closed``,
``think_tokens`` (и ``think_within_budget`` при ``--think-budget``); ``content``
и ``response_ids`` не меняются — мысль хранится отдельно от id.

``prompt_ids``/``response_ids`` — верхние поля записи, когда фасад запущен с
``--return-ids`` и ответ несёт оба массива (списки int; иначе поля
отсутствуют, запись прежняя).  ``--require-ids`` — fail-closed: ответ без
обоих массивов останавливает прогон с причиной «фасад запущен без
--return-ids: шаг оптимизатора невозможен» и ненулевым кодом.

``stop_reason``: ``eos`` при ``finish_reason == "stop"``; ``max_tokens`` при
``"length"``; ``timeout`` — запрос не уложился в ``--timeout``;
``parse_error`` — HTTP 4xx/5xx или неразбираемое тело (тело/причина в
``error``).  ``context_tokens`` — ``usage.prompt_tokens`` (нет в ответе —
``null``, без догадок); ``latency_ms`` — измеренное время вызова;
``tokens_per_sec`` — ``completion_tokens / latency`` (справочная метрика:
гейт версии 2 считает бюджет кассеты по ``latency_ms``, а не по скорости).

``--resume`` читает уже записанные ключи попытки ``--attempt`` и дописывает
недостающие пары ``(prompt_id, sample_index)``; файл
пишется построчно с ``flush``, недописанная (оборванная) строка при чтении
отбрасывается и подрезается, чтобы кассета оставалась строгим jsonl для
``run_rl_roles`` (его читатель падает на битой строке).

Журнал ``<каталог --out>/gen-journal.json`` (схема
``axiom-rollout-gen-journal/1``): ``base_url``, ``model``, ``role``,
``prompts``, ``group_size``, ``temperature``, ``seed``, ``attempt``,
``cassette_keys{attempt, sample_index_range}``, ``attempts_total``,
``ok``, ``errors{timeout,http,parse}``, ``stop_reason_histogram``,
``context_tokens_p95``, ``latency_ms_p50/p95``, ``server_guard`` (значения
заголовков ``x-axiom-decode-guard``/``x-axiom-prompt-format``, если есть),
``ids_present`` (все записанные этой командой роллауты несут
``prompt_ids``/``response_ids``), ``records_with_ids`` (сколько записано с
id), ``wall_clock_s``, ``status``.  Пути в журнале — относительные или ``~/…``
(C-054), абсолютных домашних путей нет.

Гейт входа ADR-084 §2 версии 2 (поправка №2 от 29.11) — отдельная команда
``--gate-only``: проба — выбранные ``--num-prompts`` промпты (по умолчанию
все записи роли) по ``--group-size`` роллаутов; число промптов пробы пишется
в ``probe_groups``.  Метрики: ``contract_shape`` (доля ответов с формой
контракта роли), ``reward_std`` (доля групп с непустой дисперсией награды
механических валидаторов), ``overflow_p95`` (p95
``usage.prompt_tokens/max_len``), ``json_valid`` (доля ответов с валидным
JSON контракта роли, тот же разбор, что в награде), ``rollout_p95_s`` (p95
``latency_ms`` пробы, сек) и ``cassette_forecast_hours`` (прогноз
``--plan-steps × --prompts-per-step × group_size × rollout_p95_s / 3600``).
``decode_toks`` (медиана ``completion_tokens/latency``) остаётся в отчёте
справочно.  Вердикт PASS/FAIL — по пяти условиям: 0,9 / 0,2 / 1,0 / 0,2 /
2 GPU-ч.  В кассету не пишет ничего.  Отчёт несёт
``ids_present``/``records_with_ids`` — отдал ли фасад токенные id
(``--return-ids``); без id шаг оптимизатора невозможен.

CLI::

    python3 tools/gen_rollouts.py --base-url http://127.0.0.1:8099/v1 \\
        --model axiom-arch-slice --prompts data/r9-train.jsonl --role r9 \\
        --group-size 8 --num-prompts 32 --temperature 1.0 \\
        --max-new-tokens 256 --seed 1337 [--attempt 0] [--require-ids] \\
        --out evidence/rl-roles-r9/rollouts.jsonl [--timeout 120] [--resume]

    python3 tools/gen_rollouts.py --base-url http://127.0.0.1:8099/v1 \\
        --model axiom-arch-slice --prompts data/r9-train.jsonl --role r9 \\
        --group-size 8 --num-prompts 16 --gate-only [--require-ids]

Код возврата: 0 — генерация исполнена (включая штатные отказы отдельных
запросов: они записаны в кассету как ``timeout``/``parse_error`` и не
роняют прогон — MinViableGroup, ADR-085 §8); 1 — ни один запрос не дал
ответа (``status=failed``) или гейт ``--gate-only`` не пройден; 2 — отказ
входа (нет/битый jsonl, нет записей роли).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import eval_roles  # noqa: E402  (контракт записей, раскладка сообщений, разбор JSON)
import role_think  # noqa: E402  (единый срез блока мысли, ADR-086)
import run_rl_roles  # noqa: E402  (порог гейта, награда и классификация — один источник)

#: Схема журнала генератора.
JOURNAL_SCHEMA = "axiom-rollout-gen-journal/1"

#: Контракт входных записей ролей (те же, что у ``--train`` стадии).
ROLE_CONTRACT = "axiom/role-sft-v1"

SUPPORTED_ROLES: tuple[str, ...] = ("r9", "r4", "r2")

#: Классы завершения кассеты (ADR-085 §3).
STOP_REASONS: tuple[str, ...] = ("eos", "max_tokens", "parse_error", "timeout")

#: Номер групповой попытки по умолчанию (``--attempt``): первая попытка
#: в терминах ``run_rl_roles.CassetteProvider``; сэмплы группы различает
#: ``sample_index = 0..K-1``.
DEFAULT_ATTEMPT = 0

#: Порог overflow_p95 (ADR-084 §2): p95 контекста не выше max_len.
GATE_OVERFLOW_MAX = 1.0

#: План прогона для прогноза кассеты (ADR-084 поправка №2): умолчания
#: этапа RLVR (ADR-085 §7) — 20 шагов × 4 промпта на шаг.
DEFAULT_PLAN_STEPS = 20
DEFAULT_PLAN_PROMPTS_PER_STEP = 4

#: Раскладка chat-v1: лимит контекста для overflow_p95 (ADR-083).
DEFAULT_MAX_LEN = 8192

#: Таймаут одного вызова фасада, с.
DEFAULT_TIMEOUT_S = 120.0


class GeneratorError(RuntimeError):
    """Вход/инвариант генератора нарушен: прогон не исполняется."""


# ---------------------------------------------------------------------------
# Детерминизм (AD-11): сид сэмпла без random/time
# ---------------------------------------------------------------------------


def rollout_seed(seed: int, prompt_id: str, attempt: int) -> int:
    """Детерминированный сид запроса: ``sha256("{seed}|{prompt_id}|{attempt}")``.

    Ровно формула ТЗ; ``attempt`` здесь — номер сэмпла группы (он же
    ``sample_index`` кассеты), поэтому сэмплы одной группы получают разные
    сиды, а повторный прогон с тем же ``--seed`` — те же сиды байт-в-байт.
    Номер групповой попытки ``--attempt`` в сид не входит: кассета
    детерминирована от ``(seed, prompt_id, sample_index)``.  ``random``
    и время в сид не входят.
    """
    payload = f"{int(seed)}|{prompt_id}|{int(attempt)}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# HTTP-фасад: один ход на запрос, отказ — данные, а не исключение
# ---------------------------------------------------------------------------


def _parse_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


#: Причина fail-closed ответа без токенных id (``--require-ids``).
REQUIRE_IDS_REASON = "фасад запущен без --return-ids: шаг оптимизатора невозможен"


def _id_list(value: Any) -> Optional[list[int]]:
    """Токенные id из ответа фасада: непустой список int без bool, иначе None.

    Пустой/чужой список — это отсутствие id, а не данные: шаг оптимизатора
    на пустых id всё равно не работает, поэтому ``--require-ids`` должен
    отказывать честно здесь.
    """
    if not isinstance(value, (list, tuple)):
        return None
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        result.append(int(item))
    return result or None


def require_ids(result: dict[str, Any], required: bool) -> None:
    """``--require-ids``: ответ без обоих массивов id — остановка прогона."""
    if not required:
        return
    if result.get("prompt_ids") is None or result.get("response_ids") is None:
        raise GeneratorError(REQUIRE_IDS_REASON)


def _failure(
    error_class: str, message: str, elapsed: float
) -> dict[str, Any]:
    """Запись отказа: контента нет, класс ошибки — источник истины."""
    return {
        "content": "",
        "finish_reason": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "latency_ms": max(0.0, elapsed) * 1000.0,
        "error": message,
        "error_class": error_class,
        "decode_guard": None,
        "prompt_format": None,
        "prompt_ids": None,
        "response_ids": None,
    }


def chat_once(
    opener: urllib.request.OpenerDirector,
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    """Один ``POST {base_url}/chat/completions``; отказы классифицируются.

    ``error_class``: ``timeout`` — не уложились в ``--timeout``;
    ``http`` — HTTP 4xx/5xx или сетевой отказ; ``parse`` — тело не разобрано
    или в нём нет ``choices[0].message.content``.  Тело HTTP-ошибки (до 300
    символов) сохраняется в ``error`` — как требует формат кассеты.
    """
    url = str(base_url).rstrip("/") + "/chat/completions"
    payload = {
        "model": str(model),
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_new_tokens),
        "seed": int(seed),
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=float(timeout)) as response:
            raw = response.read()
            headers = {
                str(key).lower(): str(value)
                for key, value in response.headers.items()
            }
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            detail = ""
        return _failure("http", f"HTTP {exc.code}: {detail}".strip(), elapsed)
    except (socket.timeout, TimeoutError) as exc:
        elapsed = time.perf_counter() - started
        return _failure("timeout", f"timeout: {exc}", elapsed)
    except urllib.error.URLError as exc:
        elapsed = time.perf_counter() - started
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return _failure("timeout", f"timeout: {reason}", elapsed)
        return _failure("http", f"{type(exc).__name__}: {reason}", elapsed)
    except OSError as exc:
        elapsed = time.perf_counter() - started
        return _failure("http", f"{type(exc).__name__}: {exc}", elapsed)

    elapsed = time.perf_counter() - started
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _failure("parse", f"ответ сервера не JSON: {exc}", elapsed)
    choices = body.get("choices") if isinstance(body, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return _failure("parse", "в ответе нет choices[0].message.content", elapsed)
    usage = body.get("usage") if isinstance(body, dict) else None
    return {
        "content": content,
        "finish_reason": (
            first.get("finish_reason") if isinstance(first, dict) else None
        ),
        "prompt_tokens": (
            _parse_int(usage.get("prompt_tokens"))
            if isinstance(usage, dict)
            else None
        ),
        "completion_tokens": (
            _parse_int(usage.get("completion_tokens"))
            if isinstance(usage, dict)
            else None
        ),
        "latency_ms": max(0.0, elapsed) * 1000.0,
        "error": None,
        "error_class": None,
        "decode_guard": headers.get("x-axiom-decode-guard")
        or (body.get("x_axiom_decode_guard") if isinstance(body, dict) else None),
        "prompt_format": headers.get("x-axiom-prompt-format")
        or (body.get("x_axiom_prompt_format") if isinstance(body, dict) else None),
        # ``--return-ids`` фасада: верхний уровень тела; нет/пусто — None.
        "prompt_ids": (
            _id_list(body.get("prompt_ids")) if isinstance(body, dict) else None
        ),
        "response_ids": (
            _id_list(body.get("response_ids", body.get("gen_ids")))
            if isinstance(body, dict)
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Ответ → запись кассеты (контракт читателя run_rl_roles)
# ---------------------------------------------------------------------------


def build_record(
    *,
    prompt_id: str,
    attempt: int,
    sample_index: int,
    result: dict[str, Any],
    request_seed: int,
    think_budget: int = 0,
) -> dict[str, Any]:
    """Собрать запись кассеты по факту завершения (ADR-085 §3, формат читателя)."""
    finish_reason = result.get("finish_reason")
    content = str(result.get("content", ""))
    error_class = result.get("error_class")
    truncated = finish_reason == "length"
    timed_out = error_class == "timeout"
    if timed_out:
        stop_reason = "timeout"
    elif error_class in ("http", "parse"):
        stop_reason = "parse_error"
    elif truncated:
        stop_reason = "max_tokens"
    elif finish_reason == "stop":
        stop_reason = "eos"
    else:
        # finish_reason вне контракта (нет/иной): класс по факту разбора.
        parsed_ok, _ = eval_roles.parse_content(content)
        stop_reason = "eos" if parsed_ok else "parse_error"
    latency_ms = round(float(result.get("latency_ms") or 0.0), 3)
    completion_tokens = result.get("completion_tokens")
    tokens_per_sec: Optional[float] = None
    if completion_tokens and latency_ms > 0.0:
        tokens_per_sec = round(
            float(completion_tokens) / (latency_ms / 1000.0), 3
        )
    record = {
        "prompt_id": prompt_id,
        "attempt": int(attempt),
        "sample_index": int(sample_index),
        "content": content,
        "stop_reason": stop_reason,
        "truncated": bool(truncated),
        "timed_out": bool(timed_out),
        "context_tokens": result.get("prompt_tokens"),
        "latency_ms": latency_ms,
        "completion_tokens": completion_tokens,
        "tokens_per_sec": tokens_per_sec,
        "seed": int(request_seed),
        "finish_reason": finish_reason,
        "error": result.get("error"),
    }
    # ADR-086: мысль пишется отдельным полем, не меняя content/response_ids —
    # id остаются ровно те, что выдал фасад, и годятся для шага оптимизатора.
    slice_ = role_think.strip_think(content)
    if slice_.thought is not None:
        record["thought"] = slice_.thought
        record["think_closed"] = bool(slice_.closed)
        record["think_tokens"] = int(slice_.think_tokens)
        if int(think_budget) > 0:
            record["think_within_budget"] = role_think.within_think_budget(
                slice_, int(think_budget)
            )
    # Верхние поля id — только когда фасад их отдал (--return-ids): без id
    # запись прежняя, поля отсутствуют.
    prompt_ids = result.get("prompt_ids")
    response_ids = result.get("response_ids")
    if prompt_ids:
        record["prompt_ids"] = [int(token) for token in prompt_ids]
    if response_ids:
        record["response_ids"] = [int(token) for token in response_ids]
    return record


# ---------------------------------------------------------------------------
# Кассета: чтение ключей (--resume), append, починка недописанной строки
# ---------------------------------------------------------------------------


def _record_key(record: dict[str, Any], source: str) -> tuple[str, int, int]:
    prompt_id = record.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise GeneratorError(f"{source}: запись кассеты без prompt_id")
    attempt = _parse_int(record.get("attempt", 0))
    sample_index = _parse_int(record.get("sample_index", 0))
    if attempt is None or sample_index is None:
        raise GeneratorError(f"{source}: attempt/sample_index не целые")
    return prompt_id, attempt, sample_index


def read_cassette_keys(
    path: Path, attempt: int = DEFAULT_ATTEMPT
) -> set[tuple[str, int]]:
    """Ключи ``(prompt_id, sample_index)`` записей попытки ``attempt``.

    При фиксированном ``--attempt`` ключом докатки служит пара
    ``(prompt_id, sample_index)``: записи других попыток живут в кассете
    рядом и не мешают пересэмплированию.  Недописанная последняя строка
    (следствие аварийной остановки) при чтении отбрасывается и подрезается
    из файла: ``run_rl_roles.CassetteProvider`` читает кассету строгим
    ``eval_roles._read_jsonl`` и упал бы на битой строке.  Полная строка
    без завершающего перевода строки сохраняется.
    """
    if not path.is_file():
        return set()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise GeneratorError(f"кассета не читается: {path}: {exc}") from exc
    if not data:
        return set()

    complete = data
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
            complete = data + b"\n"  # полная запись без перевода строки
            with open(path, "ab") as handle:
                handle.write(b"\n")
        else:
            # Недописанная строка отбрасывается и физически подрезается.
            with open(path, "r+b") as handle:
                handle.truncate(len(complete))

    keys: set[tuple[str, int]] = set()
    for number, raw in enumerate(complete.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GeneratorError(
                f"кассета {path}:{number}: повреждённая строка: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise GeneratorError(f"кассета {path}:{number}: запись не объект")
        prompt_id, record_attempt, sample_index = _record_key(
            record, f"{path}:{number}"
        )
        if record_attempt == int(attempt):
            keys.add((prompt_id, sample_index))
    return keys


# ---------------------------------------------------------------------------
# Вход: записи контракта axiom/role-sft-v1 (те же, что у --train стадии)
# ---------------------------------------------------------------------------


def load_role_records(path: Path, role: str) -> list[dict[str, Any]]:
    """Прочитать jsonl и отобрать записи роли (контракт проверяет eval_roles)."""
    if not path.is_file():
        raise GeneratorError(
            "prompts-набор не найден: "
            f"{run_rl_roles.sanitize_path(path, CASE_DIR)}"
        )
    records: list[dict[str, Any]] = []
    for index, record in enumerate(eval_roles._read_jsonl(path), start=1):
        eval_roles._validate_record(record, f"{path}:{index}")
        if str(record["role"]).lower() == role:
            records.append(record)
    return records


def select_records(
    records: Sequence[dict[str, Any]], limit: Optional[int], role: str
) -> list[dict[str, Any]]:
    """Ограничить выборку и проверить уникальность ``id`` (ключ кассеты)."""
    selected = list(records)
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    if not selected:
        raise GeneratorError(f"в prompts-наборе нет записей роли {role!r}")
    ids = [str(record["id"]) for record in selected]
    if len(set(ids)) != len(ids):
        raise GeneratorError(
            "дубли id в выборке промптов: ключ кассеты (prompt_id, attempt, "
            "sample_index) перестал бы быть однозначным"
        )
    return selected


# ---------------------------------------------------------------------------
# Статистика журнала
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    """Ближайший ранг (как в run_rl_roles), без интерполяции."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def median(values: Sequence[float]) -> Optional[float]:
    """Медиана как в run_rl_roles.compute_pre_rl_gate."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[middle], 3)
    return round((ordered[middle - 1] + ordered[middle]) / 2.0, 3)


def build_journal(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    prompts_path: Path,
    out_path: Path,
    prompts_count: int,
    planned: int,
    attempts_total: int,
    resumed: int,
    ok: int,
    records_with_ids: int,
    errors: dict[str, int],
    histogram: dict[str, int],
    contexts: Sequence[float],
    latencies: Sequence[float],
    server_guard: dict[str, Optional[str]],
    wall_clock_s: float,
    status: str,
) -> dict[str, Any]:
    """Журнал ``axiom-rollout-gen-journal/1``; пути — без дома (C-054)."""
    return {
        "schema": JOURNAL_SCHEMA,
        "status": status,
        "base_url": str(args.base_url),
        "model": str(args.model),
        "role": args.role,
        "prompts": run_rl_roles.sanitize_path(prompts_path, repo_root),
        "prompts_count": int(prompts_count),
        "out": run_rl_roles.sanitize_path(out_path, repo_root),
        "group_size": int(args.group_size),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "seed": int(args.seed),
        "attempt": int(args.attempt),
        "cassette_keys": {
            "attempt": int(args.attempt),
            "sample_index_range": [0, int(args.group_size) - 1],
        },
        "planned": int(planned),
        "attempts_total": int(attempts_total),
        "resumed": int(resumed),
        "ok": int(ok),
        "ids_present": bool(
            attempts_total > 0 and records_with_ids == attempts_total
        ),
        "records_with_ids": int(records_with_ids),
        "errors": {
            "timeout": int(errors.get("timeout", 0)),
            "http": int(errors.get("http", 0)),
            "parse": int(errors.get("parse", 0)),
        },
        "stop_reason_histogram": {
            reason: int(histogram.get(reason, 0)) for reason in STOP_REASONS
        },
        "context_tokens_p95": percentile(contexts, 0.95),
        "latency_ms_p50": percentile(latencies, 0.5),
        "latency_ms_p95": percentile(latencies, 0.95),
        "server_guard": {
            "decode_guard": server_guard.get("decode_guard"),
            "prompt_format": server_guard.get("prompt_format"),
        },
        "wall_clock_s": round(float(wall_clock_s), 3),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def write_journal(path: Path, journal: dict[str, Any]) -> Path:
    """Атомарная запись журнала генератора."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(journal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return path


# ---------------------------------------------------------------------------
# Генерация кассеты
# ---------------------------------------------------------------------------


def run_generation(
    args: argparse.Namespace,
    opener: urllib.request.OpenerDirector,
) -> tuple[dict[str, Any], int]:
    """Сгенерировать кассету; журнал пишется всегда, код — по статусу."""
    started = time.perf_counter()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else CASE_DIR
    prompts_path = run_rl_roles.resolve_input(args.prompts_path, repo_root)
    records = select_records(
        load_role_records(prompts_path, args.role),
        args.prompts_limit,
        args.role,
    )
    out_path = run_rl_roles.resolve_input(args.out, repo_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    planned = len(records) * int(args.group_size)

    attempt = int(args.attempt)
    keys: set[tuple[str, int]] = set()
    resumed = 0
    if args.resume:
        # Ключ докатки — пара (prompt_id, sample_index) при фиксированном
        # attempt: записи других групповых попыток не считаются записанными.
        keys = read_cassette_keys(out_path, attempt)
    else:
        # Свежая кассета: повторный прогон с тем же сидом — тот же файл.
        with out_path.open("w", encoding="utf-8"):
            pass

    errors = {"timeout": 0, "http": 0, "parse": 0}
    histogram: dict[str, int] = {}
    contexts: list[float] = []
    latencies: list[float] = []
    server_guard: dict[str, Optional[str]] = {
        "decode_guard": None,
        "prompt_format": None,
    }
    attempts_total = 0
    ok = 0
    records_with_ids = 0

    with out_path.open("a", encoding="utf-8") as handle:
        for record in records:
            prompt_id = str(record["id"])
            messages = eval_roles.request_messages(record)
            if not messages:
                raise GeneratorError(
                    f"запись {prompt_id}: request_messages пуст — "
                    "промпт роли отсутствует"
                )
            for sample_index in range(int(args.group_size)):
                key = (prompt_id, sample_index)
                if key in keys:
                    resumed += 1
                    continue
                request_seed = rollout_seed(args.seed, prompt_id, sample_index)
                result = chat_once(
                    opener,
                    base_url=args.base_url,
                    model=args.model,
                    messages=messages,
                    seed=request_seed,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    timeout=args.timeout,
                )
                require_ids(result, bool(args.require_ids))
                cassette_record = build_record(
                    prompt_id=prompt_id,
                    attempt=attempt,
                    sample_index=sample_index,
                    result=result,
                    request_seed=request_seed,
                    think_budget=int(getattr(args, "think_budget", 0)),
                )
                handle.write(
                    json.dumps(cassette_record, ensure_ascii=False, sort_keys=True)
                    + "\n"
                )
                handle.flush()
                keys.add(key)
                attempts_total += 1
                if (
                    cassette_record.get("prompt_ids")
                    and cassette_record.get("response_ids")
                ):
                    records_with_ids += 1
                histogram[cassette_record["stop_reason"]] = (
                    histogram.get(cassette_record["stop_reason"], 0) + 1
                )
                error_class = result.get("error_class")
                if error_class in errors:
                    errors[error_class] += 1
                else:
                    ok += 1
                if cassette_record["context_tokens"] is not None:
                    contexts.append(float(cassette_record["context_tokens"]))
                latencies.append(float(cassette_record["latency_ms"]))
                if result.get("decode_guard") is not None:
                    server_guard["decode_guard"] = str(result["decode_guard"])
                if result.get("prompt_format") is not None:
                    server_guard["prompt_format"] = str(result["prompt_format"])

    if attempts_total > 0 and ok == 0:
        status = "failed"
    elif attempts_total > ok:
        status = "partial"
    else:
        status = "ok"
    journal = build_journal(
        args,
        repo_root=repo_root,
        prompts_path=prompts_path,
        out_path=out_path,
        prompts_count=len(records),
        planned=planned,
        attempts_total=attempts_total,
        resumed=resumed,
        ok=ok,
        records_with_ids=records_with_ids,
        errors=errors,
        histogram=histogram,
        contexts=contexts,
        latencies=latencies,
        server_guard=server_guard,
        wall_clock_s=time.perf_counter() - started,
        status=status,
    )
    write_journal(out_path.parent / "gen-journal.json", journal)
    return journal, (0 if status in ("ok", "partial") else 1)


# ---------------------------------------------------------------------------
# Гейт входа --gate-only (ADR-084 §2): ничего не пишет в кассету
# ---------------------------------------------------------------------------


def run_gate_only(
    args: argparse.Namespace,
    opener: urllib.request.OpenerDirector,
) -> dict[str, Any]:
    """Проба гейта входа версии 2: метрики ADR-084 §2 и fail-closed вердикт.

    Награда, форма контракта и валидность JSON считаются функциями
    ``run_rl_roles`` — тем же механическим валидатором (``eval_roles``),
    которым живёт стадия; второго определения награды здесь нет.  Проба —
    все выбранные ``--num-prompts`` записи (число — ``probe_groups``);
    прогноз кассеты — ``--plan-steps × --prompts-per-step × group_size ×
    p95(latency_ms)/3600`` (ADR-084 поправка №2).  Любая неизмеренная
    метрика — провал гейта.
    """
    repo_root = Path(args.repo_root).resolve() if args.repo_root else CASE_DIR
    prompts_path = run_rl_roles.resolve_input(args.prompts_path, repo_root)
    records = select_records(
        load_role_records(prompts_path, args.role),
        args.prompts_limit,
        args.role,
    )
    for index, record in enumerate(records, start=1):
        if record["meta"].get("expected") is None:
            raise GeneratorError(
                f"{prompts_path}:{index}: запись {record['id']} без "
                "meta.expected — механический оракул награды отсутствует"
            )
    probe = records
    contract_hits = 0
    contract_total = 0
    json_valid_hits = 0
    records_with_ids = 0
    non_constant = 0
    groups_total = 0
    contexts: list[float] = []
    speeds: list[float] = []
    latencies_s: list[float] = []
    for record in probe:
        prompt_id = str(record["id"])
        messages = eval_roles.request_messages(record)
        user_text = eval_roles.record_user_text(record)
        expected = record["meta"].get("expected")
        rewards: list[float] = []
        for sample_index in range(int(args.group_size)):
            request_seed = rollout_seed(args.seed, prompt_id, sample_index)
            result = chat_once(
                opener,
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                seed=request_seed,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                timeout=args.timeout,
            )
            cassette_record = build_record(
                prompt_id=prompt_id,
                attempt=int(args.attempt),
                sample_index=sample_index,
                result=result,
                request_seed=request_seed,
                think_budget=int(getattr(args, "think_budget", 0)),
            )
            require_ids(result, bool(args.require_ids))
            contract_total += 1
            if (
                cassette_record.get("prompt_ids")
                and cassette_record.get("response_ids")
            ):
                records_with_ids += 1
            if run_rl_roles.has_contract_shape(
                args.role,
                cassette_record["content"],
                think_budget=int(getattr(args, "think_budget", 0)),
            ):
                contract_hits += 1
            if run_rl_roles.is_role_json_valid(
                args.role,
                cassette_record["content"],
                think_budget=int(getattr(args, "think_budget", 0)),
            ):
                json_valid_hits += 1
            stop_reason = run_rl_roles.classify_stop_reason(
                cassette_record["content"],
                truncated=bool(cassette_record["truncated"]),
                timed_out=bool(cassette_record["timed_out"]),
                think_budget=int(getattr(args, "think_budget", 0)),
            )
            reward, _clamped = run_rl_roles.grade_content(
                args.role,
                cassette_record["content"],
                expected,
                user_text,
                stop_reason,
                think_budget=int(getattr(args, "think_budget", 0)),
            )
            rewards.append(reward)
            if cassette_record["context_tokens"] is not None:
                contexts.append(
                    float(cassette_record["context_tokens"]) / float(args.max_len)
                )
            if cassette_record["tokens_per_sec"] is not None:
                speeds.append(float(cassette_record["tokens_per_sec"]))
            if cassette_record["latency_ms"] is not None:
                latency_ms = float(cassette_record["latency_ms"])
                if latency_ms > 0.0:
                    latencies_s.append(latency_ms / 1000.0)
        groups_total += 1
        if not run_rl_roles.is_constant_group(rewards):
            non_constant += 1

    contract_shape = (
        round(contract_hits / contract_total, 6) if contract_total else 0.0
    )
    reward_std = round(non_constant / groups_total, 6) if groups_total else 0.0
    json_valid = (
        round(json_valid_hits / contract_total, 6) if contract_total else 0.0
    )
    overflow_p95 = percentile(contexts, 0.95)
    decode_toks = median(speeds)
    rollout_p95_s = percentile(latencies_s, 0.95)
    cassette_forecast_hours: Optional[float] = None
    if rollout_p95_s is not None:
        cassette_forecast_hours = round(
            int(args.plan_steps)
            * int(args.prompts_per_step)
            * int(args.group_size)
            * float(rollout_p95_s)
            / 3600.0,
            6,
        )
    passed = bool(
        contract_shape >= run_rl_roles.GATE_CONTRACT_SHAPE
        and reward_std >= run_rl_roles.GATE_REWARD_STD
        and overflow_p95 is not None
        and overflow_p95 <= GATE_OVERFLOW_MAX
        and json_valid >= run_rl_roles.GATE_JSON_VALID
        and cassette_forecast_hours is not None
        and cassette_forecast_hours <= run_rl_roles.GATE_CASSETTE_HOURS
    )
    return {
        "probe_prompts": len(probe),
        "probe_groups": len(probe),
        "rollouts": contract_total,
        "groups": groups_total,
        "contract_shape": contract_shape,
        "reward_std": reward_std,
        "decode_toks": decode_toks,
        "overflow_p95": round(overflow_p95, 6) if overflow_p95 is not None else None,
        "json_valid": json_valid,
        "rollout_p95_s": (
            round(rollout_p95_s, 6) if rollout_p95_s is not None else None
        ),
        "cassette_forecast_hours": cassette_forecast_hours,
        "ids_present": bool(
            contract_total > 0 and records_with_ids == contract_total
        ),
        "records_with_ids": int(records_with_ids),
        "passed": passed,
        "thresholds": {
            "contract_shape": run_rl_roles.GATE_CONTRACT_SHAPE,
            "reward_std": run_rl_roles.GATE_REWARD_STD,
            "overflow_p95_max": GATE_OVERFLOW_MAX,
            "json_valid_min": run_rl_roles.GATE_JSON_VALID,
            "cassette_hours_max": run_rl_roles.GATE_CASSETTE_HOURS,
        },
        "definitions": (
            "contract_shape — доля ответов с формой контракта роли; reward_std — "
            "доля проб-групп с непустой дисперсией механической награды; "
            "overflow_p95 — p95 usage.prompt_tokens/max_len; json_valid — доля "
            "ответов с валидным JSON контракта роли (тот же разбор, что в "
            "награде); rollout_p95_s — p95 latency_ms пробы, сек; "
            "cassette_forecast_hours = --plan-steps × --prompts-per-step × "
            "group_size × rollout_p95_s / 3600 (ADR-084 поправка №2: ≤2 GPU-ч); "
            "decode_toks — медиана completion_tokens/latency, справочно"
        ),
    }


def print_gate(gate: dict[str, Any], stream: Any = None) -> None:
    """Человекочитаемый вердикт гейта: метрики с порогами, PASS/FAIL."""
    out = stream if stream is not None else sys.stdout
    thresholds = gate["thresholds"]

    def show(value: Optional[float], digits: int) -> str:
        return "null" if value is None else f"{value:.{digits}f}"

    print(
        f"[gate] contract_shape={show(gate['contract_shape'], 2)} "
        f"(порог >= {thresholds['contract_shape']:.2f})",
        file=out,
    )
    print(
        f"[gate] reward_std={show(gate['reward_std'], 2)} "
        f"(порог >= {thresholds['reward_std']:.2f})",
        file=out,
    )
    print(
        f"[gate] decode_toks={show(gate['decode_toks'], 1)} "
        f"(справочно: условие скорости версией 2 снято)",
        file=out,
    )
    print(
        f"[gate] overflow_p95={show(gate['overflow_p95'], 4)} "
        f"(порог <= {thresholds['overflow_p95_max']:.1f})",
        file=out,
    )
    print(
        f"[gate] json_valid={show(gate['json_valid'], 2)} "
        f"(порог >= {thresholds['json_valid_min']:.2f})",
        file=out,
    )
    print(
        f"[gate] rollout_p95_s={show(gate['rollout_p95_s'], 3)} "
        f"cassette_forecast_hours={show(gate['cassette_forecast_hours'], 3)} "
        f"(порог <= {thresholds['cassette_hours_max']:.1f} GPU-ч)",
        file=out,
    )
    print(f"[gate] verdict={'PASS' if gate['passed'] else 'FAIL'}", file=out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class _PromptsAction(argparse.Action):
    """``--prompts PATH`` или ``--prompts N`` (лимит) — значения копятся.

    ТЗ приводит пример, где ``--prompts`` встречается дважды (путь и число
    32); сбор значений сохраняет оба прочтения: путь и лимит разбираются
    после парсинга.  ``--num-prompts`` — явная форма лимита.
    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[str] = None,
    ) -> None:
        current = list(getattr(namespace, self.dest, None) or [])
        current.append(values)
        setattr(namespace, self.dest, current)


def _is_count_token(value: str) -> bool:
    text = str(value).strip()
    return text.isdigit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Генератор роллаутов модель → кассета для RLVR-стадии ролей "
            "(ADR-084/085): HTTP-фасад → jsonl, который читает "
            "run_rl_roles.py --rollouts"
        )
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="базовый URL фасада без /chat/completions (например, http://127.0.0.1:8099/v1)",
    )
    parser.add_argument("--model", required=True, help="имя модели в запросе")
    parser.add_argument(
        "--prompts",
        dest="prompts_values",
        action=_PromptsAction,
        metavar="PATH|N",
        help=(
            "jsonl контракта axiom/role-sft-v1; повторное числовое значение "
            "или --num-prompts задаёт лимит промптов"
        ),
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=None,
        help="взять не больше N промптов (по умолчанию — все записи роли)",
    )
    parser.add_argument("--role", required=True, choices=SUPPORTED_ROLES)
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help="K сэмплов на промпт (ADR-085 §7: 8)",
    )
    parser.add_argument(
        "--plan-steps",
        type=int,
        default=DEFAULT_PLAN_STEPS,
        help="шагов плана для прогноза кассеты (--gate-only; ADR-084 поправка №2)",
    )
    parser.add_argument(
        "--prompts-per-step",
        type=int,
        default=DEFAULT_PLAN_PROMPTS_PER_STEP,
        help="промптов на шаг плана для прогноза кассеты (--gate-only)",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="T=1 (ADR-085 §4)")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--think-budget",
        type=int,
        default=0,
        help=(
            "бюджет блока мысли «<think>…</think>» (ADR-086 п. 4): 0 — "
            "кассета прежняя (мысль только записывается отдельным полем, "
            "если маркеры есть); 32, 64, …, 256 — срез для гейта и поле "
            "think_within_budget"
        ),
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=DEFAULT_MAX_LEN,
        help="лимит контекста chat-v1 для overflow_p95 гейта",
    )
    parser.add_argument("--seed", type=int, default=1337, help="пиннутый сид (AD-11)")
    parser.add_argument(
        "--attempt",
        type=int,
        default=DEFAULT_ATTEMPT,
        help=(
            "номер групповой попытки (ADR-085 §2): пересэмплирование пишет "
            "записи рядом, не затирая прежние попытки"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="кассета jsonl (обязателен, кроме --gate-only); журнал — рядом",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="таймаут одного запроса к фасаду, с",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "пропустить уже записанные пары (prompt_id, sample_index) "
            "попытки --attempt"
        ),
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="только гейт входа ADR-084 §2; кассета не пишется",
    )
    parser.add_argument(
        "--require-ids",
        action="store_true",
        help=(
            "fail-closed: ответ фасада без prompt_ids/response_ids "
            "останавливает прогон (фасад должен быть запущен с --return-ids)"
        ),
    )
    parser.add_argument("--json", action="store_true", help="печать результата в JSON")
    parser.add_argument(
        "--repo-root",
        default=None,
        help="корень кейса для относительных путей (по умолчанию корень репозитория)",
    )
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    values = list(args.prompts_values or [])
    if not values:
        parser.error("--prompts обязателен (jsonl контракта axiom/role-sft-v1)")
    paths = [value for value in values if not _is_count_token(value)]
    counts = [int(value) for value in values if _is_count_token(value)]
    if len(paths) != 1:
        parser.error(
            "--prompts: ожидается ровно один путь к jsonl "
            f"(получено {len(paths)}); лимит задаётся числом или --num-prompts"
        )
    if args.num_prompts is not None and counts:
        parser.error("лимит промптов задан дважды: --num-prompts и числом в --prompts")
    args.prompts_path = paths[0]
    args.prompts_limit = (
        args.num_prompts
        if args.num_prompts is not None
        else (counts[-1] if counts else None)
    )
    if args.prompts_limit is not None and args.prompts_limit < 1:
        parser.error("--num-prompts/--prompts N должен быть >= 1")
    if args.group_size < 1:
        parser.error("--group-size должен быть >= 1")
    if args.plan_steps < 1:
        parser.error("--plan-steps должен быть >= 1")
    if args.prompts_per_step < 1:
        parser.error("--prompts-per-step должен быть >= 1")
    if args.attempt < 0:
        parser.error("--attempt должен быть >= 0")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens должен быть >= 1")
    if args.max_len < 1:
        parser.error("--max-len должен быть >= 1")
    try:
        args.think_budget = role_think.validate_think_budget(
            getattr(args, "think_budget", 0)
        )
    except ValueError as exc:
        parser.error(f"--think-budget: {exc}")
    if args.timeout <= 0.0:
        parser.error("--timeout должен быть > 0")
    if not 0.0 <= float(args.top_p) <= 1.0:
        parser.error("--top-p должен быть в [0, 1]")
    if args.gate_only:
        if args.resume:
            parser.error("--resume несовместим с --gate-only (кассета не пишется)")
    elif not args.out:
        parser.error("--out обязателен для генерации кассеты (кроме --gate-only)")
    return args


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    opener = urllib.request.build_opener()
    try:
        if args.gate_only:
            gate = run_gate_only(args, opener)
            if args.json:
                print(json.dumps(gate, ensure_ascii=False, indent=2))
            else:
                print_gate(gate)
            return 0 if gate["passed"] else 1
        journal, code = run_generation(args, opener)
        if args.json:
            print(json.dumps(journal, ensure_ascii=False, indent=2))
        else:
            print(
                f"[gen-rollouts] status={journal['status']} "
                f"attempts={journal['attempts_total']} ok={journal['ok']} "
                f"resumed={journal['resumed']} errors={journal['errors']}"
            )
        return code
    except (GeneratorError, eval_roles.InputError) as exc:
        print(
            f"[gen-rollouts] error: {run_rl_roles.sanitize_message(str(exc))}",
            file=sys.stderr,
        )
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"[gen-rollouts] error: {run_rl_roles.sanitize_message(str(exc))}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
