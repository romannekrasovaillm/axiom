#!/usr/bin/env python3
"""Единый измеритель декода: tokens/answer, TTFT, tok/s, обрывы, пустые ответы.

Зачем
-----
A1 и A5 иначе мерят «токенов на ответ» и «скорость декода» каждая по-своему,
и числа несравнимы.  Здесь одно определение и один инструмент для обоих:

* **токен** — декодированный токен ответа **без prompt**; число берётся из
  ``usage.completion_tokens`` сервера (или из записанного
  ``completion_tokens``/``token_ids`` кассеты).  Если числа нет, допускается
  пересчёт **только** запиннутым ``--tokenizer``; его sha256 попадает в
  отчёт, поэтому единица токена объявлена, а не «какая получится».
* **tokens/answer** — распределение ``completion_tokens`` по ответам
  (p50 — медиана, p95 — nearest-rank, max).
* **TTFT** — время от отправки запроса до **первого непустого** декодированного
  токена ответа (пустые/пробельные дельты не считаются).  В HTTP-режиме
  измеряется по SSE-потоку; в сухом режиме берётся из записанного
  ``ttft_ms``.  Нет записи — метрика честно ``null`` (не подставляется).
* **tok/s** — ``completion_tokens / latency`` (end-to-end), ровно та же
  конвенция, что у ``tools/gen_rollouts.py`` (``tokens_per_sec``) и
  ``tools/run_rl_roles.py`` (``decode_toks``); поэтому числа A1
  воспроизводимы этим инструментом.
* **обрыв по max_tokens** — ответ оборван лимитом: ``stop_reason ==
  "max_tokens"``, ``finish_reason in {"length", "max_tokens"}`` или
  (если причин нет) ``completion_tokens >= max_tokens``.  Явный
  ``finish_reason="stop"`` сильнее равенства лимиту.
* **пустой ответ** — в ответе нет ни одного непробельного символа.

Режимы
------
1. Сухой режим ``--from-jsonl FILE`` — записанные ответы (кассета).  Поля
   записи::

       {"id" | "prompt_id": "...",        # обязательный идентификатор
        "content" | "answer": "...",      # текст ответа (обязателен)
        "completion_tokens": 200,          # токены ответа без prompt (обязательно,
                                           #   кроме пустого ответа; альтернатива — usage/token_ids)
        "ttft_ms": 123.4,                  # опционально: записанный TTFT
        "latency_ms": 4567.8,              # или call_seconds/seconds
        "finish_reason": "stop",           # или stop_reason: eos|max_tokens|timeout|parse_error
        "truncated": false,                # опционально, сильнее finish_reason
        "max_tokens": 200,                 # лимит запроса (для контроля обрыва)
        "error": null}                     # непустой error/stop_reason timeout|parse_error
                                           #   → запись не входит в n

   Допускается и золотая запись контракта ``axiom/role-sft-v1``: ответ
   берётся из последнего assistant-сообщения с ``assistant_mask=1``, промпт —
   из user-сообщений.  Если в записи нет числа токенов, его можно посчитать
   запиннутым токенизатором ``--tokenizer PATH`` (``tokenizers-json/v1``,
   тот же формат, что ``build_sft_mix.TokenizerV2``); sha256 токенизатора
   попадает в отчёт, поэтому единица токена остаётся объявленной, а не
   «какой получится».  Повторный прогон на том же входе даёт побайтно тот же
   отчёт (в отчёте нет времени генерации).

2. HTTP-клиент ``--url BASE --prompts FILE`` — идёт в OpenAI-совместимый
   фасад (``POST {BASE}/chat/completions``), по умолчанию ``stream=true`` с
   ``stream_options.include_usage=true``; TTFT — первый непустой delta-чанк,
   ``completion_tokens`` — из usage.  Если сервер не умеет SSE и отвечает
   обычным JSON, TTFT берётся из заголовка ``x_axiom_ttft_ms`` (если есть),
   иначе ``null``; tok/s считается по полному времени вызова.

CLI::

    # сухой режим (CPU, без GPU): 20 golden-записей
    python3 tools/decode_bench.py --from-jsonl GOLDEN.jsonl --limit 20

    # сухой режим, если в кассете нет completion_tokens: запиннутый токенизатор
    python3 tools/decode_bench.py --from-jsonl GOLDEN.jsonl \
        --tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model

    # записанная кассета роллаутов A1 (gen_rollouts: content/latency_ms/…)
    python3 tools/decode_bench.py --from-jsonl CASSETTE.jsonl \
        --out evidence/runs/decode-bench/bench.json

    # живой сервер
    python3 tools/decode_bench.py --url http://127.0.0.1:8099/v1 \
        --prompts GOLDEN.jsonl --model axiom-arch-slice --max-tokens 1024

Код возврата: 0 — измерения есть и ошибок нет (пустой вход — тоже 0:
``n=0``, метрики ``null``, без деления на ноль); 1 — были ошибки записей
или не измерено ни одного ответа; 2 — ошибка входа (файл/формат/нет
``completion_tokens``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = "axiom-decode-bench/1"
TOOL = "tools/decode_bench.py"

DEFAULT_MODEL = "axiom-arch-slice"
DEFAULT_MAX_TOKENS = 200
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 1337
DEFAULT_TIMEOUT = 90.0

#: Классы отказов кассеты ``gen_rollouts`` — запись не является ответом.
ERROR_STOP_REASONS = frozenset({"timeout", "parse_error"})
#: Классы штатного/оборванного финала.
TRUNCATED_STOP_REASONS = frozenset({"max_tokens"})
NATURAL_STOP_REASONS = frozenset({"eos"})
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
NATURAL_FINISH_REASONS = frozenset({"stop", "eos"})

DEFINITIONS: dict[str, str] = {
    "n": (
        "число ответов, вошедших в метрики: успешные записи с текстом ответа; "
        "записи с error/stop_reason timeout|parse_error исключены и посчитаны "
        "в errors_n"
    ),
    "token": (
        "декодированный токен ОТВЕТА без prompt: usage.completion_tokens "
        "сервера (живой режим) или записанное completion_tokens/token_ids "
        "(сухой режим); если числа нет, допускается пересчёт ТОЛЬКО "
        "запиннутым --tokenizer (его sha256 фиксируется в отчёте)"
    ),
    "tokens_per_answer": (
        "распределение token по ответам; единица — токены/ответ; p50 — "
        "медиана, p95 — nearest-rank перцентиль 0.95, max — максимум"
    ),
    "ttft_ms": (
        "время от отправки запроса до первого НЕПУСТОГО декодированного "
        "токена ответа, мс; пустые и пробельные дельты не считаются; "
        "в сухом режиме — записанное ttft_ms, иначе null (не подставляется)"
    ),
    "tokens_per_sec": (
        "скорость декода end-to-end: completion_tokens / (latency_ms/1000), "
        "ток/с; та же конвенция, что tokens_per_sec в gen_rollouts и "
        "decode_toks в run_rl_roles; p50 — медиана по измеренным ответам"
    ),
    "truncated_by_max_tokens": (
        "доля ответов, оборванных лимитом max_tokens: stop_reason=max_tokens, "
        "finish_reason in {length,max_tokens} или (при отсутствии причин) "
        "completion_tokens >= max_tokens; механическая причина "
        "(stop_reason/finish_reason) сильнее флага truncated и равенства "
        "лимиту; share — по n, known_share — по записям с известным признаком"
    ),
    "empty_answer": (
        "доля ответов без единого непробельного символа; знаменатель — n"
    ),
    "percentiles": (
        "p50 — statistics.median (среднее двух центральных при чётном n); "
        "p95 — nearest-rank ceil(0.95*n); значения округлены до 0.001"
    ),
}


class BenchError(Exception):
    """Ошибка предмета измерения (код возврата 2)."""


# ---------------------------------------------------------------------------
# Вход
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Прочитать jsonl; пустые строки пропускаются, битая/не-объект — отказ."""
    rows: list[tuple[int, dict[str, Any]]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise BenchError(f"{path}:{line_no}: битый JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise BenchError(
                        f"{path}:{line_no}: запись не объект ({type(record).__name__})"
                    )
                rows.append((line_no, record))
    except OSError as exc:
        raise BenchError(f"{path}: файл не читается: {exc}") from exc
    return rows


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result


def _first_number(record: dict[str, Any], keys: Iterable[str]) -> Optional[int]:
    for key in keys:
        number = _optional_int(record.get(key))
        if number is not None:
            return number
    return None


def record_id(record: dict[str, Any], line_no: int, path: Path) -> str:
    value = record.get("id")
    if value is None:
        value = record.get("prompt_id")
    if not isinstance(value, str) or not value.strip():
        raise BenchError(f"{path}:{line_no}: запись без id/prompt_id")
    return value


def extract_answer(record: dict[str, Any]) -> Optional[str]:
    """Текст ответа: content/answer/answer_head или последний assistant."""
    for key in ("content", "answer", "answer_head"):
        value = record.get(key)
        if isinstance(value, str):
            return value
    messages = record.get("messages")
    if isinstance(messages, list):
        supervised: list[str] = []
        assistants: list[str] = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            assistants.append(content)
            try:
                mask = int(message.get("assistant_mask") or 0)
            except (TypeError, ValueError):
                mask = 0
            if mask == 1:
                supervised.append(content)
        if supervised:
            return supervised[-1]
        if assistants:
            return assistants[-1]
    return None


def extract_prompt(record: dict[str, Any]) -> Optional[str]:
    """User-текст записи: prompt/prompt_user или склейка user-сообщений."""
    for key in ("prompt", "prompt_user"):
        value = record.get(key)
        if isinstance(value, str):
            return value
    messages = record.get("messages")
    if isinstance(messages, list):
        parts = [
            str(message.get("content", ""))
            for message in messages
            if isinstance(message, dict)
            and message.get("role") == "user"
            and isinstance(message.get("content"), str)
        ]
        if parts:
            return "\n".join(parts)
    return None


def request_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Сообщения для HTTP: как eval_roles, без supervised-хода ассистента."""
    messages = record.get("messages")
    if isinstance(messages, list):
        result: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                continue
            try:
                mask = int(message.get("assistant_mask") or 0)
            except (TypeError, ValueError):
                mask = 0
            if role == "assistant" and mask == 1:
                continue
            result.append({"role": str(role), "content": content})
        if result:
            return result
    prompt = extract_prompt(record)
    if prompt is not None:
        return [{"role": "user", "content": prompt}]
    raise BenchError("запись без prompt/prompt_user/messages")


def load_tokenizer(path: Path) -> Any:
    """Загрузить запиннутый ``tokenizers-json/v1`` (чистый Python, без GPU)."""
    if not path.is_file():
        raise BenchError(f"токенизатор не найден: {path}")
    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    try:
        from build_sft_mix import TokenizerV2
    except Exception as exc:  # noqa: BLE001 — зависимость не обязательна
        raise BenchError(f"токенизатор недоступен ({path}): {exc}") from exc
    try:
        return TokenizerV2(path)
    except Exception as exc:  # noqa: BLE001 — формат/словарь не тот
        raise BenchError(f"токенизатор {path}: {exc}") from exc


def recorded_tokens(
    record: dict[str, Any],
    answer: str,
    *,
    tokenizer: Any = None,
) -> tuple[Optional[int], str]:
    """Число токенов ответа и его источник; None — число не определено."""
    for key in ("completion_tokens", "output_tokens"):
        value = _optional_int(record.get(key))
        if value is not None:
            if value < 0:
                raise BenchError(f"отрицательное {key}={value}")
            return value, "recorded"
    usage = record.get("usage")
    if isinstance(usage, dict):
        value = _optional_int(usage.get("completion_tokens"))
        if value is not None:
            if value < 0:
                raise BenchError(f"отрицательное usage.completion_tokens={value}")
            return value, "usage"
    token_ids = record.get("token_ids")
    if isinstance(token_ids, list):
        if not all(isinstance(item, int) and not isinstance(item, bool) for item in token_ids):
            raise BenchError("token_ids содержит не целые числа")
        return len(token_ids), "token_ids"
    if tokenizer is not None:
        return len(tokenizer.encode(answer)), "tokenizer"
    if answer.strip() == "":
        # Пустой ответ — ноль декодированных токенов по определению.
        return 0, "empty"
    return None, "missing"


def _record_max_tokens(record: dict[str, Any]) -> Optional[int]:
    value = _first_number(record, ("max_tokens", "max_new_tokens"))
    if value is not None:
        return value
    request = record.get("request")
    if isinstance(request, dict):
        return _optional_int(request.get("max_tokens"))
    return None


def _truncation(
    record: dict[str, Any],
    *,
    tokens: int,
    max_tokens: Optional[int],
) -> tuple[Optional[bool], str]:
    """Признак обрыва по max_tokens и основание решения (None — неизвестно)."""
    stop_reason = record.get("stop_reason")
    if isinstance(stop_reason, str):
        if stop_reason in TRUNCATED_STOP_REASONS:
            return True, "stop_reason"
        if stop_reason in NATURAL_STOP_REASONS:
            return False, "stop_reason"
    finish_reason = record.get("finish_reason")
    if isinstance(finish_reason, str):
        if finish_reason in TRUNCATED_FINISH_REASONS:
            return True, "finish_reason"
        if finish_reason in NATURAL_FINISH_REASONS:
            return False, "finish_reason"
    flag = record.get("truncated")
    if isinstance(flag, bool):
        return flag, "truncated_flag"
    if max_tokens is not None and max_tokens > 0 and tokens >= max_tokens:
        return True, "max_tokens_equality"
    return None, "unknown"


def _record_error(record: dict[str, Any]) -> Optional[str]:
    """Класс отказа записи кассеты: error/stop_reason/timed_out."""
    error = record.get("error")
    if error not in (None, "", False):
        stop_reason = record.get("stop_reason")
        if isinstance(stop_reason, str) and stop_reason in ERROR_STOP_REASONS:
            return stop_reason
        return "error"
    stop_reason = record.get("stop_reason")
    if isinstance(stop_reason, str) and stop_reason in ERROR_STOP_REASONS:
        return stop_reason
    if record.get("timed_out") is True:
        return "timeout"
    return None


def normalize(
    record: dict[str, Any],
    *,
    line_no: int,
    source: Path | str,
    default_max_tokens: Optional[int] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Нормализовать запись в единый сэмпл измерения.

    ``default_max_tokens`` — лимит запроса из CLI; в сухом режиме он НЕ
    подставляется (иначе ответ ровно в 200 токенов ложно считался бы
    обрывом): контроль обрыва опирается только на поля записи.
    """
    sample_id = record_id(record, line_no, Path(str(source)))
    error = _record_error(record)
    if error is not None:
        detail = record.get("error")
        return {
            "id": sample_id,
            "error": str(detail if detail not in (None, "") else error),
            "error_class": error,
        }
    answer = extract_answer(record)
    if answer is None:
        raise BenchError(
            f"{source}:{line_no}: запись {sample_id} без ответа "
            "(content/answer/answer_head/assistant)"
        )
    tokens, tokens_source = recorded_tokens(record, answer, tokenizer=tokenizer)
    if tokens is None:
        raise BenchError(
            f"{source}:{line_no}: запись {sample_id} без completion_tokens — "
            "токен ответа не определён (нужен completion_tokens/"
            "usage.completion_tokens кассеты или --tokenizer)"
        )
    ttft_ms = _optional_float(record.get("ttft_ms"))
    if ttft_ms is None:
        ttft_seconds = _optional_float(record.get("ttft_seconds"))
        if ttft_seconds is not None:
            ttft_ms = ttft_seconds * 1000.0
    if ttft_ms is not None and ttft_ms < 0:
        raise BenchError(f"{source}:{line_no}: запись {sample_id}: ttft_ms < 0")
    latency_ms = _optional_float(record.get("latency_ms"))
    if latency_ms is None:
        call_seconds = _optional_float(record.get("call_seconds"))
        if call_seconds is None:
            call_seconds = _optional_float(record.get("seconds"))
        if call_seconds is not None:
            latency_ms = call_seconds * 1000.0
    if latency_ms is not None and latency_ms < 0:
        raise BenchError(f"{source}:{line_no}: запись {sample_id}: latency_ms < 0")
    max_tokens = _record_max_tokens(record)
    if max_tokens is None and default_max_tokens is not None:
        max_tokens = default_max_tokens
    truncated, truncation_basis = _truncation(
        record, tokens=tokens, max_tokens=max_tokens
    )
    return {
        "id": sample_id,
        "answer": answer,
        "completion_tokens": int(tokens),
        "tokens_source": tokens_source,
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "finish_reason": record.get("finish_reason"),
        "stop_reason": record.get("stop_reason"),
        "max_tokens": max_tokens,
        "truncated": truncated,
        "truncation_basis": truncation_basis,
        "empty": answer.strip() == "",
    }


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def median(values: list[float]) -> Optional[float]:
    return round(float(statistics.median(values)), 3) if values else None


def percentile(values: list[float], quantile: float) -> Optional[float]:
    """Nearest-rank перцентиль (детерминированный, без интерполяции)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return round(float(ordered[min(rank, len(ordered)) - 1]), 3)


def summarize(
    samples: list[dict[str, Any]],
    *,
    records_n: int,
    errors: list[dict[str, Any]],
    mode: str,
    input_info: dict[str, Any],
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Собрать отчёт ``axiom-decode-bench/1`` из нормализованных сэмплов."""
    tokens = [float(sample["completion_tokens"]) for sample in samples]
    ttft = [
        float(sample["ttft_ms"])
        for sample in samples
        if sample.get("ttft_ms") is not None
    ]
    speeds = [
        float(sample["completion_tokens"]) / (float(sample["latency_ms"]) / 1000.0)
        for sample in samples
        if sample.get("latency_ms") is not None
        and float(sample["latency_ms"]) > 0
        and int(sample["completion_tokens"]) > 0
    ]
    empty_n = sum(1 for sample in samples if sample["empty"])
    truncated_n = sum(1 for sample in samples if sample.get("truncated") is True)
    truncation_known_n = sum(
        1 for sample in samples if sample.get("truncated") is not None
    )
    n = len(samples)
    basis: dict[str, int] = {}
    for sample in samples:
        key = str(sample.get("truncation_basis") or "unknown")
        basis[key] = basis.get(key, 0) + 1
    tokens_source: dict[str, int] = {}
    for sample in samples:
        key = str(sample.get("tokens_source") or "unknown")
        tokens_source[key] = tokens_source.get(key, 0) + 1
    error_classes: dict[str, int] = {}
    for error in errors:
        key = str(error.get("error_class") or "error")
        error_classes[key] = error_classes.get(key, 0) + 1
    ttft_sources: dict[str, int] = {}
    for sample in samples:
        if sample.get("ttft_ms") is None:
            continue
        source = str(sample.get("ttft_source") or "recorded")
        ttft_sources[source] = ttft_sources.get(source, 0) + 1
    return {
        "schema": SCHEMA,
        "tool": TOOL,
        "mode": mode,
        "definitions": dict(DEFINITIONS),
        "input": input_info,
        "parameters": parameters,
        "n": n,
        "records_n": int(records_n),
        "errors_n": len(errors),
        "errors": error_classes,
        "tokens_per_answer": {
            "p50": median(tokens),
            "p95": percentile(tokens, 0.95),
            "max": int(max(tokens)) if tokens else None,
        },
        "ttft_ms": {
            "p50": median(ttft),
            "p95": percentile(ttft, 0.95),
            "measured_n": len(ttft),
            "sources": ttft_sources,
        },
        "tokens_per_sec": {
            "p50": median(speeds),
            "measured_n": len(speeds),
        },
        "truncated_by_max_tokens": {
            "n": truncated_n,
            "share": round(truncated_n / n, 4) if n else 0.0,
            "known_n": truncation_known_n,
            "unknown_n": n - truncation_known_n,
            "known_share": (
                round(truncated_n / truncation_known_n, 4)
                if truncation_known_n
                else None
            ),
            "basis": basis,
        },
        "empty_answers": {
            "n": empty_n,
            "share": round(empty_n / n, 4) if n else 0.0,
        },
        "tokens_source": tokens_source,
        # Смешение записанных чисел и пересчёта токенизатором — риск двух
        # единиц; флаг виден в отчёте, чтобы сравнение не молчало.
        "tokens_source_mixed": (
            "tokenizer" in tokens_source
            and any(source not in ("tokenizer", "empty") for source in tokens_source)
        ),
        "sample_ids": [sample["id"] for sample in samples],
    }


def _display_path(path: Path) -> str:
    """Путь без абсолютного домашнего префикса (C-054)."""
    try:
        resolved = path.resolve()
    except OSError:
        return str(path)
    home = Path.home()
    try:
        return "~/" + str(resolved.relative_to(home))
    except ValueError:
        pass
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved)


def benchmark_records(
    rows: list[tuple[int, dict[str, Any]]],
    *,
    source: Path | str,
    mode: str,
    default_max_tokens: Optional[int] = None,
    tokenizer_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Измерить записи сухого режима."""
    tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path is not None else None
    tokenizer_info = (
        {
            "path": _display_path(tokenizer_path),
            "sha256": str(tokenizer.sha256),
            "vocab_size": int(tokenizer.vocab_size),
        }
        if tokenizer is not None
        else None
    )
    samples: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for line_no, record in rows:
        sample = normalize(
            record,
            line_no=line_no,
            source=source,
            default_max_tokens=default_max_tokens,
            tokenizer=tokenizer,
        )
        if "error" in sample:
            errors.append(sample)
        else:
            samples.append(sample)
    path = Path(str(source))
    input_info = {
        "path": _display_path(path),
        "sha256": sha256_file(path) if path.is_file() else None,
    }
    return summarize(
        samples,
        records_n=len(rows),
        errors=errors,
        mode=mode,
        input_info=input_info,
        parameters={
            "max_tokens": default_max_tokens,
            "temperature": None,
            "seed": None,
            "model": None,
            "tokenizer": tokenizer_info,
        },
    )


def run_from_jsonl(
    path: Path, limit: Optional[int], tokenizer_path: Optional[Path] = None
) -> dict[str, Any]:
    rows = read_jsonl(path)
    if limit is not None:
        if limit < 0:
            raise BenchError("--limit не может быть отрицательным")
        rows = rows[:limit]
    return benchmark_records(
        rows,
        source=path,
        mode="from-jsonl",
        tokenizer_path=tokenizer_path,
    )


# ---------------------------------------------------------------------------
# HTTP-клиент (OpenAI-совместимый фасад)
# ---------------------------------------------------------------------------


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")[:300]
    except OSError:
        return ""


def _parse_stream(
    response: Any, started: float
) -> tuple[str, Optional[int], Optional[float], Optional[str]]:
    """Разобрать SSE: content, completion_tokens, ttft_ms, finish_reason."""
    parts: list[str] = []
    completion_tokens: Optional[int] = None
    ttft_ms: Optional[float] = None
    finish_reason: Optional[str] = None
    for raw_line in response:
        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text or not text.startswith("data:"):
            continue
        data = text[len("data:") :].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        error = chunk.get("error")
        if error not in (None, "", False):
            raise BenchError(f"сервер вернул ошибку в потоке: {error}")
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            value = _optional_int(usage.get("completion_tokens"))
            if value is not None:
                completion_tokens = value
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            piece = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(piece, str) and piece:
                if ttft_ms is None and piece.strip():
                    ttft_ms = round((time.perf_counter() - started) * 1000.0, 3)
                parts.append(piece)
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                finish_reason = reason
    return "".join(parts), completion_tokens, ttft_ms, finish_reason


def _parse_json_response(
    body: bytes, headers: Any
) -> tuple[str, Optional[int], Optional[float], Optional[str]]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchError(f"ответ сервера не JSON: {exc}") from exc
    choices = payload.get("choices") if isinstance(payload, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise BenchError("в ответе нет choices[0].message.content")
    usage = payload.get("usage") if isinstance(payload, dict) else None
    completion_tokens = (
        _optional_int(usage.get("completion_tokens")) if isinstance(usage, dict) else None
    )
    finish_reason = (
        first.get("finish_reason") if isinstance(first, dict) else None
    )
    header = headers.get("x_axiom_ttft_ms") if headers is not None else None
    ttft_ms = _optional_float(header)
    return content, completion_tokens, ttft_ms, finish_reason


def chat_once(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    """Один запрос; вернуть запись в формате кассеты (или error)."""
    url = str(base_url).rstrip("/") + "/chat/completions"
    payload = {
        "model": str(model),
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    streamed = False
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            content_type = str(response.headers.get("Content-Type") or "")
            header_ttft = _optional_float(response.headers.get("x_axiom_ttft_ms"))
            if "text/event-stream" in content_type:
                streamed = True
                content, completion_tokens, ttft_ms, finish_reason = _parse_stream(
                    response, started
                )
                if header_ttft is not None:
                    ttft_ms = header_ttft
            else:
                body = response.read()
                content, completion_tokens, ttft_ms, finish_reason = (
                    _parse_json_response(body, response.headers)
                )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    except urllib.error.HTTPError as exc:
        return {
            "content": "",
            "error": f"HTTP {exc.code}: {_http_error_detail(exc)}".strip(),
            "stop_reason": "parse_error",
            "timed_out": False,
        }
    except (socket.timeout, TimeoutError) as exc:
        return {
            "content": "",
            "error": f"timeout: {exc}",
            "stop_reason": "timeout",
            "timed_out": True,
        }
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return {
                "content": "",
                "error": f"timeout: {reason}",
                "stop_reason": "timeout",
                "timed_out": True,
            }
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {reason}",
            "stop_reason": "parse_error",
            "timed_out": False,
        }
    except OSError as exc:
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "stop_reason": "parse_error",
            "timed_out": False,
        }
    except BenchError as exc:
        return {
            "content": "",
            "error": str(exc),
            "stop_reason": "parse_error",
            "timed_out": False,
        }
    stop_reason = None
    if isinstance(finish_reason, str):
        if finish_reason in TRUNCATED_FINISH_REASONS:
            stop_reason = "max_tokens"
        elif finish_reason in NATURAL_FINISH_REASONS:
            stop_reason = "eos"
    if completion_tokens is None and content.strip():
        return {
            "content": content,
            "completion_tokens": None,
            "error": "сервер не вернул usage.completion_tokens",
            "stop_reason": "parse_error",
            "timed_out": False,
        }
    return {
        "content": content,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "max_tokens": int(max_tokens),
        "truncated": (
            True
            if stop_reason == "max_tokens"
            else (False if stop_reason == "eos" else None)
        ),
        "ttft_source": (
            "header"
            if header_ttft is not None
            else (
                "stream_first_nonempty_delta"
                if streamed and ttft_ms is not None
                else "unmeasured"
            )
        ),
        "error": None,
    }


def benchmark_url(
    rows: list[tuple[int, dict[str, Any]]],
    *,
    source: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for line_no, record in rows:
        sample_id = record_id(record, line_no, source)
        try:
            messages = request_messages(record)
        except BenchError as exc:
            raise BenchError(f"{source}:{line_no}: {exc}") from exc
        response = chat_once(
            base_url=args.url,
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout=args.timeout,
        )
        response["id"] = sample_id
        response.setdefault("max_tokens", args.max_tokens)
        sample = normalize(
            response,
            line_no=line_no,
            source=source,
            default_max_tokens=args.max_tokens,
        )
        if "error" in sample:
            errors.append(sample)
        else:
            # Источник TTFT сохраняется отдельно: normalize не теряет его.
            sample["ttft_source"] = response.get("ttft_source")
            samples.append(sample)
    input_info = {
        "path": _display_path(source),
        "sha256": sha256_file(source) if source.is_file() else None,
    }
    return summarize(
        samples,
        records_n=len(rows),
        errors=errors,
        mode="http",
        input_info=input_info,
        parameters={
            "url": str(args.url),
            "model": str(args.model),
            "max_tokens": int(args.max_tokens),
            "temperature": float(args.temperature),
            "seed": int(args.seed),
            "timeout": float(args.timeout),
            "stream": True,
            "tokenizer": None,
        },
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Единый измеритель декода: tokens/answer, TTFT, tok/s, "
            "обрывы по max_tokens, пустые ответы (схема axiom-decode-bench/1)"
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--from-jsonl",
        type=Path,
        metavar="FILE",
        help="сухой режим: записанные ответы (кассета jsonl)",
    )
    source.add_argument(
        "--url",
        metavar="BASE_URL",
        help="HTTP-режим: OpenAI-совместимый фасад (например http://127.0.0.1:8099/v1)",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        metavar="FILE",
        help="HTTP-режим: jsonl промптов (id + prompt/prompt_user/messages)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="имя модели для HTTP")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"лимит ответа в HTTP-режиме (по умолчанию {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE, help="температура HTTP"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="сид HTTP")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="таймаут запроса, с"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="взять первые N записей входа"
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "сухой режим: запиннутый tokenizers-json/v1 для подсчёта токенов, "
            "если в кассете нет completion_tokens"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="куда записать JSON-отчёт (stdout всегда)"
    )
    return parser


def _write_report(report: dict[str, Any], out: Optional[Path]) -> str:
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return text


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_tokens <= 0:
        print("decode_bench: --max-tokens должен быть > 0", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 0:
        print("decode_bench: --limit не может быть отрицательным", file=sys.stderr)
        return 2
    try:
        if args.from_jsonl is not None:
            report = run_from_jsonl(args.from_jsonl, args.limit, args.tokenizer)
        else:
            if args.prompts is None:
                print(
                    "decode_bench: для --url нужен --prompts FILE",
                    file=sys.stderr,
                )
                return 2
            if args.tokenizer is not None:
                print(
                    "decode_bench: --tokenizer действует только в сухом режиме "
                    "(--from-jsonl); в HTTP-режиме токены берутся из usage",
                    file=sys.stderr,
                )
                return 2
            rows = read_jsonl(args.prompts)
            if args.limit is not None:
                rows = rows[: args.limit]
            report = benchmark_url(rows, source=args.prompts, args=args)
    except BenchError as exc:
        print(f"decode_bench: {exc}", file=sys.stderr)
        return 2
    try:
        text = _write_report(report, args.out)
    except OSError as exc:
        print(f"decode_bench: отчёт не записан: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text + "\n")
    if report["errors_n"] > 0:
        return 1
    if report["records_n"] > 0 and report["n"] == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
