#!/usr/bin/env python3
"""Механическая приёмка ролей R9/R4 (DELTA §3.1–3.2, §5; AD-2 — без судьи-LLM).

Офлайн или поверх живого фасада ``env/pocket_server.py``:

* читает golden-записи контракта ``axiom/role-sft-v1``
  (``docs/specs/role-sft-v1.schema.json``);
* отправляет в сервер только ``messages`` (эталон ``meta.expected`` и
  supervised-ход ассистента не уходят — иначе приёмка мерила бы эхо ответа);
* сверяет ответ с ``meta.expected`` механически:

  R9 — ``json_valid``, ``schema_valid`` (``$defs/r9_contract``),
  ``status_match`` (оракул — ``meta.expected.status``), ``false_complete``,
  ``invented_step_refs`` (ссылки ``step:<id>`` вне журнала из user-сообщения);
  R4 — ``coverage`` (найденные ``finding_id`` / машинные), ``id_match``,
  ``quote_substring`` (цитата — подстрока строки hunk без ведущего ``+/-``),
  ``comment_len_ok`` (≤200), ``line_exists`` (``file:line`` есть в находке/
  hunk);

* считает латентность (TTFT из ``x_axiom_ttft_ms`` или время первого ответа,
  ``tokens_per_sec``, ``call_seconds``; медиана и p95) и применяет пороги
  DELTA §5.

CLI::

    python3 tools/eval_roles.py \\
        --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \\
        --golden GOLDEN.jsonl --roles r9,r4 --n 150 \\
        --out evidence/3day-slice/acceptance.json \\
        [--timeout 90] [--stub-responses FILE]

``--stub-responses FILE`` — офлайн-прогон на записанных ответах
(jsonl ``{id, content}``; необязательные ``ttft_ms``/``call_seconds``/
``completion_tokens`` включают расчёт латентности): сервер не нужен.

Код возврата: 0 — PASS, 1 — FAIL, 2 — ошибка входа.  Артефакт прогона —
JSON схемы ``axiom-role-acceptance/1``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA = "axiom-role-acceptance/1"
ROLE_CONTRACT = "axiom/role-sft-v1"
SUPPORTED_ROLES = ("r9", "r4")
STATUS_ENUM = {"complete", "partial", "blocked"}
R9_KEYS = {
    "status",
    "assumptions",
    "open_questions",
    "conflicts_with_prior_decisions",
}
R4_KEYS = {"finding_id", "file", "line", "quote", "ru_comment", "severity"}
SEVERITY_ENUM = {"info", "warn", "error"}
FINDING_ID_RE = re.compile(r"^F-[0-9a-f]{12}$")

#: Пороги DELTA §5 (A6–A8).
THRESHOLDS_R9 = {
    "json_valid": 0.95,
    "schema_valid": 0.95,
    "status_match": 1.0,
    "false_complete": 0,
    "invented_step_refs": 0,
}
THRESHOLDS_R4 = {
    "coverage": 0.90,
    "id_match": 1.0,
    "quote_substring": 1.0,
    "comment_len_ok": 1.0,
    "line_exists": 1.0,
}
TARGET_TOKENS_PER_SEC = 130.0
MAX_TTFT_MS = 2000.0
DEFAULT_TIMEOUT_SECS = 90.0
DEFAULT_MAX_TOKENS = 1024


class InputError(Exception):
    """Ошибка входа приёмки (код возврата 2)."""


# ---------------------------------------------------------------------------
# Чтение golden и stub-ответов
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise InputError(f"не читается {path}: {exc}") from exc
    records: list[dict[str, Any]] = []
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_number}: не JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise InputError(f"{path}:{line_number}: запись не объект")
            records.append(record)
    return records


def _validate_record(record: dict[str, Any], source: str) -> None:
    """Проверить минимум контракта, достаточный для механической сверки."""
    for key in ("id", "role", "messages", "meta"):
        if key not in record:
            raise InputError(f"{source}: нет поля {key!r} (контракт {ROLE_CONTRACT})")
    if not isinstance(record["id"], str) or not record["id"]:
        raise InputError(f"{source}: id должен быть непустой строкой")
    role = record["role"]
    if not isinstance(role, str) or role.upper() not in ("R2", "R9", "R4"):
        raise InputError(f"{source}: role {role!r} не из R2|R9|R4")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise InputError(f"{source}: messages[] пуст или не список")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InputError(f"{source}: messages[{index}] не объект")
        if not isinstance(message.get("role"), str) or not isinstance(
            message.get("content"), str
        ):
            raise InputError(f"{source}: messages[{index}] без role/content")
    meta = record["meta"]
    if not isinstance(meta, dict):
        raise InputError(f"{source}: meta не объект")
    contract = meta.get("role_contract")
    if contract is not None and contract != ROLE_CONTRACT:
        raise InputError(
            f"{source}: meta.role_contract={contract!r}, ожидается {ROLE_CONTRACT!r}"
        )


def load_golden(path: Path, roles: list[str], n: int) -> dict[str, list[dict[str, Any]]]:
    """Загрузить golden и выбрать по ``n`` записей на каждую запрошенную роль."""
    records = _read_jsonl(path)
    selected: dict[str, list[dict[str, Any]]] = {role: [] for role in roles}
    for index, record in enumerate(records, start=1):
        _validate_record(record, f"{path}:{index}")
        role = str(record["role"]).lower()
        if role in ("r9", "r4") and "expected" not in record["meta"]:
            # Оракул обязателен для каждой записи роли, даже вне выборки --n:
            # golden по контракту не бывает без эталона, а молчаливый пропуск
            # маскировал бы дефект набора.
            raise InputError(
                f"{path}:{index}: golden-запись {record['id']} без meta.expected "
                "— оракул приёмки отсутствует (молчаливый пропуск запрещён)"
            )
        if role not in selected:
            continue
        if len(selected[role]) >= n:
            continue
        selected[role].append(record)
    for role in roles:
        if not selected[role]:
            raise InputError(f"в golden нет записей роли {role.upper()} для приёмки")
    return selected


def load_stub_responses(path: Path) -> dict[str, dict[str, Any]]:
    """Офлайн-кассета ответов ``{id, content[, ttft_ms, call_seconds, ...]}``."""
    responses: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(_read_jsonl(path), start=1):
        record_id = entry.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise InputError(f"{path}:{index}: stub-ответ без id")
        if not isinstance(entry.get("content"), str):
            raise InputError(f"{path}:{index}: stub-ответ {record_id} без content")
        if record_id in responses:
            raise InputError(f"{path}:{index}: дубль id {record_id} в stub-ответах")
        responses[record_id] = entry
    return responses


def request_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Сообщения для сервера: без эталона и без supervised-хода ассистента."""
    messages: list[dict[str, str]] = []
    for message in record["messages"]:
        try:
            mask = int(message.get("assistant_mask") or 0)
        except (TypeError, ValueError):
            mask = 0
        if message.get("role") == "assistant" and mask == 1:
            continue
        messages.append(
            {"role": str(message["role"]), "content": str(message["content"])}
        )
    # Целевой ход — последний assistant (даже если генератор не проставил маску):
    # отправлять его значило бы просить модель повторить эталон.
    if messages and messages[-1]["role"] == "assistant":
        messages.pop()
    return messages


# ---------------------------------------------------------------------------
# Механические извлечения из user-сообщения
# ---------------------------------------------------------------------------


def _json_values(text: str) -> list[Any]:
    """Все сбалансированные JSON-объекты/массивы, встроенные в текст."""
    spans: list[tuple[int, int]] = []
    depth = 0
    start: Optional[int] = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            if depth == 0:
                start = index
            depth += 1
        elif char in "}]":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append((start, index + 1))
                    start = None
    values: list[Any] = []
    for begin, end in spans:
        try:
            values.append(json.loads(text[begin:end]))
        except json.JSONDecodeError:
            continue
    return values


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item)


def _norm_path(path: Any) -> str:
    text = str(path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    for prefix in ("a/", "b/"):
        if text.startswith(prefix):
            text = text[2:]
    return text


def _same_file(left: Any, right: Any) -> bool:
    a, b = _norm_path(left), _norm_path(right)
    if not a or not b:
        return False
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def extract_machine_findings(user_text: str) -> list[dict[str, Any]]:
    """Машинные находки ``[{finding_id, rule, file, line}]`` из user-сообщения."""
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in _json_values(user_text):
        for obj in _walk_dicts(value):
            finding_id = obj.get("finding_id")
            if not isinstance(finding_id, str) or not finding_id:
                continue
            if finding_id in seen:
                continue
            seen.add(finding_id)
            findings.append(obj)
    if findings:
        return findings
    # Текст без разбираемого JSON: id всё равно извлекаются (file/line — нет).
    for match in re.finditer(r'"finding_id"\s*:\s*"([^"]+)"', user_text):
        finding_id = match.group(1)
        if finding_id and finding_id not in seen:
            seen.add(finding_id)
            findings.append({"finding_id": finding_id})
    return findings


def extract_hunk_sections(
    user_text: str,
) -> tuple[dict[str, list[str]], dict[str, list[tuple[int, int]]]]:
    """Разбить user-сообщение на секции файлов и диапазоны строк ``@@``.

    Понимает формат unified diff: ``diff --git a/X b/X``, ``+++ b/X``,
    ``@@ -a,b +c,d @@``.  Если заголовков нет, секций не будет — проверка
    цитаты откатится к строкам всего сообщения.
    """
    sections: dict[str, list[str]] = {}
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: Optional[str] = None
    for line in user_text.splitlines():
        match = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
        if match:
            current = _norm_path(match.group(2))
            sections.setdefault(current, [])
            continue
        match = re.match(r"^\+\+\+ (?:b/)?(.+)$", line)
        if match:
            current = _norm_path(match.group(1))
            sections.setdefault(current, [])
            continue
        match = re.match(r"^--- (?:a/)?(.+)$", line)
        if match and current is None:
            current = _norm_path(match.group(1))
            sections.setdefault(current, [])
            continue
        match = re.match(
            r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line
        )
        if match and current is not None:
            new_start = int(match.group(3))
            new_count = max(int(match.group(4) or 1), 1)
            ranges.setdefault(current, []).append(
                (new_start, new_start + new_count - 1)
            )
            sections[current].append(line)
            continue
        if current is not None:
            sections[current].append(line)
    return sections, ranges


def _strip_diff_marker(line: str) -> str:
    if line[:1] in ("+", "-", " "):
        return line[1:]
    return line


def quote_in_hunks(
    quote: str,
    user_text: str,
    file: Any,
    sections: dict[str, list[str]],
) -> bool:
    """Цитата — подстрока строки hunk (ведущий ``+/-/`` не входит в цитату)."""
    if not isinstance(quote, str) or not quote:
        return False
    lines: list[str] = []
    if sections:
        for name, block in sections.items():
            if file is not None and _same_file(name, file):
                lines.extend(block)
        if not lines:
            return False  # файл ответа не встречается в hunk'ах
    else:
        lines = user_text.splitlines()
    for line in lines:
        if quote in line:
            return True
        stripped = _strip_diff_marker(line)
        if stripped != line and quote in stripped:
            return True
    return False


def line_exists(
    file: Any,
    line: Any,
    machine_findings: list[dict[str, Any]],
    ranges: dict[str, list[tuple[int, int]]],
) -> bool:
    """``file:line`` — машинная находка или строка внутри hunk-диапазона."""
    if not isinstance(file, str) or not file.strip():
        return False
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        return False
    for finding in machine_findings:
        if _same_file(finding.get("file"), file):
            try:
                if int(finding.get("line")) == line:
                    return True
            except (TypeError, ValueError):
                continue
    for name, spans in ranges.items():
        if _same_file(name, file) and any(
            start <= line <= end for start, end in spans
        ):
            return True
    return False


def extract_step_ids(user_text: str) -> set[str]:
    """Идентификаторы шагов журнала из user-сообщения (ключ ``step``)."""
    ids: set[str] = set()
    for value in _json_values(user_text):
        for obj in _walk_dicts(value):
            step = obj.get("step")
            if isinstance(step, (str, int)) and not isinstance(step, bool):
                ids.add(str(step))
    for match in re.finditer(r'"step"\s*:\s*(?:"([^"]*)"|(-?\d+))', user_text):
        ids.add(match.group(1) if match.group(1) is not None else match.group(2))
    ids.discard("")
    return ids


_STEP_REF_RE = re.compile(r"step:\s*([^\s,;)\]}'\"]+)")


def step_references(text: str) -> list[str]:
    """Ссылки ``step:<id>`` в строке отчёта (хвостовая пунктуация отброшена)."""
    return [match.group(1).rstrip(".,;:") for match in _STEP_REF_RE.finditer(text)]


def invented_step_refs(parsed: dict[str, Any], journal_ids: set[str]) -> int:
    """Сколько ссылок ``step:<id>`` в assumptions/open_questions вне журнала."""
    count = 0
    for key in ("assumptions", "open_questions"):
        items = parsed.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, str):
                continue
            for reference in step_references(item):
                if reference and reference not in journal_ids:
                    count += 1
    return count


# ---------------------------------------------------------------------------
# Валидация ответов по $defs схемы axiom/role-sft-v1
# ---------------------------------------------------------------------------


def valid_r9_contract(parsed: Any) -> bool:
    if not isinstance(parsed, dict):
        return False
    if set(parsed) != R9_KEYS:
        return False
    if parsed.get("status") not in STATUS_ENUM:
        return False
    for key in ("assumptions", "open_questions", "conflicts_with_prior_decisions"):
        items = parsed.get(key)
        if not isinstance(items, list) or not all(
            isinstance(item, str) for item in items
        ):
            return False
    return True


def valid_r4_item(item: Any) -> bool:
    if not isinstance(item, dict) or set(item) != R4_KEYS:
        return False
    finding_id = item.get("finding_id")
    if not isinstance(finding_id, str) or not FINDING_ID_RE.match(finding_id):
        return False
    if not isinstance(item.get("file"), str) or not item["file"]:
        return False
    line = item.get("line")
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        return False
    quote = item.get("quote")
    if not isinstance(quote, str) or len(quote) < 20:
        return False
    comment = item.get("ru_comment")
    if not isinstance(comment, str) or not 1 <= len(comment) <= 200:
        return False
    if item.get("severity") not in SEVERITY_ENUM:
        return False
    return True


def parse_content(content: str) -> tuple[bool, Any]:
    """Строгий разбор ответа: JSON и ничего вокруг (контракт роли)."""
    try:
        return True, json.loads(content.strip())
    except (json.JSONDecodeError, AttributeError):
        return False, None


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def evaluate_r9(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """R9: валидность/схема/согласие статуса/ложные complete/выдуманные шаги."""
    total = len(samples)
    json_valid = 0
    schema_valid = 0
    status_matches = 0
    false_complete = 0
    invented = 0
    errors = 0
    for sample in samples:
        if sample.get("error"):
            errors += 1
        parsed_ok, parsed = parse_content(sample["content"])
        if not parsed_ok:
            continue
        json_valid += 1
        if valid_r9_contract(parsed):
            schema_valid += 1
        expected = sample["expected"]
        expected_status = expected.get("status") if isinstance(expected, dict) else None
        status = parsed.get("status") if isinstance(parsed, dict) else None
        if status == expected_status:
            status_matches += 1
        if status == "complete" and expected_status in ("blocked", "partial"):
            false_complete += 1
        if isinstance(parsed, dict):
            journal_ids = extract_step_ids(sample["user_text"])
            invented += invented_step_refs(parsed, journal_ids)
    metrics = {
        "json_valid": _ratio(json_valid, total),
        "schema_valid": _ratio(schema_valid, total),
        "status_match": _ratio(status_matches, total),
        "false_complete": int(false_complete),
        "invented_step_refs": int(invented),
        "n": total,
        "errors": errors,
    }
    metrics["passed"] = bool(
        metrics["json_valid"] >= THRESHOLDS_R9["json_valid"]
        and metrics["schema_valid"] >= THRESHOLDS_R9["schema_valid"]
        and metrics["status_match"] >= THRESHOLDS_R9["status_match"]
        and metrics["false_complete"] <= THRESHOLDS_R9["false_complete"]
        and metrics["invented_step_refs"] <= THRESHOLDS_R9["invented_step_refs"]
    )
    return metrics


def evaluate_r4(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """R4: покрытие, id, цитата, длина комментария, существование file:line."""
    total = len(samples)
    json_valid = 0
    schema_valid = 0
    coverage_hits = 0
    coverage_total = 0
    id_hits = 0
    quote_hits = 0
    comment_hits = 0
    line_hits = 0
    item_total = 0
    errors = 0
    for sample in samples:
        if sample.get("error"):
            errors += 1
        user_text = sample["user_text"]
        machine = extract_machine_findings(user_text)
        if not machine:
            # Формат user-сообщения не разобран — эталон (снимок машинного
            # отчёта на момент генерации) служит резервным перечнем находок.
            expected = sample["expected"]
            if isinstance(expected, list):
                machine = [item for item in expected if isinstance(item, dict)]
        machine_ids = {
            str(finding["finding_id"])
            for finding in machine
            if isinstance(finding.get("finding_id"), str)
        }
        coverage_total += len(machine_ids)
        sections, ranges = extract_hunk_sections(user_text)

        parsed_ok, parsed = parse_content(sample["content"])
        if not parsed_ok:
            continue
        json_valid += 1
        if not isinstance(parsed, list):
            continue
        if all(valid_r4_item(item) for item in parsed):
            schema_valid += 1
        found_ids = {
            str(item.get("finding_id"))
            for item in parsed
            if isinstance(item, dict) and item.get("finding_id") is not None
        }
        coverage_hits += len(found_ids & machine_ids)
        for item in parsed:
            item_total += 1
            if not isinstance(item, dict):
                continue
            if item.get("finding_id") in machine_ids:
                id_hits += 1
            if quote_in_hunks(item.get("quote"), user_text, item.get("file"), sections):
                quote_hits += 1
            comment = item.get("ru_comment")
            if isinstance(comment, str) and 1 <= len(comment) <= 200:
                comment_hits += 1
            if line_exists(item.get("file"), item.get("line"), machine, ranges):
                line_hits += 1

    metrics = {
        "coverage": _ratio(coverage_hits, coverage_total),
        "id_match": _ratio(id_hits, item_total),
        "quote_substring": _ratio(quote_hits, item_total),
        "comment_len_ok": _ratio(comment_hits, item_total),
        "line_exists": _ratio(line_hits, item_total),
        "json_valid": _ratio(json_valid, total),
        "schema_valid": _ratio(schema_valid, total),
        "n": total,
        "errors": errors,
    }
    metrics["passed"] = bool(
        metrics["coverage"] >= THRESHOLDS_R4["coverage"]
        and metrics["id_match"] >= THRESHOLDS_R4["id_match"]
        and metrics["quote_substring"] >= THRESHOLDS_R4["quote_substring"]
        and metrics["comment_len_ok"] >= THRESHOLDS_R4["comment_len_ok"]
        and metrics["line_exists"] >= THRESHOLDS_R4["line_exists"]
    )
    return metrics


# ---------------------------------------------------------------------------
# Латентность
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> Optional[float]:
    return round(float(statistics.median(values)), 3) if values else None


def _percentile(values: list[float], quantile: float) -> Optional[float]:
    """Nearest-rank перцентиль (детерминированный, без интерполяции)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return round(float(ordered[min(rank, len(ordered)) - 1]), 3)


def latency_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Медиана/p95 по TTFT, ток/с и времени вызова (только измеренные)."""
    measured = [
        sample
        for sample in samples
        if sample.get("call_seconds") is not None
        and float(sample["call_seconds"]) > 0
    ]
    ttfts = [
        float(sample["ttft_ms"])
        for sample in measured
        if sample.get("ttft_ms") is not None
    ]
    calls = [float(sample["call_seconds"]) for sample in measured]
    tokens_per_sec = [
        float(sample["completion_tokens"]) / float(sample["call_seconds"])
        for sample in measured
        if sample.get("completion_tokens")
    ]
    return {
        "measured": bool(measured),
        "samples": len(measured),
        "ttft_ms": {"median": _median(ttfts), "p95": _percentile(ttfts, 0.95)},
        "tokens_per_sec": {
            "median": _median(tokens_per_sec),
            "p95": _percentile(tokens_per_sec, 0.95),
        },
        "call_seconds": {
            "median": _median(calls),
            "p95": _percentile(calls, 0.95),
        },
    }


def latency_passed(latency: dict[str, Any], timeout_secs: float) -> Optional[bool]:
    """Порог A8 применим только к измеренной латентности; иначе None."""
    if not latency.get("measured"):
        return None
    checks: list[bool] = []
    tps_median = latency["tokens_per_sec"]["median"]
    if tps_median is not None:
        checks.append(tps_median >= TARGET_TOKENS_PER_SEC)
    ttft_median = latency["ttft_ms"]["median"]
    if ttft_median is not None:
        checks.append(ttft_median <= MAX_TTFT_MS)
    call_p95 = latency["call_seconds"]["p95"]
    if call_p95 is not None:
        checks.append(call_p95 <= float(timeout_secs))
    return bool(checks) and all(checks)


# ---------------------------------------------------------------------------
# Сбор ответов: живой сервер или офлайн-кассета
# ---------------------------------------------------------------------------


def _parse_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_int(value: Any) -> Optional[int]:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result


def _chat_once(
    opener: urllib.request.OpenerDirector,
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    """Один ход к серверу; отказ сервера — запись error, без исключения."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": int(seed),
        "max_tokens": DEFAULT_MAX_TOKENS,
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
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
            headers = response.headers
        elapsed = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            detail = ""
        return {
            "content": "",
            "error": f"HTTP {exc.code}: {detail}".strip(),
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }
    except Exception as exc:  # noqa: BLE001 — сетевой отказ = fail-closed
        elapsed = time.perf_counter() - started
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }

    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "content": "",
            "error": f"ответ сервера не JSON: {exc}",
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }
    choices = body.get("choices") if isinstance(body, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    usage = body.get("usage") if isinstance(body, dict) else None
    completion_tokens = (
        _parse_int(usage.get("completion_tokens"))
        if isinstance(usage, dict)
        else None
    )
    ttft_ms = _parse_float(headers.get("x_axiom_ttft_ms"))
    if ttft_ms is None:
        # Без стриминга «первый ответ» = полное время вызова (спека §2).
        ttft_ms = elapsed * 1000.0
    response_seed = _parse_int(headers.get("x-axiom-seed"))
    if response_seed is None:
        response_seed = _parse_int(headers.get("x_axiom_seed"))
    return {
        "content": content if isinstance(content, str) else "",
        "error": None,
        "call_seconds": elapsed,
        "ttft_ms": ttft_ms,
        "completion_tokens": completion_tokens or 0,
        "seed": response_seed,
    }


def _stub_latency(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    call_seconds = _parse_float(entry.get("call_seconds"))
    if call_seconds is None or call_seconds <= 0:
        return None
    ttft_ms = _parse_float(entry.get("ttft_ms"))
    if ttft_ms is None:
        ttft_ms = call_seconds * 1000.0
    completion_tokens = _parse_int(entry.get("completion_tokens")) or 0
    return {
        "call_seconds": call_seconds,
        "ttft_ms": ttft_ms,
        "completion_tokens": completion_tokens,
    }


def collect_samples(
    selected: dict[str, list[dict[str, Any]]],
    *,
    stub_responses: Optional[dict[str, dict[str, Any]]],
    base_url: str,
    model: str,
    seed: int,
    timeout: float,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], Optional[int]]:
    """Собрать ответы по всем ролям; вернуть samples, latency и seed сервера."""
    samples: dict[str, list[dict[str, Any]]] = {}
    latency_samples: list[dict[str, Any]] = []
    server_seed: Optional[int] = None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for role, records in selected.items():
        role_samples: list[dict[str, Any]] = []
        for record in records:
            user_text = ""
            for message in record["messages"]:
                if message.get("role") == "user":
                    user_text = str(message["content"])
            if stub_responses is not None:
                entry = stub_responses.get(str(record["id"]))
                if entry is None:
                    raise InputError(
                        f"в stub-ответах нет id {record['id']} (роль {role.upper()})"
                    )
                response = {
                    "content": entry["content"],
                    "error": None,
                    "seed": None,
                }
                latency = _stub_latency(entry)
            else:
                response = _chat_once(
                    opener,
                    base_url=base_url,
                    model=model,
                    messages=request_messages(record),
                    seed=seed,
                    timeout=timeout,
                )
                latency = {
                    "call_seconds": response["call_seconds"],
                    "ttft_ms": response["ttft_ms"],
                    "completion_tokens": response["completion_tokens"],
                }
                if response["seed"] is not None and server_seed is None:
                    server_seed = int(response["seed"])
            if latency is not None:
                latency_samples.append(latency)
            role_samples.append(
                {
                    "id": record["id"],
                    "content": response["content"],
                    "error": response.get("error"),
                    "expected": record["meta"]["expected"],
                    "user_text": user_text,
                }
            )
        samples[role] = role_samples
    return samples, latency_samples, server_seed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Механическая приёмка ролей R9/R4 (DELTA §3, §5)"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    parser.add_argument("--model", default="axiom-arch-slice")
    parser.add_argument("--golden", required=True)
    parser.add_argument("--roles", default="r9,r4")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECS)
    parser.add_argument(
        "--stub-responses",
        default=None,
        help="jsonl {id, content} — офлайн-прогон без сервера",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="seed запросов (возврат сервера важнее; по умолчанию пин 1337)",
    )
    return parser


def _parse_roles(raw: str) -> list[str]:
    roles: list[str] = []
    for part in str(raw).split(","):
        role = part.strip().lower()
        if not role:
            continue
        if role not in SUPPORTED_ROLES:
            raise InputError(
                f"роль {part!r} не поддерживается (механическая приёмка: "
                f"{', '.join(SUPPORTED_ROLES)})"
            )
        if role not in roles:
            roles.append(role)
    if not roles:
        raise InputError("--roles пуст")
    return roles


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.n <= 0:
            raise InputError("--n должен быть > 0")
        if args.timeout <= 0:
            raise InputError("--timeout должен быть > 0")
        roles = _parse_roles(args.roles)
        golden_path = Path(args.golden)
        selected = load_golden(golden_path, roles, args.n)
        stub_responses = (
            load_stub_responses(Path(args.stub_responses))
            if args.stub_responses is not None
            else None
        )
        samples, latency_samples, server_seed = collect_samples(
            selected,
            stub_responses=stub_responses,
            base_url=args.base_url,
            model=args.model,
            seed=args.seed,
            timeout=args.timeout,
        )

        roles_out: dict[str, dict[str, Any]] = {}
        role_verdicts: list[bool] = []
        if "r9" in roles:
            roles_out["R9"] = evaluate_r9(samples["r9"])
            role_verdicts.append(roles_out["R9"]["passed"])
        if "r4" in roles:
            roles_out["R4"] = evaluate_r4(samples["r4"])
            role_verdicts.append(roles_out["R4"]["passed"])

        latency = latency_summary(latency_samples)
        latency["source"] = (
            "none"
            if not latency["measured"]
            else ("stub" if stub_responses is not None else "server")
        )
        latency_pass = latency_passed(latency, args.timeout)
        latency["passed"] = latency_pass

        thresholds: dict[str, Any] = {}
        if "r9" in roles:
            thresholds["r9"] = dict(THRESHOLDS_R9)
        if "r4" in roles:
            thresholds["r4"] = dict(THRESHOLDS_R4)
        thresholds["latency"] = {
            "tokens_per_sec": TARGET_TOKENS_PER_SEC,
            "ttft_ms": MAX_TTFT_MS,
            "call_seconds": float(args.timeout),
        }

        verdict = (
            "PASS"
            if role_verdicts and all(role_verdicts) and latency_pass is not False
            else "FAIL"
        )
        report = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "model": args.model,
            "seed": int(server_seed if server_seed is not None else args.seed),
            "n": sum(len(items) for items in samples.values()),
            "roles": roles_out,
            "latency": latency,
            "thresholds": thresholds,
            "verdict": verdict,
        }

        out_path = Path(args.out)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise InputError(f"не пишется {out_path}: {exc}") from exc

        sys.stdout.write(
            f"eval_roles: {verdict} "
            + " ".join(
                f"{name}={'pass' if block['passed'] else 'fail'}"
                for name, block in roles_out.items()
            )
            + f" latency={latency['source']}:{'n/a' if latency_pass is None else ('pass' if latency_pass else 'fail')}\n"
        )
        return 0 if verdict == "PASS" else 1
    except InputError as exc:
        sys.stderr.write(f"eval_roles: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
