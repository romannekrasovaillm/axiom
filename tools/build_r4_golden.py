#!/usr/bin/env python3
"""Сборщик golden-набора R4 из реальных артефактов репозитория (W2-4, 29.11.2026).

Роль R4 (``docs/specs/ROLES-IN-ARCHSPINE.ru.md`` §3) — ревьюер поверх машинных
находок: для каждой находки вернуть ``{finding_id, file, line, quote,
ru_comment, severity}``.  Golden v1 собирался из ``git log -p`` и дал 11
записей при потолке реальной истории 265/17 (``dataset-fixes-2026-11-27``).
Задача W2-4 — расширить golden до ≥150 **без синтетики**, используя реальные
артефакты репозитория как источник находок:

* ``evidence/facts/*.json`` и ``evidence/facts/*.jsonl`` — факты датчиков;
* ``evidence/runs/**/*.json`` — журналы и отчёты прогонов;
* ``docs/reviews/*.md`` — отчёты роя;
* ``model/*.md`` — инварианты AD-*.

Запись строится механически, без LLM и ручного сочинения:

* ``source_id`` — реальный идентификатор сущности/поля (``S-016.overlap_count``,
  ``<schema>.<path>``, идентификатор из строки отчёта);
* ``quote`` — дословная подстрока реальной строки файла;
* ``line`` — номер этой строки (1-based);
* ``ru_comment`` — шаблонное резюме из полей самого артефакта (числа,
  статусы, идентификаторы), всегда содержит ``file:line``;
* ``finding_id`` — детерминированная эмиссия ``F-<sha256(rule|file|line|quote)[:12]>``
  (та же конвенция, что в ``tools/build_role_sft.py``).

Каждый кандидат проходит self-check валидаторами ``tools/eval_roles.py``
(``evaluate_r4``: coverage, id_match, quote_substring, comment_len_ok,
line_exists).  Провал — запись не включается и считается в карточке.

Детерминизм: кандидаты сортируются по (качество, sha256(seed|...)); два прогона
с одним seed дают побайтно одинаковый jsonl и карточку (кроме ``created_at``).
``--verify`` пересчитывает sha256 и падает на порче одного байта с именем файла.

AD-12: пересечение с train по ``id`` проверяется командой
``--check-train-ids <train.jsonl>``; в песочнице R4 train не смонтирован,
поэтому сборщик пишет ``r4-golden-v2-ids.txt`` и команду для стенда.

CLI::

    python3 tools/build_r4_golden.py --repo . --seed 1337 --target 200
    python3 tools/build_r4_golden.py --verify
    python3 tools/build_r4_golden.py --check-train-ids \
        ~/gb10-shared/datasets/roles/roles-v1-s1337/r4/train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_sft as role_sft  # noqa: E402
import eval_roles  # noqa: E402

BUILDER_VERSION = "axiom-role-r4-golden/1"
CARD_SCHEMA = "axiom-role-r4-golden-card/1"
DATASET_NAME = "roles-v1-s1337/r4/golden-v2"
DEFAULT_SEED = 1337
DEFAULT_TARGET = 200
MIN_ACCEPTANCE_N = 150

GOLDEN_PATH = "data/datasets/roles-v1-s1337/r4/golden-v2.jsonl"
CARD_PATH = "data/datasets/roles-v1-s1337/r4/card.json"
IDS_PATH = "data/datasets/roles-v1-s1337/r4/r4-golden-v2-ids.txt"

#: Доли типов источников в целевом объёме (сумма = 1.0).
TYPE_WEIGHTS: dict[str, float] = {
    "facts_json": 0.30,
    "runs_json": 0.30,
    "reviews_md": 0.20,
    "model_md": 0.10,
    "facts_jsonl": 0.10,
}
TYPE_ORDER = ("facts_json", "runs_json", "reviews_md", "model_md", "facts_jsonl")

#: Потолок записей с одного файла — чтобы один журнал не вытеснил остальные.
PER_FILE_CAPS: dict[str, int] = {
    "facts_json": 5,
    "runs_json": 4,
    "reviews_md": 4,
    "model_md": 3,
    "facts_jsonl": 2,
}

HUNK_CHAR_LIMIT = role_sft.R4_HUNK_CHAR_LIMIT  # 4000
QUOTE_CHAR_LIMIT = 600
CONTEXT_LINES = 2

FINDING_ID_RE = re.compile(r"^F-[0-9a-f]{12}$")
RECORD_ID_RE = re.compile(r"^r4-[0-9a-f]{12}$")
ABSOLUTE_HOME_RE = re.compile(r"/home/(?:roman|nekrasov)[a-z0-9_-]*/")
PLACEHOLDER_RE = re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b")
SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{20,}"
)
STATUS_VALUES = {
    "PASS",
    "FAIL",
    "OK",
    "ok",
    "fail",
    "pass",
    "partial",
    "blocked",
    "complete",
    "unverified",
    "warn",
    "error",
    "PENDING",
    "PROPOSED",
    "ADOPTED",
    "NOT_MEASURED",
}
FAIL_STATUSES = {"FAIL", "fail", "blocked", "error", "refused"}
WARN_STATUSES = {"partial", "PENDING", "unverified", "warn", "PROPOSED"}
PROSE_KEYS = {
    "note",
    "notes",
    "reason",
    "method",
    "command",
    "definitions",
    "source_note",
    "invocation",
    "conditions",
    "transform",
    "trigger",
    "subject",
    "code",
}
MARKDOWN_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:S-\d{3}|F-[A-Z0-9][A-Z0-9-]{2,}|C-\d{3}|ADR-\d{3}|"
    r"AD-\d{1,2}(?![0-9])|offer-\d+|W2-\d+|R[249](?![0-9])|D-\d+|"
    r"N[FR]-\d{3}|T-\d{1,2}(?![0-9])|step-\d{6,})(?![A-Za-z0-9])"
)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9-])\d+(?:[.,]\d+)?(?:e[-+]?\d+)?%?(?![A-Za-z0-9-])")
VERDICT_RE = re.compile(
    r"\b(PASS|FAIL|OK|partial|blocked|complete|unverified|warn|error|"
    r"PENDING|PROPOSED|ADOPTED|NOT_MEASURED)\b"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _short(text: str) -> str:
    return _sha256_text(text)[:12]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_markdown(text: str) -> str:
    text = text.replace("`", "").replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def _fmt_value(value: Any, *, limit: int = 80) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    text = str(value).replace("\n", " ").strip()
    if len(text) > limit:
        return text[: max(limit - 1, 1)] + "…"
    return text


def _status_severity(status: Any) -> str:
    text = str(status)
    if text in FAIL_STATUSES:
        return "error"
    if text in WARN_STATUSES:
        return "warn"
    return "info"


def _path_is_excluded(rel: str) -> bool:
    if rel.startswith("data/datasets/roles-v1-s1337/r4/"):
        return True
    name = Path(rel).name
    return name.startswith("W2-R4-GOLDEN")


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _line_quote(line: str, anchor: Optional[str] = None) -> Optional[str]:
    """Дословная подстрока строки: вся строка или окно вокруг anchor."""
    text = line.rstrip("\r")
    if len(text) < 20:
        return None
    if len(text) <= QUOTE_CHAR_LIMIT:
        return text
    start = 0
    if anchor:
        found = text.find(anchor)
        if found >= 0:
            start = max(found - 40, 0)
    quote = text[start : start + QUOTE_CHAR_LIMIT]
    if len(quote) < 20:
        return None
    return quote


def _render_hunk(rel: str, lines: Sequence[str], target: int) -> Optional[str]:
    """Unified-diff-подобный hunk из реальных строк файла (контекст, не diff)."""
    if not 1 <= target <= len(lines):
        return None
    header = f"diff --git a/{rel} b/{rel}\n--- a/{rel}\n+++ b/{rel}\n"
    for half in range(CONTEXT_LINES, -1, -1):
        start = max(1, target - half)
        end = min(len(lines), target + half)
        block = lines[start - 1 : end]
        count = len(block)
        hunks = [f"@@ -{start},{count} +{start},{count} @@"]
        hunks.extend(" " + line for line in block)
        text = header + "\n".join(hunks)
        if len(text) <= HUNK_CHAR_LIMIT:
            return text
    return None


def _comment(rel: str, line: int, body: str) -> str:
    prefix = f"{rel}:{line} — "
    body = body.strip()
    room = 200 - len(prefix)
    if room < 1:
        prefix = f"{rel}:{line} — "
        room = 200 - len(prefix)
    if len(body) > room:
        body = body[: max(room - 1, 0)] + "…"
    return (prefix + body)[:200]


@dataclass
class Candidate:
    source_type: str
    path: str
    line: int
    quote: str
    source_id: str
    rule: str
    severity: str
    comment: str
    score: int
    lines: list[str] = field(repr=False)

    @property
    def key(self) -> tuple[str, str]:
        return (self.source_id, self.quote)


@dataclass
class BuildResult:
    records: list[dict[str, Any]]
    card: dict[str, Any]
    exclusions: Counter
    candidates: Counter


# ---------------------------------------------------------------------------
# Адаптеры источников
# ---------------------------------------------------------------------------


def _iter_facts_jsonl(root: Path, exclusions: Counter) -> Iterator[Candidate]:
    for path in sorted((root / "evidence" / "facts").glob("*.jsonl")):
        rel = path.relative_to(root).as_posix()
        if _path_is_excluded(rel):
            continue
        lines = _read_lines(path)
        for index, line in enumerate(lines, 1):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                exclusions["jsonl_parse_error"] += 1
                continue
            if not isinstance(data, dict):
                continue
            fact = data.get("fact")
            value = data.get("value")
            if not isinstance(fact, str) or value is None:
                continue
            if SECRET_RE.search(line):
                exclusions["secret_like"] += 1
                continue
            if ABSOLUTE_HOME_RE.search(line):
                exclusions["absolute_home_path"] += 1
                continue
            sensor = str(data.get("sensor") or Path(rel).stem)
            status = data.get("status")
            unit = str(data.get("unit") or "").strip()
            ts = str(data.get("ts") or "").strip()
            claim = None
            verdict = None
            if isinstance(value, dict):
                claim = value.get("claim") or value.get("gate") or value.get("guard")
                verdict = value.get("verdict") or value.get("status")
                if verdict is not None:
                    summary = f"{claim}={verdict}" if claim else str(verdict)
                else:
                    summary = _fmt_value(
                        json.dumps(value, ensure_ascii=False, sort_keys=True), limit=60
                    )
                score = 4 if verdict is not None else 2
                source_id = f"{sensor}.{fact}" + (f".{claim}" if claim else "")
            else:
                summary = _fmt_value(value) + (f" {unit}" if unit else "")
                score = 5 if isinstance(value, (int, float)) and not isinstance(value, bool) else 2
                source_id = f"{sensor}.{fact}"
            if isinstance(value, bool):
                score = max(score, 3)
            if status == "unverified":
                score += 1
            effective_status = verdict if verdict is not None else status
            # Окно цитаты — вокруг значения: оно подтверждает резюме; имя
            # факта остаётся в комментарии.  Для короткой строки цитата — вся
            # строка (дословно).
            anchor = '"value":'
            if anchor not in line:
                anchor = '"value": '
            if len(line) > QUOTE_CHAR_LIMIT and anchor in line:
                quote = _line_quote(line, anchor)
            else:
                quote = _line_quote(line)
            if quote is None:
                exclusions["quote_too_short"] += 1
                continue
            body = f"{fact}={summary}"
            if status is not None:
                body += f"; status={status}"
            if ts:
                body += f"; ts={ts}"
            yield Candidate(
                source_type="facts_jsonl",
                path=rel,
                line=index,
                quote=quote,
                source_id=source_id,
                rule="fact_value",
                severity=_status_severity(effective_status),
                comment=_comment(rel, index, body),
                score=score,
                lines=lines,
            )


def _walk_json(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _walk_json(item, path + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_json(item, path + (index,))
    else:
        yield path, value


def _json_doc_id(data: Any, rel: str) -> str:
    if isinstance(data, dict):
        for key in ("schema", "snapshot_id", "run_ref", "id", "dataset"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return value
    return Path(rel).stem


def _json_path(path: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for item in path:
        if isinstance(item, int):
            parts.append(f"[{item}]")
        else:
            if parts:
                parts.append(".")
            parts.append(str(item))
    return "".join(parts)


def _find_json_line(lines: Sequence[str], key: str, value: Any) -> Optional[int]:
    key_token = json.dumps(key, ensure_ascii=False)
    value_token = json.dumps(value, ensure_ascii=False)
    hits = [
        index
        for index, line in enumerate(lines, 1)
        if key_token in line and value_token in line
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def _iter_pretty_json(root: Path, source_type: str, exclusions: Counter) -> Iterator[Candidate]:
    if source_type == "facts_json":
        paths = sorted((root / "evidence" / "facts").glob("*.json"))
    else:
        paths = sorted((root / "evidence" / "runs").rglob("*.json"))
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if _path_is_excluded(rel):
            continue
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, json.JSONDecodeError):
            exclusions[f"{source_type}_parse_error"] += 1
            continue
        lines = text.splitlines()
        leaves = list(_walk_json(data))
        key_counts = Counter(
            leaf_path[-1]
            for leaf_path, _ in leaves
            if leaf_path and isinstance(leaf_path[-1], str)
        )
        doc_id = _json_doc_id(data, rel)
        for leaf_path, value in leaves:
            if not leaf_path or not isinstance(leaf_path[-1], str):
                continue
            key = leaf_path[-1]
            if key_counts[key] != 1:
                exclusions[f"{source_type}_ambiguous_key"] += 1
                continue
            if isinstance(value, (dict, list)) or value is None:
                continue
            if key in PROSE_KEYS:
                exclusions[f"{source_type}_prose_key"] += 1
                continue
            if isinstance(value, str):
                if len(value) < 3:
                    continue
                if len(value) > 120:
                    exclusions[f"{source_type}_long_string"] += 1
                    continue
            line_no = _find_json_line(lines, key, value)
            if line_no is None:
                exclusions[f"{source_type}_ambiguous_line"] += 1
                continue
            raw_line = lines[line_no - 1]
            if SECRET_RE.search(raw_line):
                exclusions["secret_like"] += 1
                continue
            if ABSOLUTE_HOME_RE.search(raw_line):
                exclusions["absolute_home_path"] += 1
                continue
            quote = _line_quote(raw_line)
            if quote is None:
                exclusions[f"{source_type}_quote_too_short"] += 1
                continue
            path_text = _json_path(leaf_path)
            score = 0
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                score += 5
            if isinstance(value, bool):
                score += 2
            if str(value) in STATUS_VALUES or key.lower() in (
                "status",
                "verdict",
                "acceptance_status",
                "state",
            ):
                score += 4
            if isinstance(value, str) and len(value) <= 80:
                score += 1
            if len(leaf_path) <= 2:
                score += 1
            lowered = key.lower()
            if any(
                token in lowered
                for token in (
                    "count",
                    "rate",
                    "ratio",
                    "share",
                    "tokens",
                    "steps",
                    "loss",
                    "gpu",
                    "hours",
                    "sha256",
                    "json",
                    "match",
                    "n",
                )
            ):
                score += 1
            severity = _status_severity(value)
            if key.lower() in ("status", "verdict", "acceptance_status"):
                severity = _status_severity(value)
            body = f"{doc_id}: {path_text} = {_fmt_value(value)}"
            yield Candidate(
                source_type=source_type,
                path=rel,
                line=line_no,
                quote=quote,
                source_id=f"{doc_id}.{path_text}",
                rule="json_leaf" if source_type == "facts_json" else "run_leaf",
                severity=severity,
                comment=_comment(rel, line_no, body),
                score=score,
                lines=lines,
            )


def _markdown_cells(line: str) -> Optional[list[str]]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return None
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    if len(cells) < 2:
        return None
    if all(set(cell) <= set("-: ") for cell in cells):
        return None
    return cells


def _iter_markdown(root: Path, source_type: str, exclusions: Counter) -> Iterator[Candidate]:
    if source_type == "reviews_md":
        paths = sorted((root / "docs" / "reviews").glob("*.md"))
    else:
        paths = sorted((root / "model").glob("*.md"))
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if _path_is_excluded(rel):
            continue
        lines = _read_lines(path)
        in_fence = False
        for index, raw_line in enumerate(lines, 1):
            stripped = raw_line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                exclusions[f"{source_type}_code_fence"] += 1
                continue
            if not stripped:
                continue
            if PLACEHOLDER_RE.search(stripped):
                exclusions["placeholder_marker"] += 1
                continue
            if len(stripped) < 20:
                exclusions[f"{source_type}_short_line"] += 1
                continue
            ids = MARKDOWN_ID_RE.findall(stripped)
            if not ids:
                continue
            numbers = NUMBER_RE.findall(stripped)
            if not numbers and source_type != "model_md":
                # В model/*.md содержательная единица — идентификатор инварианта;
                # числа могут отсутствовать, резюме всё равно механическое.
                continue
            if SECRET_RE.search(stripped):
                exclusions["secret_like"] += 1
                continue
            if ABSOLUTE_HOME_RE.search(stripped):
                exclusions["absolute_home_path"] += 1
                continue
            cells = _markdown_cells(stripped)
            verdict_match = VERDICT_RE.search(stripped)
            verdict = verdict_match.group(1) if verdict_match else None
            if cells:
                cleaned = [_clean_markdown(cell) for cell in cells]
                first = cleaned[0] if cleaned else ""
                # Номер строки/прочерк — не ключ: ключом становится следующая
                # содержательная ячейка.
                if not first or first.isdigit() or set(first) <= set("—-"):
                    key_index = 1 if len(cleaned) > 1 else 0
                else:
                    key_index = 0
                key = cleaned[key_index] if cleaned else ""
                if not key:
                    continue
                values = [cell for cell in cleaned[key_index + 1 : key_index + 4] if cell]
                body = f"{key}: " + "; ".join(values)
                source_id = f"{rel}#{key}"
                rule = "doc_table"
                score = 3
            elif stripped.startswith(("- ", "* ")):
                content = stripped[2:].strip()
                if ":" in content:
                    label, rest = content.split(":", 1)
                elif "—" in content:
                    label, rest = content.split("—", 1)
                else:
                    label, rest = content, ""
                label = _clean_markdown(label)[:60]
                if not label:
                    continue
                ids_short = ", ".join(dict.fromkeys(ids[:3]))
                numbers_short = ", ".join(dict.fromkeys(numbers[:3]))
                body = f"{label}: {ids_short}" if ids_short else f"{label}:"
                if numbers_short:
                    body += f"; числа {numbers_short}"
                if verdict:
                    body += f"; статус {verdict}"
                non_role = [item for item in ids if item not in ("R2", "R4", "R9")]
                source_id = non_role[0] if non_role else f"{rel}#{label}"
                rule = "doc_bullet"
                score = 1
            else:
                continue
            if verdict:
                score += 2
            if len(set(ids)) >= 2:
                score += 2
            if len(numbers) >= 2:
                score += 1
            severity = _status_severity(verdict) if verdict else "info"
            quote = _line_quote(stripped)
            if quote is None:
                exclusions[f"{source_type}_quote_too_short"] += 1
                continue
            yield Candidate(
                source_type=source_type,
                path=rel,
                line=index,
                quote=quote,
                source_id=source_id,
                rule=rule,
                severity=severity,
                comment=_comment(rel, index, body),
                score=score,
                lines=lines,
            )


# ---------------------------------------------------------------------------
# Сборка записи и self-check
# ---------------------------------------------------------------------------


def _record_id(candidate: Candidate, seed: int) -> str:
    return "r4-" + _short(
        f"{seed}|r4-golden-v2|{candidate.rule}|{candidate.path}|"
        f"{candidate.line}|{candidate.quote}"
    )


def _finding_id(candidate: Candidate) -> str:
    return "F-" + _short(
        f"{candidate.rule}|{candidate.path}|{candidate.line}|{candidate.quote}"
    )


def make_record(candidate: Candidate, seed: int) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Собрать запись и проверить её валидаторами ``evaluate_r4``."""
    if candidate.quote not in candidate.lines[candidate.line - 1]:
        # quote не является подстрокой строки (защита от рассинхронизации).
        return None, "quote_not_substring"
    hunk = _render_hunk(candidate.path, candidate.lines, candidate.line)
    if hunk is None:
        return None, "hunk_over_budget"
    finding = {
        "finding_id": _finding_id(candidate),
        "rule": candidate.rule,
        "file": candidate.path,
        "line": candidate.line,
    }
    expected = [
        {
            "finding_id": finding["finding_id"],
            "file": candidate.path,
            "line": candidate.line,
            "quote": candidate.quote,
            "ru_comment": candidate.comment,
            "severity": candidate.severity,
        }
    ]
    if not FINDING_ID_RE.match(finding["finding_id"]):
        return None, "finding_id_shape"
    if not eval_roles.valid_r4_item(expected[0]):
        return None, "r4_item_invalid"
    user_text = (
        f"{role_sft.R4_INSTRUCTION}\nFINDINGS:\n"
        + json.dumps([finding], ensure_ascii=False, separators=(",", ":"))
        + "\nHUNKS:\n"
        + hunk
    )
    content = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    sample = {
        "id": _record_id(candidate, seed),
        "user_text": user_text,
        "expected": expected,
        "content": content,
    }
    metrics = eval_roles.evaluate_r4([sample])
    required = ("coverage", "id_match", "quote_substring", "comment_len_ok", "line_exists")
    if not metrics.get("passed") or any(metrics[name] < 1.0 for name in required):
        return None, "self_check_failed"
    record = {
        "id": sample["id"],
        "role": "R4",
        "messages": [
            {"role": "system", "content": role_sft.SYSTEM_R4},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": content, "assistant_mask": 1},
        ],
        "meta": {
            "source": f"{candidate.path}:{candidate.line}",
            "oracle": "finding_id_and_quote",
            "role_contract": role_sft.ROLE_CONTRACT,
            "split": "golden",
            "expected": expected,
            "source_id": candidate.source_id,
            "source_type": candidate.source_type,
            "rule": candidate.rule,
            "golden_version": "v2",
        },
    }
    errors = role_sft.validate_record(record)
    if errors:
        return None, "schema_invalid"
    return record, None


# ---------------------------------------------------------------------------
# Сборка набора
# ---------------------------------------------------------------------------


def quotas_for(target: int) -> dict[str, int]:
    quotas: dict[str, int] = {}
    remaining = target
    for index, source_type in enumerate(TYPE_ORDER):
        if index == len(TYPE_ORDER) - 1:
            quotas[source_type] = max(remaining, 0)
            break
        value = int(round(target * TYPE_WEIGHTS[source_type]))
        quotas[source_type] = value
        remaining -= value
    return quotas


def _rank_key(candidate: Candidate, seed: int) -> tuple[int, str, str, int]:
    tie = _sha256_text(
        f"{seed}|{candidate.source_type}|{candidate.path}|{candidate.line}|"
        f"{candidate.source_id}|{candidate.quote}"
    )
    return (-candidate.score, tie, candidate.path, candidate.line)


def collect_candidates(
    root: Path,
) -> tuple[dict[str, list[Candidate]], Counter, Counter]:
    exclusions: Counter = Counter()
    by_type: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in _iter_facts_jsonl(root, exclusions):
        by_type["facts_jsonl"].append(candidate)
    for candidate in _iter_pretty_json(root, "facts_json", exclusions):
        by_type["facts_json"].append(candidate)
    for candidate in _iter_pretty_json(root, "runs_json", exclusions):
        by_type["runs_json"].append(candidate)
    for candidate in _iter_markdown(root, "reviews_md", exclusions):
        by_type["reviews_md"].append(candidate)
    for candidate in _iter_markdown(root, "model_md", exclusions):
        by_type["model_md"].append(candidate)
    counts = Counter({source_type: len(items) for source_type, items in by_type.items()})
    return by_type, counts, exclusions


def build_dataset(root: Path, *, seed: int = DEFAULT_SEED, target: int = DEFAULT_TARGET) -> BuildResult:
    by_type, candidate_counts, collect_exclusions = collect_candidates(root)
    quotas = quotas_for(target)
    exclusions: Counter = Counter(collect_exclusions)
    accepted: list[Candidate] = []
    accepted_records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    source_hashes: dict[str, str] = {}

    for source_type in TYPE_ORDER:
        quota = quotas[source_type]
        cap = PER_FILE_CAPS[source_type]
        per_file: Counter = Counter()
        if quota <= 0:
            continue
        ordered = sorted(by_type.get(source_type, []), key=lambda item: _rank_key(item, seed))
        taken = 0
        for candidate in ordered:
            if taken >= quota:
                break
            if per_file[candidate.path] >= cap:
                exclusions[f"{source_type}_file_cap"] += 1
                continue
            if candidate.key in seen_keys:
                exclusions[f"{source_type}_duplicate_key"] += 1
                continue
            record, reason = make_record(candidate, seed)
            if record is None:
                exclusions[f"{source_type}_{reason or 'rejected'}"] += 1
                continue
            if record["id"] in seen_ids:
                exclusions[f"{source_type}_duplicate_id"] += 1
                continue
            seen_keys.add(candidate.key)
            seen_ids.add(record["id"])
            per_file[candidate.path] += 1
            if candidate.path not in source_hashes:
                source_hashes[candidate.path] = _sha256_bytes(
                    (root / candidate.path).read_bytes()
                )
            record["meta"]["source_sha256"] = source_hashes[candidate.path]
            accepted.append(candidate)
            accepted_records.append(record)
            taken += 1
        if taken < quota:
            exclusions[f"{source_type}_quota_short"] += quota - taken

    order = {source_type: index for index, source_type in enumerate(TYPE_ORDER)}
    paired = sorted(
        zip(accepted, accepted_records),
        key=lambda pair: (
            order[pair[0].source_type],
            pair[0].path,
            pair[0].line,
            pair[0].source_id,
        ),
    )
    records = [record for _, record in paired]
    selected = [candidate for candidate, _ in paired]

    # Агрегированный self-check на всём наборе — тот же evaluate_r4, что у приёмки.
    samples = [
        {
            "id": record["id"],
            "user_text": record["messages"][1]["content"],
            "expected": record["meta"]["expected"],
            "content": record["messages"][2]["content"],
        }
        for record in records
    ]
    aggregate = eval_roles.evaluate_r4(samples) if samples else {}
    source_type_counts = Counter(record["meta"]["source_type"] for record in records)
    sources = []
    for path in sorted(source_hashes):
        sources.append(
            {
                "path": path,
                "sha256": source_hashes[path],
                "type": next(
                    record["meta"]["source_type"]
                    for record in records
                    if record["meta"]["source"] == path
                    or record["meta"]["source"].startswith(path + ":")
                ),
                "records": sum(
                    1
                    for record in records
                    if record["meta"]["source"].startswith(path + ":")
                ),
            }
        )
    card = {
        "schema": CARD_SCHEMA,
        "dataset": DATASET_NAME,
        "created_at": _now_iso(),
        "seed": seed,
        "role": "R4",
        "role_contract": role_sft.ROLE_CONTRACT,
        "builder": {
            "name": "tools/build_r4_golden.py",
            "version": BUILDER_VERSION,
        },
        "policy": {
            "synthetic_in_golden": False,
            "llm_used": False,
            "manual_writing": False,
            "mechanical_rules": [
                "fact_value",
                "json_leaf",
                "run_leaf",
                "doc_table",
                "doc_bullet",
            ],
            "note": (
                "Запись строится из реального артефакта: source_id — реальный "
                "идентификатор сущности/поля, quote — дословная подстрока строки, "
                "line — её номер, ru_comment — шаблонное резюме из полей артефакта."
            ),
        },
        "n": len(records),
        "target_n": target,
        "min_acceptance_n": MIN_ACCEPTANCE_N,
        "source_types": {key: int(source_type_counts.get(key, 0)) for key in TYPE_ORDER},
        "candidates": {key: int(candidate_counts.get(key, 0)) for key in TYPE_ORDER},
        "sources": sources,
        "outputs": {},
        "self_check": {
            "validator": "tools/eval_roles.py::evaluate_r4",
            "required": [
                "coverage",
                "id_match",
                "quote_substring",
                "comment_len_ok",
                "line_exists",
            ],
            "records_checked": len(records),
            "records_passed": len(records) if aggregate.get("passed") else 0,
            "metrics": aggregate,
        },
        "dedup": {
            "key": "(source_id, quote)",
            "duplicates_dropped": int(
                sum(
                    value
                    for key, value in exclusions.items()
                    if key.endswith("_duplicate_key") or key.endswith("_duplicate_id")
                )
            ),
        },
        "ad12": {
            "status": "pending_stand",
            "train_available_in_sandbox": False,
            "train_path": "~/gb10-shared/datasets/roles/roles-v1-s1337/r4/train.jsonl",
            "train_sha256_pin": "83fade3ecaae330ec9dbdc2643eed066c9435123bce824ead771e933ee0cd8d7",
            "golden_v1_sha256_pin": "9c36bdd066c1fe2e5d89097f43e70abe3899f70f775b125f91b3e49255dda9cc",
            "ids_file": IDS_PATH,
            "command": (
                "sha256sum ~/gb10-shared/datasets/roles/roles-v1-s1337/r4/train.jsonl "
                "# ожидается 83fade3e…0cd8d7; python3 tools/build_r4_golden.py "
                "--check-train-ids ~/gb10-shared/datasets/roles/roles-v1-s1337/r4/train.jsonl "
                f"--golden {GOLDEN_PATH}"
            ),
            "note": (
                "R4 train в песочнице не смонтирован; пересечение по id не "
                "измерено и будет проверено архитектором на стенде. Синтетика "
                "в golden не добавлялась."
            ),
        },
        "exclusions": dict(sorted(exclusions.items())),
        "limitations": [
            "Golden v2 — механические резюме фактов, а не git-диффы: запись "
            "проверяет дисциплину id/quote/line/comment, но не качество "
            "свободного текста ревьюера.",
            "finding_id — детерминированная эмиссия из rule|file|line|quote; "
            "продукт пока не эмитит finding_id сам.",
            "Приёмка роли R4 на модели (eval_roles) не исполнялась: GPU запрещён "
            "волной (AD-7), это отдельный прогон на стенде.",
            "AD-12: пересечение с R4 train по id не измерено (train не смонтирован); "
            "id-проверка слаба по построению, 12-граммовое пересечение quote с train "
            "и риск model_md должен проверить стенд.",
        ],
    }
    return BuildResult(records=records, card=card, exclusions=exclusions, candidates=candidate_counts)


def _dump_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _dump_jsonl(records: Sequence[dict[str, Any]]) -> str:
    return (
        "\n".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records
        )
        + ("\n" if records else "")
    )


def write_outputs(
    root: Path,
    result: BuildResult,
    *,
    golden_path: Path,
    card_path: Path,
    ids_path: Path,
) -> dict[str, Any]:
    golden_bytes = _dump_jsonl(result.records).encode("utf-8")
    ids_bytes = ("\n".join(record["id"] for record in result.records) + "\n").encode("utf-8")
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_bytes(golden_bytes)
    ids_path.write_bytes(ids_bytes)
    card = result.card
    card["outputs"] = {
        "golden": {
            "path": golden_path.relative_to(root).as_posix(),
            "sha256": _sha256_bytes(golden_bytes),
            "bytes": len(golden_bytes),
            "records": len(result.records),
        },
        "ids": {
            "path": ids_path.relative_to(root).as_posix(),
            "sha256": _sha256_bytes(ids_bytes),
            "records": len(result.records),
        },
    }
    card_path.write_bytes(_dump_json(card).encode("utf-8"))
    return card


# ---------------------------------------------------------------------------
# Verify / AD-12
# ---------------------------------------------------------------------------


def _verify_record(record: Any, golden_name: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return [f"{golden_name}: запись не объект"]
    errors.extend(f"{golden_name}: {record.get('id')}: {error}" for error in role_sft.validate_record(record))
    if errors:
        return errors
    try:
        expected = record["meta"]["expected"]
        content = record["messages"][2]["content"]
        user_text = record["messages"][1]["content"]
    except (KeyError, IndexError, TypeError):
        return [f"{golden_name}: {record.get('id')}: нет messages/meta.expected"]
    if json.loads(content) != expected:
        errors.append(f"{golden_name}: {record['id']}: assistant != meta.expected")
    sample = {
        "id": record["id"],
        "user_text": user_text,
        "expected": expected,
        "content": content,
    }
    metrics = eval_roles.evaluate_r4([sample])
    required = ("coverage", "id_match", "quote_substring", "comment_len_ok", "line_exists")
    if not metrics.get("passed") or any(metrics[name] < 1.0 for name in required):
        errors.append(f"{golden_name}: {record['id']}: evaluate_r4 FAIL {metrics}")
    return errors


def verify(card_path: Path, golden_path: Path, ids_path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    if not card_path.is_file():
        return 2, [f"verify: FAIL {card_path}: карточка не найдена"]
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return 2, [f"verify: FAIL {card_path}: {error}"]
    if card.get("schema") != CARD_SCHEMA:
        errors.append(f"verify: FAIL {card_path}: schema={card.get('schema')!r}")
    for key, path in (("golden", golden_path), ("ids", ids_path)):
        expected = (card.get("outputs") or {}).get(key) or {}
        if not path.is_file():
            errors.append(f"verify: FAIL {path}: файл не найден")
            continue
        data = path.read_bytes()
        actual_sha = _sha256_bytes(data)
        if expected.get("sha256") != actual_sha:
            errors.append(
                f"verify: FAIL {path}: sha256 {actual_sha} != {expected.get('sha256')}"
            )
        if expected.get("bytes") is not None and expected.get("bytes") != len(data):
            errors.append(
                f"verify: FAIL {path}: bytes {len(data)} != {expected.get('bytes')}"
            )
    if errors:
        return 2, errors
    records = []
    try:
        for line in golden_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    except json.JSONDecodeError as error:
        return 2, [f"verify: FAIL {golden_path}: {error}"]
    if len(records) != card.get("n"):
        errors.append(f"verify: FAIL {golden_path}: records {len(records)} != n {card.get('n')}")
    for record in records:
        errors.extend(_verify_record(record, golden_path.name))
    ids = [line for line in ids_path.read_text(encoding="utf-8").splitlines() if line]
    record_ids = [record.get("id") for record in records]
    if ids != record_ids:
        errors.append(f"verify: FAIL {ids_path}: строки не совпадают с id записей")
    if errors:
        return 2, errors
    return 0, [
        f"verify: OK {golden_path} n={len(records)} sha256={card['outputs']['golden']['sha256']}"
    ]


def check_train_ids(
    golden_path: Path, train_path: Path, *, expect_train_sha256: Optional[str] = None
) -> tuple[int, dict[str, Any]]:
    golden: list[str] = []
    for line in golden_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            golden.append(json.loads(line)["id"])
    train: set[str] = set()
    malformed = 0
    with train_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                train.add(item["id"])
    train_sha = _sha256_bytes(train_path.read_bytes())
    intersection = sorted(set(golden) & train)
    report = {
        "train_path": str(train_path),
        "train_sha256": train_sha,
        "train_sha256_pin": expect_train_sha256,
        "train_ids": len(train),
        "golden_ids": len(golden),
        "intersection": len(intersection),
        "intersection_examples": intersection[:10],
        "malformed_lines": malformed,
        "status": "ok" if not intersection else "leak",
    }
    if expect_train_sha256 and train_sha != expect_train_sha256:
        report["status"] = "pin_mismatch"
        return 2, report
    return (0 if not intersection else 2), report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _summary(result: BuildResult) -> dict[str, Any]:
    return {
        "status": "complete" if result.card["n"] >= MIN_ACCEPTANCE_N else "partial",
        "n": result.card["n"],
        "target_n": result.card["target_n"],
        "source_types": result.card["source_types"],
        "self_check": result.card["self_check"]["metrics"],
        "sources": len(result.card["sources"]),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="корень репозитория")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--golden", default=GOLDEN_PATH)
    parser.add_argument("--card", default=CARD_PATH)
    parser.add_argument("--ids", default=IDS_PATH)
    parser.add_argument("--verify", action="store_true", help="проверить карточку и файлы")
    parser.add_argument("--check-train-ids", metavar="TRAIN.jsonl")
    parser.add_argument("--expect-train-sha256")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.repo).resolve()
    golden_path = Path(args.golden)
    card_path = Path(args.card)
    ids_path = Path(args.ids)
    if not golden_path.is_absolute():
        golden_path = root / golden_path
    if not card_path.is_absolute():
        card_path = root / card_path
    if not ids_path.is_absolute():
        ids_path = root / ids_path

    if args.verify:
        code, messages = verify(card_path, golden_path, ids_path)
        for message in messages:
            print(message, file=sys.stderr if code else sys.stdout)
        if args.json:
            print(json.dumps({"status": "ok" if code == 0 else "fail", "messages": messages}, ensure_ascii=False))
        return code

    if args.check_train_ids:
        train_path = Path(args.check_train_ids).expanduser()
        code, report = check_train_ids(
            golden_path, train_path, expect_train_sha256=args.expect_train_sha256
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return code

    result = build_dataset(root, seed=args.seed, target=args.target)
    card = write_outputs(
        root, result, golden_path=golden_path, card_path=card_path, ids_path=ids_path
    )
    summary = _summary(result)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"golden-v2: n={card['n']} (target {card['target_n']}) "
            f"types={card['source_types']} sources={len(card['sources'])} "
            f"self_check_passed={card['self_check']['metrics'].get('passed')}"
        )
        print(f"golden: {golden_path}")
        print(f"card:   {card_path}")
        print(f"ids:    {ids_path}")
    return 0 if card["n"] >= MIN_ACCEPTANCE_N else 2


if __name__ == "__main__":
    raise SystemExit(main())
