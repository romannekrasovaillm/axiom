#!/usr/bin/env python3
"""A4 — независимый состязательный аудит ролевого SFT-датасета (train/golden).

Задача роли A4 — не пересказывать карточку, а **пересчитать сырые файлы** и
напечатать числа, которые можно проверить повторно. Прибор проверяет пять
предметов (mission ``offer-51``, 2026-11-28):

1. **Утечка golden → train.** Пересечение на уровне записей (id, точное и
   нормализованное содержимое assistant/user/полной записи) и на уровне
   n-грамм по словам. Печатается **число** общих грамм и число golden-записей
   с пересечением, а не вердикт «ок». Окно по умолчанию — 12 (канон AD-12,
   ``tools/check_eval_leak.py``) и 13 (окно миссии); оба считаются отдельно.
   Для ролевого контракта (H1 §2) единица вердикта — **assistant-содержимое**:
   system-промпт одинаков во всех записях, а user-журнал — вход, поэтому
   структурное совпадение шаблонов входа не является утечкой эталона; полный
   текст печатается справочно с разбивкой по ролям сообщений.
2. **Приватность сырья.** Абсолютные домашние пути, ``~``-пути, секреты
   (AWS/GitHub/Slack/private key/``sk-``/assignment-паттерн C-011), ключи и
   endpoint'ы внешних LLM, email/телефон/Telegram/СНИЛС. Скан идёт по
   содержимому записей и ``meta``, не по карточке.
3. **Провенанс.** Каждая запись ссылается на существующий ``meta.source``;
   все ``step:``-ссылки эталона входят в журнал, показанный модели, и в
   исходный журнал источника; оракул пересчитывается из показанного журнала.
   Полный скан ссылок + детерминированная выборка ``--sample`` записей.
4. **Приоры.** Доли ``complete/partial/blocked`` в train и golden пересчитаны
   независимо; расхождения train↔golden и против опорных значений (ADR-082)
   печатаются в п.п.; порог ``--prior-delta-pp`` (по умолчанию 5) даёт finding.
5. **Детерминизм.** ``--second-train/--second-golden/--second-card`` сверяют
   повторную сборку: данные — побайтно, карточку — без ``created_at``.
   ``--snapshot DIR`` пересчитывает хеши снапшота слоя раскладки;
   ``--negative-test`` портит **один байт** копии и требует, чтобы
   ``collect_role_datasets --verify`` упал (стража не декоративна).

Коды возврата: ``0`` — жёстких нарушений нет (findings по приорам возможны и
печатаются), ``1`` — утечка/приватность/провенанс/снапшот провалены,
``2`` — проверить нельзя (нет файла, битый JSON, нет журналов источника).

Запуск::

    python3 tools/check_dataset_adversarial.py \
        --train roles/r9/train.jsonl --golden roles/r9/golden.jsonl \
        --repo . --ngram 12 --ngram 13 --sample 200 \
        --card roles/r9/card.json --json /tmp/adversarial.json

    python3 tools/check_dataset_adversarial.py --selftest

Прибор ничего не чинит и не переписывает: только читает, считает и печатает.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_sft as roles  # noqa: E402

try:  # механический разбор ссылок — тот же, что у приёмки ролей
    import eval_roles as role_eval  # noqa: E402

    step_references = role_eval.step_references
except Exception:  # noqa: BLE001 — прибор обязан работать и без eval_roles
    _STEP_REF_RE = re.compile(r"step:\s*([^\s,;)\]}'\"]+)")

    def step_references(text: str) -> list[str]:  # type: ignore[misc]
        return [match.group(1).rstrip(".,;:") for match in _STEP_REF_RE.finditer(text)]


SCHEMA = "axiom-dataset-adversarial/1"
DEFAULT_NGRAMS = (12, 13)
DEFAULT_SAMPLE = 200
DEFAULT_PRIOR_DELTA_PP = 5.0
ROLE_ORACLE = {
    "R9": "status_from_journal",
    "R4": "finding_id_and_quote",
    "R2": "keyword_baseline",
}

#: Абсолютный домашний путь — тот же шаблон, что у слоя раскладки (H3 A3).
ABS_PATH_PATTERN = re.compile(r"(?<![\w.])/(?:home|Users|root)/[^\s\"'`]+")
WINDOWS_HOME_PATTERN = re.compile(r"(?i)\b[A-Za-z]:\\\\?Users\\\\?[^\s\"'`]+")
TILDE_PATH_PATTERN = re.compile(r"(?<![\w])~[/\\][^\s\"'`]+")

#: Секреты: те же семейства, что в collect_role_datasets + C-011-присваивание.
SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "sk_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "github_pat": re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    "aws_akid": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "secret_assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*"
        r"[\"']?[A-Za-z0-9_\-./+]{20,}"
    ),
    "bearer": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{20,}"),
    "jwt": re.compile(
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    ),
}

#: Внешние LLM/данные с ключами (C-011): endpoint сам по себе — запах,
#: вердикт даёт только пара «endpoint + ключ/assign» в одной записи.
LLM_ENDPOINT_PATTERN = re.compile(
    r"(?i)(?:api\.openai\.com|api\.anthropic\.com|openrouter\.ai|"
    r"generativelanguage\.googleapis\.com|api\.deepseek\.com|api\.mistral\.ai|"
    r"api\.groq\.com|api\.together\.xyz|huggingface\.co/api)"
)

#: Персональные данные: минимальный механический набор, который ложно не
#: срабатывает на техническом тексте ролей.
PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone_ru": re.compile(
        r"(?<![\d])(?:\+7|8)[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?![\d])"
    ),
    "telegram": re.compile(r"(?i)\b(?:t\.me/|@)[A-Za-z][A-Za-z0-9_]{4,31}\b"),
    "snils": re.compile(r"\b\d{3}-\d{3}-\d{3} \d{2}\b"),
}


class CannotCheck(RuntimeError):
    """Проверить нельзя: файла нет, JSON битый, журналы источника недоступны."""


#: Маркер обрезки компактного рендера (tools/role_render.py).
TRUNCATION_RE = re.compile(r"… \(\+(\d+) шагов не показано\)")


def parse_shown_journal(user_text: str) -> tuple[list[dict[str, Any]], str]:
    """Журнал, который реально видит модель: JSON-массив или compact-v1 TSV.

    Возвращает ``(шаги, формат)``; формат — ``json``, ``compact-v1`` или
    ``unknown``. Для compact-v1 строка обрезки отбрасывается, но факт обрезки
    проверяет вызывающий код через :data:`TRUNCATION_RE`.
    """
    index = user_text.rfind("\n[")
    if index >= 0:
        try:
            value = json.loads(user_text[index + 1 :])
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)], "json"
        except json.JSONDecodeError:
            pass
    steps: list[dict[str, Any]] = []
    for line in user_text.splitlines()[1:]:
        if line.startswith("…"):
            break
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        status = parts[1].strip()
        if status not in ("executed", "skipped", "failed", "absent"):
            continue
        raw_exit = parts[2].strip()
        if raw_exit in ("", "null", "None"):
            exit_code: Optional[int] = None
        else:
            try:
                exit_code = int(raw_exit)
            except ValueError:
                exit_code = None
        steps.append(
            {"step": parts[0].strip(), "status": status, "exit_code": exit_code}
        )
    return steps, ("compact-v1" if steps else "unknown")


# --------------------------------------------------------------------------- #
# Базовые утилиты
# --------------------------------------------------------------------------- #


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Прочитать jsonl; вернуть записи и ошибки разбора (не бросать первую)."""
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.exists():
        raise CannotCheck(f"{path}: файла нет")
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{number}: {exc}")
                continue
            if not isinstance(value, dict):
                errors.append(f"{path}:{number}: запись не объект")
                continue
            records.append(value)
    return records, errors


def normalize_text(text: Any) -> str:
    """Lowercase + схлопывание пробелов — база точного/нормализованного сравнения."""
    return " ".join(str(text).lower().split())


def message_content(record: dict[str, Any], role: str) -> str:
    for message in record.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == role:
            return str(message.get("content") or "")
    return ""


def message_contents(record: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (str(message.get("role")), str(message.get("content") or ""))
        for message in record.get("messages") or []
        if isinstance(message, dict)
    ]


def record_text(record: dict[str, Any], kind: str) -> str:
    """Текст записи в выбранной проекции для сравнения пересечений."""
    if kind == "id":
        return str(record.get("id") or "")
    if kind == "assistant":
        return message_content(record, "assistant")
    if kind == "user":
        return message_content(record, "user")
    if kind == "full":
        return "\n".join(content for _, content in message_contents(record))
    if kind == "user_assistant":
        return message_content(record, "user") + "\n" + message_content(record, "assistant")
    raise ValueError(f"неизвестная проекция: {kind}")


def word_ngrams(text: str, size: int) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if size <= 0 or len(words) < size:
        return set()
    return {tuple(words[index : index + size]) for index in range(len(words) - size + 1)}


def char_ngrams(text: str, size: int) -> set[str]:
    lowered = text.lower()
    if size <= 0 or len(lowered) < size:
        return set()
    return {lowered[index : index + size] for index in range(len(lowered) - size + 1)}


def _hash_set(records: Sequence[dict[str, Any]], kind: str) -> set[str]:
    return {_sha256_text(normalize_text(record_text(record, kind))) for record in records}


def _duplicate_extra(records: Sequence[dict[str, Any]], kind: str) -> int:
    counts = Counter(
        _sha256_text(normalize_text(record_text(record, kind))) for record in records
    )
    return sum(count - 1 for count in counts.values() if count > 1)


def _split_of(record: dict[str, Any]) -> str:
    return str((record.get("meta") or {}).get("split") or "?")


# --------------------------------------------------------------------------- #
# 1. Утечка golden → train
# --------------------------------------------------------------------------- #


def leak_report(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    windows: Sequence[int],
) -> dict[str, Any]:
    record_level: dict[str, Any] = {}
    leak = False
    for kind in ("id", "assistant", "user", "full"):
        train_hashes = _hash_set(train, kind)
        golden_hashes = _hash_set(golden, kind)
        intersection = sorted(train_hashes & golden_hashes)
        hits = [
            str(record.get("id"))
            for record in golden
            if _sha256_text(normalize_text(record_text(record, kind))) in train_hashes
        ]
        record_level[kind] = {
            "train_unique": len(train_hashes),
            "golden_unique": len(golden_hashes),
            "intersection": len(intersection),
            "golden_records_hit": len(hits),
            "hits": hits[:10],
            "duplicates_inside_train": _duplicate_extra(train, kind),
            "duplicates_inside_golden": _duplicate_extra(golden, kind),
        }
        if kind in ("id", "assistant", "full") and intersection:
            leak = True

    ngram_level: dict[str, Any] = {}
    for size in windows:
        per_part: dict[str, Any] = {}
        for part in ("assistant", "user", "user_assistant", "full"):
            train_grams: set[Any] = set()
            for record in train:
                train_grams |= word_ngrams(record_text(record, part), size)
            golden_grams: set[Any] = set()
            shared: set[Any] = set()
            occurrences = 0
            records_hit = 0
            coverage_max = 0.0
            coverage_sum = 0.0
            examples: list[str] = []
            for record in golden:
                grams = word_ngrams(record_text(record, part), size)
                golden_grams |= grams
                common = grams & train_grams
                occurrences += len(common)
                if common:
                    records_hit += 1
                    if len(grams):
                        coverage = len(common) / len(grams)
                        coverage_max = max(coverage_max, coverage)
                        coverage_sum += coverage
                    if len(examples) < 3:
                        example = " ".join(next(iter(common)))
                        examples.append(example[:160])
                shared |= common
            per_part[part] = {
                "train_grams": len(train_grams),
                "golden_grams": len(golden_grams),
                "shared_grams": len(shared),
                "shared_gram_occurrences": occurrences,
                "shared_gram_examples": examples,
                "golden_records_with_overlap": records_hit,
                "golden_records_total": len(golden),
                "max_coverage_of_golden_record": round(coverage_max, 6),
                "mean_coverage_of_hit_records": round(
                    coverage_sum / records_hit, 6
                )
                if records_hit
                else 0.0,
            }
            if part == "assistant" and shared:
                leak = True
        per_part["char_assistant"] = _char_overlap(train, golden, size)
        ngram_level[str(size)] = per_part

    # Максимальная Jaccard-близость golden↔train по assistant 13-граммам:
    # ловит near-dup, которые не дают ни одного общего 13-грамма.
    max_jaccard = 0.0
    max_pair: Optional[list[str]] = None
    for golden_record in golden:
        golden_set = word_ngrams(message_content(golden_record, "assistant"), 13)
        if not golden_set:
            continue
        for train_record in train:
            train_set = word_ngrams(message_content(train_record, "assistant"), 13)
            union = golden_set | train_set
            if not union:
                continue
            value = len(golden_set & train_set) / len(union)
            if value > max_jaccard:
                max_jaccard = value
                max_pair = [str(golden_record.get("id")), str(train_record.get("id"))]

    # То же для user-входа: near-dup входов показывает, насколько golden
    # измеряет знакомые журналы, а не невиданный источник.
    max_user_jaccard = 0.0
    max_user_pair: Optional[list[str]] = None
    user_pairs_ge_0_8 = 0
    for golden_record in golden:
        golden_set = word_ngrams(message_content(golden_record, "user"), 13)
        if not golden_set:
            continue
        for train_record in train:
            train_set = word_ngrams(message_content(train_record, "user"), 13)
            union = golden_set | train_set
            if not union:
                continue
            value = len(golden_set & train_set) / len(union)
            if value >= 0.8:
                user_pairs_ge_0_8 += 1
            if value > max_user_jaccard:
                max_user_jaccard = value
                max_user_pair = [
                    str(golden_record.get("id")),
                    str(train_record.get("id")),
                ]

    return {
        "unit": (
            "assistant — эталон роли (H1 §2); user/full — справочно, "
            "system-промпт одинаков и структурное совпадение входа утечкой не является"
        ),
        "record_level": record_level,
        "ngram_level": ngram_level,
        "max_jaccard13_assistant": {
            "value": round(max_jaccard, 6),
            "pair": max_pair,
        },
        "near_duplicate_user13": {
            "max_jaccard": round(max_user_jaccard, 6),
            "max_pair": max_user_pair,
            "pairs_ge_0_8": user_pairs_ge_0_8,
            "golden_records": len(golden),
            "train_records": len(train),
        },
        "leak": leak,
    }


def _char_overlap(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    size: int,
) -> dict[str, Any]:
    train_grams: set[str] = set()
    for record in train:
        train_grams |= char_ngrams(message_content(record, "assistant"), size)
    shared: set[str] = set()
    records_hit = 0
    for record in golden:
        grams = char_ngrams(message_content(record, "assistant"), size)
        common = grams & train_grams
        if common:
            records_hit += 1
        shared |= common
    return {
        "train_grams": len(train_grams),
        "shared_grams": len(shared),
        "golden_records_with_overlap": records_hit,
        "note": "символьные n-граммы ловят шаблонность формулировок, не смысловую утечку",
    }


# --------------------------------------------------------------------------- #
# 1b. Кросс-снапшотная утечка: golden против чужого train
# --------------------------------------------------------------------------- #


def cross_snapshot_report(
    golden: Sequence[dict[str, Any]],
    cross_train: Sequence[dict[str, Any]],
    windows: Sequence[int],
) -> dict[str, Any]:
    """Пересечение golden с train **другого** снапшота (AD-4/AD-12).

    Нулевое пересечение локально: пара, собранная вместе, может быть чистой,
    а тот же golden против большего канонического train — нет.
    """
    result: dict[str, Any] = {
        "cross_train_records": len(cross_train),
        "golden_records": len(golden),
        "id_intersection": len(
            {str(r.get("id")) for r in golden} & {str(r.get("id")) for r in cross_train}
        ),
        "assistant_exact_intersection": len(
            _hash_set(golden, "assistant") & _hash_set(cross_train, "assistant")
        ),
        "ngrams": {},
    }
    leak = False
    for size in windows:
        train_grams: set[Any] = set()
        for record in cross_train:
            train_grams |= word_ngrams(message_content(record, "assistant"), size)
        unique: set[Any] = set()
        occurrences = 0
        hits = 0
        statuses: Counter[str] = Counter()
        for record in golden:
            grams = word_ngrams(message_content(record, "assistant"), size)
            common = grams & train_grams
            if common:
                hits += 1
                statuses[str((record.get("meta") or {}).get("expected", {}).get("status"))] += 1
            unique |= common
            occurrences += len(common)
        result["ngrams"][str(size)] = {
            "shared_grams_unique": len(unique),
            "shared_gram_occurrences": occurrences,
            "golden_records_hit": hits,
            "golden_records_total": len(golden),
            "hit_statuses": dict(statuses),
        }
        if unique:
            leak = True
    result["leak"] = leak
    return result


# --------------------------------------------------------------------------- #
# 2. Приватность
# --------------------------------------------------------------------------- #


def _mask(value: str) -> str:
    value = value.replace("\n", " ")
    if len(value) <= 8:
        return value[:2] + "…"
    return value[:8] + "…"


def privacy_report(
    train: Sequence[dict[str, Any]], golden: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    counts: Counter[tuple[str, str, str]] = Counter()
    examples: dict[str, list[dict[str, str]]] = defaultdict(list)
    llm_endpoint_records: dict[str, int] = {"train": 0, "golden": 0}
    llm_with_key_records: dict[str, int] = {"train": 0, "golden": 0}

    for split, records in (("train", train), ("golden", golden)):
        for record in records:
            blob = "\n".join(content for _, content in message_contents(record))
            blob += "\n" + json.dumps(record.get("meta") or {}, ensure_ascii=False)
            had_endpoint = bool(LLM_ENDPOINT_PATTERN.search(blob))
            had_key = any(pattern.search(blob) for pattern in SECRET_PATTERNS.values())
            if had_endpoint:
                llm_endpoint_records[split] += 1
            if had_endpoint and had_key:
                llm_with_key_records[split] += 1
            groups = {
                "absolute_home_path": ABS_PATH_PATTERN,
                "windows_home_path": WINDOWS_HOME_PATTERN,
                "tilde_path": TILDE_PATH_PATTERN,
            }
            groups.update({f"secret:{name}": pattern for name, pattern in SECRET_PATTERNS.items()})
            groups.update({f"pii:{name}": pattern for name, pattern in PII_PATTERNS.items()})
            for name, pattern in groups.items():
                for match in pattern.finditer(blob):
                    counts[(name, split, str(record.get("id")))] += 1
                    if len(examples[name]) < 3:
                        examples[name].append(
                            {
                                "split": split,
                                "id": str(record.get("id")),
                                "masked": _mask(match.group(0)),
                            }
                        )

    by_pattern: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "golden": 0})
    records_by_pattern: dict[str, set[str]] = defaultdict(set)
    for (name, split, record_id), count in counts.items():
        by_pattern[name][split] += count
        records_by_pattern[name].add(f"{split}:{record_id}")

    hard_fail = any(
        values["train"] or values["golden"]
        for name, values in by_pattern.items()
        if name.startswith("secret:")
        or name in ("absolute_home_path", "windows_home_path")
    ) or llm_with_key_records["train"] > 0 or llm_with_key_records["golden"] > 0
    warning = any(
        values["train"] or values["golden"]
        for name, values in by_pattern.items()
        if name in ("tilde_path",)
        or name.startswith("pii:")
    )
    return {
        "patterns": {name: values for name, values in sorted(by_pattern.items())},
        "records_affected": {
            name: len(ids) for name, ids in sorted(records_by_pattern.items())
        },
        "examples_masked": examples,
        "llm_endpoint_records": llm_endpoint_records,
        "llm_endpoint_with_key_records": llm_with_key_records,
        "privacy_fail": hard_fail,
        "privacy_warning": warning,
        "note": (
            "приватность считается по сырым jsonl (content + meta), не по карточке; "
            "абсолютный путь/секрет — fail, ~-путь/PII — warning"
        ),
    }


# --------------------------------------------------------------------------- #
# 3. Провенанс
# --------------------------------------------------------------------------- #


def _load_source_journals(repo: Path) -> tuple[dict[str, Any], dict[str, int]]:
    evidence = repo / "evidence"
    if not evidence.exists():
        return {}, {"evidence_files": 0, "skipped_sources": 0}
    journals, skipped, total = roles.extract_r9_journals(evidence, repo)
    return (
        {journal.source: journal for journal in journals},
        {"evidence_files": total, "skipped_sources": skipped, "journals": len(journals)},
    )


def parse_prompt_journal(user_text: str) -> list[dict[str, Any]]:
    """Журнал в user-сообщении R9: последняя строка, начинающаяся с ``[``."""
    index = user_text.rfind("\n[")
    if index < 0:
        raise ValueError("в user нет JSON-массива журнала")
    value = json.loads(user_text[index + 1 :])
    if not isinstance(value, list):
        raise ValueError("журнал в user — не список")
    return [item for item in value if isinstance(item, dict)]


def _source_exists(repo: Path, source: str) -> bool:
    path = Path(source)
    if path.is_absolute():
        return path.exists()
    return (repo / path).exists()


def provenance_report(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    repo: Path,
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    records = [("train", record) for record in train] + [
        ("golden", record) for record in golden
    ]
    roles_present = sorted(
        {str(record.get("role") or "?") for _, record in records}
    )
    journals, journal_stats = _load_source_journals(repo)
    journals_applicable = roles_present == ["R9"]

    source_missing: list[dict[str, str]] = []
    source_absolute: list[dict[str, str]] = []
    split_mismatch: list[dict[str, str]] = []
    prompt_parse_errors: list[dict[str, str]] = []
    prompt_step_entries = 0
    prompt_steps_not_in_source = 0
    refs_total = 0
    refs_not_in_prompt = 0
    refs_not_in_source = 0
    oracle_mismatches = 0
    source_in_user = 0
    source_in_assistant = 0
    schema_errors: list[dict[str, Any]] = []
    fact_source_records: dict[str, int] = {"train": 0, "golden": 0}

    per_record: list[dict[str, Any]] = []
    for split, record in records:
        record_id = str(record.get("id") or "?")
        meta = record.get("meta") or {}
        source = str(meta.get("source") or "")
        expected_split = "train" if split == "train" else "golden"
        if meta.get("split") != expected_split:
            split_mismatch.append(
                {
                    "split": split,
                    "id": record_id,
                    "meta_split": str(meta.get("split")),
                }
            )
        if source:
            if source.startswith("evidence/facts/"):
                fact_source_records[split] += 1
        exists = bool(source) and _source_exists(repo, source)
        absolute = bool(source) and Path(source).is_absolute()
        if not exists:
            source_missing.append({"split": split, "id": record_id, "source": source})
        if absolute:
            source_absolute.append({"split": split, "id": record_id, "source": source})
        problems = roles.validate_record(record)
        if problems:
            schema_errors.append({"split": split, "id": record_id, "problems": problems})

        user_text = message_content(record, "user")
        assistant_text = message_content(record, "assistant")
        if source and source in user_text:
            source_in_user += 1
        if source and source in assistant_text:
            source_in_assistant += 1

        prompt_ids: set[str] = set()
        oracle_match: Optional[bool] = None
        if journals_applicable:
            try:
                journal = parse_prompt_journal(user_text)
                prompt_ids = {str(item.get("step")) for item in journal}
                prompt_step_entries += len(prompt_ids)
                oracle_match = roles.oracle_status(journal) == (
                    (meta.get("expected") or {}).get("status")
                )
                if not oracle_match:
                    oracle_mismatches += 1
            except (ValueError, json.JSONDecodeError) as exc:
                prompt_parse_errors.append(
                    {"split": split, "id": record_id, "error": str(exc)}
                )

        refs = step_references(assistant_text)
        refs_total += len(refs)
        if journals_applicable:
            refs_not_prompt = [ref for ref in refs if ref not in prompt_ids]
            refs_not_in_prompt += len(refs_not_prompt)
            source_journal = journals.get(source)
            if source_journal is not None:
                source_ids = {str(entry.get("step")) for entry in source_journal.steps}
                refs_not_source = [ref for ref in refs if ref not in source_ids]
                refs_not_in_source += len(refs_not_source)
                prompt_steps_not_in_source += sum(
                    1 for step in prompt_ids if step not in source_ids
                )
            else:
                refs_not_source = []
            per_record.append(
                {
                    "split": split,
                    "id": record_id,
                    "source_exists": exists,
                    "source_in_user": bool(source and source in user_text),
                    "source_in_assistant": bool(source and source in assistant_text),
                    "prompt_steps": len(prompt_ids),
                    "step_refs": len(refs),
                    "step_refs_not_in_prompt": len(refs_not_prompt),
                    "step_refs_not_in_source": len(refs_not_source),
                    "oracle_match": oracle_match,
                }
            )

    # Детерминированная выборка: sha256("sample|id"), первые N.
    ordered = sorted(
        records,
        key=lambda pair: _sha256_text(f"{seed}|sample|{pair[1].get('id')}"),
    )
    sample = ordered[: max(0, sample_size)]
    sample_failures = []
    for split, record in sample:
        record_id = str(record.get("id") or "?")
        meta = record.get("meta") or {}
        source = str(meta.get("source") or "")
        if not source or not _source_exists(repo, source):
            sample_failures.append({"split": split, "id": record_id, "check": "source"})
            continue
        if roles.validate_record(record):
            sample_failures.append({"split": split, "id": record_id, "check": "schema"})
            continue
        if not journals_applicable:
            continue
        try:
            journal = parse_prompt_journal(message_content(record, "user"))
        except (ValueError, json.JSONDecodeError):
            sample_failures.append({"split": split, "id": record_id, "check": "prompt_parse"})
            continue
        prompt_ids = {str(item.get("step")) for item in journal}
        if roles.oracle_status(journal) != (meta.get("expected") or {}).get("status"):
            sample_failures.append({"split": split, "id": record_id, "check": "oracle"})
        refs = step_references(message_content(record, "assistant"))
        if any(ref not in prompt_ids for ref in refs):
            sample_failures.append({"split": split, "id": record_id, "check": "step_ref"})

    # Неоднозначность эталона: одинаковый user, разные ответы.
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, record in records:
        groups[_sha256_text(normalize_text(message_content(record, "user")))].append(record)
    ambiguous_groups = [group for group in groups.values() if len(group) > 1]
    ambiguous_records = sum(len(group) for group in ambiguous_groups)
    ambiguous_status_conflict = 0
    ambiguous_only_source = 0
    source_pattern = re.compile(r"источник [^;]+;")
    for group in ambiguous_groups:
        statuses = {
            (record.get("meta") or {}).get("expected", {}).get("status")
            for record in group
        }
        if len(statuses) > 1:
            ambiguous_status_conflict += 1
        answers = {
            source_pattern.sub("источник <SRC>;", message_content(record, "assistant"))
            for record in group
        }
        if len(answers) == 1:
            ambiguous_only_source += 1

    provenance_fail = bool(
        source_missing
        or source_absolute
        or split_mismatch
        or prompt_parse_errors
        or schema_errors
        or (journals_applicable and (refs_not_in_prompt or refs_not_in_source
                                     or prompt_steps_not_in_source or oracle_mismatches))
    )
    return {
        "roles_present": roles_present,
        "journals_applicable": journals_applicable,
        "journal_stats": journal_stats,
        "source_missing": source_missing[:20],
        "source_missing_count": len(source_missing),
        "source_absolute": source_absolute[:20],
        "source_absolute_count": len(source_absolute),
        "split_mismatch": split_mismatch[:20],
        "split_mismatch_count": len(split_mismatch),
        "schema_errors": schema_errors[:20],
        "schema_error_count": len(schema_errors),
        "prompt_parse_errors": prompt_parse_errors[:20],
        "prompt_parse_error_count": len(prompt_parse_errors),
        "prompt_step_entries": prompt_step_entries,
        "prompt_steps_not_in_source": prompt_steps_not_in_source,
        "step_refs_total": refs_total,
        "step_refs_not_in_prompt": refs_not_in_prompt,
        "step_refs_not_in_source": refs_not_in_source,
        "oracle_mismatches": oracle_mismatches,
        "source_in_user": source_in_user,
        "source_in_assistant": source_in_assistant,
        "fact_source_records": fact_source_records,
        "fact_source_total": sum(fact_source_records.values()),
        "provenance_warning": sum(fact_source_records.values()) > 0,
        "label_ambiguity": {
            "groups": len(ambiguous_groups),
            "records": ambiguous_records,
            "status_conflict_groups": ambiguous_status_conflict,
            "only_source_differs_groups": ambiguous_only_source,
        },
        "sample": {
            "n": len(sample),
            "splits": dict(Counter(split for split, _ in sample)),
            "failures": sample_failures,
        },
        "provenance_fail": provenance_fail,
    }


# --------------------------------------------------------------------------- #
# 4. Приоры
# --------------------------------------------------------------------------- #


def _distribution(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for record in records:
        status = (record.get("meta") or {}).get("expected", {}).get("status")
        counts[str(status)] += 1
    total = len(records)
    return {
        "n": total,
        "counts": dict(sorted(counts.items())),
        "percent": {
            key: round(100.0 * value / total, 2) if total else 0.0
            for key, value in sorted(counts.items())
        },
    }


def prior_report(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    threshold_pp: float,
    ref_blocked_train: Optional[float],
    ref_blocked_golden: Optional[float],
) -> dict[str, Any]:
    train_dist = _distribution(train)
    golden_dist = _distribution(golden)
    findings: list[dict[str, Any]] = []
    deltas: dict[str, float] = {}
    for status in ("blocked", "partial", "complete"):
        train_pct = train_dist["percent"].get(status, 0.0)
        golden_pct = golden_dist["percent"].get(status, 0.0)
        delta = round(golden_pct - train_pct, 2)
        deltas[status] = delta
        if abs(delta) > threshold_pp:
            findings.append(
                {
                    "kind": "prior_train_vs_golden",
                    "status": status,
                    "train_percent": train_pct,
                    "golden_percent": golden_pct,
                    "delta_pp": delta,
                    "threshold_pp": threshold_pp,
                    "note": "golden не стратифицирован по статусу относительно train",
                }
            )
    reference: dict[str, Any] = {}
    if ref_blocked_train is not None:
        measured = train_dist["percent"].get("blocked", 0.0)
        reference["train_blocked"] = {
            "reference_percent": ref_blocked_train,
            "measured_percent": measured,
            "delta_pp": round(measured - ref_blocked_train, 2),
        }
        if abs(measured - ref_blocked_train) > threshold_pp:
            findings.append(
                {
                    "kind": "prior_vs_reference",
                    "split": "train",
                    "status": "blocked",
                    "delta_pp": round(measured - ref_blocked_train, 2),
                    "threshold_pp": threshold_pp,
                }
            )
    if ref_blocked_golden is not None:
        measured = golden_dist["percent"].get("blocked", 0.0)
        reference["golden_blocked"] = {
            "reference_percent": ref_blocked_golden,
            "measured_percent": measured,
            "delta_pp": round(measured - ref_blocked_golden, 2),
        }
        if abs(measured - ref_blocked_golden) > threshold_pp:
            findings.append(
                {
                    "kind": "prior_vs_reference",
                    "split": "golden",
                    "status": "blocked",
                    "delta_pp": round(measured - ref_blocked_golden, 2),
                    "threshold_pp": threshold_pp,
                }
            )
    return {
        "train": train_dist,
        "golden": golden_dist,
        "deltas_golden_minus_train_pp": deltas,
        "reference": reference,
        "threshold_pp": threshold_pp,
        "findings": findings,
        "prior_findings": bool(findings),
    }


# --------------------------------------------------------------------------- #
# 4b. Объяснение смещения сплита: что делает 12-граммовая стража
# --------------------------------------------------------------------------- #


def split_bias_report(
    repo: Path, count: int, seed: int, golden_frac: float
) -> dict[str, Any]:
    """Повторить деление R9 и посчитать, кого стража 12-грамм понижает.

    Финальные файлы не несут распределение *кандидатов* в golden, поэтому
    смещение сплита видно только повторной генерацией тем же производителем.
    """
    journals, skipped, total = roles.extract_r9_journals(repo / "evidence", repo)
    records, _ = roles.generate_r9_records(journals, count, seed)
    for record in records:
        value = int(roles._sha256(f"{seed}|{record['id']}")[:8], 16) / 0x100000000
        record["meta"]["split"] = "golden" if value < golden_frac else "train"
    candidates: Counter[str] = Counter(
        record["meta"]["expected"]["status"]
        for record in records
        if record["meta"]["split"] == "golden"
    )
    train_grams: set[tuple[str, ...]] = set()
    for record in records:
        if record["meta"]["split"] == "train":
            train_grams |= roles.text_ngrams(roles._assistant_content(record))
    demoted: Counter[str] = Counter()
    kept: Counter[str] = Counter()
    for record in records:
        if record["meta"]["split"] != "golden":
            continue
        grams = roles.text_ngrams(roles._assistant_content(record))
        status = record["meta"]["expected"]["status"]
        if grams & train_grams:
            record["meta"]["split"] = "train"
            train_grams |= grams
            demoted[status] += 1
        else:
            kept[status] += 1
    rates = {
        status: round(
            100.0 * demoted[status] / (demoted[status] + kept[status]), 2
        )
        for status in sorted(set(demoted) | set(kept))
    }
    return {
        "n": count,
        "seed": seed,
        "golden_frac": golden_frac,
        "journals": len(journals),
        "skipped_sources": skipped,
        "evidence_files": total,
        "candidates": dict(sorted(candidates.items())),
        "demoted": dict(sorted(demoted.items())),
        "kept": dict(sorted(kept.items())),
        "demotion_rate_percent": rates,
        "finding": (
            "12-граммовая стража понижает golden-кандидатов неравномерно по статусу"
            if rates and (max(rates.values()) - min(rates.values())) > 5.0
            else "смещение стражи по статусу в пределах 5 п.п."
        ),
    }


# --------------------------------------------------------------------------- #
# 5. Детерминизм
# --------------------------------------------------------------------------- #


def _strip_created_at(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_created_at(item)
            for key, item in value.items()
            if key != "created_at"
        }
    if isinstance(value, list):
        return [_strip_created_at(item) for item in value]
    return value


def determinism_report(
    train_path: Path,
    golden_path: Path,
    card_path: Optional[Path],
    second_train: Optional[Path],
    second_golden: Optional[Path],
    second_card: Optional[Path],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "train_sha256": sha256_bytes(train_path.read_bytes()),
        "golden_sha256": sha256_bytes(golden_path.read_bytes()),
    }
    if second_train and second_golden:
        second_train_sha = sha256_bytes(second_train.read_bytes())
        second_golden_sha = sha256_bytes(second_golden.read_bytes())
        report["second_train_sha256"] = second_train_sha
        report["second_golden_sha256"] = second_golden_sha
        report["train_byte_equal"] = report["train_sha256"] == second_train_sha
        report["golden_byte_equal"] = report["golden_sha256"] == second_golden_sha
        report["data_byte_equal"] = bool(
            report["train_byte_equal"] and report["golden_byte_equal"]
        )
    else:
        report["data_byte_equal"] = None
        report["note_data"] = "вторая сборка не передана"
    if card_path and second_card and card_path.exists() and second_card.exists():
        first = json.loads(card_path.read_text(encoding="utf-8"))
        second = json.loads(second_card.read_text(encoding="utf-8"))
        first_created = first.get("created_at")
        second_created = second.get("created_at")
        normalized_equal = _strip_created_at(first) == _strip_created_at(second)
        report["card_equal_except_created_at"] = normalized_equal
        report["card_created_at"] = [first_created, second_created]
    else:
        report["card_equal_except_created_at"] = None
    return report


def _mutate_one_byte_valid_json(path: Path) -> bool:
    """Порча ровно 1 байта, сохраняющая валидность JSON первой строки."""
    payload = path.read_bytes()
    marker = b'"status":"'
    index = payload.find(marker)
    if index < 0:
        return False
    position = index + len(marker)
    original = payload[position : position + 1]
    replacement = b"c" if original != b"c" else b"d"
    mutated = payload[:position] + replacement + payload[position + 1 :]
    # Первая строка обязана остаться валидным JSON (иначе тест ловит парсер,
    # а не хеш).
    first_line = mutated.split(b"\n", 1)[0]
    try:
        json.loads(first_line.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False
    path.write_bytes(mutated)
    return True


def snapshot_report(
    snapshot: Path,
    negative_test: bool,
    collect_module: Any,
) -> dict[str, Any]:
    if not snapshot.exists():
        raise CannotCheck(f"{snapshot}: снапшота нет")
    result = collect_module.verify_snapshot(snapshot)
    report: dict[str, Any] = {
        "snapshot": str(snapshot),
        "verify_ok": bool(result.get("ok")),
        "violations": result.get("violations") or [],
        "roles": result.get("roles"),
        "records": result.get("records"),
    }
    if negative_test:
        with tempfile.TemporaryDirectory(prefix="a4-negative-") as tmp:
            copy = Path(tmp) / "snapshot"
            shutil.copytree(snapshot, copy)
            train_files = sorted(copy.glob("*/train.jsonl"))
            preferred = [path for path in train_files if path.parent.name != "mix"]
            train_files = preferred or train_files
            if not train_files:
                report["negative_test"] = {
                    "ok": False,
                    "reason": "в снапшоте нет */train.jsonl",
                }
            else:
                mutated = _mutate_one_byte_valid_json(train_files[0])
                if not mutated:
                    report["negative_test"] = {
                        "ok": False,
                        "reason": "не удалось испортить 1 байт с сохранением JSON",
                    }
                else:
                    broken = collect_module.verify_snapshot(copy)
                    report["negative_test"] = {
                        "ok": not broken.get("ok"),
                        "mutated_file": str(train_files[0].relative_to(copy)),
                        "verify_ok_after_corruption": bool(broken.get("ok")),
                        "violations": broken.get("violations") or [],
                    }
    return report


# --------------------------------------------------------------------------- #
# Сверка с карточкой
# --------------------------------------------------------------------------- #


def card_crosscheck(
    card_path: Path,
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    train_path: Path,
    golden_path: Path,
) -> dict[str, Any]:
    card = json.loads(card_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    outputs = card.get("outputs") or {}
    for split, records, path in (
        ("train", train, train_path),
        ("golden", golden, golden_path),
    ):
        meta = outputs.get(split) or {}
        if meta.get("records") not in (None, len(records)):
            problems.append(
                f"card.outputs.{split}.records={meta.get('records')} против {len(records)}"
            )
        digest = sha256_bytes(path.read_bytes())
        if meta.get("sha256") and meta.get("sha256") != digest:
            problems.append(f"card.outputs.{split}.sha256 не совпал с файлом")
    counts = ((card.get("counts") or {}).get("r9") or {})
    if counts:
        declared_total = ((counts.get("total") or {}).get("records"))
        if declared_total not in (None, len(train) + len(golden)):
            problems.append(
                f"card.counts.r9.total={declared_total} против {len(train) + len(golden)}"
            )
        oracle = counts.get("oracle") or {}
        measured: Counter[str] = Counter()
        for record in list(train) + list(golden):
            measured[str((record.get("meta") or {}).get("expected", {}).get("status"))] += 1
        for status, value in oracle.items():
            if measured.get(status, 0) != value:
                problems.append(
                    f"card.counts.r9.oracle.{status}={value} против {measured.get(status, 0)}"
                )
    return {"card": str(card_path), "problems": problems, "ok": not problems}


# --------------------------------------------------------------------------- #
# Режим одного train-файла (канонический train в compact-v1)
# --------------------------------------------------------------------------- #


def train_only_report(
    train: Sequence[dict[str, Any]],
    repo: Path,
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    """Аудит одного train-файла: приватность, провенанс, обрезка compact-v1.

    Нужен для канонического train, у которого golden в контуре нет. Проверяет
    то, что можно проверить без второго сплита: источник, `step:`-ссылки,
    пересчёт оракула по **показанному** входу, обрезку и конфликты меток среди
    одинаковых user-входов.
    """
    journals, journal_stats = _load_source_journals(repo)
    source_missing = 0
    source_absolute = 0
    schema_errors = 0
    prompt_parse_errors = 0
    step_refs = 0
    refs_not_in_prompt = 0
    refs_not_in_source = 0
    oracle_mismatches = 0
    truncated_records = 0
    hidden_steps = 0
    truncated_oracle_mismatches = 0
    truncated_refs_not_shown = 0
    source_in_assistant = 0
    source_in_user = 0
    fact_source_records = 0
    format_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    truncated_status: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for record in train:
        record_id = str(record.get("id") or "?")
        meta = record.get("meta") or {}
        source = str(meta.get("source") or "")
        expected = str((meta.get("expected") or {}).get("status"))
        status_counts[expected] += 1
        if source.startswith("evidence/facts/"):
            fact_source_records += 1
        if source and not _source_exists(repo, source):
            source_missing += 1
        if source and Path(source).is_absolute():
            source_absolute += 1
        if roles.validate_record(record):
            schema_errors += 1
        user_text = message_content(record, "user")
        assistant_text = message_content(record, "assistant")
        if source and source in user_text:
            source_in_user += 1
        if source and source in assistant_text:
            source_in_assistant += 1
        steps, fmt = parse_shown_journal(user_text)
        format_counts[fmt] += 1
        if not steps:
            prompt_parse_errors += 1
            continue
        oracle = roles.oracle_status(steps)
        refs = step_references(assistant_text)
        step_refs += len(refs)
        prompt_ids = {str(item.get("step")) for item in steps}
        bad_prompt = [ref for ref in refs if ref not in prompt_ids]
        refs_not_in_prompt += len(bad_prompt)
        source_journal = journals.get(source)
        if source_journal is not None:
            source_ids = {str(entry.get("step")) for entry in source_journal.steps}
            refs_not_in_source += sum(1 for ref in refs if ref not in source_ids)
        if oracle != expected:
            oracle_mismatches += 1
        marker = TRUNCATION_RE.search(user_text)
        if marker:
            truncated_records += 1
            hidden_steps += int(marker.group(1))
            truncated_status[expected] += 1
            if oracle != expected:
                truncated_oracle_mismatches += 1
            if bad_prompt:
                truncated_refs_not_shown += 1
            if len(examples) < 10:
                examples.append(
                    {
                        "id": record_id,
                        "status": expected,
                        "oracle_from_shown": oracle,
                        "hidden_steps": int(marker.group(1)),
                        "refs_not_shown": len(bad_prompt),
                        "source": source,
                    }
                )

    # Конфликты меток среди одинаковых user-входов (compact-коллизии).
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in train:
        groups[_sha256_text(normalize_text(message_content(record, "user")))].append(record)
    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    conflict_groups = [
        group
        for group in duplicate_groups
        if len(
            {
                str((record.get("meta") or {}).get("expected", {}).get("status"))
                for record in group
            }
        )
        > 1
    ]
    conflict_records = sum(len(group) for group in conflict_groups)

    privacy = privacy_report(train, [])
    sample = sorted(
        train, key=lambda record: _sha256_text(f"{seed}|sample|{record.get('id')}")
    )[: max(0, sample_size)]
    sample_fail = 0
    for record in sample:
        steps, _ = parse_shown_journal(message_content(record, "user"))
        if not steps:
            sample_fail += 1
            continue
        prompt_ids = {str(item.get("step")) for item in steps}
        if any(
            ref not in prompt_ids
            for ref in step_references(message_content(record, "assistant"))
        ):
            sample_fail += 1

    fail = bool(
        source_missing
        or source_absolute
        or schema_errors
        or prompt_parse_errors
        or oracle_mismatches
        or conflict_groups
    )
    return {
        "n": len(train),
        "journal_stats": journal_stats,
        "source_missing": source_missing,
        "source_absolute": source_absolute,
        "schema_errors": schema_errors,
        "prompt_parse_errors": prompt_parse_errors,
        "format_counts": dict(format_counts),
        "status_counts": dict(status_counts),
        "step_refs": step_refs,
        "refs_not_in_prompt": refs_not_in_prompt,
        "refs_not_in_source": refs_not_in_source,
        "oracle_mismatches": oracle_mismatches,
        "source_in_assistant": source_in_assistant,
        "source_in_user": source_in_user,
        "fact_source_records": fact_source_records,
        "compact_truncation": {
            "records": truncated_records,
            "hidden_steps": hidden_steps,
            "status_counts": dict(truncated_status),
            "oracle_mismatches": truncated_oracle_mismatches,
            "records_with_refs_not_shown": truncated_refs_not_shown,
            "examples": examples,
        },
        "duplicate_user_groups": len(duplicate_groups),
        "duplicate_user_records": sum(len(group) for group in duplicate_groups),
        "label_conflict_groups": len(conflict_groups),
        "label_conflict_records": conflict_records,
        "sample": {"n": len(sample), "failures": sample_fail},
        "privacy": privacy,
        "fail": fail,
    }


# --------------------------------------------------------------------------- #
# Сборка отчёта
# --------------------------------------------------------------------------- #


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    repo = Path(args.repo).expanduser().resolve()
    train_path = Path(args.train).expanduser()
    golden_path = Path(args.golden).expanduser()
    train, train_errors = load_jsonl(train_path)
    golden, golden_errors = load_jsonl(golden_path)
    if not train or not golden:
        raise CannotCheck("train или golden пуст")
    if train_errors or golden_errors:
        raise CannotCheck(
            f"битые строки: train={len(train_errors)}, golden={len(golden_errors)}"
        )
    windows = tuple(dict.fromkeys(int(value) for value in args.ngram))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "train": str(train_path),
            "golden": str(golden_path),
            "train_records": len(train),
            "golden_records": len(golden),
            "train_sha256": sha256_bytes(train_path.read_bytes()),
            "golden_sha256": sha256_bytes(golden_path.read_bytes()),
            "repo": str(repo),
            "ngram_windows": list(windows),
        },
        "leak": leak_report(train, golden, windows),
        "privacy": privacy_report(train, golden),
        "provenance": provenance_report(train, golden, repo, args.sample, args.seed),
        "priors": prior_report(
            train,
            golden,
            args.prior_delta_pp,
            args.ref_blocked_train,
            args.ref_blocked_golden,
        ),        "determinism": determinism_report(
            train_path,
            golden_path,
            Path(args.card) if args.card else None,
            Path(args.second_train) if args.second_train else None,
            Path(args.second_golden) if args.second_golden else None,
            Path(args.second_card) if args.second_card else None,
        ),
    }
    if args.card:
        report["card_crosscheck"] = card_crosscheck(
            Path(args.card), train, golden, train_path, golden_path
        )
    if args.cross_train:
        cross_records, cross_errors = load_jsonl(Path(args.cross_train).expanduser())
        if cross_errors or not cross_records:
            raise CannotCheck(
                f"--cross-train: битые/пустые строки: {len(cross_errors)}"
            )
        report["cross_snapshot"] = cross_snapshot_report(
            golden, cross_records, windows
        )
    if args.split_bias_n:
        report["split_bias"] = split_bias_report(
            repo, args.split_bias_n, args.seed, args.golden_frac
        )
    if args.snapshot:
        try:
            import collect_role_datasets as collect_module
        except Exception as exc:  # noqa: BLE001
            raise CannotCheck(f"collect_role_datasets не импортируется: {exc}") from exc
        report["snapshot"] = snapshot_report(
            Path(args.snapshot), args.negative_test, collect_module
        )
    hard_fail = bool(
        report["leak"]["leak"]
        or report["privacy"]["privacy_fail"]
        or report["provenance"]["provenance_fail"]
        or (report.get("card_crosscheck") and not report["card_crosscheck"]["ok"])
        or (report.get("snapshot") and not report["snapshot"]["verify_ok"])
        or (
            report.get("snapshot", {}).get("negative_test")
            and not report["snapshot"]["negative_test"].get("ok")
        )
    )
    prior_findings = report["priors"]["prior_findings"]
    cross_finding = bool(
        report.get("cross_snapshot") and report["cross_snapshot"]["leak"]
    )
    report["verdict"] = {
        "status": "fail" if hard_fail else ("findings" if (prior_findings or cross_finding) else "pass"),
        "hard_fail": hard_fail,
        "prior_findings": prior_findings,
        "cross_snapshot_leak": cross_finding,
        "leak": report["leak"]["leak"],
        "privacy": report["privacy"]["privacy_fail"],
        "provenance": report["provenance"]["provenance_fail"],
    }
    return report


def print_human(report: dict[str, Any]) -> None:
    inputs = report["inputs"]
    leak = report["leak"]
    print(
        f"A4 adversarial: train={inputs['train_records']} "
        f"golden={inputs['golden_records']} windows={inputs['ngram_windows']}"
    )
    for kind, value in leak["record_level"].items():
        print(
            f"  record {kind}: intersection={value['intersection']} "
            f"golden_hit={value['golden_records_hit']}"
        )
    for size, parts in leak["ngram_level"].items():
        assistant = parts["assistant"]
        print(
            f"  {size}-gram assistant: shared={assistant['shared_grams']} "
            f"occurrences={assistant['shared_gram_occurrences']} "
            f"golden_records={assistant['golden_records_with_overlap']}"
            f"/{assistant['golden_records_total']} "
            f"train_grams={assistant['train_grams']} golden_grams={assistant['golden_grams']}"
        )
        for part in ("user", "full"):
            entry = parts[part]
            print(
                f"    informational {part}: shared={entry['shared_grams']} "
                f"occurrences={entry['shared_gram_occurrences']} "
                f"golden_records={entry['golden_records_with_overlap']}"
            )
    print(
        f"  privacy: fail={report['privacy']['privacy_fail']} "
        f"warning={report['privacy']['privacy_warning']} "
        f"patterns={report['privacy']['patterns'] or '{}'}"
    )
    provenance = report["provenance"]
    print(
        "  provenance: source_missing={} split_mismatch={} step_refs={} refs_not_prompt={} "
        "refs_not_source={} oracle_mismatch={} sample_fail={} fact_source={}".format(
            provenance["source_missing_count"],
            provenance.get("split_mismatch_count", 0),
            provenance["step_refs_total"],
            provenance["step_refs_not_in_prompt"],
            provenance["step_refs_not_in_source"],
            provenance["oracle_mismatches"],
            len(provenance["sample"]["failures"]),
            provenance.get("fact_source_total", 0),
        )
    )
    priors = report["priors"]
    print(
        "  priors: train={} golden={} deltas_pp={}".format(
            priors["train"]["percent"], priors["golden"]["percent"],
            priors["deltas_golden_minus_train_pp"],
        )
    )
    for finding in priors["findings"]:
        print(f"    FINDING {finding}")
    if "split_bias" in report:
        bias = report["split_bias"]
        print(
            "  split_bias: candidates={} demoted={} kept={} rates_pp={}".format(
                bias["candidates"], bias["demoted"], bias["kept"],
                bias["demotion_rate_percent"],
            )
        )
    determinism = report["determinism"]
    if determinism.get("data_byte_equal") is not None:
        print(
            "  determinism: data_byte_equal={} card_equal_except_created_at={}".format(
                determinism.get("data_byte_equal"),
                determinism.get("card_equal_except_created_at"),
            )
        )
    if "snapshot" in report:
        snapshot = report["snapshot"]
        print(
            "  snapshot: verify_ok={} violations={} negative_test={}".format(
                snapshot["verify_ok"], len(snapshot["violations"]),
                snapshot.get("negative_test"),
            )
        )
    if "cross_snapshot" in report:
        cross = report["cross_snapshot"]
        print(
            "  cross_snapshot: id={} assistant_exact={} ngrams={} leak={}".format(
                cross["id_intersection"], cross["assistant_exact_intersection"],
                {k: (v["shared_grams_unique"], v["golden_records_hit"])
                 for k, v in cross["ngrams"].items()},
                cross["leak"],
            )
        )
    print(f"  VERDICT: {report['verdict']['status']}")


# --------------------------------------------------------------------------- #
# Selftest: доказывает, что стражи краснеют на мутантах
# --------------------------------------------------------------------------- #


def _selftest_records(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system = "Ты — R9. Верни JSON."
    journal_a = [
        {"step": "alpha", "status": "executed", "exit_code": 0},
        {"step": "beta", "status": "executed", "exit_code": 0},
    ]
    journal_b = [
        {"step": "gamma", "status": "failed", "exit_code": 2},
        {"step": "delta", "status": "executed", "exit_code": 0},
    ]
    journal_c = [
        {"step": "epsilon", "status": "skipped", "exit_code": 0},
        {"step": "zeta", "status": "executed", "exit_code": 0},
    ]

    def record(record_id: str, journal: list[dict[str, Any]], status: str) -> dict[str, Any]:
        source = f"evidence/synthetic/{record_id}.json"
        path = root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"steps": journal}, ensure_ascii=False), encoding="utf-8"
        )
        answer = {
            "status": status,
            "assumptions": [
                f"источник {source}; шаг step:{journal[0]['step']} учтён по журналу",
                "проверка механическая: статус собран из показанного журнала шагов, "
                + " ".join([record_id] * 40),
            ],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        }
        return {
            "id": record_id,
            "role": "R9",
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "Ниже журнал шагов прогона.\n"
                    + json.dumps(journal, ensure_ascii=False, separators=(",", ":")),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
                    "assistant_mask": 1,
                },
            ],
            "meta": {
                "source": source,
                "oracle": "status_from_journal",
                "role_contract": "axiom/role-sft-v1",
                "expected": answer,
                "split": "train",
            },
        }

    train = [
        record("r9-000000000001", journal_a, "complete"),
        record("r9-000000000002", journal_b, "blocked"),
    ]
    golden = [
        record("r9-000000000003", journal_c, "partial"),
        record("r9-000000000004", journal_a, "complete"),
    ]
    for item in golden:
        item["meta"]["split"] = "golden"
    return train, golden


def selftest() -> int:
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="a4-selftest-") as tmp:
        root = Path(tmp)
        train, golden = _selftest_records(root)
        leak = leak_report(train, golden, (12, 13))
        checks.append(("clean: записи не пересекаются", leak["record_level"]["full"]["intersection"] == 0))
        checks.append(
            (
                "clean: assistant 13-граммы не пересекаются",
                leak["ngram_level"]["13"]["assistant"]["shared_grams"] == 0,
            )
        )
        # Мутант 1: точная копия train в golden.
        mutant = json.loads(json.dumps(train[0]))
        mutant["id"] = "r9-000000000099"
        mutant["meta"]["split"] = "golden"
        leak_exact = leak_report(train, [mutant], (12, 13))
        checks.append(
            ("мутант exact: пересечение записей найдено", leak_exact["leak"])
        )
        # Мутант 2: нормализованная копия (регистр/пробелы).
        mutant2 = json.loads(json.dumps(train[0]))
        mutant2["id"] = "r9-000000000098"
        for message in mutant2["messages"]:
            message["content"] = "  " + message["content"].upper() + "  "
        mutant2["meta"]["split"] = "golden"
        leak_norm = leak_report(train[:-1], [mutant2], (12, 13))
        checks.append(
            ("мутант normalized: пересечение assistant найдено", leak_norm["record_level"]["assistant"]["intersection"] > 0)
        )
        # Мутант 3: один токен изменён → 13-граммы частично общие.
        mutant3 = json.loads(json.dumps(train[0]))
        mutant3["id"] = "r9-000000000097"
        mutant3["meta"]["split"] = "golden"
        answer = json.loads(mutant3["messages"][2]["content"])
        answer["assumptions"][0] += " и ещё одно слово"
        mutant3["messages"][2]["content"] = json.dumps(answer, ensure_ascii=False)
        leak_ngram = leak_report(train, [mutant3], (13,))
        checks.append(
            (
                "мутант ngram: 13-граммовое пересечение найдено",
                leak_ngram["ngram_level"]["13"]["assistant"]["shared_grams"] > 0,
            )
        )
        # Мутант 4: секрет и абсолютный путь.
        dirty = json.loads(json.dumps(golden[0]))
        dirty["id"] = "r9-000000000096"
        dirty["messages"][2]["content"] += ' sk-ABCDEFGHIJKLMNOPQRSTUVWX /home/owner/private/data'
        privacy = privacy_report(train, [dirty])
        checks.append(("мутант secret/path: privacy_fail", privacy["privacy_fail"]))
        # Мутант 5: выдуманный step.
        invented = json.loads(json.dumps(golden[0]))
        invented["id"] = "r9-000000000095"
        answer = json.loads(invented["messages"][2]["content"])
        answer["assumptions"].append("шаг step:invented-999 учтён")
        invented["messages"][2]["content"] = json.dumps(answer, ensure_ascii=False)
        prov = provenance_report(train, [invented], root, 10, 1337)
        checks.append(
            ("мутант invented step: provenance_fail", prov["provenance_fail"])
        )
        # Чистая пара проходит провенанс.
        prov_clean = provenance_report(train, golden, root, 4, 1337)
        checks.append(("clean: provenance_fail=False", not prov_clean["provenance_fail"]))
        # Детерминизм на одинаковых файлах.
        train_path = root / "train.jsonl"
        golden_path = root / "golden.jsonl"
        train_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n",
            encoding="utf-8",
        )
        golden_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in golden) + "\n",
            encoding="utf-8",
        )
        det = determinism_report(train_path, golden_path, None, train_path, golden_path, None)
        checks.append(("determinism: одинаковые байты", det["data_byte_equal"] is True))
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"  {'OK ' if ok else 'FAIL'} {name}")
    print(f"selftest: {len(checks) - len(failed)}/{len(checks)}")
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A4 — независимый состязательный аудит ролевого SFT-датасета"
    )
    parser.add_argument("--train", help="train.jsonl")
    parser.add_argument("--golden", help="golden.jsonl")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="аудит одного train-файла (приватность/провенанс/обрезка compact-v1)",
    )
    parser.add_argument("--repo", default=".", help="корень репозитория (для meta.source)")
    parser.add_argument(
        "--ngram",
        type=int,
        action="append",
        default=None,
        help="длина словарного окна; можно несколько (по умолчанию 12 и 13)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=DEFAULT_SAMPLE,
        help="объём детерминированной выборки провенанса",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--card", help="card.json производителя для сверки")
    parser.add_argument("--second-train", help="повторная сборка train для детерминизма")
    parser.add_argument("--second-golden", help="повторная сборка golden")
    parser.add_argument("--second-card", help="повторная карточка")
    parser.add_argument(
        "--cross-train",
        help="чужой train (другой снапшот) для кросс-проверки утечки golden",
    )
    parser.add_argument("--snapshot", help="каталог снапшота слоя раскладки")
    parser.add_argument(
        "--negative-test",
        action="store_true",
        help="портить 1 байт копии снапшота и требовать FAIL у --verify",
    )
    parser.add_argument(
        "--prior-delta-pp",
        type=float,
        default=DEFAULT_PRIOR_DELTA_PP,
        help="порог расхождения долей, п.п.",
    )
    parser.add_argument("--ref-blocked-train", type=float, default=None)
    parser.add_argument("--ref-blocked-golden", type=float, default=None)
    parser.add_argument(
        "--split-bias-n",
        type=int,
        default=0,
        help="повторить генерацию R9 на N записях и показать смещение стражи 12-грамм",
    )
    parser.add_argument("--golden-frac", type=float, default=0.10)
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.train:
        print("check_dataset_adversarial: нужен --train", file=sys.stderr)
        return 2
    if args.train_only:
        try:
            train, errors = load_jsonl(Path(args.train).expanduser())
        except CannotCheck as exc:
            print(f"check_dataset_adversarial: {exc}", file=sys.stderr)
            return 2
        if errors or not train:
            print(
                f"check_dataset_adversarial: битые/пустые строки: {len(errors)}",
                file=sys.stderr,
            )
            return 2
        report = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "train_only",
            "inputs": {
                "train": str(Path(args.train).expanduser()),
                "train_records": len(train),
                "train_sha256": sha256_bytes(Path(args.train).expanduser().read_bytes()),
                "repo": str(Path(args.repo).expanduser().resolve()),
            },
            "train_only": train_only_report(
                train, Path(args.repo).expanduser().resolve(), args.sample, args.seed
            ),
        }
        report["verdict"] = {
            "status": "fail" if report["train_only"]["fail"] else "pass",
            "hard_fail": report["train_only"]["fail"],
        }
        if not args.quiet:
            block = report["train_only"]
            print(
                f"A4 train-only: n={block['n']} formats={block['format_counts']} "
                f"status={block['status_counts']}"
            )
            print(
                "  provenance: source_missing={} refs={} refs_not_prompt={} "
                "refs_not_source={} oracle_mismatch={} fact_source={}".format(
                    block["source_missing"], block["step_refs"],
                    block["refs_not_in_prompt"], block["refs_not_in_source"],
                    block["oracle_mismatches"], block["fact_source_records"],
                )
            )
            compact = block["compact_truncation"]
            print(
                "  compact: truncated={} hidden_steps={} oracle_mismatch={} "
                "refs_not_shown={}".format(
                    compact["records"], compact["hidden_steps"],
                    compact["oracle_mismatches"],
                    compact["records_with_refs_not_shown"],
                )
            )
            print(
                "  labels: duplicate_user_groups={} conflict_groups={} "
                "conflict_records={}".format(
                    block["duplicate_user_groups"],
                    block["label_conflict_groups"],
                    block["label_conflict_records"],
                )
            )
            print(f"  privacy: fail={block['privacy']['privacy_fail']}")
            print(f"  VERDICT: {report['verdict']['status']}")
        if args.json_path:
            Path(args.json_path).write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return 1 if report["verdict"]["hard_fail"] else 0
    if not args.golden:
        print("check_dataset_adversarial: нужны --train и --golden", file=sys.stderr)
        return 2
    if args.ngram is None:
        args.ngram = list(DEFAULT_NGRAMS)
    try:
        report = build_report(args)
    except CannotCheck as exc:
        print(f"check_dataset_adversarial: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print_human(report)
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    if report["verdict"]["hard_fail"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
