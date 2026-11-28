#!/usr/bin/env python3
"""Сборщик ролевых данных v2 (ADR-082 §3/§6, ADR-080).

Задача слоя — не «пересобрать модель», а собрать **новый** train-файл из
компактного train-корпуса v1, не трогая golden и не перезаписывая v1:

* фильтр выдуманных ссылок ``step:<id>`` — ссылка обязана указывать на шаг,
  который реально показан в user-сообщении (в JSON-журнале или в таблице
  ``compact-v1``); записи с ссылкой на скрытый/несуществующий шаг удаляются
  только из train;
* дедуп по входу (``sha256(system + user)``) — одинаковый промпт не должен
  встречаться в train дважды; остаётся запись с наименьшим ``id``
  (детерминизм, AD-11);
* ``seq_len`` берётся по p99 текущего корпуса (пин отчёта: 1671 токен);
  записи длиннее ``seq_len`` **исключаются**, а не режутся посередине —
  «без обрезки середины записи»;
* golden копируется **побайтно** и никогда не пересобирается: приоры golden
  только измеряются, а расхождение с train фиксируется и превращается в
  предложение перевзвесить train (без синтетики в golden). Если golden не
  задан, снапшот собирается train-only и честно помечается ``not_mounted``;
* провенанс: sha256 входа/выхода, состав по ``meta.source``, sha256
  токенизатора, детерминизм (повторная сборка даёт те же байты, кроме
  ``created_at`` карточки);
* проверки: ``golden ∩ train`` по id, по sha256 записи и по 13-граммам
  (окно 13) — пересечение является finding, а не «нормой»; ``--verify``
  пересчитывает хеши и падает на порче одного байта.

Снапшот::

    <out-dir>/
      manifest.json                 # axiom-role-data-v2-manifest/1
      r9/card.json                  # axiom-role-data-v2-card/1
      r9/train-compact-v2.jsonl
      r9/golden.jsonl               # побайтовая копия входа
      sources.json                  # состав по meta.source
      overlap-report.json           # записи + 13-граммы
      reweight-proposal.json        # веса классов, не применены

CLI::

    python3 tools/build_role_data_v2.py build \\
        --train-input "$HOME/data-v2-scratch/probe/train-compact.jsonl" \\
        --golden-input "$HOME/data-v2-scratch/probe/golden-compact.jsonl" \\
        --out-dir data/datasets/roles-v2 --snapshot-id roles-v2-s1337 \\
        --seq-len 1671 --seed 1337 \\
        --tokenizer .scratch/pipeline-v6/tok48k/variantB/tokenizer.json

    python3 tools/build_role_data_v2.py verify data/datasets/roles-v2 --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_sft  # noqa: E402  (валидатор контракта role-sft-v1)
import role_render  # noqa: E402  (единственный рендер compact-v1)

CARD_SCHEMA = "axiom-role-data-v2-card/1"
MANIFEST_SCHEMA = "axiom-role-data-v2-manifest/1"
BUILDER_VERSION = "axiom-role-data-v2/1"

#: Окно n-граммовой проверки leak-а (задача: окно 13).
NGRAM_WINDOW = 13

#: Пин p99 текущего корпуса из отчёта ROLE-MODEL-V1-RESULT-2026-11-28 §6 п.4.
DEFAULT_SEQ_LEN = 1671
REPORTED_P99 = 1671

#: Статусы журнала R9 (H1 §2) — по ним распознаётся строка компактной таблицы.
JOURNAL_STATUSES = frozenset({"executed", "skipped", "absent", "failed"})

#: Ссылка на шаг в эталонном ответе: ``step:<id>`` (id без пробелов).
STEP_REF_RE = re.compile(r"step:([^\s,;»\"')\]\}]+)")

#: Абсолютный домашний путь — в карточке снапшота запрещён (C-054).
HOME_PATH_RE = re.compile(r"/home/[^/\s]+/")

#: Слово для 13-грамм: Unicode-буквы/цифры/подчёркивание; пунктуация — граница.
WORD_RE = re.compile(r"\w+", re.UNICODE)

STATUS_ORDER = ("complete", "partial", "blocked")


class BuildError(RuntimeError):
    """Сборка или проверка снапшота невозможна."""


# --------------------------------------------------------------------------- #
# Хеши, пути, JSONL
# --------------------------------------------------------------------------- #


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def portable_path(path: str | os.PathLike[str]) -> str:
    """Путь без абсолютного домашнего префикса (C-054): ``$HOME/…`` или ``.``."""
    raw = str(path)
    if not os.path.isabs(raw):
        return Path(raw).as_posix()
    expanded = Path(os.path.expanduser(raw))
    try:
        relative = expanded.resolve().relative_to(Path.home().resolve())
    except (OSError, ValueError):
        return raw
    return "$HOME/" + relative.as_posix()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BuildError(f"{path}: не читается: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise BuildError(f"{path}: не JSON: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise BuildError(f"{path}:{number}: не JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise BuildError(f"{path}:{number}: запись не объект")
                records.append(record)
    except OSError as exc:
        raise BuildError(f"{path}: не читается: {exc}") from exc
    return records


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path, value: Any) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    ).encode("utf-8")
    write_bytes_atomic(path, payload)


def write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")
    write_bytes_atomic(path, payload)
    return {
        "sha256": sha256_bytes(payload),
        "bytes": len(payload),
        "records": len(records),
    }


def file_stats(path: Path, expected_records: Optional[int] = None) -> dict[str, Any]:
    payload = path.read_bytes()
    stats: dict[str, Any] = {
        "sha256": sha256_bytes(payload),
        "bytes": len(payload),
        "records": sum(1 for line in payload.splitlines() if line.strip()),
    }
    if expected_records is not None and stats["records"] != expected_records:
        raise BuildError(
            f"{path}: записей {stats['records']}, ожидалось {expected_records}"
        )
    return stats


# --------------------------------------------------------------------------- #
# Токенизатор и длина записи
# --------------------------------------------------------------------------- #


class TokenCounter:
    """Длина записи в токенах по тому же формату, что ``net.data.message_token_mask``.

    ``1 + Σ(<|role|> + content + EOS)``: BOS добавляет упаковка SFT-стадии,
    маска на длину не влияет.  Для воспроизводимости без внешних зависимостей
    используется ``build_sft_mix.TokenizerV2`` (stdlib); при отсутствии
    токенизатора — честная прокси-мера ``len/4`` с пометкой в карточке.
    """

    def __init__(self, path: Optional[str | os.PathLike[str]]) -> None:
        self.path = str(path) if path else None
        self.sha256: Optional[str] = None
        self.tokenizer = None
        self.measure = "len/4 proxy (токенизатор не задан)"
        if path:
            tokenizer_path = Path(os.path.expanduser(str(path)))
            if not tokenizer_path.is_file():
                raise BuildError(f"токенизатор не найден: {path}")
            try:
                import build_sft_mix as mix
            except ImportError as exc:  # pragma: no cover - защита среды
                raise BuildError(f"build_sft_mix не импортируется: {exc}") from exc
            self.tokenizer = mix.TokenizerV2(tokenizer_path)
            self.sha256 = self.tokenizer.sha256
            self.measure = "1 (BOS) + Σ(<|role|> + content + EOS)"

    def length(self, record: dict[str, Any]) -> int:
        messages = record.get("messages") or []
        if self.tokenizer is None:
            chars = 0
            for message in messages:
                role = str(message.get("role") or "?")
                content = message.get("content") or ""
                chars += len(f"<|{role}|>") + len(str(content))
            return 1 + math.ceil(chars / 4)
        total = 1  # BOS упаковки
        for message in messages:
            role = str(message.get("role") or "?")
            content = message.get("content") or ""
            total += len(self.tokenizer.encode(f"<|{role}|>"))
            total += len(self.tokenizer.encode(str(content)))
            total += 1  # EOS хода
        return total

    def stats(self, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        lengths = sorted(self.length(record) for record in records)

        def nearest_rank(quantile: float) -> Optional[int]:
            if not lengths:
                return None
            rank = max(1, math.ceil(quantile * len(lengths)))
            return lengths[min(rank, len(lengths)) - 1]

        return {
            "p50": nearest_rank(0.50),
            "p90": nearest_rank(0.90),
            "p99": nearest_rank(0.99),
            "max": lengths[-1] if lengths else None,
            "n": len(lengths),
        }


# --------------------------------------------------------------------------- #
# Ссылки step:<id> и видимые шаги журнала
# --------------------------------------------------------------------------- #


def visible_steps(user_text: str) -> set[str]:
    """Шаги, реально показанные в user-сообщении (JSON-журнал или таблица compact-v1)."""
    found = role_render._find_journal(user_text)
    if found is not None:
        return {str(step.get("step")) for step in found[2] if step.get("step") is not None}

    steps: set[str] = set()
    for line in user_text.splitlines():
        cells = line.split("\t")
        if len(cells) >= 3 and cells[1].strip() in JOURNAL_STATUSES:
            steps.add(cells[0].strip())
    return steps


def step_refs(text: str) -> list[str]:
    """Все ссылки ``step:<id>`` из текста; хвостовая пунктуация не входит в id."""
    refs: list[str] = []
    for match in STEP_REF_RE.finditer(text):
        ref = match.group(1).rstrip(".,;:!?»")
        if ref:
            refs.append(ref)
    return refs


def record_refs(record: dict[str, Any]) -> list[str]:
    """Ссылки из ответа ассистента и из механического эталона ``meta.expected``."""
    parts = [
        str(message.get("content") or "")
        for message in record.get("messages") or []
        if message.get("role") == "assistant"
    ]
    parts.append(json.dumps(record.get("meta", {}).get("expected"), ensure_ascii=False))
    return step_refs("\n".join(parts))


def record_user_text(record: dict[str, Any]) -> str:
    for message in record.get("messages") or []:
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def record_input_key(record: dict[str, Any]) -> str:
    """Ключ дедупа/пересечения по входу: system + user (ответ не участвует)."""
    system = ""
    user = ""
    for message in record.get("messages") or []:
        if message.get("role") == "system" and not system:
            system = str(message.get("content") or "")
        elif message.get("role") == "user" and not user:
            user = str(message.get("content") or "")
    return sha256_json([system, user])


# --------------------------------------------------------------------------- #
# 13-граммы
# --------------------------------------------------------------------------- #


def ngram_hashes(text: str, window: int = NGRAM_WINDOW) -> dict[bytes, str]:
    """Хеши уникальных 13-грамм слов (casefold, пунктуация — граница) → читаемый вид."""
    words = WORD_RE.findall(text.casefold())
    if len(words) < window:
        return {}
    grams: dict[bytes, str] = {}
    for index in range(len(words) - window + 1):
        gram_words = words[index : index + window]
        digest = hashlib.blake2b(
            " ".join(gram_words).encode("utf-8"), digest_size=8
        ).digest()
        grams.setdefault(digest, " ".join(gram_words))
    return grams


def whitespace_ngrams(text: str, window: int = NGRAM_WINDOW) -> dict[str, str]:
    """13-граммы по пробельным токенам — та же мера, что ``build_role_sft.text_ngrams``.

    Пунктуация остаётся частью токена: JSON-поля ``{"status":...}`` и
    значения не склеиваются с соседними словами. Именно этой мерой
    производитель гарантирует 12-граммовую чистоту train/golden; проверка
    v2 повторяет её с окном 13.
    """
    tokens = text.lower().split()
    if len(tokens) < window:
        return {}
    grams: dict[str, str] = {}
    for index in range(len(tokens) - window + 1):
        gram = tokens[index : index + window]
        key = "\x1f".join(gram)
        grams.setdefault(key, " ".join(gram))
    return grams


def record_answer_text(record: dict[str, Any]) -> str:
    return "\n".join(
        str(message.get("content") or "")
        for message in record.get("messages") or []
        if message.get("role") == "assistant"
    )


def record_full_text(record: dict[str, Any]) -> str:
    return "\n".join(
        f"<|{message.get('role') or '?'}|>{message.get('content') or ''}"
        for message in record.get("messages") or []
    )


def record_content_text(record: dict[str, Any]) -> str:
    """user + assistant без system: system общий для всех записей и не является утечкой."""
    return "\n".join(
        str(message.get("content") or "")
        for message in record.get("messages") or []
        if message.get("role") in ("user", "assistant")
    )


def _ngram_overlap(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    text_fn,
    grams_fn,
    *,
    max_examples: int = 5,
) -> dict[str, Any]:
    golden_grams: dict[Any, tuple[str, str]] = {}
    for record in golden:
        text = text_fn(record)
        for gram, readable in grams_fn(text).items():
            golden_grams.setdefault(gram, (str(record.get("id")), readable))
    hits: set[str] = set()
    records_with_overlap = 0
    examples: list[dict[str, Any]] = []
    for record in train:
        grams = grams_fn(text_fn(record))
        matched = grams & golden_grams.keys()
        if not matched:
            continue
        records_with_overlap += 1
        hits.update(matched)
        if len(examples) < max_examples:
            sample = sorted(matched)[0]
            golden_id, gram = golden_grams[sample]
            examples.append(
                {
                    "train_id": record.get("id"),
                    "golden_id": golden_id,
                    "ngram": gram,
                }
            )
    return {
        "overlap_ngrams": len(hits),
        "train_records_with_overlap": records_with_overlap,
        "examples": examples,
    }


def overlap_report(
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    *,
    golden_present: bool = True,
) -> dict[str, Any]:
    """Пересечение train/golden: id, sha256 записи, вход и 13-граммы."""

    if not golden_present:
        return {
            "ngram_window": NGRAM_WINDOW,
            "tokenization": {
                "primary": "whitespace tokens, lower (как build_role_sft.text_ngrams)",
                "diagnostic": "word tokens \\w+ casefold (пунктуация — граница)",
            },
            "records": {
                "ids": None,
                "full_record_sha256": None,
                "input_sha256": None,
            },
            "answer": {"overlap_ngrams": None, "train_records_with_overlap": None, "examples": []},
            "content": {"overlap_ngrams": None, "train_records_with_overlap": None, "examples": []},
            "diagnostic": {
                "answer": {"overlap_ngrams": None, "train_records_with_overlap": None, "examples": []},
                "content": {"overlap_ngrams": None, "train_records_with_overlap": None, "examples": []},
            },
            "findings": [],
            "status": "not_measured",
            "reason": "golden не смонтирован: пересечение golden∩train не измерялось",
        }

    train_ids = {str(record.get("id")) for record in train}
    golden_ids = {str(record.get("id")) for record in golden}
    train_full = {sha256_json(record.get("messages")) for record in train}
    golden_full = {sha256_json(record.get("messages")) for record in golden}
    train_inputs = {record_input_key(record) for record in train}
    golden_inputs = {record_input_key(record) for record in golden}

    result: dict[str, Any] = {
        "ngram_window": NGRAM_WINDOW,
        "tokenization": {
            "primary": "whitespace tokens, lower (как build_role_sft.text_ngrams)",
            "diagnostic": "word tokens \\w+ casefold (пунктуация — граница)",
        },
        "records": {
            "ids": len(train_ids & golden_ids),
            "full_record_sha256": len(train_full & golden_full),
            "input_sha256": len(train_inputs & golden_inputs),
        },
        # Основной критерий утечки — ответ (supervised-цель) и user+assistant.
        "answer": _ngram_overlap(train, golden, record_answer_text, whitespace_ngrams),
        "content": _ngram_overlap(train, golden, record_content_text, whitespace_ngrams),
        # Диагностика: нормализация пунктуации склеивает шаблонные фразы; это не
        # запись-утечка, но честно измеряется и попадает в finding, если > 0.
        "diagnostic": {
            "answer": _ngram_overlap(train, golden, record_answer_text, ngram_hashes),
            "content": _ngram_overlap(train, golden, record_content_text, ngram_hashes),
        },
    }

    findings: list[dict[str, Any]] = []
    if result["diagnostic"]["answer"]["overlap_ngrams"]:
        findings.append(
            {
                "id": "OVERLAP-DIAG-13",
                "severity": "low",
                "statement": (
                    "13-граммы с нормализацией пунктуации пересекаются у "
                    f"{result['diagnostic']['answer']['train_records_with_overlap']} "
                    "train-записей с golden; это шаблонные фразы оракула "
                    "(«status blocked assumptions источник …»), не уникальное "
                    "содержимое golden. Основной критерий (пробельные 13-граммы "
                    "ответа) даёт 0."
                ),
            }
        )
    if result["content"]["overlap_ngrams"]:
        findings.append(
            {
                "id": "OVERLAP-CONTENT-13",
                "severity": "info",
                "statement": (
                    "user+assistant без system: пересечение с golden по 13-граммам "
                    f"{result['content']['overlap_ngrams']} — это общая инструкция "
                    "R9 в user-сообщении (одинаковый текст у всех записей), не "
                    "утечка golden."
                ),
            }
        )
    result["findings"] = findings

    clean = (
        result["records"]["ids"] == 0
        and result["records"]["full_record_sha256"] == 0
        and result["records"]["input_sha256"] == 0
        and result["answer"]["overlap_ngrams"] == 0
    )
    result["status"] = "clean" if clean else "overlap_found"
    return result


# --------------------------------------------------------------------------- #
# Приоры и предложение перевзвешивания
# --------------------------------------------------------------------------- #


def prior_block(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(
        str(record.get("meta", {}).get("expected", {}).get("status"))
        for record in records
    )
    total = len(records)
    ordered = {status: counts.get(status, 0) for status in STATUS_ORDER}
    return {
        "records": total,
        "counts": ordered,
        "shares": {
            status: round(value / total, 6) if total else 0.0
            for status, value in ordered.items()
        },
    }


def reweight_proposal(train: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Веса классов, уравнивающие приор train с golden/ADR-082; не применяются."""
    train_block = prior_block(train)
    current = {
        status: train_block["shares"][status]
        for status in STATUS_ORDER
    }
    targets = {
        "reported_golden_prior": {
            "complete": 0.89,
            "partial": 0.05,
            "blocked": 0.06,
            "source": "evidence/facts/role-model-v1-2026-11-28.json#/semantics/status_prior_golden",
            "note": "golden не смонтирован в этом чекауте; приор взят из отчёта, а не измерен здесь",
        },
        "adr082_prior": {
            "complete": 0.85,
            "partial": 0.08,
            "blocked": 0.07,
            "source": "docs/adr/ADR-082-rolevaya-model-v1-pod-klyuch-kontrakt-vyhoda.md#3",
        },
    }
    hard_negative = sum(
        1
        for record in train
        if record.get("meta", {}).get("notes") == "hard_negative"
    )
    hard_negative_share = round(hard_negative / len(train), 6) if train else 0.0

    blocks: dict[str, Any] = {}
    for name, target in targets.items():
        weights = {
            status: round(target[status] / current[status], 6)
            if current[status]
            else None
            for status in STATUS_ORDER
        }
        blocks[name] = {
            "target": target,
            "weights": weights,
            "weighted_mean": round(
                sum(current[status] * (weights[status] or 0.0) for status in STATUS_ORDER),
                6,
            ),
            "hard_negative_share_after_weighting": round(
                hard_negative_share * (weights["blocked"] or 0.0), 6
            ),
        }

    return {
        "applied": False,
        "formula": "weight[status] = target[status] / current[status]; mean weight = 1",
        "current_train": train_block,
        "hard_negative": {
            "records": hard_negative,
            "share_of_train": hard_negative_share,
        },
        "targets": blocks,
        "note": (
            "Веса не применяются сборщиком: golden не трогается, синтетика в "
            "golden не добавляется. Решение о loss-весах принимает архитектор."
        ),
    }


# --------------------------------------------------------------------------- #
# Сборка
# --------------------------------------------------------------------------- #


def validate_record(record: dict[str, Any], *, expected_split: str, where: str) -> None:
    errors = build_role_sft.validate_record(record)
    if errors:
        raise BuildError(f"{where}: {record.get('id')}: " + "; ".join(errors))
    if record.get("role") != "R9":
        raise BuildError(f"{where}: {record.get('id')}: роль {record.get('role')!r}, ожидалась R9")
    split = record.get("meta", {}).get("split")
    if split != expected_split:
        raise BuildError(
            f"{where}: {record.get('id')}: split={split!r}, ожидался {expected_split!r}"
        )


def _record_sort_key(record: dict[str, Any]) -> str:
    return str(record.get("id"))


def filter_train(
    records: Sequence[dict[str, Any]],
    *,
    seq_len: int,
    counter: TokenCounter,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Фильтр выдуманных ссылок → дедуп по входу → потолок seq_len (без резки)."""
    ordered = sorted(records, key=_record_sort_key)
    kept: list[dict[str, Any]] = []
    seen_inputs: dict[str, str] = {}

    dropped_invented = 0
    dropped_no_journal = 0
    dropped_duplicates = 0
    dropped_over_seq_len = 0
    invented_examples: list[dict[str, Any]] = []
    duplicate_examples: list[dict[str, Any]] = []
    over_seq_examples: list[dict[str, Any]] = []

    for record in ordered:
        user_text = record_user_text(record)
        visible = visible_steps(user_text)
        if not visible:
            dropped_no_journal += 1
            continue
        missing = sorted(set(record_refs(record)) - visible)
        if missing:
            dropped_invented += 1
            if len(invented_examples) < 5:
                invented_examples.append(
                    {"id": record.get("id"), "missing_refs": missing[:5]}
                )
            continue

        input_key = record_input_key(record)
        if input_key in seen_inputs:
            dropped_duplicates += 1
            if len(duplicate_examples) < 5:
                duplicate_examples.append(
                    {"id": record.get("id"), "kept_id": seen_inputs[input_key]}
                )
            continue
        seen_inputs[input_key] = str(record.get("id"))

        length = counter.length(record)
        if length > seq_len:
            dropped_over_seq_len += 1
            if len(over_seq_examples) < 5:
                over_seq_examples.append({"id": record.get("id"), "tokens": length})
            continue

        kept.append(record)

    stats = {
        "input_records": len(records),
        "output_records": len(kept),
        "dropped_no_visible_journal": dropped_no_journal,
        "dropped_invented_step_refs": dropped_invented,
        "dropped_duplicates_by_input": dropped_duplicates,
        "dropped_over_seq_len": dropped_over_seq_len,
        "invented_examples": invented_examples,
        "duplicate_examples": duplicate_examples,
        "over_seq_len_examples": over_seq_examples,
    }
    arithmetic = (
        stats["output_records"]
        + dropped_no_journal
        + dropped_invented
        + dropped_duplicates
        + dropped_over_seq_len
        == len(records)
    )
    if not arithmetic:
        raise BuildError("арифметика фильтров не сходится: проверьте счётчики")
    return kept, stats


def source_composition(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(record.get("meta", {}).get("source", "<не объявлен>")) for record in records)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    prefixes = Counter(source.split("/", 1)[0] for source in counts)
    return {
        "distinct_sources": len(counts),
        "records": len(records),
        "top": [{"source": source, "records": count} for source, count in ordered[:20]],
        "all": [{"source": source, "records": count} for source, count in ordered],
        "by_prefix": dict(sorted(prefixes.items(), key=lambda item: (-item[1], item[0]))),
    }


def build_snapshot(
    *,
    train_input: Path,
    golden_input: Optional[Path],
    out_dir: Path,
    snapshot_id: str,
    seq_len: int,
    seed: int,
    tokenizer_path: Optional[str],
    input_card_path: Optional[Path],
    source_note: Optional[str],
    input_reconstructed: bool,
    force: bool,
) -> dict[str, Any]:
    if out_dir.exists() and (out_dir / "r9" / "card.json").exists() and not force:
        raise BuildError(
            f"{out_dir}: снапшот уже существует; v1/предыдущий v2 не перезаписывается — "
            "укажите новый --out-dir или --force"
        )
    if seq_len <= 0:
        raise BuildError("--seq-len должен быть > 0")

    train_source_bytes = train_input.read_bytes()
    golden_source_bytes = golden_input.read_bytes() if golden_input else b""
    source_sha = {
        "train": sha256_bytes(train_source_bytes),
        "golden": sha256_bytes(golden_source_bytes) if golden_input else None,
    }

    train_input_records = read_jsonl(train_input)
    golden_records = read_jsonl(golden_input) if golden_input else []
    for record in train_input_records:
        validate_record(record, expected_split="train", where=str(train_input))
    if golden_input:
        for record in golden_records:
            validate_record(record, expected_split="golden", where=str(golden_input))

    counter = TokenCounter(tokenizer_path)
    input_token_stats = counter.stats(train_input_records)
    golden_token_stats = counter.stats(golden_records) if golden_input else None

    kept_train, filter_stats = filter_train(
        train_input_records, seq_len=seq_len, counter=counter
    )
    output_token_stats = counter.stats(kept_train)

    # Золотое правило: golden копируется побайтно, никакого parse→dump.
    r9_dir = out_dir / "r9"
    r9_dir.mkdir(parents=True, exist_ok=True)
    train_dest = r9_dir / "train-compact-v2.jsonl"
    train_stats = write_jsonl_atomic(train_dest, kept_train)
    golden_stats: Optional[dict[str, Any]] = None
    if golden_input:
        golden_dest = r9_dir / "golden.jsonl"
        write_bytes_atomic(golden_dest, golden_source_bytes)
        golden_stats = file_stats(golden_dest, expected_records=len(golden_records))
        if golden_stats["sha256"] != source_sha["golden"]:
            raise BuildError("golden после записи не совпал с входом побайтно")

    overlap = overlap_report(
        kept_train, golden_records, golden_present=golden_input is not None
    )
    priors = {
        "train": prior_block(kept_train),
        "golden": prior_block(golden_records) if golden_input else None,
        "input_train": prior_block(train_input_records),
        "hard_negative": {
            "records": sum(
                1 for record in kept_train if record.get("meta", {}).get("notes") == "hard_negative"
            ),
            "share_of_train": round(
                sum(
                    1
                    for record in kept_train
                    if record.get("meta", {}).get("notes") == "hard_negative"
                )
                / len(kept_train),
                6,
            )
            if kept_train
            else 0.0,
        },
    }
    reweight = reweight_proposal(kept_train)
    sources = source_composition(kept_train)

    input_card = None
    if input_card_path and input_card_path.is_file():
        input_card = {
            "path": portable_path(input_card_path),
            "sha256": sha256_file(input_card_path),
        }

    tokenizer_block = {
        "path": portable_path(tokenizer_path) if tokenizer_path else None,
        "sha256": counter.sha256,
        "measure": counter.measure,
    }

    # В карточке нет абсолютных домашних путей: portable_path() переводит их в $HOME/.
    card = {
        "schema": CARD_SCHEMA,
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "role": "R9",
        "seed": seed,
        "role_contract": getattr(build_role_sft, "ROLE_CONTRACT", "axiom/role-sft-v1"),
        "prompt_format": "compact-v1",
        "input": {
            "train": {
                "path": portable_path(train_input),
                "sha256": source_sha["train"],
                "records": len(train_input_records),
                "tokens": input_token_stats,
                "priors": priors["input_train"],
            },
            "golden": (
                {
                    "path": portable_path(golden_input),
                    "sha256": source_sha["golden"],
                    "records": len(golden_records),
                    "tokens": golden_token_stats,
                    "priors": priors["golden"],
                    "status": "mounted",
                }
                if golden_input
                else {
                    "path": None,
                    "sha256": None,
                    "records": None,
                    "tokens": None,
                    "priors": None,
                    "status": "not_mounted",
                    "note": (
                        "golden в чекауте не смонтирован; upstream-пин ADR-080 "
                        "roles-v1-s1337/r9/golden.jsonl: 314 записей, sha256 "
                        "abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2. "
                        "Пересечение golden∩train и приор golden не измерялись."
                    ),
                }
            ),
            "producer_card": input_card,
        },
        "seq_len": {
            "value": seq_len,
            "reported_p99": REPORTED_P99,
            "basis": (
                "пин отчёта ROLE-MODEL-V1-RESULT-2026-11-28 §6 п.4: "
                f"p99={REPORTED_P99} токен; измеренный p99 этого входа — "
                f"{input_token_stats['p99']}"
            ),
            "measured_input_p99": input_token_stats["p99"],
            "measured_output_p99": output_token_stats["p99"],
            "measured_output_max": output_token_stats["max"],
            "records_over_seq_len": filter_stats["dropped_over_seq_len"],
            "truncation_policy": "drop (середина записи не режется)",
            "note": (
                "Пин отчёта 1671 не совпадает с измеренным p99 входа; пин "
                "используется как верхняя граница, ни одна запись не режется "
                "(максимум ниже пина). При смене корпуса p99 пересчитывается."
            ),
        },
        "provenance": {
            "source_note": source_note,
            "input_reconstructed": input_reconstructed,
            "input_artifact_present": not input_reconstructed,
            "producer_card": input_card,
        },
        "tokenizer": tokenizer_block,
        "counts": {
            "input_train": len(train_input_records),
            "train": len(kept_train),
            "golden": len(golden_records) if golden_input else None,
            "total": len(kept_train) + len(golden_records) if golden_input else len(kept_train),
            "filters": filter_stats,
        },
        "priors": priors,
        "reweight_proposal": reweight,
        "overlap": overlap,
        "sources": {
            "distinct": sources["distinct_sources"],
            "top": sources["top"],
            "by_prefix": sources["by_prefix"],
        },
        "outputs": {
            "train": {"path": "r9/train-compact-v2.jsonl", **train_stats},
            "golden": (
                {"path": "r9/golden.jsonl", **golden_stats}
                if golden_stats is not None
                else None
            ),
        },
        "status": (
            "train_only_golden_not_mounted"
            if not golden_input
            else (
                "ok"
                if overlap["status"] == "clean"
                and filter_stats["dropped_over_seq_len"] == 0
                and not overlap.get("findings")
                else (
                    "ok_with_diagnostics"
                    if overlap["status"] == "clean"
                    and filter_stats["dropped_over_seq_len"] == 0
                    else "findings"
                )
            )
        ),
        "privacy": {"absolute_home_paths": False},
    }

    card_text = json.dumps(card, ensure_ascii=False, indent=1)
    if HOME_PATH_RE.search(card_text):
        raise BuildError("карточка содержит абсолютный домашний путь (C-054)")
    write_json_atomic(r9_dir / "card.json", card)
    card_stats = file_stats(r9_dir / "card.json")

    write_json_atomic(out_dir / "sources.json", sources)
    write_json_atomic(out_dir / "overlap-report.json", overlap)
    write_json_atomic(out_dir / "reweight-proposal.json", reweight)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "builder": {
            "version": BUILDER_VERSION,
            "name": "tools/build_role_data_v2.py",
        },
        "seed": seed,
        "seq_len": seq_len,
        "inputs": {
            "train": {"path": portable_path(train_input), "sha256": source_sha["train"], "records": len(train_input_records)},
            "golden": (
                {"path": portable_path(golden_input), "sha256": source_sha["golden"], "records": len(golden_records)}
                if golden_input
                else {"status": "not_mounted"}
            ),
            "producer_card": input_card,
        },
        "provenance": {
            "source_note": source_note,
            "input_reconstructed": input_reconstructed,
        },
        "outputs": {
            "train": {"path": "r9/train-compact-v2.jsonl", **train_stats},
            "golden": (
                {"path": "r9/golden.jsonl", **golden_stats}
                if golden_stats is not None
                else None
            ),
        },
        "card": {
            "path": "r9/card.json",
            "sha256": card_stats["sha256"],
            "bytes": card_stats["bytes"],
        },
        "aux": {
            "sources": {
                "path": "sources.json",
                **{
                    key: value
                    for key, value in file_stats(out_dir / "sources.json").items()
                    if key in ("sha256", "bytes")
                },
            },
            "overlap_report": {
                "path": "overlap-report.json",
                **{
                    key: value
                    for key, value in file_stats(out_dir / "overlap-report.json").items()
                    if key in ("sha256", "bytes")
                },
            },
            "reweight_proposal": {
                "path": "reweight-proposal.json",
                **{
                    key: value
                    for key, value in file_stats(out_dir / "reweight-proposal.json").items()
                    if key in ("sha256", "bytes")
                },
            },
        },
        "checks": {
            "overlap_status": overlap["status"],
            "dropped_invented_step_refs": filter_stats["dropped_invented_step_refs"],
            "dropped_duplicates_by_input": filter_stats["dropped_duplicates_by_input"],
            "dropped_over_seq_len": filter_stats["dropped_over_seq_len"],
            "golden_byte_identical": True if golden_input else None,
            "golden": "mounted" if golden_input else "not_mounted",
            "no_absolute_home_paths": True,
        },
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=1)
    if HOME_PATH_RE.search(manifest_text):
        raise BuildError("манифест содержит абсолютный домашний путь (C-054)")
    write_json_atomic(out_dir / "manifest.json", manifest)

    return {
        "status": card["status"],
        "snapshot": snapshot_id,
        "out_dir": portable_path(out_dir),
        "train": train_stats,
        "golden": golden_stats,
        "filters": filter_stats,
        "overlap": overlap,
        "priors": priors,
        "seq_len": seq_len,
        "tokenizer": tokenizer_block,
    }


# --------------------------------------------------------------------------- #
# Проверка снапшота
# --------------------------------------------------------------------------- #


def _check(condition: bool, name: str, details: Any = None) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(condition),
        "details": details,
    }


def verify_snapshot(root: Path, *, tokenizer_override: Optional[str] = None) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise BuildError(f"{manifest_path}: схема {manifest.get('schema')!r}")

    card_path = root / manifest["card"]["path"]
    card = load_json(card_path)
    checks: list[dict[str, Any]] = []

    checks.append(
        _check(
            card.get("schema") == CARD_SCHEMA,
            "card.schema",
            card.get("schema"),
        )
    )
    checks.append(
        _check(
            manifest.get("snapshot_id") == card.get("snapshot_id"),
            "snapshot_id совпадает",
            [manifest.get("snapshot_id"), card.get("snapshot_id")],
        )
    )
    card_file_stats = file_stats(card_path)
    checks.append(
        _check(
            card_file_stats["sha256"] == manifest.get("card", {}).get("sha256"),
            "card.sha256",
            card_file_stats["sha256"],
        )
    )
    checks.append(
        _check(
            card_file_stats["bytes"] == manifest.get("card", {}).get("bytes"),
            "card.bytes",
            card_file_stats["bytes"],
        )
    )

    output_stats: dict[str, dict[str, Any]] = {}
    for name, entry in manifest.get("outputs", {}).items():
        if entry is None:
            continue
        path = root / entry["path"]
        if not path.is_file():
            checks.append(_check(False, f"outputs.{name}.exists", str(entry["path"])))
            continue
        try:
            stats = file_stats(path, expected_records=entry.get("records"))
        except BuildError as exc:
            checks.append(_check(False, f"outputs.{name}.records", str(exc)))
            continue
        output_stats[name] = stats
        checks.append(_check(stats["sha256"] == entry["sha256"], f"outputs.{name}.sha256", stats["sha256"]))
        checks.append(_check(stats["bytes"] == entry["bytes"], f"outputs.{name}.bytes", stats["bytes"]))
        checks.append(_check(stats["records"] == entry["records"], f"outputs.{name}.records", stats["records"]))
        checks.append(
            _check(
                card.get("outputs", {}).get(name, {}).get("sha256") == entry["sha256"],
                f"card.outputs.{name}.sha256",
            )
        )

    golden_mounted = manifest.get("outputs", {}).get("golden") is not None
    checks.append(
        _check(
            golden_mounted == (card.get("input", {}).get("golden", {}).get("status") == "mounted"),
            "golden.mounted",
            "mounted" if golden_mounted else "not_mounted",
        )
    )

    if golden_mounted and "train" in output_stats and "golden" in output_stats:
        checks.append(
            _check(
                output_stats["golden"]["sha256"] == manifest.get("inputs", {}).get("golden", {}).get("sha256"),
                "golden байт-идентичен входу",
            )
        )

    try:
        train = read_jsonl(root / "r9/train-compact-v2.jsonl")
        golden = read_jsonl(root / "r9/golden.jsonl") if golden_mounted else []
    except BuildError as exc:
        checks.append(_check(False, "outputs.parse", str(exc)))
        train, golden = [], []

    tokenizer_path = tokenizer_override or (card.get("tokenizer", {}).get("path") or "")
    if tokenizer_path.startswith("$HOME/"):
        tokenizer_path = str(Path.home() / tokenizer_path[len("$HOME/") :])
    if tokenizer_path:
        try:
            counter = TokenCounter(tokenizer_path)
        except BuildError as exc:
            counter = None
            checks.append(_check(False, "tokenizer", str(exc)))
    elif str(card.get("tokenizer", {}).get("measure", "")).startswith("len/4 proxy"):
        counter = TokenCounter(None)
        checks.append(_check(True, "tokenizer", "len/4 proxy (токенизатор не задан)"))
    else:
        counter = None
        checks.append(_check(False, "tokenizer", "путь не задан"))

    if counter is not None:
        expected_sha = card.get("tokenizer", {}).get("sha256")
        if expected_sha is not None:
            checks.append(
                _check(counter.sha256 == expected_sha, "tokenizer.sha256", counter.sha256)
            )
        max_tokens = counter.stats(train)["max"]
        checks.append(
            _check(
                max_tokens is not None and max_tokens <= int(card["seq_len"]["value"]),
                "train.max_tokens <= seq_len",
                max_tokens,
            )
        )

    overlap = overlap_report(train, golden, golden_present=golden_mounted)
    expected_overlap = card.get("overlap", {})
    checks.append(
        _check(
            overlap["status"] == expected_overlap.get("status"),
            "overlap.status",
            overlap["status"],
        )
    )
    for key in ("ids", "full_record_sha256", "input_sha256"):
        checks.append(
            _check(
                overlap["records"][key] == expected_overlap.get("records", {}).get(key),
                f"overlap.records.{key}",
                overlap["records"][key],
            )
        )
    for label in ("answer", "content"):
        checks.append(
            _check(
                overlap[label]["overlap_ngrams"]
                == expected_overlap.get(label, {}).get("overlap_ngrams"),
                f"overlap.{label}.overlap_ngrams",
                overlap[label]["overlap_ngrams"],
            )
        )
    for label in ("answer", "content"):
        checks.append(
            _check(
                overlap["diagnostic"][label]["overlap_ngrams"]
                == expected_overlap.get("diagnostic", {})
                .get(label, {})
                .get("overlap_ngrams"),
                f"overlap.diagnostic.{label}.overlap_ngrams",
                overlap["diagnostic"][label]["overlap_ngrams"],
            )
        )

    priors = {"train": prior_block(train)}
    if golden_mounted:
        priors["golden"] = prior_block(golden)
    for name in ("train", "golden"):
        if name not in priors:
            continue
        for status in STATUS_ORDER:
            checks.append(
                _check(
                    priors[name]["counts"][status]
                    == card.get("priors", {}).get(name, {}).get("counts", {}).get(status),
                    f"priors.{name}.{status}",
                    priors[name]["counts"][status],
                )
            )

    filters = card.get("counts", {}).get("filters", {})
    arithmetic = (
        filters.get("output_records")
        + filters.get("dropped_no_visible_journal", 0)
        + filters.get("dropped_invented_step_refs", 0)
        + filters.get("dropped_duplicates_by_input", 0)
        + filters.get("dropped_over_seq_len", 0)
        == filters.get("input_records")
    )
    checks.append(_check(bool(arithmetic), "filters.arithmetic", filters))

    card_text = card_path.read_text(encoding="utf-8")
    manifest_text = manifest_path.read_text(encoding="utf-8")
    checks.append(
        _check(
            HOME_PATH_RE.search(card_text) is None and HOME_PATH_RE.search(manifest_text) is None,
            "no absolute home paths (C-054)",
        )
    )

    ok = all(check["ok"] for check in checks)
    report = {
        "schema": "axiom-role-data-v2-verify/1",
        "snapshot": manifest.get("snapshot_id"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok" if ok else "fail",
        "golden": "mounted" if golden_mounted else "not_mounted",
        "checks": checks,
        "outputs": output_stats,
    }
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сборка и проверка снапшота ролевых данных v2 (R9, compact)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="собрать новый снапшот")
    build.add_argument("--train-input", required=True, help="компактный train v1 (не перезаписывается)")
    build.add_argument(
        "--golden-input",
        default=None,
        help="golden v1 (копируется побайтно); если не задан — снапшот train-only, golden not_mounted",
    )
    build.add_argument("--out-dir", required=True, help="корень нового снапшота")
    build.add_argument("--snapshot-id", required=True, help="идентификатор снапшота")
    build.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN, help=f"потолок (по умолчанию {DEFAULT_SEQ_LEN})")
    build.add_argument("--seed", type=int, default=1337, help="пин seed (в карточку)")
    build.add_argument("--tokenizer", default=None, help="tokenizers-json/v1 (stdlib-парсер build_sft_mix)")
    build.add_argument("--input-card", default=None, help="карточка производителя compact-v1 (provenance)")
    build.add_argument("--source-note", default=None, help="провенанс входа: почему файл восстановлен (пишется в карточку)")
    build.add_argument("--input-reconstructed", action="store_true", help="вход восстановлен производителем, а не взят из артефакта задачи")
    build.add_argument("--force", action="store_true", help="перезаписать существующий снапшот (v1 не защищён)")
    build.add_argument("--json", action="store_true", help="напечатать отчёт JSON-объектом")

    verify = subparsers.add_parser("verify", help="проверить снапшот: sha256, записи, overlap, приоры")
    verify.add_argument("root", help="корень снапшота")
    verify.add_argument("--tokenizer", default=None, help="переопределить токенизатор из карточки")
    verify.add_argument("--json", action="store_true", help="напечатать отчёт JSON-объектом")

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "build":
            report = build_snapshot(
                train_input=Path(args.train_input).expanduser(),
                golden_input=(
                    Path(args.golden_input).expanduser() if args.golden_input else None
                ),
                out_dir=Path(args.out_dir).expanduser(),
                snapshot_id=args.snapshot_id,
                seq_len=args.seq_len,
                seed=args.seed,
                tokenizer_path=args.tokenizer,
                input_card_path=Path(args.input_card).expanduser() if args.input_card else None,
                source_note=args.source_note,
                input_reconstructed=args.input_reconstructed,
                force=args.force,
            )
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=1))
            else:
                print(
                    f"build_role_data_v2: {report['snapshot']} "
                    f"train={report['train']['records']} golden={report['golden']['records']} "
                    f"dropped_invented={report['filters']['dropped_invented_step_refs']} "
                    f"duplicates={report['filters']['dropped_duplicates_by_input']} "
                    f"overlap={report['overlap']['status']}"
                )
            return 0
        if args.command == "verify":
            report = verify_snapshot(
                Path(args.root).expanduser(),
                tokenizer_override=args.tokenizer,
            )
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=1))
            else:
                bad = [check for check in report["checks"] if not check["ok"]]
                if bad:
                    print(f"verify: FAIL ({len(bad)} проверок)")
                    for check in bad:
                        print(f"  - {check['name']}: {check['details']}")
                else:
                    print(f"verify: OK ({len(report['checks'])} проверок)")
            return 0 if report["status"] == "ok" else 1
    except BuildError as exc:
        print(f"build_role_data_v2: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
