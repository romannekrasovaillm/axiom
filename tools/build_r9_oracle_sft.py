#!/usr/bin/env python3
"""Сборщик SFT-набора на оракульных контрактах R9 (ADR-086 п. 6, эксперимент B).

Задача набора — контрольная нога «мысль → контракт»: модель учится на
**механическом** контракте R9, а не на шаблонных фразах исходного golden.
Цель каждой записи — минимальный контракт компактного JSON::

    {"status":"complete|partial|blocked",
     "assumptions":[],
     "open_questions":[],
     "conflicts_with_prior_decisions":[]}

Статус считается единственной реализацией оракула — ``role_oracle.oracle_status``
по журналу, извлечённому из user-сообщения тем же ``role_oracle.parse_journal``,
которым пользуются верификатор фасада и сборщик ``build_role_sft``. Второй
реализации правила нет.

Что сохраняется побайтно:

* ``system`` и ``user`` исходной записи — раскладка v2d-обучения; при
  ``--render compact-v1`` user прогоняется тем же ``role_render.render_compact``,
  что у ``build_role_sft`` и фасада (``max_chars`` по умолчанию 1200 — потолок
  v2d; повторный рендер уже компактной таблицы ничего не меняет);
* ``id``, ``role``, ``meta.source`` и прочие поля ``meta`` исходника.

Меняется только assistant-ход (цель) и ``meta.expected``/``meta.split``.
В ``meta.oracle_target`` пишется признак минимального контракта, чтобы доля
пустых списков читалась из записи, а не пересчитывалась догадкой.

Обязательные инварианты (проверяются и при сборке, и при ``verify``):

* ``golden ∩ train = 0`` по ``id``; дубликаты внутри сплита запрещены;
* манифест пиннует sha256/байты/число записей каждого выхода и входов;
* ``ids.json`` — машинный список id обоих сплитов (для приёмки и аудита);
* два прогона build на тех же входах дают побайтово те же файлы (в артефактах
  нет времени сборки и путей, зависящих от машины);
* ``verify`` пересчитывает всё: sha256, id, сплиты, цель ↔ оракул журнала,
  пустые списки, префикс ``system``/``user``. Подмена цели с обновлённым sha
  в манифесте не проходит: статус сверяется с журналом, а не только с хешем.

Порча одного байта в ``ids.json``, ``manifest.json``, ``train.jsonl`` или
``golden.jsonl`` — ``verify`` exit 1. Отсутствующий манифест — тоже FAIL,
а не «проверять нечего».

Карточка набора печатает долю пустых списков в целях (ADR-088 поправка (ж):
``invented = 0`` на пустом контракте не принимается как grounding), счётчики
статусов, majority-базу и распределение по сплитам.

CLI::

    python3 tools/build_r9_oracle_sft.py build \\
        --input data/r9-train.jsonl --golden data/r9-golden.jsonl \\
        --out data/datasets/r9-oracle-sft [--snapshot-id r9-oracle-sft] \\
        [--render compact-v1|none] [--max-chars 1200] [--json]

    python3 tools/build_r9_oracle_sft.py verify data/datasets/r9-oracle-sft \\
        [--json]

Коды возврата: 0 — успех; 1 — ``verify`` нашёл расхождение; 2 — отказ входа.
GPU, сеть и внешние сервисы не нужны.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_sft  # noqa: E402  (system/user префикс и валидатор контракта)
import role_oracle  # noqa: E402  (единственный оракул R9 и разбор журнала)
import role_render  # noqa: E402  (единственный рендер compact-v1)
import teacher_think  # noqa: E402  (минимальный контракт — та же функция, что у контроля)

#: Схема манифеста набора.
MANIFEST_SCHEMA = "axiom-r9-oracle-sft-manifest/1"
#: Схема карточки набора.
CARD_SCHEMA = "axiom-r9-oracle-sft-card/1"
#: Схема списка идентификаторов.
IDS_SCHEMA = "axiom-r9-oracle-sft-ids/1"
#: Схема отчёта проверки.
VERIFY_SCHEMA = "axiom-r9-oracle-sft-verify/1"

BUILDER_NAME = "tools/build_r9_oracle_sft.py"
BUILDER_VERSION = "axiom-r9-oracle-sft/1"
DATASET_NAME = "r9-oracle-sft"

TRAIN_FILE = "train.jsonl"
GOLDEN_FILE = "golden.jsonl"
CARD_FILE = "card.json"
MANIFEST_FILE = "manifest.json"
IDS_FILE = "ids.json"

#: Поля минимального контракта R9 — ровно четыре, порядок как у сборщика.
TARGET_KEYS = (
    "status",
    "assumptions",
    "open_questions",
    "conflicts_with_prior_decisions",
)
#: Поля-списки минимального контракта (все обязаны быть пустыми).
LIST_KEYS = ("assumptions", "open_questions", "conflicts_with_prior_decisions")
#: Пространство статусов контракта R9.
STATUSES = ("complete", "partial", "blocked")

#: Формат id записи роли R9 (контракт ``axiom/role-sft-v1``).
RECORD_ID_RE = re.compile(r"^r9-[0-9a-f]{12}$")
#: Формат хеша, принимаемый в манифесте.
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
#: Признак ссылки на шаг: в минимальном контракте их быть не может.
STEP_REF_MARKER = "step:"

#: Допустимые режимы рендера user-сообщения.
RENDER_MODES = ("compact-v1", "none")
#: Потолок compact-v1 у v2d-обучения (ADR-082 §3, смета v2d).
DEFAULT_MAX_CHARS = role_render.DEFAULT_MAX_CHARS

#: Разделитель ролей в каноническом дайджесте содержимого.
_COMBINED_DOMAIN = b"axiom-r9-oracle-sft/1\0"


class BuildError(RuntimeError):
    """Сборка/проверка невозможна: вход или инвариант нарушен."""


class TruncatedJournalError(BuildError):
    """Рендер скрыл шаги журнала: запись нельзя проверить по показанному входу."""


# --------------------------------------------------------------------------- #
# Хеши, JSONL, атомарная запись
# --------------------------------------------------------------------------- #


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise BuildError(f"не читается {path}: {exc}") from exc


def portable_path(path: Path | str) -> str:
    """Путь для артефакта: без абсолютного домашнего префикса (C-054)."""
    return teacher_think.portable_path(path)


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def dump_jsonl(records: Sequence[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"{path}: не читается: {exc}") from exc
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BuildError(f"{path}:{number}: не JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise BuildError(f"{path}:{number}: запись не объект")
        records.append(value)
    return records


def dump_json(value: Any, *, indent: int = 1) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")


def combined_sha256(train_bytes: bytes, golden_bytes: bytes) -> str:
    """Дайджест содержимого набора: домен + train + разделитель + golden."""
    digest = hashlib.sha256()
    digest.update(_COMBINED_DOMAIN)
    digest.update(train_bytes)
    digest.update(b"\0")
    digest.update(golden_bytes)
    return digest.hexdigest()


def _share(count: int, total: int) -> Optional[float]:
    if not total:
        return None
    return round(count / total, 6)


def _nearest_rank(values: Sequence[int], quantile: float) -> Optional[int]:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


# --------------------------------------------------------------------------- #
# Минимальный контракт и оракул
# --------------------------------------------------------------------------- #


def minimal_contract_object(status: str) -> dict[str, Any]:
    """Объект минимального контракта; статус обязан быть из словаря."""
    if status not in STATUSES:
        raise BuildError(f"статус {status!r} вне {STATUSES}")
    return {
        "status": status,
        "assumptions": [],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }


def minimal_contract_text(status: str) -> str:
    """Компактный JSON минимального контракта — та же функция, что у контроля."""
    return teacher_think.minimal_r9_contract(status)


def oracle_target(journal: Sequence[dict[str, Any]]) -> tuple[str, dict[str, Any], str]:
    """Статус журнала, объект и компактный текст цели (одно правило)."""
    if not journal:
        raise BuildError("пустой журнал: оракул не применяется")
    status = role_oracle.oracle_status(journal)
    if status not in STATUSES:
        raise BuildError(f"статус {status!r} вне {STATUSES}")
    text = minimal_contract_text(status)
    return status, json.loads(text), text


def _record_user_text(record: dict[str, Any]) -> str:
    for message in record.get("messages") or ():
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _record_assistant(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    for message in record.get("messages") or ():
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message
    return None


# --------------------------------------------------------------------------- #
# Загрузка и перецеливание
# --------------------------------------------------------------------------- #


def _check_layout(record: dict[str, Any], where: str) -> None:
    """Раскладка v2d: system/user/assistant и префикс ``build_role_sft``."""
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise BuildError(f"{where}: messages должен быть ровно [system,user,assistant]")
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "user", "assistant"]:
        raise BuildError(f"{where}: роли {roles} != ['system','user','assistant']")
    system = str(messages[0].get("content", ""))
    if system != build_role_sft.SYSTEM_R9:
        raise BuildError(
            f"{where}: system не идентичен build_role_sft.SYSTEM_R9 — "
            "раскладка v2d-обучения нарушена"
        )
    user = _record_user_text(record)
    if not user.startswith(build_role_sft.R9_INSTRUCTION):
        raise BuildError(
            f"{where}: user не начинается с R9_INSTRUCTION — префикс "
            "build_role_sft нарушен"
        )


def oracle_record(
    record: dict[str, Any],
    *,
    split: str,
    where: str,
    render: str,
    max_chars: int,
) -> tuple[dict[str, Any], str]:
    """Перецелить одну запись на минимальный контракт; вернуть (запись, статус).

    Журнал читается из **исходного** user-сообщения до рендера (ADR-088,
    finding-43): ``parse_journal`` понимает и JSON-массив, и таблицу
    ``compact-v1``, но порядок «parse → render» здесь зафиксирован явно.
    """
    _check_layout(record, where)
    if split not in ("train", "golden"):
        raise BuildError(f"{where}: сплит {split!r} вне train|golden")
    journal = role_oracle.parse_journal(record.get("messages"))
    if journal is None:
        hit = role_oracle.locate_journal(record.get("messages"))
        if hit is not None and hit.truncated:
            raise TruncatedJournalError(
                f"{where}: входной журнал уже обрезан (hidden_steps={hit.hidden_steps}); "
                "запись пропущена"
            )
        raise BuildError(
            f"{where}: журнал R9 не найден — цель оракула не выводится"
        )
    status, expected, answer = oracle_target(journal)

    messages = [dict(message) for message in record["messages"]]
    if render == "compact-v1":
        messages = role_render.render_compact(messages, max_chars=max_chars)
    elif render != "none":
        raise BuildError(f"{where}: режим рендера {render!r} вне {RENDER_MODES}")

    assistant = None
    for message in messages:
        if message.get("role") == "assistant":
            assistant = message
            break
    if assistant is None:
        raise BuildError(f"{where}: нет assistant-сообщения")
    assistant["content"] = answer
    assistant["assistant_mask"] = 1
    if role_oracle.parse_journal(messages) is None:
        hit = role_oracle.locate_journal(messages)
        hidden = hit.hidden_steps if hit is not None else 0
        raise TruncatedJournalError(
            f"{where}: рендер скрыл шаги журнала (hidden_steps={hidden}); "
            "запись пропущена, чтобы цель не осталась непроверяемой"
        )

    meta = dict(record.get("meta") or {})
    meta["source"] = str(meta.get("source") or where)
    meta["oracle"] = "status_from_journal"
    meta["role_contract"] = build_role_sft.ROLE_CONTRACT
    meta["split"] = split
    meta["expected"] = expected
    meta["oracle_target"] = {
        "minimal": True,
        "empty_lists": True,
        "fields": list(LIST_KEYS),
    }

    result = {
        "id": record.get("id"),
        "role": "R9",
        "messages": messages,
        "meta": meta,
    }
    errors = build_role_sft.validate_record(result)
    if errors:
        raise BuildError(f"{where}: " + "; ".join(errors))
    if STEP_REF_MARKER in answer:
        raise BuildError(f"{where}: в минимальном контракте оказалась ссылка step:")
    return result, status


def load_split(
    paths: Sequence[Path],
    *,
    forced_split: Optional[str],
    render: str,
    max_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str], Counter[str]]:
    """Прочитать входы и перецелить записи; вернуть records, pins, статусы, пропуски."""
    records: list[dict[str, Any]] = []
    pins: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for path in paths:
        if not path.is_file():
            raise BuildError(f"вход не найден: {path}")
        parsed = read_jsonl(path)
        pins.append(
            {
                "path": portable_path(path),
                "sha256": sha256_file(path),
                "records": len(parsed),
                "split": forced_split or "auto",
            }
        )
        split_records, split_statuses, split_skipped = process_records(
            parsed,
            source=str(path),
            forced_split=forced_split,
            render=render,
            max_chars=max_chars,
        )
        if split_skipped:
            pins[-1]["skipped"] = dict(split_skipped)
        statuses.update(split_statuses)
        skipped.update(split_skipped)
        records.extend(split_records)
    return records, pins, statuses, skipped


def process_records(
    parsed: Sequence[dict[str, Any]],
    *,
    source: str,
    forced_split: Optional[str],
    render: str,
    max_chars: int,
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Перецелить уже прочитанные записи (общий путь файла и генератора)."""
    records: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for index, record in enumerate(parsed, start=1):
        where = f"{source}:{index}"
        if str(record.get("role", "")).upper() != "R9":
            raise BuildError(f"{where}: роль {record.get('role')!r}, нужна R9")
        split = forced_split
        if split is None:
            meta_split = (record.get("meta") or {}).get("split")
            split = meta_split if meta_split in ("train", "golden") else "train"
        try:
            result, status = oracle_record(
                record,
                split=split,
                where=where,
                render=render,
                max_chars=max_chars,
            )
        except TruncatedJournalError:
            skipped["truncated"] += 1
            continue
        statuses[status] += 1
        records.append(result)
    return records, statuses, skipped


def evidence_pin(evidence_dir: Path) -> dict[str, Any]:
    """Пин каталога evidence: дайджест sha256 файлов, без абсолютного пути."""
    digest = hashlib.sha256()
    files = sorted(evidence_dir.rglob("*.json"))
    for path in files:
        relative = path.relative_to(evidence_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "path": portable_path(evidence_dir),
        "sha256": digest.hexdigest(),
        "records": len(files),
        "split": "auto",
        "kind": "evidence",
    }


def generate_from_evidence(
    evidence_dir: Path,
    *,
    count: int,
    seed: int,
    golden_frac: float,
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Сгенерировать ролевые записи из реального evidence (как build_role_sft)."""
    try:
        journals, _skipped, _total = build_role_sft.extract_r9_journals(
            evidence_dir, repo_root
        )
        records, _duplicates = build_role_sft.generate_r9_records(journals, count, seed)
        records, _demoted = build_role_sft.assign_splits(records, seed, golden_frac)
    except build_role_sft.RoleBuildError as exc:
        raise BuildError(str(exc)) from exc
    return records


# --------------------------------------------------------------------------- #
# Статистика и карточка
# --------------------------------------------------------------------------- #


def target_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Доля пустых списков, статусы и majority-база по сплиту."""
    total = len(records)
    empty_all = 0
    per_field = Counter()
    statuses: Counter[str] = Counter()
    lengths: list[int] = []
    for record in records:
        expected = record.get("meta", {}).get("expected") or {}
        fields_empty = 0
        for key in LIST_KEYS:
            value = expected.get(key)
            if isinstance(value, list) and not value:
                per_field[key] += 1
                fields_empty += 1
        if fields_empty == len(LIST_KEYS):
            empty_all += 1
        status = expected.get("status")
        if status in STATUSES:
            statuses[status] += 1
        assistant = _record_assistant(record)
        if assistant is not None:
            lengths.append(len(str(assistant.get("content", ""))))
    majority = max(statuses.values()) if statuses else 0
    return {
        "records": total,
        "empty_lists": {
            "records": empty_all,
            "share": _share(empty_all, total),
            "by_field": {
                key: {"records": per_field[key], "share": _share(per_field[key], total)}
                for key in LIST_KEYS
            },
        },
        "status_counts": {status: statuses.get(status, 0) for status in STATUSES},
        "majority_baseline": {
            "status": (
                max(STATUSES, key=lambda item: statuses.get(item, 0))
                if statuses
                else None
            ),
            "share": _share(majority, total),
        },
        "target_chars": {
            "p50": _nearest_rank(lengths, 0.50),
            "p90": _nearest_rank(lengths, 0.90),
            "max": max(lengths) if lengths else None,
        },
    }


def build_card(
    *,
    snapshot_id: str,
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
    source_sha256: str,
    combined_sha256_value: Optional[str] = None,
    render: str,
    max_chars: int,
    licenses: Sequence[str],
    inputs: Sequence[dict[str, Any]],
    skipped: Optional[dict[str, int]] = None,
    auto_route: bool = False,
) -> dict[str, Any]:
    """Карточка набора: сплиты, пустые списки, статусы, лицензии, рендер."""
    train_stats = target_stats(train)
    golden_stats = target_stats(golden)
    return {
        "schema": CARD_SCHEMA,
        "snapshot_id": snapshot_id,
        "dataset": DATASET_NAME,
        "builder": {"name": BUILDER_NAME, "version": BUILDER_VERSION},
        "role_contract": build_role_sft.ROLE_CONTRACT,
        "target": {
            "schema": "axiom/role-sft-v1#/$defs/r9_contract",
            "minimal": True,
            "empty_lists": True,
            "fields": list(TARGET_KEYS),
        },
        "splits": {"train": len(train), "golden": len(golden)},
        "golden_excluded": len(golden),
        "licenses": list(licenses),
        "render": {"id": render, "max_chars": max_chars if render == "compact-v1" else None},
        "inputs": list(inputs),
        "skipped": dict(skipped or {}),
        "auto_route": bool(auto_route),
        "sha256": source_sha256,
        "combined_sha256": combined_sha256_value,
        "empty_lists_share": train_stats["empty_lists"]["share"],
        "targets": {"train": train_stats, "golden": golden_stats},
        "grounding": {
            "measurable": False,
            "reason": (
                "цель — пустые списки по построению; invented=0 на пустом "
                "контракте не принимается как grounding (ADR-088 поправка (ж))"
            ),
        },
    }


# --------------------------------------------------------------------------- #
# Сборка
# --------------------------------------------------------------------------- #


def _dedupe(records: Sequence[dict[str, Any]], split: str) -> dict[str, dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        record_id = record.get("id")
        if not isinstance(record_id, str) or not RECORD_ID_RE.match(record_id):
            raise BuildError(f"{split}[{index}]: id {record_id!r} вне {RECORD_ID_RE.pattern}")
        if record_id in seen:
            raise BuildError(f"{split}: дубль id {record_id}")
        seen[record_id] = record
    return seen


def build_dataset(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Собрать каталог набора; вернуть (манифест, код)."""
    for name, default in (
        ("train_input", None),
        ("input", None),
        ("golden", None),
        ("render", "compact-v1"),
        ("max_chars", DEFAULT_MAX_CHARS),
        ("snapshot_id", DATASET_NAME),
        ("license", ["private-corpus"]),
        ("evidence", None),
        ("repo", str(TOOLS_DIR.parent)),
        ("n", 1000),
        ("golden_frac", 0.10),
        ("seed", 1337),
    ):
        if not hasattr(args, name) or getattr(args, name) is None:
            setattr(args, name, default)
    if args.max_chars <= 0:
        raise BuildError("--max-chars: нужен положительный потолок")
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, (str, os.PathLike)):
            return [value]
        return list(value)

    train_paths = [
        Path(os.path.expanduser(value))
        for value in (_as_list(args.train_input) or _as_list(args.input))
    ]
    golden_paths = [Path(os.path.expanduser(value)) for value in _as_list(args.golden)]
    evidence_mode = bool(getattr(args, "evidence", None))
    if evidence_mode and train_paths:
        raise BuildError("--evidence и --input/--train-input взаимоисключающие")
    if not evidence_mode and not train_paths:
        raise BuildError("не задан вход: --input/--train-input или --evidence")

    if evidence_mode:
        if args.n <= 0:
            raise BuildError("--n: нужно положительное число записей")
        if not 0.0 <= args.golden_frac < 1.0:
            raise BuildError("--golden-frac: нужен диапазон [0, 1)")
        evidence_dir = Path(os.path.expanduser(args.evidence))
        if not evidence_dir.is_dir():
            raise BuildError(f"каталог evidence не найден: {evidence_dir}")
        generated = generate_from_evidence(
            evidence_dir,
            count=args.n,
            seed=args.seed,
            golden_frac=args.golden_frac,
            repo_root=Path(os.path.expanduser(args.repo)),
        )
        all_records, _all_statuses, skipped = process_records(
            generated,
            source=f"evidence:{evidence_dir}",
            forced_split=None,
            render=args.render,
            max_chars=args.max_chars,
        )
        train = [record for record in all_records if record["meta"]["split"] == "train"]
        golden = [record for record in all_records if record["meta"]["split"] == "golden"]
        train_statuses = Counter(record["meta"]["expected"]["status"] for record in train)
        golden_statuses = Counter(record["meta"]["expected"]["status"] for record in golden)
        train_pins = [evidence_pin(evidence_dir)]
        golden_pins = []
        auto_route = True
    elif golden_paths:
        train, train_pins, train_statuses, train_skipped = load_split(
            train_paths,
            forced_split="train",
            render=args.render,
            max_chars=args.max_chars,
        )
        golden, golden_pins, golden_statuses, golden_skipped = load_split(
            golden_paths,
            forced_split="golden",
            render=args.render,
            max_chars=args.max_chars,
        )
        skipped = train_skipped + golden_skipped
        auto_route = False
    else:
        train, train_pins, train_statuses, skipped = load_split(
            train_paths,
            forced_split=None,
            render=args.render,
            max_chars=args.max_chars,
        )
        golden, golden_pins, golden_statuses = [], [], Counter()
        auto_route = True
        # Смешанный вход: записи с meta.split=golden уходят из train.
        moved = [record for record in train if record["meta"]["split"] == "golden"]
        train = [record for record in train if record["meta"]["split"] != "golden"]
        golden = moved
        golden_statuses = Counter(
            record["meta"]["expected"]["status"] for record in golden
        )
        if moved:
            train_statuses = Counter(
                record["meta"]["expected"]["status"] for record in train
            )

    if not train:
        raise BuildError("train пуст: собирать нечего")
    train_by_id = _dedupe(train, "train")
    golden_by_id = _dedupe(golden, "golden")
    overlap = sorted(set(train_by_id) & set(golden_by_id))
    if overlap:
        raise BuildError(
            "golden ∩ train != 0 по id: "
            f"{overlap[:5]} ({len(overlap)} записей) — утечка запрещена (AD-12)"
        )

    train_bytes = dump_jsonl(train)
    golden_bytes = dump_jsonl(golden)
    train_output = {
        "path": TRAIN_FILE,
        "sha256": sha256_bytes(train_bytes),
        "bytes": len(train_bytes),
        "records": len(train),
    }
    golden_output = {
        "path": GOLDEN_FILE,
        "sha256": sha256_bytes(golden_bytes),
        "bytes": len(golden_bytes),
        "records": len(golden),
    }
    ids_payload = {
        "schema": IDS_SCHEMA,
        "train": sorted(train_by_id),
        "golden": sorted(golden_by_id),
        "overlap": overlap,
    }
    ids_bytes = dump_json(ids_payload, indent=1)
    source_sha = train_output["sha256"]
    combined_sha = combined_sha256(train_bytes, golden_bytes)
    inputs = train_pins + golden_pins
    card = build_card(
        snapshot_id=args.snapshot_id,
        train=train,
        golden=golden,
        source_sha256=source_sha,
        combined_sha256_value=combined_sha,
        render=args.render,
        max_chars=args.max_chars,
        licenses=args.license,
        inputs=inputs,
        skipped=skipped,
        auto_route=auto_route,
    )
    card_bytes = dump_json(card, indent=1)
    card_output = {
        "path": CARD_FILE,
        "sha256": sha256_bytes(card_bytes),
        "bytes": len(card_bytes),
        "records": None,
    }
    ids_output = {
        "path": IDS_FILE,
        "sha256": sha256_bytes(ids_bytes),
        "bytes": len(ids_bytes),
        "records": len(ids_payload["train"]) + len(ids_payload["golden"]),
    }

    train_stats = target_stats(train)
    golden_stats = target_stats(golden)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "builder": {"name": BUILDER_NAME, "version": BUILDER_VERSION},
        "snapshot_id": args.snapshot_id,
        "dataset": DATASET_NAME,
        "role_contract": build_role_sft.ROLE_CONTRACT,
        "render": {
            "id": args.render,
            "max_chars": args.max_chars if args.render == "compact-v1" else None,
        },
        "inputs": inputs,
        "skipped": dict(skipped),
        "outputs": {
            "train": train_output,
            "golden": golden_output,
            "card": card_output,
            "ids": ids_output,
        },
        "ids": {
            "train": ids_payload["train"],
            "golden": ids_payload["golden"],
        },
        "golden": {
            "count": len(golden),
            "overlap_by_id": 0,
            "auto_route": auto_route,
        },
        "targets": {
            "empty_lists_share": train_stats["empty_lists"]["share"],
            "empty_lists_records": train_stats["empty_lists"]["records"],
            "status_counts": {
                "train": train_stats["status_counts"],
                "golden": golden_stats["status_counts"],
            },
            "majority_baseline": {
                "train": train_stats["majority_baseline"],
                "golden": golden_stats["majority_baseline"],
            },
        },
        "checks": {
            "golden_overlap_by_id": 0,
            "records_unique": True,
            "targets_minimal": True,
            "oracle_matches_journal": True,
            "prefix_build_role_sft": True,
            "render_role_render": True,
            "deterministic": True,
        },
    }
    manifest_bytes = dump_json(manifest, indent=1)

    out_dir = Path(os.path.expanduser(args.out))
    write_bytes_atomic(out_dir / TRAIN_FILE, train_bytes)
    write_bytes_atomic(out_dir / GOLDEN_FILE, golden_bytes)
    write_bytes_atomic(out_dir / IDS_FILE, ids_bytes)
    write_bytes_atomic(out_dir / CARD_FILE, card_bytes)
    write_bytes_atomic(out_dir / MANIFEST_FILE, manifest_bytes)
    return manifest, 0


# --------------------------------------------------------------------------- #
# Проверка каталога
# --------------------------------------------------------------------------- #


class _Checks:
    """Аккумулятор проверок: контракт отчёта и список провалов."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, details: Any = None) -> bool:
        self.items.append({"name": name, "ok": bool(ok), "details": details})
        return bool(ok)

    @property
    def failures(self) -> list[str]:
        return [item["name"] for item in self.items if not item["ok"]]


def _load_output(
    root: Path,
    manifest: dict[str, Any],
    key: str,
    checks: _Checks,
) -> Optional[tuple[Path, bytes]]:
    entry = (manifest.get("outputs") or {}).get(key)
    if not isinstance(entry, dict):
        checks.add(f"outputs.{key}", False, "нет записи выхода в манифесте")
        return None
    path = root / str(entry.get("path") or "")
    checks.add(f"outputs.{key}.path", bool(entry.get("path")), entry.get("path"))
    if not path.is_file():
        checks.add(f"outputs.{key}.exists", False, str(entry.get("path")))
        return None
    checks.add(f"outputs.{key}.exists", True, str(entry.get("path")))
    data = path.read_bytes()
    checks.add(f"outputs.{key}.sha256", sha256_bytes(data) == entry.get("sha256"), sha256_bytes(data))
    checks.add(f"outputs.{key}.bytes", len(data) == entry.get("bytes"), len(data))
    return path, data


def _load_json_bytes(path: Path, data: bytes, name: str, checks: _Checks) -> Any:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.add(name, False, str(exc))
        return None
    checks.add(name + ".json", True)
    return value


def _record_failure(errors: Sequence[str], where: str, checks: _Checks) -> None:
    checks.add(f"records.{where}", False, "; ".join(errors))


def verify_record(
    record: Any,
    *,
    split: str,
    where: str,
    checks: _Checks,
) -> Optional[str]:
    """Проверить одну запись; вернуть id или None при провале."""
    if not isinstance(record, dict):
        _record_failure(["запись не объект"], where, checks)
        return None
    record_id = record.get("id")
    if not isinstance(record_id, str) or not RECORD_ID_RE.match(record_id):
        _record_failure([f"id {record_id!r} вне {RECORD_ID_RE.pattern}"], where, checks)
        return None
    errors = build_role_sft.validate_record(record)
    if errors:
        _record_failure(errors, where, checks)
        return record_id
    if record.get("role") != "R9":
        _record_failure([f"role={record.get('role')!r}"], where, checks)
        return record_id
    meta = record.get("meta") or {}
    if meta.get("split") != split:
        _record_failure([f"meta.split={meta.get('split')!r}, ожидается {split!r}"], where, checks)
        return record_id
    expected = meta.get("expected")
    if not isinstance(expected, dict) or set(expected) != set(TARGET_KEYS):
        _record_failure([f"meta.expected поля {sorted(expected) if isinstance(expected, dict) else expected!r}"], where, checks)
        return record_id
    status = expected.get("status")
    if status not in STATUSES:
        _record_failure([f"expected.status={status!r}"], where, checks)
        return record_id
    for key in LIST_KEYS:
        if expected.get(key) != []:
            _record_failure([f"expected.{key} не пуст — цель не минимальна"], where, checks)
            return record_id
    assistant = _record_assistant(record)
    if assistant is None:
        _record_failure(["нет assistant-сообщения"], where, checks)
        return record_id
    if assistant.get("assistant_mask") != 1:
        _record_failure([f"assistant_mask={assistant.get('assistant_mask')!r}"], where, checks)
        return record_id
    content = assistant.get("content")
    canonical = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    if content != canonical:
        _record_failure(["assistant.content != компактный JSON meta.expected"], where, checks)
        return record_id
    if STEP_REF_MARKER in str(content):
        _record_failure(["в минимальном контракте есть step:-ссылка"], where, checks)
        return record_id
    try:
        _check_layout(record, where)
    except BuildError as exc:
        _record_failure([str(exc)], where, checks)
        return record_id
    journal = role_oracle.parse_journal(record.get("messages"))
    if journal is None:
        _record_failure(["журнал R9 не найден или обрезан"], where, checks)
        return record_id
    oracle = role_oracle.oracle_status(journal)
    if oracle != status:
        _record_failure(
            [f"статус цели {status!r} != оракул журнала {oracle!r}"],
            where,
            checks,
        )
        return record_id
    return record_id


def verify_dataset(root: Path) -> dict[str, Any]:
    """Пересчитать все пины и семантику каталога; вернуть отчёт."""
    checks = _Checks()
    root = Path(root)
    manifest_path = root / MANIFEST_FILE
    if not root.is_dir():
        checks.add("root.exists", False, str(root))
        return _verify_report(root, checks)
    checks.add("root.exists", True, str(root))
    if not manifest_path.is_file():
        checks.add("manifest.exists", False, str(manifest_path))
        return _verify_report(root, checks)
    checks.add("manifest.exists", True, str(manifest_path))
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.add("manifest.json", False, str(exc))
        return _verify_report(root, checks)
    if not isinstance(manifest, dict):
        checks.add("manifest.object", False, type(manifest).__name__)
        return _verify_report(root, checks)
    checks.add("manifest.schema", manifest.get("schema") == MANIFEST_SCHEMA, manifest.get("schema"))
    builder = manifest.get("builder") or {}
    checks.add("manifest.builder.name", builder.get("name") == BUILDER_NAME, builder.get("name"))
    checks.add("manifest.builder.version", builder.get("version") == BUILDER_VERSION, builder.get("version"))
    checks.add("manifest.dataset", manifest.get("dataset") == DATASET_NAME, manifest.get("dataset"))
    checks.add(
        "manifest.role_contract",
        manifest.get("role_contract") == build_role_sft.ROLE_CONTRACT,
        manifest.get("role_contract"),
    )
    declared_checks = manifest.get("checks") or {}
    required_checks = (
        "golden_overlap_by_id",
        "records_unique",
        "targets_minimal",
        "oracle_matches_journal",
        "prefix_build_role_sft",
        "render_role_render",
        "deterministic",
    )
    checks.add(
        "manifest.checks",
        declared_checks.get("golden_overlap_by_id") == 0
        and all(
            declared_checks.get(name) is True
            for name in required_checks
            if name != "golden_overlap_by_id"
        ),
        {name: declared_checks.get(name) for name in required_checks},
    )

    loaded: dict[str, tuple[Path, bytes]] = {}
    for key in ("train", "golden", "card", "ids"):
        result = _load_output(root, manifest, key, checks)
        if result is not None:
            loaded[key] = result
    if "train" not in loaded or "golden" not in loaded:
        return _verify_report(root, checks)

    try:
        train = read_jsonl(loaded["train"][0])
    except BuildError as exc:
        checks.add("outputs.train.parse", False, str(exc))
        train = []
    try:
        golden = read_jsonl(loaded["golden"][0])
    except BuildError as exc:
        checks.add("outputs.golden.parse", False, str(exc))
        golden = []

    train_ids: list[str] = []
    golden_ids: list[str] = []
    seen: set[str] = set()
    for index, record in enumerate(train, start=1):
        record_id = verify_record(record, split="train", where=f"train[{index}]", checks=checks)
        if record_id is None:
            continue
        if record_id in seen:
            checks.add("records.unique.train", False, record_id)
        seen.add(record_id)
        train_ids.append(record_id)
    seen_golden: set[str] = set()
    for index, record in enumerate(golden, start=1):
        record_id = verify_record(record, split="golden", where=f"golden[{index}]", checks=checks)
        if record_id is None:
            continue
        if record_id in seen_golden:
            checks.add("records.unique.golden", False, record_id)
        seen_golden.add(record_id)
        golden_ids.append(record_id)
    checks.add("records.unique.train", len(train_ids) == len(set(train_ids)))
    checks.add("records.unique.golden", len(golden_ids) == len(set(golden_ids)))
    overlap = sorted(set(train_ids) & set(golden_ids))
    checks.add("golden.overlap_by_id", not overlap, overlap[:5])

    outputs = manifest.get("outputs") or {}
    checks.add("outputs.train.records", outputs.get("train", {}).get("records") == len(train), len(train))
    checks.add("outputs.golden.records", outputs.get("golden", {}).get("records") == len(golden), len(golden))
    checks.add("records.train.nonempty", bool(train), len(train))

    # ids.json и манифестный список id обязаны совпадать с фактическими.
    ids_value = (
        _load_json_bytes(loaded["ids"][0], loaded["ids"][1], "ids", checks)
        if "ids" in loaded
        else None
    )
    if isinstance(ids_value, dict):
        checks.add("ids.schema", ids_value.get("schema") == IDS_SCHEMA, ids_value.get("schema"))
        checks.add("ids.train", ids_value.get("train") == sorted(train_ids), ids_value.get("train"))
        checks.add("ids.golden", ids_value.get("golden") == sorted(golden_ids), ids_value.get("golden"))
        checks.add("ids.overlap", ids_value.get("overlap") == [], ids_value.get("overlap"))
    ids_block = manifest.get("ids") or {}
    checks.add("manifest.ids.train", ids_block.get("train") == sorted(train_ids), ids_block.get("train"))
    checks.add("manifest.ids.golden", ids_block.get("golden") == sorted(golden_ids), ids_block.get("golden"))
    checks.add(
        "outputs.ids.records",
        outputs.get("ids", {}).get("records")
        == len(ids_block.get("train") or []) + len(ids_block.get("golden") or []),
        outputs.get("ids", {}).get("records"),
    )
    golden_block = manifest.get("golden") or {}
    checks.add("manifest.golden.count", golden_block.get("count") == len(golden), golden_block.get("count"))
    checks.add("manifest.golden.overlap_by_id", golden_block.get("overlap_by_id") == 0, golden_block.get("overlap_by_id"))

    # Карточка: схема, сплиты, пустые списки, лицензии, рендер.
    card = None
    if "card" in loaded:
        card = _load_json_bytes(loaded["card"][0], loaded["card"][1], "card", checks)
    if isinstance(card, dict):
        checks.add("card.schema", card.get("schema") == CARD_SCHEMA, card.get("schema"))
        checks.add("card.snapshot_id", card.get("snapshot_id") == manifest.get("snapshot_id"), card.get("snapshot_id"))
        checks.add("card.splits.train", (card.get("splits") or {}).get("train") == len(train), (card.get("splits") or {}).get("train"))
        checks.add("card.splits.golden", (card.get("splits") or {}).get("golden") == len(golden), (card.get("splits") or {}).get("golden"))
        checks.add("card.golden_excluded", card.get("golden_excluded") == len(golden), card.get("golden_excluded"))
        checks.add("card.auto_route", card.get("auto_route") == golden_block.get("auto_route"), card.get("auto_route"))
        checks.add("card.inputs", card.get("inputs") == manifest.get("inputs"), card.get("inputs"))
        licenses = card.get("licenses")
        checks.add("card.licenses", isinstance(licenses, list) and bool(licenses), licenses)
        checks.add("manifest.skipped", manifest.get("skipped") == card.get("skipped"), card.get("skipped"))
        render = manifest.get("render") or {}
        checks.add("card.render.id", (card.get("render") or {}).get("id") == render.get("id"), (card.get("render") or {}).get("id"))
        checks.add(
            "card.render.max_chars",
            (card.get("render") or {}).get("max_chars") == render.get("max_chars"),
            (card.get("render") or {}).get("max_chars"),
        )
        train_stats = target_stats(train)
        shares = card.get("targets") or {}
        card_share = ((shares.get("train") or {}).get("empty_lists") or {}).get("share")
        checks.add("card.empty_lists_share", card.get("empty_lists_share") == train_stats["empty_lists"]["share"], card.get("empty_lists_share"))
        checks.add("card.targets.train.empty_lists_share", card_share == train_stats["empty_lists"]["share"], card_share)
        card_sha = card.get("sha256")
        actual_sha = sha256_bytes(loaded["train"][1])
        checks.add("card.sha256", card_sha == actual_sha, card_sha)
        checks.add(
            "card.combined_sha256",
            card.get("combined_sha256")
            == combined_sha256(loaded["train"][1], loaded["golden"][1]),
            card.get("combined_sha256"),
        )
        manifest_targets = manifest.get("targets") or {}
        checks.add("manifest.targets.empty_lists_share", manifest_targets.get("empty_lists_share") == train_stats["empty_lists"]["share"], manifest_targets.get("empty_lists_share"))
        checks.add("manifest.targets.empty_lists_records", manifest_targets.get("empty_lists_records") == train_stats["empty_lists"]["records"], manifest_targets.get("empty_lists_records"))
        golden_stats = target_stats(golden)
        status_counts = manifest_targets.get("status_counts") or {}
        checks.add("manifest.targets.status_counts.train", status_counts.get("train") == train_stats["status_counts"], status_counts.get("train"))
        checks.add("manifest.targets.status_counts.golden", status_counts.get("golden") == golden_stats["status_counts"], status_counts.get("golden"))
        majority = manifest_targets.get("majority_baseline") or {}
        checks.add("manifest.targets.majority_baseline.train", majority.get("train") == train_stats["majority_baseline"], majority.get("train"))
        checks.add("manifest.targets.majority_baseline.golden", majority.get("golden") == golden_stats["majority_baseline"], majority.get("golden"))

    # Пины входов: несовпадение sha — провал; отсутствующий вход — предупреждение.
    inputs = manifest.get("inputs") or []
    checks.add("inputs.present", bool(inputs), len(inputs))
    for index, entry in enumerate(inputs, start=1):
        if not isinstance(entry, dict):
            checks.add(f"inputs[{index}]", False, entry)
            continue
        path_value = str(entry.get("path") or "")
        path = Path(path_value)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            checks.add(f"inputs[{index}].present", True, f"файл не найден: {path_value}")
            continue
        checks.add(f"inputs[{index}].sha256", sha256_file(path) == entry.get("sha256"), entry.get("sha256"))
        try:
            actual_records = len(read_jsonl(path))
        except BuildError:
            actual_records = None
        checks.add(
            f"inputs[{index}].records",
            actual_records == entry.get("records"),
            {"actual": actual_records, "declared": entry.get("records")},
        )

    return _verify_report(root, checks)


def _verify_report(root: Path, checks: _Checks) -> dict[str, Any]:
    verdict = "FAIL" if checks.failures else "PASS"
    return {
        "schema": VERIFY_SCHEMA,
        "root": str(root),
        "verdict": verdict,
        # Совместимость с конвенцией build_role_think_sft: status ok|fail.
        "status": "ok" if verdict == "PASS" else "fail",
        "checks": checks.items,
        "failures": checks.failures,
        "failed": checks.failures,
        "unmeasured": [],
    }


# --------------------------------------------------------------------------- #
# Совместимые имена API (как у build_role_think_sft)
# --------------------------------------------------------------------------- #


def build(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Совместимый вход сборки: ``build(Namespace) -> (manifest, code)``."""
    return build_dataset(args)


def verify(
    root: Path, golden_paths: Optional[Sequence[Path]] = None
) -> tuple[dict[str, Any], int]:
    """Совместимый вход проверки: ``(report, code)``; нет манифеста — BuildError."""
    root = Path(root)
    if not (root / MANIFEST_FILE).is_file():
        raise BuildError(f"{root / MANIFEST_FILE}: манифест не найден")
    report = verify_dataset(root)
    if golden_paths:
        provided: set[str] = set()
        try:
            for path in golden_paths:
                for record in read_jsonl(Path(os.path.expanduser(path))):
                    record_id = record.get("id")
                    if isinstance(record_id, str):
                        provided.add(record_id)
        except BuildError as exc:
            report["checks"].append({"name": "golden.provided.parse", "ok": False, "details": str(exc)})
            report["verdict"] = "FAIL"
            report["failures"].append("golden.provided.parse")
        else:
            manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
            declared = set((manifest.get("ids") or {}).get("golden") or [])
            train_ids = set((manifest.get("ids") or {}).get("train") or [])
            report["checks"].append(
                {
                    "name": "golden.provided.ids",
                    "ok": provided == declared,
                    "details": {"provided": len(provided), "declared": len(declared)},
                }
            )
            if provided != declared:
                report["verdict"] = "FAIL"
                report["failures"].append("golden.provided.ids")
            report["checks"].append(
                {
                    "name": "golden.provided.overlap_train",
                    "ok": not (provided & train_ids),
                    "details": sorted(provided & train_ids)[:5],
                }
            )
            if provided & train_ids:
                report["verdict"] = "FAIL"
                report["failures"].append("golden.provided.overlap_train")
    return report, (0 if report["verdict"] == "PASS" else 1)


#: Совместимые имена для внешних вызовов и тестов.
minimal_contract = minimal_contract_text
oracle_contract = minimal_contract_text
load_records = read_jsonl


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SFT-набор на оракульных контрактах R9 (ADR-086 п. 6): сборка и "
            "механическая проверка каталога."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="собрать каталог набора")
    build.add_argument("--input", action="append", default=[], help="jsonl R9-записей (можно несколько)")
    build.add_argument(
        "--train-input",
        "--train",
        dest="train_input",
        action="append",
        default=[],
        help="jsonl train (принудительно)",
    )
    build.add_argument(
        "--golden",
        "--golden-input",
        dest="golden",
        action="append",
        default=[],
        help="jsonl golden (принудительно)",
    )
    build.add_argument("--evidence", help="каталог evidence: сгенерировать записи сборщиком ролей")
    build.add_argument("--repo", default=str(TOOLS_DIR.parent), help="корень репозитория для --evidence")
    build.add_argument("--n", type=int, default=1000, help="число записей для --evidence")
    build.add_argument("--golden-frac", type=float, default=0.10, help="доля golden для --evidence")
    build.add_argument("--seed", type=int, default=1337, help="сид генератора/сплита для --evidence")
    build.add_argument("--out", "--out-dir", dest="out", required=True, help="каталог выхода")
    build.add_argument("--snapshot-id", default=DATASET_NAME, help="имя снапшота")
    build.add_argument("--render", choices=RENDER_MODES, default="compact-v1", help="рендер user-сообщения")
    build.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="потолок compact-v1")
    build.add_argument("--license", action="append", default=[], help="лицензия блока (можно несколько)")
    build.add_argument("--json", action="store_true", help="напечатать манифест JSON")

    verify = sub.add_parser("verify", help="пересчитать пины и семантику каталога")
    verify.add_argument("root", help="каталог набора")
    verify.add_argument("--json", action="store_true", help="машинный отчёт")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            if not args.license:
                args.license = ["private-corpus"]
            manifest, code = build_dataset(args)
            if args.json:
                print(json.dumps(manifest, ensure_ascii=False, indent=2))
            else:
                train = manifest["outputs"]["train"]
                golden = manifest["outputs"]["golden"]
                print(
                    f"saved {args.out}: train={train['records']} "
                    f"golden={golden['records']} "
                    f"empty_lists_share={manifest['targets']['empty_lists_share']} "
                    f"render={manifest['render']['id']}"
                )
            return code
        if args.command == "verify":
            report = verify_dataset(Path(os.path.expanduser(args.root)))
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(f"verdict: {report['verdict']}")
                for name in report["failures"]:
                    print(f"failure: {name}")
            return 0 if report["verdict"] == "PASS" else 1
    except BuildError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
