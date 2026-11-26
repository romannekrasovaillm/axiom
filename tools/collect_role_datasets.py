#!/usr/bin/env python3
"""Сборка ролевых датасетов под стадию ``sft_roles`` (ADR-078, ``stage_set v2``).

Что делает
----------
Берёт записи контракта ``axiom/role-sft-v1`` у ``tools/build_role_sft.py``
(единственный производитель; оракулы ролей механические — AD-2/C-039) и
раскладывает их в **готовый вход стадии**: по одному датасету на роль, карточка
на роль и общий манифест снапшота.

Зачем отдельный слой
--------------------
Стадия ``sft_roles`` (``docs/specs/SFT-ROLES-STAGE.delta.md`` §2) требует от
входа: ``datasets`` — по одному jsonl на роль, **только ``split: train``**;
обязательную карточку с ``sha256`` содержимого, лицензиями, сплитами, числом
записей и честным масштабом (n ≠ бюджет). ``build_role_sft`` пишет один общий
jsonl на все роли и карточку без хешей файлов: такой вход стадия принять не
может. Этот слой ничего не выдумывает — он фильтрует, хеширует, проверяет и
считает; записи остаются ровно теми, что произвёл производитель.

Раскладка снапшота
------------------
::

    <out-root>/<snapshot>/
      manifest.json           # axiom-role-datasets/1: роли, хеши, варианты V1/V2
      builder/card.json       # сырая карточка производителя (provenance)
      r2/train.jsonl  r2/golden.jsonl  r2/card.json
      r9/train.jsonl  r9/golden.jsonl  r9/card.json
      r4/train.jsonl  r4/golden.jsonl  r4/card.json
      mix/train.jsonl         # V1: объединённый train (V2 — файлы ролей)

``golden`` пишется рядом, но в обучение не идёт никогда: манифест объявляет
``stage.train_only = true``, каждый файл карточки помечен сплитом, а
``golden ∩ train`` проверяется по id и по содержимому ответа.

Бюджет
------
ADR-071: 20M токенов ≈ 6000 записей (R2 8M, R9 5M, R4 5M, общее 2M). Оценка
токенов — конвенция репозитория ``len/4`` (как ``R9_USER_CHAR_LIMIT``).
Карточка печатает и оценку, и **дефицит записей до бюджета**, чтобы объём
приёмки (n=150) никогда не выдавался за бюджет: это разные числа.

CLI::

    python3 tools/collect_role_datasets.py --repo . --roles r9,r4 \\
        --n-r9 1000 --synth-r4 2000 --out-root ~/gb10-shared/datasets/roles

    python3 tools/collect_role_datasets.py --verify \\
        ~/gb10-shared/datasets/roles/roles-v1-s1337

Датасеты в репозиторий не пишутся (C-032/C-033): канонический ``out-root`` —
сетевой диск, каталог внутри репозитория отклоняется без ``--allow-in-repo``.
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
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_role_sft as roles  # noqa: E402


class CollectError(RuntimeError):
    """Сборка или проверка невозможна: вход неполон либо снапшот испорчен."""


#: Схема карточки ролевого датасета.
CARD_SCHEMA = "axiom-role-dataset-card/1"

#: Схема манифеста снапшота ролевых датасетов.
MANIFEST_SCHEMA = "axiom-role-datasets/1"

#: Контракт стадии, под который собирается вход (ADR-078).
STAGE_CONTRACT = "sft-roles"

#: Версия ``stage_set``, куда входит стадия ``sft_roles`` (ADR-078 п.1).
STAGE_SET_VERSION = "v2"

#: Конвенция оценки токенов репозитория: ``len(text) / 4`` (H1, H15).
CHARS_PER_TOKEN = 4

#: Порядок ролей в манифесте (стабильность байт-в-байт при том же сиде).
ROLE_ORDER = ("r2", "r9", "r4")

#: Бюджет роли в токенах (ADR-071).
ROLE_BUDGETS = {"r2": 8_000_000, "r9": 5_000_000, "r4": 5_000_000}

#: «Общее» в бюджете ADR-071 (кросс-ролевые и общие записи).
COMMON_BUDGET_TOKENS = 2_000_000

#: Бюджеты вариантов абляции в токенах (ADR-078 п.4, таблица V0–V4).
VARIANT_BUDGETS = {
    "V1": 6_000_000,
    "V2-R2": 8_000_000,
    "V3": 2_000_000,
    "V4": 2_000_000,
}

#: Источник бюджетов вариантов (печатается в манифесте).
VARIANT_BUDGET_SOURCE = "ADR-078 п.4: V2-R2 8M, V1 6M, V3 2M, V4 2M"

#: Пояснение к бюджету (печатается в карточке, а не только в доке).
BUDGET_SOURCE = (
    "ADR-071: 20M токенов ≈ 6000 записей "
    "(R2 8M, R9 5M, R4 5M, общее 2M)"
)

#: Оракул роли: считается механикой, модель в контуре приёмки не участвует.
ORACLES = {
    "r2": "keyword_baseline",
    "r9": "status_from_journal",
    "r4": "finding_id_and_quote",
}

#: Лицензии блоков по роли: внутренний контур, внешнее распространение запрещено.
LICENSES = {
    "r2": [
        "internal: журнал режимов кейса (.arch-handoff/mode-ledger.jsonl), "
        "AD-6/C-021 — внешнее распространение запрещено",
        "external: allowlist режимов archspine (assets/modes), только чтение, "
        "копия в репозиторий не создаётся",
        "builtin fallback: имена и типы аргументов известных MCP-инструментов",
    ],
    "r9": [
        "internal: артефакты прогонов evidence/** кейса, AD-6/C-021 — внешнее "
        "распространение запрещено",
    ],
    "r4": [
        "internal: история git репозитория кейса (docs/adr, model, spine, "
        "constraints), AD-6/C-021 — внешнее распространение запрещено",
        "internal: детерминированные синтетические мутации тех же файлов "
        "(meta.synthetic=true, только train)",
    ],
}

#: Признаки секретов: при находке сборка падает (записи — тоже артефакт).
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
)

#: Абсолютные домашние/стендовые пути: запись с ними в датасет не идёт (H3 A3).
ABS_PATH_PATTERN = re.compile(r"(?<![\w.])/(?:home|Users|root)/[^\s\"']+")

#: Допустимое имя снапшота (без слэшей и пробелов — путь не выходит за out-root).
SNAPSHOT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# --------------------------------------------------------------------------- #
# Утилиты: хеши, jsonl, оценки
# --------------------------------------------------------------------------- #


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _jsonl_payload(records: Sequence[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")


def _write_jsonl(
    path: Path, records: Sequence[dict[str, Any]], root: Path
) -> dict[str, Any]:
    payload = _jsonl_payload(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": _sha256_bytes(payload),
        "bytes": len(payload),
        "records": len(records),
    }


def _write_json(
    path: Path, payload: dict[str, Any], root: Optional[Path] = None
) -> dict[str, Any]:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return {
        "path": (
            path.relative_to(root).as_posix() if root is not None else path.as_posix()
        ),
        "sha256": _sha256_bytes(raw),
        "bytes": len(raw),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise CollectError(f"{path}:{number}: не JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise CollectError(f"{path}:{number}: запись не объект")
            records.append(record)
    return records


def _record_tokens(record: dict[str, Any]) -> int:
    """Оценка токенов записи по конвенции репозитория: ``len / 4``."""
    chars = 0
    for message in record.get("messages", []):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
    return max(0, int(round(chars / CHARS_PER_TOKEN)))


def _scan_secrets(blob: str) -> list[str]:
    hits: list[str] = []
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(blob):
            hits.append(match.group(0)[:12] + "…")
    return hits


def _scan_abs_paths(blob: str) -> list[str]:
    return [match.group(0) for match in ABS_PATH_PATTERN.finditer(blob)]


# --------------------------------------------------------------------------- #
# Проверки записей и сплитов
# --------------------------------------------------------------------------- #


def _validate_bundle(
    role_key: str, train: Sequence[dict[str, Any]], golden: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Проверить пару файлов роли: схема, роль, сплит, пересечения, пути, секреты."""
    errors: list[str] = []
    warnings: list[str] = []
    secrets: list[str] = []
    meta_abs_paths: list[str] = []
    content_abs_paths = 0

    def check(
        records: Sequence[dict[str, Any]], split: str
    ) -> tuple[list[str], list[str], list[str], int]:
        ids: list[str] = []
        found_secrets: list[str] = []
        found_meta_abs: list[str] = []
        found_content_abs = 0
        for record in records:
            record_id = record.get("id", "?")
            for problem in roles.validate_record(record):
                errors.append(f"{record_id}: схема: {problem}")
            if record.get("role") != role_key.upper():
                errors.append(
                    f"{record_id}: роль {record.get('role')!r} вместо "
                    f"{role_key.upper()!r}"
                )
            meta = record.get("meta")
            if not isinstance(meta, dict):
                errors.append(f"{record_id}: нет meta")
                continue
            if meta.get("split") != split:
                errors.append(
                    f"{record_id}: split={meta.get('split')!r} в файле {split}"
                )
            ids.append(str(record_id))
            blob = json.dumps(record, ensure_ascii=False)
            # Провенанс — только meta.source (+ id): абсолютный путь там
            # означает непереносимый источник (H3 A3). Пути в content и в
            # meta.expected законны: для R4 это предмет находки (quote).
            meta_blob = f"{record_id} {meta.get('source', '')}"
            found_secrets.extend(_scan_secrets(blob))
            found_meta_abs.extend(_scan_abs_paths(meta_blob))
            found_content_abs += len(_scan_abs_paths(blob)) - len(
                _scan_abs_paths(meta_blob)
            )
        return ids, found_secrets, found_meta_abs, found_content_abs

    train_ids, secrets_a, meta_a, content_a = check(train, "train")
    golden_ids, secrets_b, meta_b, content_b = check(golden, "golden")
    secrets.extend(secrets_a + secrets_b)
    meta_abs_paths.extend(meta_a + meta_b)
    content_abs_paths = content_a + content_b

    id_counts = Counter(train_ids + golden_ids)
    duplicates = sorted(item for item, count in id_counts.items() if count > 1)
    if duplicates:
        errors.append(f"повтор id: {', '.join(duplicates[:5])}")
    overlap = sorted(set(train_ids) & set(golden_ids))
    if overlap:
        errors.append(f"golden ∩ train по id: {', '.join(overlap[:5])}")

    train_answers = {_sha256_bytes(_jsonl_payload([record])) for record in train}
    golden_answers = {_sha256_bytes(_jsonl_payload([record])) for record in golden}
    content_overlap = train_answers & golden_answers
    if content_overlap:
        errors.append(
            f"golden ∩ train по содержимому записи: {len(content_overlap)} шт."
        )

    if secrets:
        errors.append(f"секреты в записях: {sorted(set(secrets))}")
    if meta_abs_paths:
        errors.append(
            f"абсолютные пути в meta: {sorted(set(meta_abs_paths))[:5]}"
        )
    if content_abs_paths:
        warnings.append(
            f"абсолютные пути в content: {content_abs_paths} шт. "
            "(для R4 это законный предмет находки; в обучение уходит как есть)"
        )

    return {
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "schema_valid": not any("схема:" in item for item in errors),
            "role_matches": not any("роль " in item for item in errors),
            "split_matches": not any("split=" in item for item in errors),
            "duplicate_ids": 0 if not duplicates else len(duplicates),
            "golden_in_train": len(overlap) + len(content_overlap),
            "secrets": len(secrets),
            "absolute_paths_meta": len(meta_abs_paths),
            "absolute_paths_content": content_abs_paths,
        },
    }


# --------------------------------------------------------------------------- #
# Бюджетная арифметика
# --------------------------------------------------------------------------- #


def _scale(
    role_key: str,
    train: Sequence[dict[str, Any]],
    golden: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Оценка токенов и дефицит до бюджета ADR-071 (n ≠ бюджет — явно)."""
    tokens_train = sum(_record_tokens(record) for record in train)
    tokens_golden = sum(_record_tokens(record) for record in golden)
    total_records = len(train) + len(golden)
    tokens_all = tokens_train + tokens_golden
    mean = tokens_all / total_records if total_records else 0.0
    budget = ROLE_BUDGETS[role_key]
    records_for_budget = int(math.ceil(budget / mean)) if mean > 0 else None
    deficit = (
        max(0, records_for_budget - len(train))
        if records_for_budget is not None
        else None
    )
    epochs = round(budget / tokens_all, 2) if tokens_all else None
    return {
        "budget_tokens": budget,
        "budget_source": BUDGET_SOURCE,
        "tokens_estimate_convention": "len(content)/4 (конвенция репозитория)",
        "tokens_all_estimate": tokens_all,
        "tokens_train_estimate": tokens_train,
        "tokens_golden_estimate": tokens_golden,
        "tokens_per_record_mean": round(mean, 1),
        "records_for_budget": records_for_budget,
        "epochs_for_budget": epochs,
        "train_records": len(train),
        "deficit_records": deficit,
        "covered_frac": (
            round(min(1.0, tokens_train / budget), 6) if budget else None
        ),
        "note": (
            "n записей — фактический объём снапшота; records_for_budget — "
            "сколько записей нужно на бюджет ADR-071 при измеренной длине "
            "записи; дефицит положителен, пока бюджет не покрыт; "
            "epochs_for_budget — сколько эпох по всему снапшоту даст бюджет "
            "(ADR-078 п.4 считает бюджет в токенах, не в записях)"
        ),
    }


# --------------------------------------------------------------------------- #
# Сборка снапшота
# --------------------------------------------------------------------------- #


def _builder_argv(args: argparse.Namespace, staging: Path) -> list[str]:
    argv = [
        "--repo",
        str(args.repo),
        "--evidence",
        str(args.evidence),
        "--docs",
        str(args.docs),
        "--spine",
        str(args.spine),
        "--constraints",
        str(args.constraints),
        "--config",
        str(args.config),
        "--roles",
        ",".join(args.selected_roles),
        "--out",
        str(staging / "train.jsonl"),
        "--golden-out",
        str(staging / "golden.jsonl"),
        "--card",
        str(staging / "card.json"),
        "--seed",
        str(args.seed),
        "--golden-frac",
        str(args.golden_frac),
    ]
    for flag, value in (
        ("--n-r9", args.n_r9),
        ("--n-r4", args.n_r4),
        ("--n-r2", args.n_r2),
        ("--synth-r4", args.synth_r4),
    ):
        argv.extend([flag, str(value)])
    if args.synth_r2 is not None:
        argv.extend(["--synth-r2", str(args.synth_r2)])
    for flag, value in (
        ("--ledger", args.ledger),
        ("--modes-dir", args.modes_dir),
        ("--tool-schemas", args.tool_schemas),
    ):
        if value:
            argv.extend([flag, str(value)])
    return argv


def _install_snapshot(staged: Path, target: Path) -> None:
    if target.exists():
        if not (target / "manifest.json").exists():
            raise CollectError(
                f"{target}: каталог существует и не является снапшотом ролевого "
                "датасета (нет manifest.json) — не перезаписываю"
            )
        shutil.rmtree(target)
    os.replace(staged, target)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    repo = Path(args.repo).expanduser()
    out_root = Path(args.out_root).expanduser()
    if not out_root.is_absolute():
        out_root = repo / out_root
    out_root = out_root.resolve()
    repo_resolved = repo.resolve()
    if not args.allow_in_repo and (
        out_root == repo_resolved or out_root.is_relative_to(repo_resolved)
    ):
        raise CollectError(
            f"{out_root}: датасеты внутри репозитория запрещены (C-032/C-033); "
            "укажите --out-root на сетевом диске или --allow-in-repo для теста"
        )

    snapshot = args.snapshot or f"roles-v1-s{args.seed}"
    if not SNAPSHOT_PATTERN.match(snapshot):
        raise CollectError(f"--snapshot={snapshot!r}: допустимы [A-Za-z0-9._-]")

    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".collect-", dir=out_root))
    staged = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=out_root))
    try:
        builder_card = roles.build(_builder_argv(args, staging))
        train_all = _load_jsonl(staging / "train.jsonl")
        golden_all = _load_jsonl(staging / "golden.jsonl")
        if not train_all and not golden_all:
            raise CollectError(
                "производитель не дал ни одной записи: задайте объёмы явно "
                "(--n-r9, --n-r4, --synth-r4, --n-r2, --synth-r2) — "
                "«как есть» датасет не собирается"
            )

        role_entries: dict[str, Any] = {}
        train_by_role: dict[str, list[dict[str, Any]]] = {}
        totals = {"train": 0, "golden": 0, "tokens_train_estimate": 0}
        overall_checks = {
            "golden_in_train": 0,
            "secrets": 0,
            "absolute_paths_meta": 0,
            "absolute_paths_content": 0,
            "schema_invalid_files": 0,
        }

        for role_key in ROLE_ORDER:
            if role_key not in args.selected_roles:
                continue
            train = sorted(
                (r for r in train_all if r.get("role") == role_key.upper()),
                key=lambda r: str(r.get("id")),
            )
            golden = sorted(
                (r for r in golden_all if r.get("role") == role_key.upper()),
                key=lambda r: str(r.get("id")),
            )
            if not train:
                raise CollectError(
                    f"роль {role_key}: нет train-записей — стадии нечего обучать"
                )
            report = _validate_bundle(role_key, train, golden)
            if report["errors"]:
                raise CollectError(
                    f"роль {role_key}: " + "; ".join(report["errors"])
                )
            train_by_role[role_key] = train

            role_dir = staged / role_key
            files = {
                "train": _write_jsonl(role_dir / "train.jsonl", train, staged),
                "golden": _write_jsonl(role_dir / "golden.jsonl", golden, staged),
            }
            scale = _scale(role_key, train, golden)
            builder_counts = builder_card["counts"][role_key]
            card = {
                "schema": CARD_SCHEMA,
                "role": role_key.upper(),
                "role_key": role_key,
                "role_contract": roles.ROLE_CONTRACT,
                "snapshot": snapshot,
                "created_at": _now(),
                "seed": args.seed,
                "oracle": ORACLES[role_key],
                "stage": {
                    "contract": STAGE_CONTRACT,
                    "stage_set": STAGE_SET_VERSION,
                    "allowed_split": "train",
                    "train_only": True,
                },
                "files": files,
                "splits": {
                    "train": len(train),
                    "golden": len(golden),
                    "golden_excluded_from_training": True,
                    "overlap_ids": 0,
                },
                "sources": {
                    "builder_card_sha256": "",
                    "builder_counts": builder_counts,
                    "licenses": LICENSES[role_key],
                },
                # Проекция под `stage-journal.json` §3 (SFT-ROLES-STAGE.delta):
                # стадия не должна изобретать ключи карточки заново.
                "journal_card": {
                    "sha256": files["train"]["sha256"],
                    "train": len(train),
                    "golden_excluded": len(golden),
                    "licenses": LICENSES[role_key],
                    "tokens_estimate": scale["tokens_train_estimate"],
                    "note": (
                        "sha256 — хеш train-файла (golden в прогон не идёт); "
                        "tokens_estimate — оценка len/4 для tokens_seen"
                    ),
                },
                "scale": scale,
                "checks": report["checks"],
                "warnings": report["warnings"],
                "builder_card_sha256": "",
            }
            card_path = staged / role_key / "card.json"
            written = _write_json(card_path, card, staged)
            role_entries[role_key] = {
                "card": written["path"],
                "card_sha256": written["sha256"],
                "train_sha256": files["train"]["sha256"],
                "golden_sha256": files["golden"]["sha256"],
                "records": {
                    "train": len(train),
                    "golden": len(golden),
                    "total": len(train) + len(golden),
                },
                "scale": scale,
                "oracle": ORACLES[role_key],
            }
            totals["train"] += len(train)
            totals["golden"] += len(golden)
            totals["tokens_train_estimate"] += scale["tokens_train_estimate"]
            for key in (
                "golden_in_train",
                "secrets",
                "absolute_paths_meta",
                "absolute_paths_content",
            ):
                overall_checks[key] += report["checks"][key]
            if not report["checks"]["schema_valid"]:
                overall_checks["schema_invalid_files"] += 1

        if not role_entries:
            raise CollectError("ни одна роль не собрана: --roles пуст")

        mix_records = sorted(
            (record for records in train_by_role.values() for record in records),
            key=lambda r: str(r.get("id")),
        )
        mix_ids = [str(r.get("id")) for r in mix_records]
        if len(mix_ids) != len(set(mix_ids)):
            raise CollectError("mix: повтор id между ролями")
        if any(record.get("meta", {}).get("split") != "train" for record in mix_records):
            raise CollectError("mix: в объединённый train попал не train-сплит")
        mix_files = _write_jsonl(staged / "mix" / "train.jsonl", mix_records, staged)

        builder_card_path = staged / "builder" / "card.json"
        builder_written = _write_json(builder_card_path, builder_card, staged)

        selected = [role for role in ROLE_ORDER if role in role_entries]
        budget_total = sum(ROLE_BUDGETS[role] for role in selected) + (
            COMMON_BUDGET_TOKENS if len(selected) == len(ROLE_ORDER) else 0
        )
        tokens_by_role = {
            role: role_entries[role]["scale"]["tokens_train_estimate"]
            for role in selected
        }
        tokens_available = {
            "V1": sum(tokens_by_role.values()),
            "V2-R2": tokens_by_role.get("r2", 0),
            "V3": tokens_by_role.get("r2", 0) + tokens_by_role.get("r9", 0),
            "V4": tokens_by_role.get("r2", 0) + tokens_by_role.get("r4", 0),
        }
        variant_epochs = {
            variant: (
                round(VARIANT_BUDGETS[variant] / tokens, 2) if tokens else None
            )
            for variant, tokens in tokens_available.items()
        }
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "snapshot": snapshot,
            "created_at": _now(),
            "seed": args.seed,
            "role_contract": roles.ROLE_CONTRACT,
            "stage": {
                "contract": STAGE_CONTRACT,
                "stage_set": STAGE_SET_VERSION,
                "train_only": True,
                "golden_policy": "golden пишется рядом и в обучение не идёт никогда",
            },
            "roles": role_entries,
            "mix": {
                "path": mix_files["path"],
                "sha256": mix_files["sha256"],
                "bytes": mix_files["bytes"],
                "records": mix_files["records"],
                "tokens_estimate": sum(_record_tokens(r) for r in mix_records),
                "roles": selected,
                "note": "V1 (совместный микс); V2 — train.jsonl каждой роли",
            },
            "variants": {
                "V1": [mix_files["path"]],
                "V2": [role_entries[role]["card"] for role in selected],
                "V3": "база + LoRA: вход тот же per-role train (см. ADR-078 п.3)",
                "V4": "поэтапно: порядок ролей задаёт прогон, данные те же",
            },
            "variant_budgets": {
                "budgets_tokens": VARIANT_BUDGETS,
                "source": VARIANT_BUDGET_SOURCE,
                "tokens_available": tokens_available,
                "epochs_estimate": variant_epochs,
                "note": (
                    "бюджет варианта — в токенах (ADR-078 п.4); эпохи = бюджет "
                    "/ токены доступного снапшота; >3 эпох — сигнал обогащать "
                    "данные, а не крутить одно и то же"
                ),
            },
            "totals": {
                "roles": len(selected),
                "train": totals["train"],
                "golden": totals["golden"],
                "records": totals["train"] + totals["golden"],
                "tokens_train_estimate": totals["tokens_train_estimate"],
                "budget_tokens_total": budget_total,
                "budget_source": BUDGET_SOURCE,
            },
            "checks": {
                "golden_in_train": overall_checks["golden_in_train"],
                "secrets": overall_checks["secrets"],
                "absolute_paths_meta": overall_checks["absolute_paths_meta"],
                "absolute_paths_content": overall_checks["absolute_paths_content"],
                "schema_invalid_files": overall_checks["schema_invalid_files"],
            },
            "builder_card": {
                "path": "builder/card.json",
                "sha256": builder_written["sha256"],
                "records": {
                    "r2": builder_card["counts"]["r2"]["records"],
                    "r9": builder_card["counts"]["r9"]["records"],
                    "r4": builder_card["counts"]["r4"]["records"],
                },
                "skipped_sources": builder_card.get("skipped_sources"),
                "golden_demoted_for_ngrams": builder_card.get(
                    "golden_demoted_for_ngrams"
                ),
            },
            "license": "internal: контур кейса, внешнее распространение запрещено (AD-6/C-021)",
        }

        # Карточки ссылаются на хеш карточки производителя: правим после записи.
        for role in selected:
            role_card = json.loads(
                (staged / role / "card.json").read_text(encoding="utf-8")
            )
            role_card["builder_card_sha256"] = builder_written["sha256"]
            role_card["sources"]["builder_card_sha256"] = builder_written["sha256"]
            written = _write_json(staged / role / "card.json", role_card, staged)
            role_entries[role]["card_sha256"] = written["sha256"]

        manifest_path = staged / "manifest.json"
        _write_json(manifest_path, manifest)

        target = out_root / snapshot
        _install_snapshot(staged, target)
        return {
            "snapshot_dir": str(target),
            "manifest": manifest,
            "roles": role_entries,
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Проверка готового снапшота
# --------------------------------------------------------------------------- #


def verify_snapshot(snapshot_dir: Path) -> dict[str, Any]:
    """Пересчитать хеши, сплиты и бюджет снапшота; вернуть список нарушений."""
    violations: list[str] = []
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.exists():
        raise CollectError(f"{snapshot_dir}: нет manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        violations.append(
            f"manifest.schema={manifest.get('schema')!r} вместо {MANIFEST_SCHEMA!r}"
        )
    if manifest.get("stage", {}).get("contract") != STAGE_CONTRACT:
        violations.append("manifest.stage.contract не sft-roles")
    if manifest.get("stage", {}).get("train_only") is not True:
        violations.append("manifest.stage.train_only не true")

    role_entries = manifest.get("roles") or {}
    if not role_entries:
        violations.append("manifest.roles пуст")

    train_by_role: dict[str, list[dict[str, Any]]] = {}
    tokens_by_role: dict[str, int] = {}
    seen_roles: list[str] = []
    totals = {"train": 0, "golden": 0}
    for role_key in ROLE_ORDER:
        entry = role_entries.get(role_key)
        if not entry:
            continue
        seen_roles.append(role_key)
        card_path = snapshot_dir / str(entry.get("card"))
        if not card_path.exists():
            violations.append(f"{role_key}: нет карточки {entry.get('card')}")
            continue
        if _sha256_bytes(card_path.read_bytes()) != entry.get("card_sha256"):
            violations.append(f"{role_key}: sha256 карточки не совпал с манифестом")
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if card.get("role") != role_key.upper():
            violations.append(f"{role_key}: card.role={card.get('role')!r}")
        loaded: dict[str, list[dict[str, Any]]] = {}
        for split in ("train", "golden"):
            meta = (card.get("files") or {}).get(split) or {}
            path = snapshot_dir / str(meta.get("path"))
            if not path.exists():
                violations.append(f"{role_key}/{split}: нет файла {meta.get('path')}")
                continue
            payload = path.read_bytes()
            if _sha256_bytes(payload) != meta.get("sha256"):
                violations.append(f"{role_key}/{split}: sha256 файла не совпал")
            records = _load_jsonl(path)
            if len(records) != meta.get("records"):
                violations.append(
                    f"{role_key}/{split}: записей {len(records)} вместо "
                    f"{meta.get('records')}"
                )
            loaded[split] = records
        train = loaded.get("train", [])
        golden = loaded.get("golden", [])
        train_by_role[role_key] = train
        report = _validate_bundle(role_key, train, golden)
        for problem in report["errors"]:
            violations.append(f"{role_key}: {problem}")
        splits = card.get("splits") or {}
        if splits.get("train") != len(train):
            violations.append(f"{role_key}: card.splits.train не совпал с файлом")
        if splits.get("golden") != len(golden):
            violations.append(f"{role_key}: card.splits.golden не совпал с файлом")
        scale = _scale(role_key, train, golden)
        tokens_by_role[role_key] = scale["tokens_train_estimate"]
        if (card.get("scale") or {}).get("tokens_train_estimate") != scale[
            "tokens_train_estimate"
        ]:
            violations.append(f"{role_key}: оценка токенов train не совпала")
        if (card.get("scale") or {}).get("records_for_budget") != scale[
            "records_for_budget"
        ]:
            violations.append(f"{role_key}: records_for_budget не совпал")
        journal_card = card.get("journal_card") or {}
        if journal_card:
            expected_journal = {
                "sha256": (card.get("files") or {}).get("train", {}).get("sha256"),
                "train": len(train),
                "golden_excluded": len(golden),
                "licenses": (card.get("sources") or {}).get("licenses"),
                "tokens_estimate": scale["tokens_train_estimate"],
            }
            for key, value in expected_journal.items():
                if journal_card.get(key) != value:
                    violations.append(
                        f"{role_key}: journal_card.{key} не совпал с файлами"
                    )
        else:
            violations.append(f"{role_key}: нет journal_card (входной контракт §3)")
        totals["train"] += len(train)
        totals["golden"] += len(golden)

    mix = manifest.get("mix") or {}
    if mix:
        mix_path = snapshot_dir / str(mix.get("path"))
        if not mix_path.exists():
            violations.append(f"mix: нет файла {mix.get('path')}")
        else:
            payload = mix_path.read_bytes()
            if _sha256_bytes(payload) != mix.get("sha256"):
                violations.append("mix: sha256 не совпал")
            mix_records = _load_jsonl(mix_path)
            if len(mix_records) != mix.get("records"):
                violations.append("mix: число записей не совпало")
            union = sorted(
                str(record.get("id"))
                for records in train_by_role.values()
                for record in records
            )
            got = sorted(str(record.get("id")) for record in mix_records)
            if union != got:
                violations.append("mix: состав id не равен объединению ролей")
            if any(
                record.get("meta", {}).get("split") != "train"
                for record in mix_records
            ):
                violations.append("mix: в train попал не train-сплит")
    else:
        violations.append("mix отсутствует в манифесте")

    manifest_totals = manifest.get("totals") or {}
    if manifest_totals.get("train") != totals["train"]:
        violations.append("manifest.totals.train не совпал с файлами")
    if manifest_totals.get("golden") != totals["golden"]:
        violations.append("manifest.totals.golden не совпал с файлами")

    variant_budgets = manifest.get("variant_budgets") or {}
    if variant_budgets:
        available = {
            "V1": sum(tokens_by_role.values()),
            "V2-R2": tokens_by_role.get("r2", 0),
            "V3": tokens_by_role.get("r2", 0) + tokens_by_role.get("r9", 0),
            "V4": tokens_by_role.get("r2", 0) + tokens_by_role.get("r4", 0),
        }
        if variant_budgets.get("tokens_available") != available:
            violations.append("manifest.variant_budgets.tokens_available не совпал")
        expected_epochs = {
            variant: (
                round(VARIANT_BUDGETS[variant] / tokens, 2) if tokens else None
            )
            for variant, tokens in available.items()
        }
        if variant_budgets.get("epochs_estimate") != expected_epochs:
            violations.append("manifest.variant_budgets.epochs_estimate не совпал")

    checks = manifest.get("checks") or {}
    for key in ("golden_in_train", "secrets", "absolute_paths_meta"):
        if checks.get(key) not in (0, None):
            violations.append(f"manifest.checks.{key}={checks.get(key)}")
    if manifest.get("builder_card"):
        builder_path = snapshot_dir / str(manifest["builder_card"].get("path"))
        if not builder_path.exists():
            violations.append("builder/card.json отсутствует")
        elif _sha256_bytes(builder_path.read_bytes()) != manifest[
            "builder_card"
        ].get("sha256"):
            violations.append("builder/card.json: sha256 не совпал")

    return {
        "ok": not violations,
        "violations": violations,
        "roles": seen_roles,
        "records": totals,
        "snapshot": manifest.get("snapshot"),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_roles(raw: str) -> list[str]:
    return [role for role in ROLE_ORDER if role in roles.parse_roles(raw)]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Сборщик ролевых датасетов под стадию sft_roles (ADR-078): "
            "per-role train/golden + карточка + манифест, с проверкой хешей"
        )
    )
    parser.add_argument("--repo", default=".", help="корень репозитория")
    parser.add_argument("--evidence", default="evidence")
    parser.add_argument("--docs", default="docs/adr")
    parser.add_argument("--spine", default="ARCHITECTURE-SPINE.md")
    parser.add_argument("--constraints", default="CONSTRAINTS.yaml")
    parser.add_argument("--config", default="net/config-arch195m.json")
    parser.add_argument(
        "--roles",
        default="r9,r4",
        help="роли через запятую (r2|r9|r4); R2 требует --ledger",
    )
    parser.add_argument(
        "--out-root",
        default="~/gb10-shared/datasets/roles",
        help="каталог снапшотов ролевых датасетов (вне репозитория)",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="имя снапшота (по умолчанию roles-v1-s<seed>)",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--golden-frac", type=float, default=0.10)
    parser.add_argument("--n-r9", type=int, default=0)
    parser.add_argument("--n-r4", type=int, default=0)
    parser.add_argument("--n-r2", type=int, default=150)
    parser.add_argument("--synth-r4", type=int, default=0)
    parser.add_argument("--synth-r2", type=int, default=None)
    parser.add_argument(
        "--ledger", default=".arch-handoff/mode-ledger.jsonl", help="журнал режимов R2"
    )
    parser.add_argument("--modes-dir", default=None)
    parser.add_argument("--tool-schemas", default=None)
    parser.add_argument(
        "--allow-in-repo",
        action="store_true",
        help="разрешить out-root внутри репозитория (только для тестов)",
    )
    parser.add_argument(
        "--verify",
        default=None,
        metavar="SNAPSHOT_DIR",
        help="проверить готовый снапшот вместо сборки",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.selected_roles = parse_roles(args.roles)
    except roles.RoleBuildError as exc:
        parser.error(str(exc))
    if not args.selected_roles:
        parser.error("--roles пуст")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.verify:
            result = verify_snapshot(Path(args.verify).expanduser())
            if result["ok"]:
                print(
                    "collect_role_datasets: verify OK "
                    f"snapshot={result['snapshot']} roles={len(result['roles'])} "
                    f"train={result['records']['train']} "
                    f"golden={result['records']['golden']}",
                    file=sys.stderr,
                )
                return 0
            print("collect_role_datasets: verify FAIL", file=sys.stderr)
            for problem in result["violations"]:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        result = collect(args)
    except (CollectError, roles.RoleBuildError) as exc:
        print(f"collect_role_datasets: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        manifest = result["manifest"]
        roles_summary = " ".join(
            f"{role}={entry['records']['train']}train/"
            f"{entry['records']['golden']}golden"
            for role, entry in result["roles"].items()
        )
        print(
            "collect_role_datasets: "
            f"snapshot={result['snapshot_dir']} {roles_summary} "
            f"mix={manifest['mix']['records']} "
            f"tokens_train={manifest['totals']['tokens_train_estimate']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
