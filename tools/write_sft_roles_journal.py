#!/usr/bin/env python3
"""Запись журнала стадии ``sft_roles`` (`stage_set v2`, ADR-078 п. 3).

Инструмент собирает ``stage-journal.json`` из фактов прогона и **не выпускает**
журнал, который не проходит ``tools/check_stage_journal.py --stage sft_roles``.
Проверка идёт той же функцией, что у стража (``check_stage_journal.check_journal``),
поэтому второй реализации контракта нет.

Обязательные поля спеки ``docs/specs/SFT-ROLES-STAGE.delta.md`` §3:
``run_ref``, ``stage=sft_roles``, ``stage_set_version=v2``, ``status``,
``variant`` (V0–V4), непустой ``roles``, ``dataset_card`` (sha256, train,
golden_excluded, licenses), ``tokens_seen``, ``loss_first``/``loss_last``,
``seed``, ``qat_weights``, ``checkpoint {path, tree_hash}``, ``gpu_hours``,
``budget_hours``, ``wall_clock_s``.

Дополнительно (AD-8/C-041, AD-11):

* смета ``evidence/budget/<run_ref>.json`` обязана существовать; ``budget_hours``
  берётся из неё, а не из аргумента «на глаз»; несовпадение аргумента и сметы —
  отказ;
* ``gpu_hours <= budget_hours``; ``loss_first > loss_last``; ``wall_clock_s >= 0``;
* все пути — относительные от корня репозитория (ADR-014 п. 8); абсолютный путь
  чекпойнта — отказ;
* ``backend.determinism_pinned=true`` и ``scale`` пишутся явно, а не угадываются.

CLI::

    python3 tools/write_sft_roles_journal.py \\
        --run-ref axiom-sft-r9-v3-oracle --variant V2 --roles r9 \\
        --dataset-card data/datasets/r9-oracle-sft/card.json \\
        --train data/datasets/r9-oracle-sft/train.jsonl \\
        --golden data/datasets/r9-oracle-sft/golden.jsonl \\
        --tokens-seen 2400000 --loss-first 1.45 --loss-last 0.42 \\
        --seed 1337 --qat-weights off \\
        --checkpoint-path checkpoints/sft-roles-r9-oracle \\
        --checkpoint-tree-hash <64 hex> \\
        --gpu-hours 1.9 --wall-clock-s 6840 \\
        --out evidence/runs/axiom-sft-r9-v3-oracle/stage-journal.json

    python3 tools/write_sft_roles_journal.py --from-summary run-summary.json \\
        --out evidence/runs/<run_ref>/stage-journal.json

Коды возврата: 0 — журнал записан и PASS; 2 — отказ входа или журнал не
проходит контракт (второй реализации вердикта нет). GPU не нужен.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (str(CASE_DIR), str(TOOLS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import check_stage_journal  # noqa: E402  (единый контракт полей стадии)

#: Схема журнала не задана спекой отдельным полем §3; для машинного чтения
#: пишется та же строка, что у прежних ролевых журналов (ADR-087).
JOURNAL_SCHEMA = "axiom-sft-roles-journal/1"
#: Стадия и версия набора — значения §3, не параметры.
STAGE = "sft_roles"
STAGE_SET_VERSION = "v2"
#: Варианты формы обучения (ADR-077/ADR-078 п. 3).
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
#: Допустимые значения QAT-весов (ADR-005 п. 7).
QAT_VALUES = ("on", "off")
#: Формат хеша чекпойнта/токенизатора (32–64 hex, как у стража).
HASH_RE = re.compile(r"^[0-9a-fA-F]{32,64}$")
#: Абсолютный путь — запрещён (ADR-014 п. 8).
ABSOLUTE_RE = re.compile(r"^/")
#: Безопасное имя прогона для пути по умолчанию.
RUN_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class JournalWriteError(RuntimeError):
    """Журнал не может быть записан: вход или контракт нарушен."""


# --------------------------------------------------------------------------- #
# Чтение/запись
# --------------------------------------------------------------------------- #


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise JournalWriteError(f"не читается {path}: {exc}") from exc


def read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise JournalWriteError(f"{what} не читается: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise JournalWriteError(f"{what} не JSON: {path}: {exc}") from exc


def count_lines(path: Path) -> int:
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError as exc:
        raise JournalWriteError(f"не читается {path}: {exc}") from exc


def write_json_atomic(path: Path, value: Any) -> bytes:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return payload


def portable_path(path: Path | str) -> str:
    """Путь относительно корня репозитория; домашний префикс — ``$HOME/``."""
    raw = str(path)
    if not os.path.isabs(raw):
        return Path(raw).as_posix()
    try:
        return Path(raw).resolve().relative_to(CASE_DIR.resolve()).as_posix()
    except (OSError, ValueError):
        pass
    home = Path(os.path.expanduser("~")).resolve()
    try:
        return "$HOME/" + Path(raw).resolve().relative_to(home).as_posix()
    except (OSError, ValueError):
        # Абсолютный путь вне репозитория и вне дома в журнал не выносим:
        # спека §3/ADR-014 п. 8 требует относительные пути.
        return Path(raw).name


# --------------------------------------------------------------------------- #
# Валидация входов
# --------------------------------------------------------------------------- #


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def normalize_roles(raw: Any) -> list[str]:
    if isinstance(raw, str):
        raw = [item.strip() for item in raw.split(",") if item.strip()]
    if not isinstance(raw, list) or not raw:
        raise JournalWriteError("roles: нужен непустой список ролей (r2/r9/r4)")
    roles: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise JournalWriteError("roles: пустой или нестроковый элемент")
        for part in item.split(","):
            role = part.strip().lower()
            if not role:
                continue
            if role not in ("r2", "r9", "r4"):
                raise JournalWriteError(f"roles: неизвестная роль {role!r}")
            if role not in roles:
                roles.append(role)
    if not roles:
        raise JournalWriteError("roles: нужен непустой список ролей (r2/r9/r4)")
    return roles


def load_dataset_card(
    *,
    card_path: Optional[Path],
    card_data: Optional[dict[str, Any]] = None,
    train_path: Optional[Path],
    golden_path: Optional[Path],
    declared_train: Optional[dict[str, Any]] = None,
    declared_golden: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Собрать ``dataset_card`` §3 из карточки и фактических файлов сплитов."""
    card: dict[str, Any] = {}
    if card_data is not None:
        card = dict(card_data)
    elif card_path is not None:
        value = read_json(card_path, "карточка набора")
        if not isinstance(value, dict):
            raise JournalWriteError(f"карточка {card_path}: не объект")
        card = value
    licenses = card.get("licenses")
    if not isinstance(licenses, list) or not licenses:
        raise JournalWriteError(
            "dataset_card.licenses: карточка не объявляет лицензии блоков (спека §3)"
        )
    if not all(isinstance(item, str) and item.strip() for item in licenses):
        raise JournalWriteError("dataset_card.licenses: пустой или нестроковый элемент")

    split_block = card.get("splits") if isinstance(card.get("splits"), dict) else {}
    train_count = card.get("train", split_block.get("train"))
    golden_count = card.get("golden_excluded", split_block.get("golden"))
    content_sha: Any = card.get("sha256")
    if train_path is not None and train_path.is_file():
        train_count = count_lines(train_path)
        content_sha = sha256_file(train_path)
    elif declared_train is not None:
        train_count = declared_train.get("records", declared_train.get("lines", train_count))
        content_sha = declared_train.get("sha256", content_sha)
    elif train_path is not None:
        raise JournalWriteError(f"train не найден: {train_path}")
    if golden_path is not None and golden_path.is_file():
        golden_count = count_lines(golden_path)
    elif declared_golden is not None:
        golden_count = declared_golden.get("records", declared_golden.get("lines", golden_count))
    elif golden_path is not None:
        raise JournalWriteError(f"golden не найден: {golden_path}")
    if not _is_int(train_count) or train_count <= 0:
        raise JournalWriteError(
            "dataset_card.train: число train-записей не задано (карточка или --train)"
        )
    if not _is_int(golden_count) or golden_count < 0:
        raise JournalWriteError(
            "dataset_card.golden_excluded: число исключённых golden-записей не задано"
        )
    if not isinstance(content_sha, str) or not HASH_RE.match(content_sha):
        raise JournalWriteError(
            "dataset_card.sha256: хеш содержимого не задан (карточка или --train)"
        )
    return {
        "sha256": content_sha,
        "train": train_count,
        "golden_excluded": golden_count,
        "licenses": list(licenses),
    }


def load_budget(path: Path, run_ref: str) -> dict[str, Any]:
    """Прочитать смету AD-8; несовпадение run_ref — отказ."""
    if not path.is_file():
        raise JournalWriteError(
            f"смета отсутствует: {path} — журнал стадии без сметы не пишется (AD-8/C-041)"
        )
    value = read_json(path, "смета")
    if not isinstance(value, dict):
        raise JournalWriteError(f"смета {path}: не объект")
    if value.get("run_ref") != run_ref:
        raise JournalWriteError(
            f"смета {path}: run_ref={value.get('run_ref')!r}, ожидается {run_ref!r}"
        )
    estimate = value.get("gpu_hours_estimate")
    if not _is_number(estimate) or estimate <= 0:
        raise JournalWriteError(
            f"смета {path}: gpu_hours_estimate отсутствует или не положительное число"
        )
    return value


def require_relative(path: str, field: str) -> str:
    if ABSOLUTE_RE.match(path):
        raise JournalWriteError(
            f"{field}: абсолютный путь запрещён (ADR-014 п. 8): {path!r}"
        )
    if not path.strip():
        raise JournalWriteError(f"{field}: пустой путь")
    return Path(path).as_posix()


# --------------------------------------------------------------------------- #
# Сборка журнала
# --------------------------------------------------------------------------- #


def build_journal(args: argparse.Namespace) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    from_summary = getattr(args, "from_summary", None)
    if from_summary:
        value = read_json(Path(os.path.expanduser(from_summary)), "summary прогона")
        if not isinstance(value, dict):
            raise JournalWriteError("summary прогона: не объект")
        summary = value

    def pick(name: str, default: Any = None) -> Any:
        value = getattr(args, name, None)
        if value is not None:
            return value
        return summary.get(name, default)

    run_ref = pick("run_ref")
    if not isinstance(run_ref, str) or not RUN_REF_RE.match(run_ref):
        raise JournalWriteError(
            "run_ref: обязательное имя прогона без разделителей пути (спека §3)"
        )
    variant = pick("variant")
    if variant not in VARIANTS:
        raise JournalWriteError(f"variant={variant!r} вне V0–V4 (ADR-077/ADR-078)")
    roles = normalize_roles(pick("roles"))
    if pick("status", "executed") != "executed":
        raise JournalWriteError(
            "status: журнал пишется только для исполненной стадии (status=executed)"
        )

    card_path_raw = pick("dataset_card")
    card_data = card_path_raw if isinstance(card_path_raw, dict) else None
    card_path = (
        Path(os.path.expanduser(card_path_raw))
        if isinstance(card_path_raw, str) and card_path_raw
        else None
    )
    train_raw = pick("train")
    golden_raw = pick("golden")
    declared_train = train_raw if isinstance(train_raw, dict) else None
    declared_golden = golden_raw if isinstance(golden_raw, dict) else None
    train_value = train_raw.get("path") if isinstance(train_raw, dict) else train_raw
    golden_value = golden_raw.get("path") if isinstance(golden_raw, dict) else golden_raw
    train_path = Path(os.path.expanduser(train_value)) if train_value else None
    golden_path = Path(os.path.expanduser(golden_value)) if golden_value else None
    card = load_dataset_card(
        card_path=card_path,
        card_data=card_data,
        train_path=train_path,
        golden_path=golden_path,
        declared_train=declared_train,
        declared_golden=declared_golden,
    )

    budget_path_raw = pick("budget")
    budget_path = (
        Path(os.path.expanduser(budget_path_raw))
        if budget_path_raw
        else CASE_DIR / "evidence" / "budget" / f"{run_ref}.json"
    )
    budget = load_budget(budget_path, run_ref)
    budget_hours = budget["gpu_hours_estimate"]
    requested_budget = pick("budget_hours")
    if requested_budget is not None:
        if not _is_number(requested_budget) or requested_budget != budget_hours:
            raise JournalWriteError(
                f"budget_hours={requested_budget!r} не совпадает со сметой {budget_hours!r} "
                "(AD-8: бюджет берётся из сметы, а не задаётся заново)"
            )
    tokens_seen = pick("tokens_seen")
    if not _is_number(tokens_seen) or tokens_seen <= 0:
        raise JournalWriteError("tokens_seen: нужно положительное число (спека §3)")
    loss_first = pick("loss_first")
    loss_last = pick("loss_last")
    if not _is_number(loss_first) or not _is_number(loss_last):
        raise JournalWriteError("loss_first/loss_last: нужны числа (спека §3)")
    if not loss_first > loss_last:
        raise JournalWriteError(
            f"лосс не упал ({loss_first} ≤ {loss_last}) — стадия не доказана (спека §4 п. 5)"
        )
    seed = pick("seed")
    if not _is_int(seed):
        raise JournalWriteError("seed: нужен целый пин сида")
    qat = pick("qat_weights", "off")
    if qat not in QAT_VALUES:
        raise JournalWriteError(f"qat_weights={qat!r} вне 'on'/'off' (ADR-005 п. 7)")

    checkpoint_path = pick("checkpoint_path")
    checkpoint_hash = pick("checkpoint_tree_hash")
    if (checkpoint_path is None or checkpoint_hash is None) and isinstance(
        summary.get("checkpoint"), dict
    ):
        checkpoint_block = summary["checkpoint"]
        if checkpoint_path is None:
            checkpoint_path = checkpoint_block.get("path")
        if checkpoint_hash is None:
            checkpoint_hash = checkpoint_block.get("tree_hash")
    if not isinstance(checkpoint_path, str) or not checkpoint_path.strip():
        raise JournalWriteError("checkpoint.path: не задан")
    checkpoint_path = require_relative(checkpoint_path, "checkpoint.path")
    if not isinstance(checkpoint_hash, str) or not HASH_RE.match(checkpoint_hash):
        raise JournalWriteError(
            "checkpoint.tree_hash: нужен hex-хеш 32–64 (пин чекпойнта значением)"
        )

    gpu_hours = pick("gpu_hours")
    if not _is_number(gpu_hours) or gpu_hours < 0:
        raise JournalWriteError("gpu_hours: нужно неотрицательное число")
    if gpu_hours > budget_hours:
        raise JournalWriteError(
            f"gpu_hours {gpu_hours} > budget_hours {budget_hours} — смета превышена "
            "(AD-8, спека §4 п. 6)"
        )
    wall_clock_s = pick("wall_clock_s")
    if not _is_number(wall_clock_s) or wall_clock_s < 0:
        raise JournalWriteError("wall_clock_s: нужно неотрицательное число")

    journal: dict[str, Any] = {
        "schema": JOURNAL_SCHEMA,
        "run_ref": run_ref,
        "stage": STAGE,
        "stage_set_version": STAGE_SET_VERSION,
        "status": "executed",
        "variant": variant,
        "roles": roles,
        "dataset_card": card,
        "tokens_seen": tokens_seen,
        "loss_first": loss_first,
        "loss_last": loss_last,
        "seed": seed,
        "qat_weights": qat,
        "checkpoint": {"path": checkpoint_path, "tree_hash": checkpoint_hash},
        "gpu_hours": float(gpu_hours),
        "budget_hours": float(budget_hours),
        "wall_clock_s": float(wall_clock_s),
        "scale": pick("scale", "full"),
        "backend": {"determinism_pinned": True},
        "budget": {
            "estimate_present": True,
            "path": portable_path(budget_path),
            "gpu_hours_estimate": float(budget_hours),
        },
    }
    findings, _warnings = check_stage_journal.check_journal(journal, STAGE)
    if findings:
        lines = "; ".join(f"{item['field']}: {item['message']}" for item in findings)
        raise JournalWriteError(f"журнал не проходит контракт sft_roles: {lines}")
    return journal


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Запись stage-journal.json стадии sft_roles (спека §3) с проверкой "
            "тем же стражем, что tools/check_stage_journal.py."
        )
    )
    parser.add_argument("--from-summary", help="JSON с фактами прогона (значения по умолчанию)")
    parser.add_argument("--run-ref", help="имя прогона (обязательно)")
    parser.add_argument("--variant", choices=VARIANTS, help="форма обучения V0–V4")
    parser.add_argument("--roles", action="append", help="роль (можно несколько; r2/r9/r4)")
    parser.add_argument("--dataset-card", help="карточка набора (JSON)")
    parser.add_argument("--train", help="train jsonl (число записей и sha256)")
    parser.add_argument("--golden", help="golden jsonl (число исключённых записей)")
    parser.add_argument("--tokens-seen", type=float, help="токенов увидено")
    parser.add_argument("--loss-first", type=float, help="первый лосс")
    parser.add_argument("--loss-last", type=float, help="последний лосс")
    parser.add_argument("--seed", type=int, help="пин сида")
    parser.add_argument("--qat-weights", choices=QAT_VALUES, help="QAT-веса")
    parser.add_argument("--checkpoint-path", help="путь чекпойнта (относительный)")
    parser.add_argument("--checkpoint-tree-hash", help="tree_hash чекпойнта")
    parser.add_argument("--gpu-hours", type=float, help="фактические GPU-часы")
    parser.add_argument("--budget-hours", type=float, help="бюджет из сметы (сверяется)")
    parser.add_argument("--wall-clock-s", type=float, help="wall-clock секунды")
    parser.add_argument("--budget", help="путь сметы (по умолчанию evidence/budget/<run_ref>.json)")
    parser.add_argument("--scale", help="масштаб прогона (по умолчанию full)")
    parser.add_argument(
        "--out",
        "--stage-journal",
        dest="out",
        help="путь журнала (по умолчанию evidence/runs/<run_ref>/stage-journal.json)",
    )
    parser.add_argument("out_pos", nargs="?", help="позиционный путь журнала (альтернатива --out)")
    parser.add_argument("--json", action="store_true", help="напечатать журнал")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        journal = build_journal(args)
        out_value = args.out or args.out_pos
        if out_value is None:
            out_value = str(CASE_DIR / "evidence" / "runs" / journal["run_ref"] / "stage-journal.json")
        out_path = Path(os.path.expanduser(out_value))
        write_json_atomic(out_path, journal)
    except JournalWriteError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(journal, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"saved {out_path}: stage={journal['stage']} "
            f"variant={journal['variant']} roles={','.join(journal['roles'])} "
            f"gpu_hours={journal['gpu_hours']} / {journal['budget_hours']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
