#!/usr/bin/env python3
"""Сводка диагностики ``diag-45500`` (ADR-060, поправка 2026-11-14).

Читает два отчёта ``tools/eval_checkpoint.py`` (схема
``axiom-eval-checkpoint/1``) и пишет ``summary.json`` ровно из семи полей::

    {"ckpt": ..., "pre_loss": ..., "post_loss": ..., "delta": ...,
     "verdict": "no_global_degradation|degradation_suspect|inconclusive",
     "threshold": ..., "ts": ...}

Канонический отчёт eval-инструмента хранит источники в
``checkpoints.<name>.w_holdout.loss``; в ТЗ тот же путь назван
``entries[].w_holdout.loss`` — принимаются обе раскладки.  Любая ошибка
чтения/разбора (нет файла, битый JSON, loss не число/не конечен) даёт
вердикт ``inconclusive`` и код 0: сводка обязана появиться даже при сбойной
оценке, а падать из-за отчёта нельзя.

CLI::

    diag_45500_summary.py --ckpt PATH --pre pre.json --post post.json \
        --threshold 4.365 --out summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, MutableSequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: pre_loss <= threshold — глобальной деградации не видно.
VERDICT_NO_DEGRADATION = "no_global_degradation"
#: pre_loss > threshold — сдвиг требует разбора.
VERDICT_DEGRADATION_SUSPECT = "degradation_suspect"
#: Отчёт не прочитан/не разобран — решение не выносится.
VERDICT_INCONCLUSIVE = "inconclusive"

#: Источники отчёта в порядке приоритета.
_REPORT_SCOPES = ("checkpoints", "entries")


def _finite_number(value: object, what: str) -> float:
    """Привести число к float; bool, строки и NaN/Inf отвергаются."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what}: ожидалось число, получено {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what}: число не конечно ({value!r})")
    return number


def _loss_from_entry(entry: object) -> float | None:
    """Достать ``w_holdout.loss`` из одной записи отчёта."""
    if not isinstance(entry, Mapping):
        return None
    window = entry.get("w_holdout")
    if not isinstance(window, Mapping) or "loss" not in window:
        return None
    return _finite_number(window["loss"], "w_holdout.loss")


def extract_w_holdout_loss(document: object) -> float:
    """Вернуть loss источника ``w_holdout`` из документа отчёта.

    Поддерживаются ``checkpoints`` (dict, канон eval_checkpoint.py) и
    ``entries`` (dict или list, формулировка ТЗ).  Если записей несколько и
    loss в них расходится — это неоднозначность, а не «первая победила».
    """
    if not isinstance(document, Mapping):
        raise ValueError("корень отчёта — не JSON-объект")

    entries: list[tuple[str, object]] = []
    for scope in _REPORT_SCOPES:
        raw = document.get(scope)
        if isinstance(raw, Mapping):
            entries.extend((f"{scope}.{name}", entry) for name, entry in raw.items())
        elif isinstance(raw, list):
            entries.extend((f"{scope}[{index}]", entry) for index, entry in enumerate(raw))
        if entries:
            break
    if not entries:
        raise ValueError("в отчёте нет ни checkpoints, ни entries")

    losses: list[tuple[str, float]] = []
    for label, entry in entries:
        try:
            loss = _loss_from_entry(entry)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        if loss is not None:
            losses.append((label, loss))
    if not losses:
        raise ValueError("w_holdout.loss не найден в отчёте")

    values = {loss for _, loss in losses}
    if len(values) > 1:
        raise ValueError(f"неоднозначный w_holdout.loss: {sorted(values)}")
    return losses[0][1]


def read_report_loss(path: str | Path) -> float:
    """Прочитать отчёт и вернуть ``w_holdout.loss``."""
    with Path(path).open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    return extract_w_holdout_loss(document)


def build_summary(
    ckpt: str | Path,
    pre_path: str | Path,
    post_path: str | Path,
    threshold: float,
    now: datetime | None = None,
    errors: MutableSequence[str] | None = None,
) -> dict[str, Any]:
    """Собрать summary.json; ошибки разбора не бросаются, а дают inconclusive.

    ``errors`` — необязательный приёмник человекочитаемых причин (для журнала
    драйвера); в сам summary.json он не попадает.
    """
    threshold_value = _finite_number(threshold, "threshold")
    moment = now if now is not None else datetime.now(timezone.utc)
    timestamp = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    problems: list[str] = []
    pre_loss: float | None = None
    post_loss: float | None = None
    try:
        pre_loss = read_report_loss(pre_path)
    except (OSError, ValueError) as exc:
        problems.append(f"pre: {exc}")
    try:
        post_loss = read_report_loss(post_path)
    except (OSError, ValueError) as exc:
        problems.append(f"post: {exc}")

    delta: float | None = None
    if pre_loss is None or post_loss is None:
        verdict = VERDICT_INCONCLUSIVE
    else:
        delta = post_loss - pre_loss
        if pre_loss <= threshold_value:
            verdict = VERDICT_NO_DEGRADATION
        else:
            verdict = VERDICT_DEGRADATION_SUSPECT

    summary: dict[str, Any] = {
        "ckpt": str(ckpt),
        "pre_loss": pre_loss,
        "post_loss": post_loss,
        "delta": delta,
        "verdict": verdict,
        "threshold": threshold_value,
        "ts": timestamp,
    }
    if errors is not None:
        errors.extend(problems)
    return summary


def write_summary(path: str | Path, summary: Mapping[str, Any]) -> None:
    """Атомарно записать summary.json (temp-файл рядом, затем rename)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diag_45500_summary.py",
        description="Сводка diag-45500 по pre.json/post.json (axiom-eval-checkpoint/1).",
    )
    parser.add_argument("--ckpt", required=True, help="путь чекпоинта (поле ckpt)")
    parser.add_argument("--pre", required=True, type=Path, help="отчёт оценки pre-региона")
    parser.add_argument("--post", required=True, type=Path, help="отчёт оценки post-региона")
    parser.add_argument(
        "--threshold",
        required=True,
        type=float,
        help="порог pre_loss (<= — no_global_degradation)",
    )
    parser.add_argument("--out", required=True, type=Path, help="куда записать summary.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    problems: list[str] = []
    try:
        summary = build_summary(
            ckpt=args.ckpt,
            pre_path=args.pre,
            post_path=args.post,
            threshold=args.threshold,
            errors=problems,
        )
    except ValueError as exc:
        # Негодный порог/аргументы — единственный путь к коду 2.
        print(f"[diag-45500] ERROR: {exc}", file=sys.stderr)
        return 2

    write_summary(args.out, summary)
    for problem in problems:
        print(f"[diag-45500] WARN: {problem}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
