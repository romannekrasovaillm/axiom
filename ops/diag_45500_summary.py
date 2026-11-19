#!/usr/bin/env python3
"""Сводки диагностик ``diag-45500`` и ``diag-transition-46500`` (ADR-060).

Модуль переиспользуется двумя драйверами и поддерживает два режима.

Режим ``diag45500`` (по умолчанию) — абсолютный порог на pre-регионе.
Пишет ``summary.json`` ровно из семи полей::

    {"ckpt": ..., "pre_loss": ..., "post_loss": ..., "delta": ...,
     "verdict": "no_global_degradation|degradation_suspect|inconclusive",
     "threshold": ..., "ts": ...}

Режим ``transition`` — тренд на переходе W→Q: два чекпоинта (базовый
``c44100`` и новый ``c46500``) в каждом из двух отчётов.  Пишет ровно
девять полей::

    {"ckpt": ..., "pre_base": ..., "pre_new": ..., "delta_pre": ...,
     "post_base": ..., "post_new": ..., "delta_post": ...,
     "verdict": "degrades_further|stable|improving|inconclusive", "ts": ...}

Вердикт — по ``delta_pre``: ``> 0.32`` — degrades_further, ``0.22..0.32`` —
stable, ``< 0.22`` — improving.  Ошибка чтения/разбора pre-величин (нет файла,
битый JSON, нет записи чекпоинта, loss не число/не конечен) даёт вердикт
``inconclusive``; сбой post-половины оставляет её поля ``null``, но не отменяет
тренд по pre.  Код возврата в обоих случаях 0: сводка обязана появиться даже
при сбойной оценке, а падать из-за отчёта нельзя.

Канонический отчёт eval-инструмента хранит источники в
``checkpoints.<name>.w_holdout.loss``; в ТЗ тот же путь назван
``entries[].w_holdout.loss`` — принимаются обе раскладки (для ``entries``
списком имя записи берётся из поля ``name``).

CLI::

    # режим diag-45500
    diag_45500_summary.py --ckpt PATH --pre pre.json --post post.json \
        --threshold 4.365 --out summary.json

    # режим перехода W→Q
    diag_45500_summary.py --mode transition --ckpt PATH \
        --pre pre.json --post post.json --base-name c44100 --new-name c46500 \
        --degrade-threshold 0.32 --improve-threshold 0.22 --out summary.json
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

#: Transition: delta_pre > degrade_threshold — деградация продолжается.
VERDICT_DEGRADES_FURTHER = "degrades_further"
#: Transition: improve_threshold <= delta_pre <= degrade_threshold.
VERDICT_STABLE = "stable"
#: Transition: delta_pre < improve_threshold — сдвиг откатывается.
VERDICT_IMPROVING = "improving"

#: Пороги тренда перехода W→Q (ТЗ; базовый delta_pre 0.269 из diag-45500).
DEFAULT_DEGRADE_THRESHOLD = 0.32
DEFAULT_IMPROVE_THRESHOLD = 0.22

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


def _entry_label(entry: object, index: int) -> str:
    """Имя записи ``entries``: поле ``name``, иначе порядковый индекс."""
    if isinstance(entry, Mapping):
        name = entry.get("name")
        if isinstance(name, str) and name:
            return name
    return str(index)


def _scope_entries(
    document: Mapping[str, Any], scope: str
) -> list[tuple[str, object]]:
    """Записи области отчёта как пары (имя, запись)."""
    raw = document.get(scope)
    entries: list[tuple[str, object]] = []
    if isinstance(raw, Mapping):
        entries.extend((str(name), entry) for name, entry in raw.items())
    elif isinstance(raw, list):
        entries.extend(
            (_entry_label(entry, index), entry) for index, entry in enumerate(raw)
        )
    return entries


def extract_named_loss(document: object, name: str) -> float:
    """Вернуть ``w_holdout.loss`` записи чекпоинта с именем ``name``.

    В отличие от :func:`extract_w_holdout_loss`, запись выбирается по имени:
    в отчётах перехода W→Q законно лежат два чекпоинта (``c44100`` и
    ``c46500``) с разными loss, и «первая запись победила» здесь недопустима.
    """
    if not isinstance(document, Mapping):
        raise ValueError("корень отчёта — не JSON-объект")

    wanted = str(name)
    for scope in _REPORT_SCOPES:
        for label, entry in _scope_entries(document, scope):
            if label != wanted:
                continue
            loss = _loss_from_entry(entry)
            if loss is None:
                raise ValueError(f"{scope}.{label}: w_holdout.loss не найден")
            return loss
    raise ValueError(f"в отчёте нет записи чекпоинта {wanted!r}")


def read_named_report_loss(path: str | Path, name: str) -> float:
    """Прочитать отчёт и вернуть ``w_holdout.loss`` чекпоинта ``name``."""
    with Path(path).open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    return extract_named_loss(document, name)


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


#: Допуск сравнения: delta, полученная вычитанием float, на самой границе
#: может оказаться 0.3200000000000003.  Такая точка обязана попасть в
#: ``stable`` (границы включены), а не в соседний вердикт из-за IEEE-754.
_TREND_EPS = 1e-9


def _transition_verdict(
    delta_pre: float,
    degrade_threshold: float,
    improve_threshold: float,
) -> str:
    """Вердикт тренда по delta_pre (границы включены в ``stable``)."""
    if delta_pre > degrade_threshold + _TREND_EPS:
        return VERDICT_DEGRADES_FURTHER
    if delta_pre < improve_threshold - _TREND_EPS:
        return VERDICT_IMPROVING
    return VERDICT_STABLE


def build_transition_summary(
    ckpt: str | Path,
    pre_path: str | Path,
    post_path: str | Path,
    base_name: str,
    new_name: str,
    degrade_threshold: float = DEFAULT_DEGRADE_THRESHOLD,
    improve_threshold: float = DEFAULT_IMPROVE_THRESHOLD,
    now: datetime | None = None,
    errors: MutableSequence[str] | None = None,
) -> dict[str, Any]:
    """Собрать summary.json перехода W→Q; ошибки разбора pre дают inconclusive.

    ``base_name``/``new_name`` — имена чекпоинтов в отчётах eval-инструмента
    (``--ckpt NAME=PATH``): например, ``c44100`` и ``c46500``.  Вердикт
    определён только по ``delta_pre``: если pre-величины обе разобраны,
    вердикт выносится даже при сбойной post-половине (её поля остаются
    ``null``).  Не разобрана хотя бы одна pre-величина — ``inconclusive``.

    ``errors`` — необязательный приёмник человекочитаемых причин (для журнала
    драйвера); в сам summary.json он не попадает.
    """
    degrade_value = _finite_number(degrade_threshold, "degrade_threshold")
    improve_value = _finite_number(improve_threshold, "improve_threshold")
    if improve_value > degrade_value:
        raise ValueError(
            "improve_threshold не может быть больше degrade_threshold: "
            f"{improve_value} > {degrade_value}"
        )
    moment = now if now is not None else datetime.now(timezone.utc)
    timestamp = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    problems: list[str] = []
    pre_base: float | None = None
    pre_new: float | None = None
    post_base: float | None = None
    post_new: float | None = None
    for label, path, name in (
        ("pre_base", pre_path, base_name),
        ("pre_new", pre_path, new_name),
        ("post_base", post_path, base_name),
        ("post_new", post_path, new_name),
    ):
        try:
            loss = read_named_report_loss(path, name)
        except (OSError, ValueError) as exc:
            problems.append(f"{label} ({name}): {exc}")
            continue
        if label == "pre_base":
            pre_base = loss
        elif label == "pre_new":
            pre_new = loss
        elif label == "post_base":
            post_base = loss
        else:
            post_new = loss

    delta_pre: float | None = None
    delta_post: float | None = None
    if pre_base is None or pre_new is None:
        # Без обеих pre-величин тренд не определён — решение не выносится.
        verdict = VERDICT_INCONCLUSIVE
    else:
        delta_pre = pre_new - pre_base
        verdict = _transition_verdict(delta_pre, degrade_value, improve_value)
    if post_base is not None and post_new is not None:
        delta_post = post_new - post_base

    summary: dict[str, Any] = {
        "ckpt": str(ckpt),
        "pre_base": pre_base,
        "pre_new": pre_new,
        "delta_pre": delta_pre,
        "post_base": post_base,
        "post_new": post_new,
        "delta_post": delta_post,
        "verdict": verdict,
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
        description=(
            "Сводка диагностик ADR-060: diag-45500 (абсолютный порог) и "
            "diag-transition-46500 (тренд W→Q) по pre.json/post.json "
            "(axiom-eval-checkpoint/2; поля /1 сохранены)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("diag45500", "transition"),
        default="diag45500",
        help="диагностика: абсолютный порог или тренд перехода W→Q",
    )
    parser.add_argument("--ckpt", required=True, help="путь чекпоинта (поле ckpt)")
    parser.add_argument("--pre", required=True, type=Path, help="отчёт оценки pre-региона")
    parser.add_argument("--post", required=True, type=Path, help="отчёт оценки post-региона")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="режим diag45500: порог pre_loss (<= — no_global_degradation)",
    )
    parser.add_argument(
        "--base-name",
        default=None,
        help="режим transition: имя базового чекпоинта в отчёте (например c44100)",
    )
    parser.add_argument(
        "--new-name",
        default=None,
        help="режим transition: имя нового чекпоинта в отчёте (например c46500)",
    )
    parser.add_argument(
        "--degrade-threshold",
        type=float,
        default=DEFAULT_DEGRADE_THRESHOLD,
        help="режим transition: delta_pre > порога — degrades_further",
    )
    parser.add_argument(
        "--improve-threshold",
        type=float,
        default=DEFAULT_IMPROVE_THRESHOLD,
        help="режим transition: delta_pre < порога — improving",
    )
    parser.add_argument("--out", required=True, type=Path, help="куда записать summary.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prefix = "[diag-transition-46500]" if args.mode == "transition" else "[diag-45500]"

    problems: list[str] = []
    if args.mode == "transition":
        if not args.base_name or not args.new_name:
            print(
                f"{prefix} ERROR: режим transition требует "
                "--base-name и --new-name",
                file=sys.stderr,
            )
            return 2
        try:
            summary = build_transition_summary(
                ckpt=args.ckpt,
                pre_path=args.pre,
                post_path=args.post,
                base_name=args.base_name,
                new_name=args.new_name,
                degrade_threshold=args.degrade_threshold,
                improve_threshold=args.improve_threshold,
                errors=problems,
            )
        except ValueError as exc:
            print(f"{prefix} ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        if args.threshold is None:
            print(
                f"{prefix} ERROR: режим diag45500 требует --threshold",
                file=sys.stderr,
            )
            return 2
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
            print(f"{prefix} ERROR: {exc}", file=sys.stderr)
            return 2

    write_summary(args.out, summary)
    for problem in problems:
        print(f"{prefix} WARN: {problem}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
