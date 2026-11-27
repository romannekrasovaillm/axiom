#!/usr/bin/env python3
"""Гигиена eval-числа: PPL без идентичности среза — не число (EVAL-HYGIENE §3).

Находка адверсариального ревью эвиденса 27.11.2026: два отчёта об одном и том
же чекпойнте дают «PPL базы» 203,53 и 1190,71 — разница 5,8× создана срезом и
режимом (n=64 против n=20, batch 2 против 1, разные наборы), а не моделью.
Читатель сравнивает «×2,02» и «×2,19» и приписывает разницу модели.  Это класс
ошибки Лагуны (LAG-ADR-025/041/044): число без протокола — справочное.

Прибор механически проверяет каждый ``evidence/**/*.json`` (рекурсивно, кроме
записей датчиков ``evidence/facts/S-*.jsonl``), в котором встречается ключ
``ppl`` (на любой глубине).  Требования:

* **идентичность среза** — у каждой записи с числом ``ppl`` (в том же объекте,
  где лежит ключ; протокол-блок уровнем выше её не подменяет):
  ``holdout`` или ``holdout_sha256`` (непустая строка), ``n_texts`` (int > 0),
  ``n_tokens`` (int > 0), ``batch_size`` (int > 0), ``add_bos`` (bool);
* **согласие сторон** — если в файле больше одного PPL-числа (сравнение
  base/after), у всех сторон идентичность обязана совпадать поле в поле;
  расхождение — находка ``slice_mismatch`` с именами полей;
* **подтверждённая чистота** — если в файле встречается слово ``clean`` или
  ``чист`` (регистронезависимо; механический прокси «применительно к набору»),
  обязан быть ``leak_check.overlap_count`` (int, == 0) **или**
  ``leak_check.fact_ref`` на файл факта ``S-016.jsonl``, в котором последняя
  запись ``overlap_count`` имеет ``status: ok`` и ``value == 0``; иначе —
  находка ``clean_unsupported``.

Отчёт (схема ``axiom-ppl-identity/1``)::

    {"schema": "axiom-ppl-identity/1",
     "passed": bool,
     "checked_files": N,
     "findings": [{"file": ..., "code": "missing_identity|slice_mismatch|clean_unsupported",
                   "detail": ...}],
     "skipped": [{"file": ..., "reason": ...}]}

Коды возврата:

* ``0`` — PASS: все PPL-числа с идентичностью, стороны согласны, чистота
  подтверждена;
* ``1`` — есть находки (включая нечитаемый JSON: это находка, а не пропуск);
* ``2`` — проверить нечего или вход нечитаем (нет ``evidence/``, нет ни одного
  JSON с числом ``ppl``, ``--repo`` не каталог).  «Нечего проверять» — тоже не
  PASS: гейт на ``command_succeeds`` краснеет и на коде 2.

Прибор ничего не чинит и не ищет «правильный» порог: красный результат
закрывается пересъёмкой числа с идентичностью среза или пометкой числа
справочным (legacy-not-checked), а не правкой проверки.

Запуск::

    python3 tools/check_ppl_identity.py --repo . [--json OUT] [--quiet]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator

#: Схема отчёта прибора.
REPORT_SCHEMA = "axiom-ppl-identity/1"

EXIT_PASS = 0
EXIT_FINDINGS = 1
EXIT_CANNOT = 2

#: Ключ числа и обязательные поля идентичности среза.
PPL_KEY = "ppl"
INT_FIELDS = ("n_texts", "n_tokens", "batch_size")
BOOL_FIELDS = ("add_bos",)
IDENTITY_FIELDS = ("holdout",) + INT_FIELDS + BOOL_FIELDS

#: Сенсор чистоты eval-набора (AD-12 / C-043): файл факта и запись пересечения.
LEAK_SENSOR_FILE = "S-016.jsonl"
LEAK_FACT = "overlap_count"

#: Слова-триггеры заявления о чистоте набора.
_CLEAN_TOKENS = ("clean",)
_CLEAN_PREFIXES = ("чист",)
_TOKEN_SPLIT = re.compile(r"[^0-9a-zа-яё]+")

#: Потолок перечисляемых сторон в detail — отчёт остаётся читаемым.
MAX_SIDES_IN_DETAIL = 8


def _is_int(value: Any) -> bool:
    """Строгий int: bool — не число (JSON true/false не проходит как 1/0)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """PPL-число: int/float, но не bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --------------------------------------------------------------------------- #
# Обход JSON: PPL-числа и заявления о чистоте
# --------------------------------------------------------------------------- #


def iter_ppl_records(data: Any) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Найти все числовые ``ppl``-записи.

    Возвращает ``(records, nonnumeric)``: ``records`` — пары
    ``(путь_объекта-с-числом, сам объект)``; ``nonnumeric`` — пути ключей
    ``ppl``, значение которых не число (например, честное «не исполнен»).
    """
    records: list[tuple[str, dict[str, Any]]] = []
    nonnumeric: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                child_path = f"{path}.{key}" if path else str(key)
                if key == PPL_KEY:
                    if _is_number(child):
                        records.append((path, node))
                        continue
                    nonnumeric.append(child_path)
                walk(child, child_path)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f"{path}[{index}]")

    walk(data, "")
    return records, nonnumeric


def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN_SPLIT.split(text.lower()) if token]


def _has_clean_token(text: str) -> bool:
    return any(
        token in _CLEAN_TOKENS or token.startswith(_CLEAN_PREFIXES)
        for token in _tokens(text)
    )


def find_clean_claim(data: Any) -> str | None:
    """Путь первого ключа/строки со словом clean/чист (None — слова нет)."""
    def walk(node: Any, path: str) -> str | None:
        if isinstance(node, dict):
            for key, child in node.items():
                child_path = f"{path}.{key}" if path else str(key)
                if _has_clean_token(str(key)):
                    return child_path
                found = walk(child, child_path)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for index, child in enumerate(node):
                found = walk(child, f"{path}[{index}]")
                if found is not None:
                    return found
        elif isinstance(node, str):
            if _has_clean_token(node):
                return path or "<root>"
        return None

    return walk(data, "")


def _iter_leak_checks(node: Any) -> Iterator[dict[str, Any]]:
    """Все объекты ``leak_check`` на любой глубине файла."""
    if isinstance(node, dict):
        for key, child in node.items():
            if key == "leak_check" and isinstance(child, dict):
                yield child
            yield from _iter_leak_checks(child)
    elif isinstance(node, list):
        for child in node:
            yield from _iter_leak_checks(child)


# --------------------------------------------------------------------------- #
# Идентичность среза
# --------------------------------------------------------------------------- #


def _holdout_token(side: dict[str, Any]) -> tuple[str, str] | None:
    """Пин среза: sha256 (сильнее) или имя набора; None — пина нет."""
    sha = side.get("holdout_sha256")
    if isinstance(sha, str) and sha.strip():
        return ("holdout_sha256", sha.strip())
    name = side.get("holdout")
    if isinstance(name, str) and name.strip():
        return ("holdout", name.strip())
    return None


def side_identity(side: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Идентичность записи с ``ppl``: значения и список проблемных полей."""
    problems: list[str] = []
    values: dict[str, Any] = {}

    holdout = _holdout_token(side)
    if holdout is None:
        problems.append("holdout|holdout_sha256 (непустая строка)")
    else:
        values["holdout"] = holdout

    for field in INT_FIELDS:
        value = side.get(field)
        if not _is_int(value) or value <= 0:
            problems.append(f"{field} (int > 0)")
        else:
            values[field] = value

    for field in BOOL_FIELDS:
        value = side.get(field)
        if not isinstance(value, bool):
            problems.append(f"{field} (bool)")
        else:
            values[field] = value

    return values, problems


def _render(field: str, value: Any) -> str:
    if field != "holdout":
        return repr(value)
    kind, raw = value
    if len(raw) > 24:
        raw = raw[:21] + "…"
    return f"{kind}={raw}"


def compare_identities(sides: list[tuple[str, dict[str, Any]]]) -> str | None:
    """Расхождение идентичности сторон одного файла; None — стороны согласны."""
    if len(sides) < 2:
        return None
    problems: list[str] = []
    for field in IDENTITY_FIELDS:
        groups: dict[Any, list[str]] = {}
        for side_path, values in sides:
            groups.setdefault(values[field], []).append(side_path or "<root>")
        if len(groups) < 2:
            continue
        if field == "holdout":
            kinds = {value[0] for value in groups}
            label = (
                "holdout_sha256" if kinds == {"holdout_sha256"}
                else "holdout" if kinds == {"holdout"}
                else "holdout/holdout_sha256"
            )
        else:
            label = field
        rendered: list[str] = []
        for value, paths in groups.items():
            shown = ", ".join(paths[:MAX_SIDES_IN_DETAIL])
            if len(paths) > MAX_SIDES_IN_DETAIL:
                shown += f", … (всего {len(paths)})"
            rendered.append(f"{_render(field, value)} у [{shown}]")
        problems.append(f"{label}: " + "; ".join(rendered))
    return "; ".join(problems) if problems else None


# --------------------------------------------------------------------------- #
# Чистота набора: leak_check или факт S-016
# --------------------------------------------------------------------------- #


def last_overlap_ok(fact_file: Path) -> bool:
    """Последняя запись ``overlap_count`` в файле факта: status ok, value 0."""
    last: dict[str, Any] | None = None
    try:
        for line in fact_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record, dict) and record.get("fact") == LEAK_FACT:
                last = record
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (
        last is not None
        and last.get("status") == "ok"
        and _is_int(last.get("value"))
        and last["value"] == 0
    )


def fact_ref_ok(ref: str, repo_root: Path, report_dir: Path) -> bool:
    """fact_ref ведёт на S-016.jsonl с последним overlap_count = ok/0."""
    raw = Path(ref)
    candidates = [raw] if raw.is_absolute() else [repo_root / raw, report_dir / raw]
    for candidate in candidates:
        if candidate.name != LEAK_SENSOR_FILE:
            continue
        if candidate.is_file() and last_overlap_ok(candidate):
            return True
    return False


def leak_supported(data: Any, repo_root: Path, report_path: Path) -> bool:
    """Чистота подтверждена: overlap_count == 0 или валидный fact_ref на S-016."""
    for leak_check in _iter_leak_checks(data):
        overlap = leak_check.get("overlap_count")
        if _is_int(overlap) and overlap == 0:
            return True
        ref = leak_check.get("fact_ref")
        if isinstance(ref, str) and ref.strip():
            if fact_ref_ok(ref.strip(), repo_root, report_path.parent):
                return True
    return False


# --------------------------------------------------------------------------- #
# Ядро проверки
# --------------------------------------------------------------------------- #


def _report(
    passed: bool,
    checked_files: int,
    findings: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "passed": bool(passed),
        "checked_files": checked_files,
        "findings": findings,
        "skipped": skipped,
    }


def _is_sensor_fact_file(path: Path, evidence: Path) -> bool:
    """Записи датчиков ``evidence/facts/S-*.jsonl`` прибор не сканирует."""
    try:
        relative = path.relative_to(evidence)
    except ValueError:
        return False
    return (
        len(relative.parts) >= 2
        and relative.parts[0] == "facts"
        and relative.name.startswith("S-")
        and relative.name.endswith(".jsonl")
    )


def check_repo(repo: str | Path) -> tuple[int, dict[str, Any]]:
    """Проверить PPL-отчёты в ``repo/evidence``.  Возвращает (код, отчёт)."""
    repo_root = Path(repo).resolve()
    if not repo_root.is_dir():
        return EXIT_CANNOT, _report(
            False, 0, [], [{"file": str(repo), "reason": "repo не найден или не каталог"}]
        )

    evidence = repo_root / "evidence"
    if not evidence.is_dir():
        return EXIT_CANNOT, _report(
            False, 0, [], [{"file": "evidence", "reason": "каталог evidence/ отсутствует"}]
        )

    try:
        files = sorted(
            path for path in evidence.rglob("*.json") if not _is_sensor_fact_file(path, evidence)
        )
    except OSError as exc:
        return EXIT_CANNOT, _report(
            False,
            0,
            [],
            [{"file": "evidence", "reason": f"каталог evidence не читается: {exc}"}],
        )
    if not files:
        return EXIT_CANNOT, _report(
            False, 0, [], [{"file": "evidence", "reason": "нет ни одного *.json — проверять нечего"}]
        )

    findings: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    checked_files = 0

    for path in files:
        relative = path.relative_to(repo_root).as_posix()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            checked_files += 1
            findings.append(
                {
                    "file": relative,
                    "code": "missing_identity",
                    "detail": (
                        f"файл не читается как JSON ({type(exc).__name__}: {exc}); "
                        "идентичность среза не доказана — fail-closed, не пропуск"
                    ),
                }
            )
            continue

        records, nonnumeric = iter_ppl_records(data)
        if not records:
            if nonnumeric:
                shown = ", ".join(nonnumeric[:3])
                if len(nonnumeric) > 3:
                    shown += f", … (всего {len(nonnumeric)})"
                skipped.append({"file": relative, "reason": f"ppl без числа: {shown}"})
            continue

        checked_files += 1

        sides: list[tuple[str, dict[str, Any]]] = []
        missing_notes: list[str] = []
        for side_path, side in records:
            values, problems = side_identity(side)
            if problems:
                missing_notes.append(f"{side_path or '<root>'}: " + ", ".join(problems))
            else:
                sides.append((side_path, values))
        if missing_notes:
            shown_notes = missing_notes[:MAX_SIDES_IN_DETAIL]
            if len(missing_notes) > MAX_SIDES_IN_DETAIL:
                shown_notes.append(f"… (всего {len(missing_notes)} записей)")
            findings.append(
                {
                    "file": relative,
                    "code": "missing_identity",
                    "detail": "нет идентичности среза у PPL: " + "; ".join(shown_notes),
                }
            )

        mismatch = compare_identities(sides)
        if mismatch:
            findings.append({"file": relative, "code": "slice_mismatch", "detail": mismatch})

        clean_claim = find_clean_claim(data)
        if clean_claim is not None and not leak_supported(data, repo_root, path):
            findings.append(
                {
                    "file": relative,
                    "code": "clean_unsupported",
                    "detail": (
                        f"слово clean/чист в '{clean_claim}', но нет "
                        "leak_check.overlap_count == 0 и нет валидного "
                        "leak_check.fact_ref на S-016 (последний overlap_count: status ok, value 0)"
                    ),
                }
            )

    if findings:
        code = EXIT_FINDINGS
    elif checked_files == 0:
        code = EXIT_CANNOT
        skipped.append(
            {"file": "evidence", "reason": "нет ни одного JSON с числом ppl — проверять нечего"}
        )
    else:
        code = EXIT_PASS
    return code, _report(code == EXIT_PASS, checked_files, findings, skipped)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PPL без идентичности среза — не число (EVAL-HYGIENE §3)"
    )
    parser.add_argument(
        "--repo", default=".", help="корень репозитория (по умолчанию текущий каталог)"
    )
    parser.add_argument("--json", dest="json_path", default=None, help="куда записать отчёт")
    parser.add_argument("--quiet", action="store_true", help="не печатать отчёт в stdout")
    args = parser.parse_args(argv)

    code, report = check_repo(args.repo)

    if args.json_path:
        try:
            out = Path(args.json_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            print(f"check_ppl_identity: отчёт не записан: {exc}", file=sys.stderr)
            code = EXIT_CANNOT

    if not args.quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
