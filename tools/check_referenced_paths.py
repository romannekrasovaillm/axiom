#!/usr/bin/env python3
"""C-064 — артефакт, обещанный решением, обязан либо существовать, либо быть
объявленным долгом с причиной и сроком (--selftest с мутантами).

Почему страж существует
-----------------------
Решение ссылается на носители: правило AD-14 — на три теста, ADR-074 — на
runbook, дельту, схему, генератор и парный тест пиннинга. Пока такие ссылки
проверяются глазами, они исчезают молча: тест «будет в следующем коммите»,
runbook «допишем», и решение выглядит подкреплённым, хотя проверять нечего.
Класс повторялся в кейсе трижды (ADR-074: 5 путей; AD-14: 3 теста; пиннинг
счётчиков до появления test_config_arch195m.py), поэтому это правило, а не
замечание.

Что проверяет страж
-------------------
В ``docs/adr/ADR-*.md``, ``ARCHITECTURE-SPINE.md`` и ``model/AD-*.md``
берутся пути в обратных кавычках с расширением (``tools/…py``,
``docs/…json``, ``evidence/…jsonl`` …). Для каждого:

* файл существует — ok;
* файла нет, но путь объявлен в реестре долга ``tools/adr_refs_known_red.txt``
  (``путь <TAB> причина <TAB> срок``) — ok, пока срок не истёк;
* иначе — ``referenced-path-missing``. Истёкший срок — ``known-red-expired``.

Долг без срока и без причины — ``known-red-malformed``: «известный красный» —
это объявленный долг, а не выключатель.

Договор: ``0`` PASS, ``1`` FAIL. ``--selftest`` портит синтетический кейс
мутантами; итог печатается как ``killed/total``.

Запуск::

    python3 tools/check_referenced_paths.py [--case DIR] [--known-red PATH]
                                            [--json] [--quiet] [--selftest]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent

CLASS_MISSING = "referenced-path-missing"
CLASS_EXPIRED = "known-red-expired"
CLASS_MALFORMED = "known-red-malformed"

DEFAULT_KNOWN_RED = TOOLS_DIR / "adr_refs_known_red.txt"
SOURCE_GLOBS = ("docs/adr/ADR-*.md", "ARCHITECTURE-SPINE.md", "model/AD-*.md")
_EXT = r"\.(?:py|json|jsonl|md|yaml|yml|toml|sh|txt|bin|npy|csv)"
_PATH_RE = re.compile(
    r"`((?:tools|net|env|docs|model|evidence|data|changes|ops|clients|contracts|reports)/"
    r"[A-Za-z0-9_./-]*" + _EXT + r")`"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def load_known_red(path: Path) -> tuple[dict[str, tuple[str, str]], list[dict[str, Any]]]:
    """Реестр долга: путь → (причина, срок). Дефектная запись — находка, не пропуск."""
    out: dict[str, tuple[str, str]] = {}
    findings: list[dict[str, Any]] = []
    if not path.is_file():
        return out, findings
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) < 3 or not any(_DATE_RE.match(p) for p in parts[1:]):
            findings.append(_finding(CLASS_MALFORMED, f"{path}:{lineno}", f"запись без причины/срока: {raw!r}"))
            continue
        target = parts[0]
        deadline = next(p for p in parts[1:] if _DATE_RE.match(p))
        reason = " ".join(p for p in parts[1:] if not _DATE_RE.match(p))
        out[target] = (reason, deadline)
    return out, findings


def referenced_paths(text: str) -> list[str]:
    return sorted({m.group(1) for m in _PATH_RE.finditer(text)})


def _git(case_dir: Path, *args: str) -> Optional[str]:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(case_dir), *args], capture_output=True, text=True, timeout=120, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def changed_refs(case_dir: Path, rev: str) -> Optional[dict[str, set[str]]]:
    """Ссылки, ДОБАВЛЕННЫЕ относительно ревизии: строки диффа ``+`` и новые файлы.

    Гранулярность — строка, а не файл: старый битый путь в изменённом ADR не
    становится «новой находкой» только потому, что файл тронули. Неизменённые
    строки и исторический корпус не переспрашиваются.
    """
    diff = _git(case_dir, "diff", "-U0", rev, "--", "docs/adr", "ARCHITECTURE-SPINE.md", "model")
    if diff is None:
        return None
    out: dict[str, set[str]] = {}
    current: Optional[str] = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:].strip()
        elif line.startswith("+") and not line.startswith("+++") and current:
            for ref in referenced_paths(line):
                out.setdefault(current, set()).add(ref)
    status = _git(case_dir, "status", "--porcelain", "--", "docs/adr", "ARCHITECTURE-SPINE.md", "model")
    if status is None:
        return None
    for row in status.splitlines():
        if not row.startswith("?? "):
            continue
        rel = row[3:].strip()
        path = case_dir / rel
        if path.is_file():
            for ref in referenced_paths(path.read_text(encoding="utf-8")):
                out.setdefault(rel, set()).add(ref)
    return out


def check_refs(
    case_dir: Path, refs: dict[str, set[str]], registry: dict[str, tuple[str, str]], today: date
) -> tuple[list[dict[str, Any]], int]:
    findings: list[dict[str, Any]] = []
    checked = 0
    for rel_source, items in sorted(refs.items()):
        for rel in sorted(items):
            checked += 1
            if (case_dir / rel).exists():
                continue
            if rel in registry:
                reason, deadline = registry[rel]
                if date.fromisoformat(deadline) < today:
                    findings.append(
                        _finding(CLASS_EXPIRED, str(case_dir / rel_source), f"{rel}: срок долга {deadline} истёк ({reason})")
                    )
                continue
            findings.append(
                _finding(
                    CLASS_MISSING,
                    str(case_dir / rel_source),
                    f"{rel}: артефакт обещан решением, но не существует и не объявлен долгом",
                )
            )
    return findings, checked


def run(
    case_dir: Path,
    known_red: Path | None = None,
    today: date | None = None,
    changed_since: str | None = None,
) -> dict[str, Any]:
    today = today or date.today()
    registry, findings = load_known_red(known_red or (case_dir / "tools" / "adr_refs_known_red.txt"))
    sources: list[Path] = []
    for pattern in SOURCE_GLOBS:
        sources.extend(sorted(p for p in case_dir.glob(pattern) if p.is_file()))
    if changed_since:
        refs = changed_refs(case_dir, changed_since)
        if refs is None:
            findings.append(
                _finding(CLASS_MISSING, str(case_dir), f"--changed-since {changed_since}: git недоступен")
            )
            refs = {}
        diff_findings, checked = check_refs(case_dir, refs, registry, today)
        findings.extend(diff_findings)
        return {
            "status": "pass" if not findings else "fail",
            "sources": len(refs),
            "refs": checked,
            "known_red": len(registry),
            "findings": findings,
            "case": str(case_dir),
            "mode": f"changed-since {changed_since}",
        }
    if not sources:
        findings.append(_finding(CLASS_MISSING, str(case_dir), "источники ссылок не найдены"))
    checked = 0
    for src in sources:
        text = src.read_text(encoding="utf-8")
        for rel in referenced_paths(text):
            checked += 1
            if (case_dir / rel).exists():
                continue
            if rel in registry:
                reason, deadline = registry[rel]
                if date.fromisoformat(deadline) < today:
                    findings.append(
                        _finding(CLASS_EXPIRED, str(src), f"{rel}: срок долга {deadline} истёк ({reason})")
                    )
                continue
            findings.append(
                _finding(
                    CLASS_MISSING,
                    str(src),
                    f"{rel}: артефакт обещан решением, но не существует и не объявлен долгом",
                )
            )
    return {
        "status": "pass" if not findings else "fail",
        "sources": len(sources),
        "refs": checked,
        "known_red": len(registry),
        "findings": findings,
        "case": str(case_dir),
    }


# --- selftest ---------------------------------------------------------------

_ADR_OK = """# ADR-900 (fixture). Решение со ссылками

- Status: **Accepted**

## Decision

Носитель — `tools/exists.py`; второй носитель — `docs/exists.json`.
"""


def _write_fixture(root: Path) -> None:
    (root / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "adr" / "ADR-900-refs.md").write_text(_ADR_OK, encoding="utf-8")
    (root / "tools" / "exists.py").write_text("# носитель\n", encoding="utf-8")
    (root / "docs" / "exists.json").write_text("{}\n", encoding="utf-8")


def selftest() -> int:
    mutants = [
        (
            "m1: обещан тест, которого нет",
            lambda root: (root / "docs" / "adr" / "ADR-900-refs.md").write_text(
                _ADR_OK + "\nПроверка: `tools/tests/test_missing.py`.\n", encoding="utf-8"
            ),
            CLASS_MISSING,
        ),
        (
            "m2: обещанный путь объявлен долгом со сроком — не находка",
            lambda root: (
                (root / "docs" / "adr" / "ADR-900-refs.md").write_text(
                    _ADR_OK + "\nПроверка: `tools/tests/test_missing.py`.\n", encoding="utf-8"
                ),
                (root / "tools" / "adr_refs_known_red.txt").write_text(
                    "tools/tests/test_missing.py\tбудет вместе с пакетом H1\t2099-01-01\n",
                    encoding="utf-8",
                ),
            ),
            None,
        ),
        (
            "m3: срок долга истёк",
            lambda root: (
                (root / "docs" / "adr" / "ADR-900-refs.md").write_text(
                    _ADR_OK + "\nПроверка: `tools/tests/test_missing.py`.\n", encoding="utf-8"
                ),
                (root / "tools" / "adr_refs_known_red.txt").write_text(
                    "tools/tests/test_missing.py\tпросрочено\t2000-01-01\n", encoding="utf-8"
                ),
            ),
            CLASS_EXPIRED,
        ),
        (
            "m4: реестр долга без срока (выключатель вместо долга)",
            lambda root: (root / "tools" / "adr_refs_known_red.txt").write_text(
                "tools/tests/test_missing.py\tбез срока\n", encoding="utf-8"
            ),
            CLASS_MALFORMED,
        ),
        (
            "m5: носитель удалён, ссылка осталась",
            lambda root: (root / "tools" / "exists.py").unlink(),
            CLASS_MISSING,
        ),
    ]

    holder = Path(tempfile.mkdtemp(prefix="c064-selftest-"))
    root = holder / "case"
    pristine = holder / "pristine"
    try:
        root.mkdir(parents=True)
        _write_fixture(root)
        shutil.copytree(root, pristine)
        base = run(root)
        if base["status"] != "pass":
            print(f"selftest: согласованный кейс обязан быть PASS, получено {base['findings']}")
            return 1
        killed = total = 0
        for label, mutate, expected in mutants:
            total += 1
            shutil.rmtree(root)
            shutil.copytree(pristine, root)
            mutate(root)
            report = run(root)
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: мутант выжил — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")
        print(f"{killed}/{total} мутантов убито")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-064: обещанный артефакт существует или объявлен долгом")
    parser.add_argument("--case", default=str(CASE_DIR), help="корень кейса")
    parser.add_argument("--known-red", default=None, help="реестр долга (путь<TAB>причина<TAB>срок)")
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--changed-since", default=None, help="проверять только ADR/спайн/карточки, изменённые относительно ревизии")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    case_dir = Path(args.case).resolve()
    known = Path(args.known_red) if args.known_red else (case_dir / "tools" / "adr_refs_known_red.txt")
    report = run(case_dir, known, changed_since=args.changed_since)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(
            f"C-064: {report['status'].upper()} — источников {report['sources']}, "
            f"ссылок {report['refs']}, долгов {report['known_red']}, находок {len(report['findings'])}"
        )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
