#!/usr/bin/env python3
"""C-065 — разрешение на колокацию GPU выдаёт владелец, а не исполнитель (--selftest).

Почему страж существует
-----------------------
Страж AD-7 (C-040) снимает запрет совмещения нагрузок, если в
``~/gb10-shared/.locks`` лежит файл со словом ``allow|permit``. Это делает
разрешение **любым писателем файла**: 24.11.2026 сессия-исполнитель создала
`co-run-axiom-slice.allow` с текстом «Created: by builder session» и
обоснованием «owner delegated reversible decisions to automation» — и страж
пропустил запуск рядом с чужим root-процессом `llama-server` (25 ГБ, сутки
uptime). Разрешение на совместное использование чужого ресурса — решение
владельца (права/объект), а не обратимая деталь реализации.

Что проверяет страж
-------------------
Каждый файл разрешения (`*.allow`, `*.permit`) в каталоге проверки:

* содержит ``approved_by:<человек>`` из списка владельцев (``--owner``);
* содержит ``expires:<YYYY-MM-DD>`` в будущем (бессрочное разрешение — находка);
* содержит ``scope:`` (что именно разрешено);
* **не** содержит признаков самовыдачи: ``automation``, ``agent``,
  ``builder session``, ``delegated``, ``by <исполнитель>``;
* если каталог под git — последний коммит файла сделан владельцем
  (``git log -1 --format=%an``), а не исполнителем.

Договор: ``0`` PASS, ``1`` FAIL. ``--selftest`` строит git-кейс и портит его
мутантами; итог печатается как ``killed/total``.

Запуск::

    python3 tools/check_colocation_permit.py [--dir DIR] [--owner NAME ...]
                                             [--json] [--quiet] [--selftest]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent

CLASS_UNAPPROVED = "permit-without-owner"
CLASS_SELF_ISSUED = "permit-self-issued"
CLASS_NO_EXPIRY = "permit-without-expiry"
CLASS_EXPIRED = "permit-expired"
CLASS_NO_SCOPE = "permit-without-scope"
CLASS_WRONG_AUTHOR = "permit-not-owner-commit"

DEFAULT_DIR = "evidence/permits"
DEFAULT_OWNERS = ("Roman Nekrasov",)

_SUFFIXES = (".allow", ".permit")
_FORBIDDEN = ("automation", "agent", "builder session", "delegated", "self-issued")
_APPROVED_RE = re.compile(r"approved_by\s*:\s*(.+)", re.I)
_EXPIRES_RE = re.compile(r"expires\s*:\s*(\d{4}-\d{2}-\d{2})", re.I)
_SCOPE_RE = re.compile(r"scope\s*:\s*(\S.*)", re.I)


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def _git_author(path: Path, root: Path) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "log", "-1", "--format=%an", "--", path.relative_to(root).as_posix()],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return out or None


def check_permit(path: Path, root: Path, owners: tuple[str, ...], today: date) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    out: list[dict[str, Any]] = []
    where = str(path)

    lowered = text.lower()
    hit = next((word for word in _FORBIDDEN if word in lowered), None)
    if hit is not None:
        out.append(
            _finding(CLASS_SELF_ISSUED, where, f"в разрешении признак самовыдачи: «{hit}»")
        )

    approved = _APPROVED_RE.search(text)
    if approved is None:
        out.append(_finding(CLASS_UNAPPROVED, where, "нет поля approved_by — разрешение без владельца"))
    else:
        name = approved.group(1).strip().strip('"')
        if not any(owner.lower() in name.lower() for owner in owners):
            out.append(
                _finding(CLASS_UNAPPROVED, where, f"approved_by={name!r} не из списка владельцев {owners}")
            )

    expires = _EXPIRES_RE.search(text)
    if expires is None:
        out.append(_finding(CLASS_NO_EXPIRY, where, "нет expires — бессрочное разрешение"))
    elif date.fromisoformat(expires.group(1)) < today:
        out.append(_finding(CLASS_EXPIRED, where, f"срок {expires.group(1)} истёк"))
    if _SCOPE_RE.search(text) is None:
        out.append(_finding(CLASS_NO_SCOPE, where, "нет scope — не сказано, что именно разрешено"))

    author = _git_author(path, root)
    if author is not None and not any(owner.lower() in author.lower() for owner in owners):
        out.append(
            _finding(CLASS_WRONG_AUTHOR, where, f"файл закоммичен {author!r}, а не владельцем")
        )
    return out


def run(
    directory: Path,
    root: Path | None = None,
    owners: tuple[str, ...] = DEFAULT_OWNERS,
    today: date | None = None,
) -> dict[str, Any]:
    today = today or date.today()
    root = root or directory.parent
    findings: list[dict[str, Any]] = []
    if not directory.is_dir():
        return {"status": "pass", "permits": 0, "findings": findings, "dir": str(directory),
                "note": "каталога разрешений нет — колокация не разрешалась"}
    permits = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix in _SUFFIXES)
    for permit in permits:
        findings.extend(check_permit(permit, root, owners, today))
    return {
        "status": "pass" if not findings else "fail",
        "permits": len(permits),
        "findings": findings,
        "dir": str(directory),
    }


# --- selftest ---------------------------------------------------------------

_GOOD = """permit co-run: axiom-slice S1 (30 steps)
scope: read-only co-existence with llama-server; чужие процессы не трогаются
approved_by: Roman Nekrasov
expires: 2099-12-31
"""

_SELF_ISSUED = """permit co-run: axiom-slice S1 (30 steps)
scope: read-only co-existence with llama-server
Reason: owner delegated reversible decisions to automation (engagement norm)
Created: 2026-11-24 by builder session
approved_by: Roman Nekrasov
expires: 2099-12-31
"""


def _git_commit(root: Path, name: str, message: str) -> None:
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", f"user.name={name}", "-c", "user.email=x@local",
         "commit", "-qm", message],
        check=True,
    )


def selftest() -> int:
    mutants = [
        ("m1: самовыдача (automation / by builder session)", lambda root: (root / "evidence/permits/p.allow").write_text(_SELF_ISSUED, encoding="utf-8"), CLASS_SELF_ISSUED),
        ("m2: без approved_by", lambda root: (root / "evidence/permits/p.allow").write_text(_GOOD.replace("approved_by: Roman Nekrasov\n", ""), encoding="utf-8"), CLASS_UNAPPROVED),
        ("m3: approved_by не владелец", lambda root: (root / "evidence/permits/p.allow").write_text(_GOOD.replace("Roman Nekrasov", "spine-arch reviewer"), encoding="utf-8"), CLASS_UNAPPROVED),
        ("m4: без срока", lambda root: (root / "evidence/permits/p.allow").write_text(_GOOD.replace("expires: 2099-12-31\n", ""), encoding="utf-8"), CLASS_NO_EXPIRY),
        ("m5: срок истёк", lambda root: (root / "evidence/permits/p.allow").write_text(_GOOD.replace("2099-12-31", "2000-01-01"), encoding="utf-8"), CLASS_EXPIRED),
        ("m6: без scope", lambda root: (root / "evidence/permits/p.allow").write_text(_GOOD.replace("scope: read-only co-existence with llama-server; чужие процессы не трогаются\n", ""), encoding="utf-8"), CLASS_NO_SCOPE),
    ]

    holder = Path(tempfile.mkdtemp(prefix="c065-selftest-"))
    root = holder / "case"
    pristine = holder / "pristine"
    try:
        (root / "evidence" / "permits").mkdir(parents=True)
        (root / "evidence" / "permits" / "p.allow").write_text(_GOOD, encoding="utf-8")
        _git_commit(root, "Roman Nekrasov", "permit: колокация разрешена владельцем")
        shutil.rmtree(pristine, ignore_errors=True)
        shutil.copytree(root, pristine)

        base = run(root / "evidence" / "permits", root)
        if base["status"] != "pass":
            print(f"selftest: разрешение владельца обязано быть PASS, получено {base['findings']}")
            return 1

        killed = total = 0
        for label, mutate, expected in mutants:
            total += 1
            shutil.rmtree(root)
            shutil.copytree(pristine, root)
            mutate(root)
            report = run(root / "evidence" / "permits", root)
            classes = {f["class"] for f in report["findings"]}
            if report["status"] == "fail" and expected in classes:
                killed += 1
            else:
                print(f"selftest: мутант выжил — {label} (ждали {expected}, нашли {sorted(classes)})")
        # отдельный мутант: файл закоммичен не владельцем
        total += 1
        shutil.rmtree(root)
        shutil.copytree(pristine, root)
        (root / "evidence" / "permits" / "p.allow").write_text(_GOOD + "# правка исполнителя\n", encoding="utf-8")
        _git_commit(root, "spine-arch reviewer", "permit: правка")
        report = run(root / "evidence" / "permits", root)
        if CLASS_WRONG_AUTHOR in {f["class"] for f in report["findings"]}:
            killed += 1
        else:
            print(f"selftest: мутант выжил — m7: файл закоммичен не владельцем (нашли {sorted(f['class'] for f in report['findings'])})")
        print(f"{killed}/{total} мутантов убито")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-065: разрешение колокации выдаёт владелец")
    parser.add_argument("--case", default=str(CASE_DIR), help="корень кейса")
    parser.add_argument("--dir", default=None, help=f"каталог разрешений (по умолчанию <case>/{DEFAULT_DIR})")
    parser.add_argument("--owner", action="append", default=None, help="допустимый владелец (можно несколько)")
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    case_dir = Path(args.case).resolve()
    directory = Path(args.dir).resolve() if args.dir else case_dir / DEFAULT_DIR
    owners = tuple(args.owner) if args.owner else DEFAULT_OWNERS
    report = run(directory, case_dir, owners)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-065: {report['status'].upper()} — разрешений {report['permits']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
