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
CLASS_NO_RECEIPT = "permit-without-receipt"
CLASS_RECEIPT_UNVERIFIABLE = "permit-receipt-unverifiable"
CLASS_RECEIPT_NOT_OWNER = "permit-receipt-not-owner"

DEFAULT_DIR = "evidence/permits"
DEFAULT_OWNERS = ("Roman Nekrasov",)

_SUFFIXES = (".allow", ".permit")
_FORBIDDEN = ("automation", "agent", "builder session", "delegated", "self-issued")
_APPROVED_RE = re.compile(r"approved_by\s*:\s*(.+)", re.I)
_EXPIRES_RE = re.compile(r"expires\s*:\s*(\d{4}-\d{2}-\d{2})", re.I)
_SCOPE_RE = re.compile(r"scope\s*:\s*(\S.*)", re.I)
_RECEIPT_RE = re.compile(r"receipt\s*:\s*(\S.*)", re.I)
_QUOTED_RE = re.compile(r"[«\"']([^»\"']{4,})[»\"']")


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


def _receipt_records(path: Path) -> list[dict[str, Any]]:
    """Записи квитанции из репозиторного файла: список или объект с messages."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        messages = data.get("messages") or data.get("records") or [data]
        return [r for r in messages if isinstance(r, dict)]
    return []


def check_receipt(
    text: str,
    where: str,
    session_log: Optional[Path],
    window_hours: int,
    receipt_file: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Квитанция: разрешение обязано ссылаться на слова владельца, а не на себя.

    ``receipt:`` обязана присутствовать. Если дан журнал сессии (JSONL), цитата
    из квитанции ищется среди сообщений ``kind=user``: найдена — ok, найдена
    только у assistant/tool — ``permit-receipt-not-owner``, не найдена —
    ``permit-receipt-unverifiable`` (fail-closed: «слово в файле» доказательством
    не считается).
    """
    out: list[dict[str, Any]] = []
    receipt = _RECEIPT_RE.search(text)
    if receipt is None:
        return [_finding(CLASS_NO_RECEIPT, where, "нет receipt — не сказано, чем подтверждено согласие владельца")]
    if session_log is None and receipt_file is None:
        # Квитанция есть, но сверять её не с чем: слово в файле доказательством
        # не считается (fail-closed) — иначе permit проходит «на слове».
        quoted = _QUOTED_RE.search(receipt.group(1))
        what = quoted.group(1).strip() if quoted else receipt.group(1).strip()
        return [
            _finding(
                CLASS_RECEIPT_UNVERIFIABLE,
                where,
                f"квитанция {what!r} не сверена ни с журналом сессии, ни с файлом receipts/",
            )
        ]
    quoted = _QUOTED_RE.search(receipt.group(1))
    if quoted is None:
        return [_finding(CLASS_RECEIPT_UNVERIFIABLE, where, "в receipt нет цитаты владельца")]
    phrase = quoted.group(1).strip()

    # Детерминированный источник: квитанция лежит в репозитории рядом с permit
    # (evidence/permits/receipts/<run>.json). Журнал сессии — режим аудита:
    # он живёт в $HOME и на свежем чекауте/в CI отсутствует, а вердикт гейта
    # не вправе зависеть от окружения (AD-11).
    if receipt_file is not None:
        if not receipt_file.is_file():
            return [_finding(CLASS_RECEIPT_UNVERIFIABLE, where, f"нет файла квитанции {receipt_file.name}")]
        said = any(
            phrase in str(r.get("content") or "") and str(r.get("kind") or "") == "user"
            for r in _receipt_records(receipt_file)
        )
        if said:
            return out
        other = any(
            phrase in str(r.get("content") or "") and str(r.get("kind") or "") in ("assistant", "tool")
            for r in _receipt_records(receipt_file)
        )
        return [
            _finding(
                CLASS_RECEIPT_NOT_OWNER if other else CLASS_RECEIPT_UNVERIFIABLE,
                where,
                f"в квитанции {receipt_file.name} нет слов владельца {phrase!r}",
            )
        ]

    if not session_log.is_file():
        return [_finding(CLASS_RECEIPT_UNVERIFIABLE, where, f"журнал сессии {session_log} не найден")]
    owner_said = other_said = False
    for line in session_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        if phrase not in line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = str(record.get("content") or "")
        if phrase not in content:
            continue  # цитата встречается в reasoning, а не в самом сообщении
        kind = str(record.get("kind") or record.get("type") or "")
        if kind == "user":
            owner_said = True
        elif kind in ("assistant", "tool"):
            other_said = True
    if owner_said:
        return out
    if other_said:
        return [_finding(CLASS_RECEIPT_NOT_OWNER, where, f"цитата {phrase!r} есть только в ответах исполнителя")]
    return [_finding(CLASS_RECEIPT_UNVERIFIABLE, where, f"цитаты {phrase!r} нет в журнале сессии")]


def check_permit(
    path: Path,
    root: Path,
    owners: tuple[str, ...],
    today: date,
    session_log: Optional[Path] = None,
    window_hours: int = 24,
    receipt_file: Optional[Path] = None,
) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if receipt_file is None:
        candidate = path.parent / "receipts" / f"{path.stem}.json"
        receipt_file = candidate if candidate.is_file() else None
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

    out.extend(check_receipt(text, where, session_log, window_hours, receipt_file))

    # Автор коммита проверяется, только если в кейсе есть чужая git-идентичность:
    # агенты коммитят под именем владельца, поэтому сама по себе эта проверка
    # слабая — доказательство даёт квитанция выше.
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
    session_log: Path | None = None,
    window_hours: int = 24,
) -> dict[str, Any]:
    today = today or date.today()
    root = root or directory.parent
    findings: list[dict[str, Any]] = []
    if not directory.is_dir():
        return {"status": "pass", "permits": 0, "findings": findings, "dir": str(directory),
                "note": "каталога разрешений нет — колокация не разрешалась"}
    permits = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix in _SUFFIXES)
    for permit in permits:
        findings.extend(check_permit(permit, root, owners, today, session_log, window_hours))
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
receipt: owner approval in chat («разрешаю коллокацию»)
"""

_SELF_ISSUED = """permit co-run: axiom-slice S1 (30 steps)
scope: read-only co-existence with llama-server
Reason: owner delegated reversible decisions to automation (engagement norm)
Created: 2026-11-24 by builder session
approved_by: Roman Nekrasov
expires: 2099-12-31
receipt: owner approval in chat («разрешаю коллокацию»)
"""


_SESSION_LOG = '\n'.join([
    '{"kind": "user", "content": "разрешаю коллокацию", "ts": "2026-11-24T13:10:00+03:00"}',
    '{"kind": "assistant", "content": "", "reasoning_content": "разрешаю коллокацию — так решил владелец"}',
]) + '\n'

_SESSION_LOG_FAKE = '\n'.join([
    '{"kind": "assistant", "content": "разрешаю коллокацию", "ts": "2026-11-24T13:10:00+03:00"}',
]) + '\n'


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
        # Квитанция — в репозитории: вердикт не зависит от $HOME и живых журналов.
        (root / "evidence" / "permits" / "receipts").mkdir()
        (root / "evidence" / "permits" / "receipts" / "p.json").write_text(
            '[{"kind": "user", "content": "разрешаю коллокацию"}]', encoding="utf-8"
        )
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
        # квитанция: обязательна и обязана быть словами владельца в журнале
        receipt_mutants = [
            ("m8: без receipt", lambda r: (r / "evidence/permits/p.allow").write_text(
                _GOOD.replace("receipt: owner approval in chat («разрешаю коллокацию»)\n", ""), encoding="utf-8"),
             CLASS_NO_RECEIPT, True),
            ("m9: цитаты нет в журнале", lambda r: (r / "evidence/permits/p.allow").write_text(
                _GOOD.replace("«разрешаю коллокацию»", "«разрешаю что-то другое»"), encoding="utf-8"),
             CLASS_RECEIPT_UNVERIFIABLE, True),
            ("m10: цитата только в ответах исполнителя", lambda r: (
                (r / "evidence/permits/p.allow").write_text(_GOOD, encoding="utf-8"),
                (r / "session.jsonl").write_text(_SESSION_LOG_FAKE, encoding="utf-8")),
             CLASS_RECEIPT_NOT_OWNER, True),
        ]
        for label, mutate, expected, use_log in receipt_mutants:
            total += 1
            shutil.rmtree(root)
            shutil.copytree(pristine, root)
            # режим аудита по журналу: репозиторная квитанция убирается,
            # иначе она (по приоритету) перекрывает журнал
            shutil.rmtree(root / "evidence" / "permits" / "receipts", ignore_errors=True)
            (root / "session.jsonl").write_text(_SESSION_LOG, encoding="utf-8")
            mutate(root)
            report = run(root / "evidence" / "permits", root, session_log=root / "session.jsonl")
            classes = {f["class"] for f in report["findings"]}
            if report["status"] == "fail" and expected in classes:
                killed += 1
            else:
                print(f"selftest: мутант выжил — {label} (ждали {expected}, нашли {sorted(classes)})")

        # квитанция в репозитории: обязательна и обязана быть словами владельца
        receipt_file_mutants = [
            ("m11: нет файла квитанции", lambda r: (r / "evidence/permits/receipts/p.json").unlink(), CLASS_RECEIPT_UNVERIFIABLE),
            ("m12: квитанция от исполнителя", lambda r: (r / "evidence/permits/receipts/p.json").write_text(
                '[{"kind": "assistant", "content": "разрешаю коллокацию"}]', encoding="utf-8"), CLASS_RECEIPT_NOT_OWNER),
            ("m13: в квитанции другая фраза", lambda r: (r / "evidence/permits/receipts/p.json").write_text(
                '[{"kind": "user", "content": "разрешаю что-то другое"}]', encoding="utf-8"), CLASS_RECEIPT_UNVERIFIABLE),
        ]
        for label, mutate, expected in receipt_file_mutants:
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
    parser.add_argument("--session-log", default=None, help="журнал сессии (JSONL) для проверки квитанции")
    parser.add_argument("--window-hours", type=int, default=24, help="окно поиска квитанции")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    case_dir = Path(args.case).resolve()
    directory = Path(args.dir).resolve() if args.dir else case_dir / DEFAULT_DIR
    owners = tuple(args.owner) if args.owner else DEFAULT_OWNERS
    log = Path(args.session_log) if args.session_log else None
    report = run(directory, case_dir, owners, session_log=log, window_hours=args.window_hours)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-065: {report['status'].upper()} — разрешений {report['permits']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
