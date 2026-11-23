#!/usr/bin/env python3
"""C-063 — изменение инварианта доходит до модели (--selftest с мутантами).

Почему страж существует
-----------------------
ADR, который «Правит» спайнальный инвариант (``**Правит:** AD-7, AD-8``), меняет
ратифицированное правило. Носителей у правила два: блок ``## AD-n`` в
``ARCHITECTURE-SPINE.md`` и карточка ``model/AD-n-*.md`` (её читают
``model_query``/``trace_check`` и по ней сверяется агент). Обновить один и забыть
второй — значит получить модель, которая утверждает отменённое: ровно это и
случилось после ADR-072 (аренда запрещена): спайн AD-7/AD-8 переписан, а карточки
``model/AD-7``/``model/AD-8`` продолжали утверждать «обучение идёт на аренде» и
«смета в H800-часах». Ни одно правило этого не видело: у карточек проверяются
Binds/Prevents/Rule (C-004/C-006), а не их согласие с действующими ADR.

Что проверяет страж
-------------------
Для каждого ``docs/adr/ADR-*.md`` со статусом, который ещё обязывает (не
Superseded/Deprecated/Rejected):

* из шапки извлекается список ``AD-n`` после ``Правит:``/``Amends:``;
* для каждого ``AD-n`` карточка ``model/AD-n-*.md`` обязана существовать
  (``ad-missing``) и обязана ссылаться на этот ADR по номеру
  (``amendment-not-propagated``): без ссылки карточка выглядит действующей и
  утверждает отменённое.

Договор: ``0`` PASS, ``1`` FAIL. ``--selftest`` строит кейс и портит его
мутантами; итог печатается как ``killed/total`` (его читает
``tools/properties/mutate.py``).

Запуск::

    python3 tools/check_adr_amends_propagation.py [--case DIR] [--json] [--quiet] [--selftest]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent

CLASS_MISSING = "ad-missing"
CLASS_NOT_PROPAGATED = "amendment-not-propagated"

#: Статусы, при которых ADR больше не обязывает (править модель нечего).
_BINDING_EXCLUDED = ("superseded", "deprecated", "rejected", "отозван", "замещён")

_AMENDS_RE = re.compile(r"(?:Правит|Amends)\s*:\*{0,2}\s*([^\n]+)")
_STATUS_RE = re.compile(r"^\s*-?\s*Status\s*:\s*([^\n]+)", re.M)
_AD_ID_RE = re.compile(r"\bAD-(\d+)\b")


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def amended_ids(text: str) -> list[str]:
    """AD-n, которые ADR объявляет правимыми (шапка, первое вхождение «Правит:»)."""
    match = _AMENDS_RE.search(text[:4000])
    if match is None:
        return []
    return sorted({f"AD-{n}" for n in _AD_ID_RE.findall(match.group(1))}, key=lambda s: int(s[3:]))


def is_binding(text: str) -> Optional[bool]:
    """Обязывает ли ADR: ``None`` — статус не объявлен, судить нельзя (fail-closed)."""
    match = _STATUS_RE.search(text)
    if match is None:
        return None
    status = match.group(1).lower()
    return not any(word in status for word in _BINDING_EXCLUDED)


def model_card(case_dir: Path, ad: str) -> Optional[Path]:
    found = sorted((case_dir / "model").glob(f"{ad}-*.md"))
    return found[0] if found else None


def check_adr(case_dir: Path, adr: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    text = adr.read_text(encoding="utf-8")
    ids = amended_ids(text)
    if not ids:
        return out
    binding = is_binding(text)
    if binding is None:
        out.append(_finding(CLASS_NOT_PROPAGATED, str(adr), "нет строки Status — обязывание не проверяемо"))
        return out
    if not binding:
        return out
    number = adr.name.split("-")[1] if adr.name.startswith("ADR-") else ""
    if not number:
        out.append(_finding(CLASS_NOT_PROPAGATED, str(adr), "имя файла без номера ADR-NNN"))
        return out
    for ad in ids:
        card = model_card(case_dir, ad)
        if card is None:
            out.append(
                _finding(CLASS_MISSING, str(adr), f"правит {ad}, но карточки model/{ad}-*.md нет")
            )
            continue
        body = card.read_text(encoding="utf-8")
        if f"ADR-{number}" not in body:
            out.append(
                _finding(
                    CLASS_NOT_PROPAGATED,
                    str(card),
                    f"правится {adr.name}, но карточка не ссылается на ADR-{number}: "
                    "модель продолжает утверждать отменённое",
                )
            )
    return out


def run(case_dir: Path) -> dict[str, Any]:
    adrs = sorted(p for p in (case_dir / "docs" / "adr").glob("ADR-*.md") if p.is_file())
    findings: list[dict[str, Any]] = []
    if not adrs:
        findings.append(_finding(CLASS_MISSING, str(case_dir / "docs" / "adr"), "ADR не найдены"))
    for adr in adrs:
        findings.extend(check_adr(case_dir, adr))
    return {
        "status": "pass" if not findings else "fail",
        "adrs": len(adrs),
        "findings": findings,
        "case": str(case_dir),
    }


# --- selftest ---------------------------------------------------------------

_ADR_AMENDS = """# ADR-900. Тестовое решение, правящее инвариант

- Date: 2026-01-01
- Status: **Accepted**
- **Правит:** AD-7 (формулировка правила)

## Decision

Инвариант AD-7 переписывается: единственный ресурс — собственный стенд.
"""

_MODEL_CARD = """---
id: AD-7
type: ad
status: "ADOPTED"
---

- **Binds**: инференс ↔ стенд
- **Prevents**: OOM
- **Rule**: на стенде одновременно одна нагрузка. Amended by ADR-900.
"""


def _write_fixture(root: Path, card: str = _MODEL_CARD, adr: str = _ADR_AMENDS) -> None:
    (root / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "adr" / "ADR-900-amends.md").write_text(adr, encoding="utf-8")
    (root / "model" / "AD-7-resurs.md").write_text(card, encoding="utf-8")


def selftest() -> int:
    """Проверка проверки: согласованный кейс PASS, каждый мутант убит."""
    mutants = [
        (
            "m1: карточка не ссылается на правящий ADR",
            lambda root: (root / "model" / "AD-7-resurs.md").write_text(
                _MODEL_CARD.replace(" Amended by ADR-900.", ""), encoding="utf-8"
            ),
            CLASS_NOT_PROPAGATED,
        ),
        (
            "m2: карточки правимого инварианта нет",
            lambda root: (root / "model" / "AD-7-resurs.md").unlink(),
            CLASS_MISSING,
        ),
        (
            "m3: ссылка на другой ADR (пропагация в чужое решение)",
            lambda root: (root / "model" / "AD-7-resurs.md").write_text(
                _MODEL_CARD.replace("Amended by ADR-900", "Amended by ADR-901"), encoding="utf-8"
            ),
            CLASS_NOT_PROPAGATED,
        ),
        (
            "m4: статус ADR не объявлен (обязывание не проверяемо)",
            lambda root: (root / "docs" / "adr" / "ADR-900-amends.md").write_text(
                _ADR_AMENDS.replace("- Status: **Accepted**\n", ""), encoding="utf-8"
            ),
            CLASS_NOT_PROPAGATED,
        ),
        (
            "m5: ADR правит несуществующий инвариант",
            lambda root: (root / "docs" / "adr" / "ADR-900-amends.md").write_text(
                _ADR_AMENDS.replace("**Правит:** AD-7", "**Правит:** AD-77"), encoding="utf-8"
            ),
            CLASS_MISSING,
        ),
    ]

    holder = Path(tempfile.mkdtemp(prefix="c063-selftest-"))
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
        # положительный контроль: необязывающий статус снимает требование
        shutil.rmtree(root)
        shutil.copytree(pristine, root)
        (root / "docs" / "adr" / "ADR-900-amends.md").write_text(
            _ADR_AMENDS.replace("**Accepted**", "**Superseded**"), encoding="utf-8"
        )
        if run(root)["status"] != "pass":
            print("selftest: ADR в статусе Superseded не должен требовать пропагации")
            return 1
        killed = total = 0
        for label, mutate, expected in mutants:
            total += 1
            shutil.rmtree(root)
            shutil.copytree(pristine, root)
            mutate(root)
            report = run(root)
            classes = {f["class"] for f in report["findings"]}
            if report["status"] == "fail" and expected in classes:
                killed += 1
            else:
                print(f"selftest: мутант выжил — {label} (ждали {expected}, нашли {sorted(classes)})")
        print(f"{killed}/{total} мутантов убито")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-063: правка инварианта доходит до model/AD-n")
    parser.add_argument("--case", default=str(CASE_DIR), help="корень кейса")
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    report = run(Path(args.case).resolve())
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-063: {report['status'].upper()} — ADR {report['adrs']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
