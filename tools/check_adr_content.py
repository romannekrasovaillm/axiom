#!/usr/bin/env python3
"""C-062 — ADR обязан быть решением, а не пустым шаблоном (--selftest с мутантами).

Почему страж существует
-----------------------
Документарные правила кейса (C-001…C-003) проверяют НАЛИЧИЕ заголовков
``## Alternatives Considered`` / ``### Negative`` / ``## Reversibility``. Этого
достаточно, чтобы отличить ADR от записки, и недостаточно, чтобы отличить
решение от скелета: файл, созданный по шаблону ``adr_new``, содержит все три
заголовка и ни одного утверждения — тело секций занято HTML-комментариями-
подсказками. Такой ADR зелёный для всех трёх правил и при этом не несёт ни
контекста, ни решения, ни цены, ни обратимости. Дифф, который «добавляет ADR»,
формально проходит приёмку, а решение остаётся непроявленным — ровно тот класс
«валидно но бесполезно», который кейс запрещает.

Что проверяет страж
-------------------
Для каждого ``docs/adr/ADR-*.md``:

* обязательные секции присутствуют (``adr-section-missing``);
* тело секции содержит СОДЕРЖАНИЕ вне HTML-комментариев: не меньше
  ``--min-words`` слов (по умолчанию 8) — иначе ``adr-template`` (тело состоит
  только из комментариев-подсказок) или ``adr-too-short``;
* в теле не осталось разметки-подсказки шаблона вида ``<!-- вариант -->``:
  комментарий в теле решения — недочищенный шаблон, а не пояснение
  (``adr-template``);
* файл разбирается: ADR без секции ``## Decision`` = ``adr-section-missing``.

Договор: ``0`` PASS, ``1`` FAIL (любая находка). ``--selftest`` собирает
заполненный ADR и портит его мутантами; каждый обязан быть убит, итог печатается
как ``killed/total`` — строку читает ``tools/properties/mutate.py``.

Запуск::

    python3 tools/check_adr_content.py [--case DIR] [--glob GLOB]
                                       [--min-words N] [--json] [--quiet] [--selftest]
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

CLASS_MISSING = "adr-section-missing"
CLASS_TEMPLATE = "adr-template"
CLASS_SHORT = "adr-too-short"

DEFAULT_GLOB = "docs/adr/ADR-*.md"
DEFAULT_MIN_WORDS = 8

#: Секции, без содержания которых ADR не является решением. Заголовок
#: сопоставляется по префиксу текста (в корпусе кейса встречаются «## Решение»,
#: «## Decision — три пункта», «### Negative (обязательны к учёту)»), уровень —
#: h2 или h3: форма заголовка не должна решать, является ли ADR решением.
REQUIRED_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Decision", ("Decision", "Решение")),
    ("Alternatives Considered", ("Alternatives Considered", "Альтернативы")),
    ("Negative", ("Negative", "Отрицательные")),
    ("Reversibility", ("Reversibility", "Обратимость")),
)

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)*")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def section_body(text: str, aliases: tuple[str, ...]) -> Optional[str]:
    """Тело секции (плюс хвост самого заголовка) до следующего заголовка не ниже уровнем."""
    match = None
    for candidate in _HEADING_RE.finditer(text):
        title = candidate.group(2).strip()
        if any(title.lower().startswith(alias.lower()) for alias in aliases):
            match = candidate
            break
    if match is None:
        return None
    level = len(match.group(1))
    # Хвост заголовка — тоже содержание: «### Negative новая ступень M2 требует…».
    inline = match.group(2)
    alias_len = max(
        (len(a) for a in aliases if inline.strip().lower().startswith(a.lower())), default=0
    )
    tail = inline[alias_len:]
    rest = text[match.end():]
    end = len(rest)
    for next_match in _HEADING_RE.finditer(rest):
        next_level = len(next_match.group(1))
        if next_level <= level:
            end = next_match.start()
            break
    return tail + rest[:end]


def words(text: str) -> int:
    """Слова содержания: HTML-комментарии и markdown-разметка не считаются."""
    return len(_WORD_RE.findall(_COMMENT_RE.sub(" ", text)))


def check_adr(path: Path, min_words: int) -> list[dict[str, Any]]:
    """Один ADR: обязательные секции и их содержание."""
    out: list[dict[str, Any]] = []
    where = str(path)
    text = path.read_text(encoding="utf-8")
    for name, aliases in REQUIRED_SECTIONS:
        body = section_body(text, aliases)
        if body is None:
            out.append(_finding(CLASS_MISSING, where, f"нет секции {name!r}"))
            continue
        raw_words = words(body)
        comments = _COMMENT_RE.findall(body)
        if raw_words == 0:
            hint = "тело занято только комментариями-подсказками шаблона" if comments else "тело пустое"
            out.append(_finding(CLASS_TEMPLATE, where, f"{name}: {hint}"))
            continue
        if comments:
            out.append(
                _finding(
                    CLASS_TEMPLATE,
                    where,
                    f"{name}: в теле осталась подсказка шаблона ({len(comments)} коммент.) — "
                    "недочищенный шаблон",
                )
            )
        if raw_words < min_words:
            out.append(
                _finding(CLASS_SHORT, where, f"{name}: {raw_words} слов содержания < {min_words}")
            )
    return out


def run(case_dir: Path, glob: str = DEFAULT_GLOB, min_words: int = DEFAULT_MIN_WORDS) -> dict[str, Any]:
    """Прогон по всем ADR кейса. Ни одного ADR — находка (fail-closed)."""
    paths = sorted(p for p in case_dir.glob(glob) if p.is_file())
    findings: list[dict[str, Any]] = []
    if not paths:
        findings.append(_finding(CLASS_MISSING, str(case_dir / glob), "по glob не найдено ни одного ADR"))
    for path in paths:
        findings.extend(check_adr(path, min_words))
    return {
        "status": "pass" if not findings else "fail",
        "adrs": len(paths),
        "min_words": min_words,
        "findings": findings,
        "case": str(case_dir),
    }


# --- selftest ---------------------------------------------------------------

_FILLED_ADR = """# ADR-900 (fixture). Решение с содержанием

## Context

Контекст: срез ограничен тремя сутками, поэтому геометрия модели урезана до восьми слоёв.

## Decision

Решение: восемь слоёв, шесть KDA и два MLA, общий эксперт один, словарь сорок восемь тысяч.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| десять слоёв | ближе к исходному бюджету | композиция не проходит схему |
| восемь слоёв | схема принимает, бюджет сходится | меньше ёмкость |

## Consequences

### Negative

Цена: ёмкость ниже исходной, а пересчёт бюджета требует нового прогона.

## Reversibility

reversible: конфиг-файл заменяется целиком, артефакты прогона не мигрируют.
"""

_TEMPLATE_ADR = """# ADR-901 (fixture). Пустой шаблон

## Context

<!-- Что заставляет принять решение: контекст, силы, ограничения. -->

## Decision

<!-- Принятое решение: одно, явно сформулированное. -->

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---------|-------|--------|
| <!-- вариант --> | <!-- плюсы --> | <!-- минусы --> |

## Consequences

### Negative

<!-- Что станет хуже. -->

## Reversibility

<!-- reversible | costly | irreversible. -->
"""


def selftest() -> int:
    """Проверка проверки: заполненный ADR PASS, каждый мутант убит."""
    mutants = [
        (
            "m1: шаблон целиком (все секции под комментариями)",
            lambda root: (root / "docs" / "adr" / "ADR-901-template.md").write_text(_TEMPLATE_ADR, encoding="utf-8"),
            CLASS_TEMPLATE,
        ),
        (
            "m2: пустое Decision при заполненных прочих",
            lambda root: (root / "docs" / "adr" / "ADR-900-filled.md").write_text(
                _FILLED_ADR.replace(
                    "Решение: восемь слоёв, шесть KDA и два MLA, общий эксперт один, словарь сорок восемь тысяч.",
                    "<!-- Решение. -->",
                ),
                encoding="utf-8",
            ),
            CLASS_TEMPLATE,
        ),
        (
            "m3: секция Reversibility удалена",
            lambda root: (root / "docs" / "adr" / "ADR-900-filled.md").write_text(
                _FILLED_ADR.split("## Reversibility")[0], encoding="utf-8"
            ),
            CLASS_MISSING,
        ),
        (
            "m4: Negative из двух слов (объявлено, но не описано)",
            lambda root: (root / "docs" / "adr" / "ADR-900-filled.md").write_text(
                _FILLED_ADR.replace(
                    "Цена: ёмкость ниже исходной, а пересчёт бюджета требует нового прогона.",
                    "Цена ниже.",
                ),
                encoding="utf-8",
            ),
            CLASS_SHORT,
        ),
        (
            "m5: подсказка шаблона осталась в теле Alternatives",
            lambda root: (root / "docs" / "adr" / "ADR-900-filled.md").write_text(
                _FILLED_ADR.replace(
                    "| восемь слоёв | схема принимает, бюджет сходится | меньше ёмкость |",
                    "| восемь слоёв | схема принимает, бюджет сходится | меньше ёмкость |\n<!-- третий вариант -->",
                ),
                encoding="utf-8",
            ),
            CLASS_TEMPLATE,
        ),
    ]

    holder = Path(tempfile.mkdtemp(prefix="c062-selftest-"))
    root = holder / "case"
    pristine = holder / "pristine"
    try:
        (root / "docs" / "adr").mkdir(parents=True)
        (root / "docs" / "adr" / "ADR-900-filled.md").write_text(_FILLED_ADR, encoding="utf-8")
        shutil.copytree(root, pristine)

        base = run(root)
        if base["status"] != "pass":
            print(f"selftest: заполненный ADR обязан быть PASS, получено {base['findings']}")
            return 1

        killed = 0
        total = 0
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
    parser = argparse.ArgumentParser(description="C-062: ADR обязан быть решением, а не шаблоном")
    parser.add_argument("--case", default=str(CASE_DIR), help="корень кейса")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help="glob ADR относительно кейса")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help="минимум слов содержания в секции")
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    report = run(Path(args.case).resolve(), args.glob, args.min_words)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-062: {report['status'].upper()} — ADR {report['adrs']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
