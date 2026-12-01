#!/usr/bin/env python3
"""Оракул R5 — механический вердикт экстрактивной выжимки evidence/логов.

Контракт ``axiom/r5-oracle/v1`` (миссия волны 4, §1): чистый Python 3.12,
только stdlib, без сети и без модели.  Оракул сверяет выжимку с источником
по трём осям:

* **ID** — покрытие ключевых идентификаторов (``coverage``);
* **факты** — пары ``(ID, значение)`` в одной строке (``facts_coverage``);
* **длина** — выжимка не длиннее бюджета источника (``length_budget``).

Плюс двухсторонняя чистота: ``invented_ids`` (ID, которых нет в источнике) и
``invented_facts`` (пар, которых нет в источнике).  Вердикт ``verdict()``
собирает всё в один словарь с фиксированными полями; ``passed`` — ровно
конъюнкция порогов §1 п.6, ``reasons`` перечисляет **все** нарушения.

Решения, которые контракт оставляет открытыми (они объявлены и на доске роя,
и в отчёте ``docs/reviews/W4-R5-ORACLE.ru.md``):

1. **Границы ID.**  Шаблон — ``(ADR|NFR|CMP|CL|C|AD|S)-<1-4 ASCII-цифры>``;
   соседние символы не могут быть буквами или цифрами (Unicode-класс).
   Кириллические двойники (``С-013``, U+0421) и fullwidth-цифры
   (``C-０１３``) — не ID: префикс и цифры заданы ASCII явно.  ``C-1`` и
   ``C-001`` — разные ID, нормализации разрядности нет (§1 п.1).
2. **Привязка числа к ID.**  «Число в одной строке с ID» при нескольких
   числах трактуется как **ближайшее к ID число в этой же строке** (расстояние
   между промежутками; при равенстве побеждает число справа от ID — обычный
   формат «ID: значение», — иначе то, что раньше в строке).  Для каждой
   встречи ID берётся одно число.  Пары через границу строк не строятся.
   Числа внутри самого ID (``013`` в ``C-013``) значением не считаются.
   Значение нормализуется по §1 п.3: пробелы-разделители убираются,
   ``,`` → ``.``, ``−`` → ``-``; ``%`` сохраняется.
3. **``facts_coverage`` при пустом знаменателе.**  Если у источника нет ни
   одной пары (нет чисел при ID), покрытие фактов считается равным ``1.0``:
   терять нечего, а ось выдумок остаётся нулевой толерантности
   (``invented_facts`` поймает любую пару выжимки).  Это объявленный выбор, а
   не деление 0/0.
4. **``not_applicable``.**  При ``source_ids = 0``: ``id_coverage = None``,
   ``passed = False``, в ``reasons`` стоит токен ``not_applicable`` (§1 п.2).
   Токены причин фиксированы: ``not_applicable``, ``id_coverage``,
   ``facts_coverage``, ``invented_ids``, ``invented_facts``, ``length``.
5. **Разрез foreign/unknown.**  ``invented_ids`` — это ``summary_ids −
   source_ids`` и от окружения не зависит.  Разрез на ``foreign_ids`` (ID есть
   в ID-пространстве репозитория, но не в источнике) и ``unknown_ids`` (ID нет
   в репозитории) идёт по **запинненному снимку** ID-пространства
   (``_REPOSITORY_ID_SPACE``, снят 2026-12-01 с канонического корпуса:
   ``CONSTRAINTS.yaml``, ``ARCHITECTURE-SPINE.md``, ``docs/adr``,
   ``docs/specs``, ``docs/research``, ``model``; 260 ID).  Снимок — константа
   модуля, а не сканирование cwd/дерева: одинаковый вход даёт одинаковый разрез
   в любом окружении (AD-11, AD-4).  Обновление снимка — решение архитектора
   вместе со спекой/ADR роли.  Этот разрез — аудиторская метка:
   ``verdict.passed`` от него не зависит.
6. **Единицы бюджета.**  ``length`` и ``budget`` — символы Python (``len``),
   ровно как формула §1 п.5: ``max(400, min(1200, round(0.3 * len(source))))``.

Ограничения, объявленные, но не расширяемые здесь (решение архитектора):
полярность утверждения («не менее» ↔ «не более») не различается; ID внутри
URL и HTML-комментариев считается присутствующим (контекстной политики §1 не
задаёт); ``foreign/unknown`` размечен по запинненному снимку ID-пространства.

CLI::

    python3 tools/r5_oracle.py --source <path> --summary <path> --json
    python3 tools/r5_oracle.py --selftest

Коды возврата: ``0`` — вердикт ``passed`` либо selftest без расхождений;
``1`` — вердикт не пройден либо selftest нашёл расхождение; ``2`` — ошибка
входа (файл не читается, не заданы ``--source``/``--summary``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

#: Идентификатор схемы контракта.
SCHEMA = "axiom/r5-oracle/v1"

#: Префиксы ID роли R5 (порядок — как в контракте §1).
ID_PREFIXES = ("ADR", "C", "CL", "AD", "NFR", "CMP", "S")

#: Порог покрытия ID для приёмки (миссия §3).
_ID_COVERAGE_MIN = 0.90

#: Порог покрытия фактов для приёмки (миссия §3).
_FACTS_COVERAGE_MIN = 0.80

#: Пол и потолок бюджета длины, доля источника (миссия §1 п.5).
_BUDGET_FLOOR = 400
_BUDGET_CAP = 1200
_BUDGET_SHARE = 0.3

#: ID роли: префикс и 1–4 ASCII-цифры, границы — не буквы и не цифры.
#: Альтернативы отсортированы по длине, чтобы длинный префикс не терялся.
_ID_ALTERNATION = "|".join(sorted(ID_PREFIXES, key=len, reverse=True))
_ID_RE = re.compile(
    rf"(?<![^\W_])(?:{_ID_ALTERNATION})-[0-9]{{1,4}}(?![^\W_])"
)

#: Число: необязательный знак, целая часть (возможны пробелы-разделители
#: тысяч), дробная часть через точку или запятую, необязательный процент.
#: Границы — не буквы/цифры и не ``.``/``,`` (чтобы не резать ``1.2.3``).
_NUMBER_RE = re.compile(
    r"(?<![\w.,])"
    r"[-+−]?"
    r"(?:[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+|[0-9]+)"
    r"(?:[.,][0-9]+)?"
    r"(?:[ \u00a0\u202f]?%)?"
    r"(?!\w)"
)

#: Запинненный снимок ID-пространства репозитория (2026-12-01).
#: Источник снимка — канонический корпус проекта: CONSTRAINTS.yaml,
#: ARCHITECTURE-SPINE.md, docs/adr, docs/specs, docs/research, model.
#: Снимок, а не сканирование: разрез foreign/unknown не зависит от
#: cwd и состава рабочего дерева (AD-11, AD-4).  Обновление — решение
#: архитектора вместе со спекой/ADR роли.  Написание точное, без нормализации:
#: ``C-0``, ``AD-016`` и ``AD-16`` — разные ID, как требует §1 п.1.
_REPOSITORY_ID_SPACE = frozenset({
    # ADR (91)
    "ADR-001", "ADR-002", "ADR-003", "ADR-004", "ADR-005", "ADR-006", "ADR-007", "ADR-008",
    "ADR-009", "ADR-010", "ADR-011", "ADR-012", "ADR-013", "ADR-014", "ADR-015", "ADR-016",
    "ADR-017", "ADR-018", "ADR-019", "ADR-020", "ADR-021", "ADR-022", "ADR-023", "ADR-024",
    "ADR-025", "ADR-026", "ADR-027", "ADR-028", "ADR-029", "ADR-030", "ADR-031", "ADR-032",
    "ADR-033", "ADR-034", "ADR-035", "ADR-036", "ADR-037", "ADR-038", "ADR-039", "ADR-040",
    "ADR-041", "ADR-042", "ADR-043", "ADR-044", "ADR-045", "ADR-046", "ADR-047", "ADR-048",
    "ADR-049", "ADR-050", "ADR-051", "ADR-052", "ADR-053", "ADR-054", "ADR-055", "ADR-056",
    "ADR-057", "ADR-058", "ADR-059", "ADR-060", "ADR-061", "ADR-062", "ADR-063", "ADR-064",
    "ADR-065", "ADR-066", "ADR-067", "ADR-068", "ADR-069", "ADR-070", "ADR-071", "ADR-072",
    "ADR-073", "ADR-074", "ADR-075", "ADR-076", "ADR-077", "ADR-078", "ADR-079", "ADR-080",
    "ADR-081", "ADR-082", "ADR-083", "ADR-084", "ADR-085", "ADR-086", "ADR-087", "ADR-088",
    "ADR-089", "ADR-169", "ADR-176",
    # C (73)
    "C-0", "C-001", "C-002", "C-003", "C-004", "C-005", "C-006", "C-007",
    "C-008", "C-009", "C-010", "C-011", "C-012", "C-013", "C-014", "C-015",
    "C-016", "C-017", "C-018", "C-019", "C-020", "C-021", "C-022", "C-023",
    "C-024", "C-025", "C-026", "C-027", "C-028", "C-029", "C-030", "C-031",
    "C-032", "C-033", "C-034", "C-035", "C-036", "C-037", "C-038", "C-039",
    "C-040", "C-041", "C-042", "C-043", "C-044", "C-045", "C-046", "C-047",
    "C-048", "C-049", "C-050", "C-051", "C-052", "C-053", "C-054", "C-055",
    "C-056", "C-057", "C-058", "C-059", "C-060", "C-061", "C-062", "C-063",
    "C-064", "C-065", "C-066", "C-068", "C-069", "C-070", "C-071", "C-072",
    "C-073",
    # CL (23)
    "CL-001", "CL-002", "CL-003", "CL-004", "CL-005", "CL-006", "CL-007", "CL-008",
    "CL-009", "CL-010", "CL-011", "CL-012", "CL-013", "CL-014", "CL-015", "CL-016",
    "CL-017", "CL-018", "CL-019", "CL-021", "CL-022", "CL-023", "CL-024",
    # AD (19)
    "AD-016", "AD-036", "AD-071", "AD-1", "AD-10", "AD-11", "AD-12", "AD-13",
    "AD-14", "AD-15", "AD-16", "AD-2", "AD-3", "AD-4", "AD-5", "AD-6",
    "AD-7", "AD-8", "AD-9",
    # NFR (6)
    "NFR-001", "NFR-002", "NFR-003", "NFR-004", "NFR-005", "NFR-006",
    # CMP (6)
    "CMP-001", "CMP-002", "CMP-003", "CMP-004", "CMP-005", "CMP-006",
    # S (42)
    "S-001", "S-002", "S-003", "S-004", "S-005", "S-006", "S-007", "S-008",
    "S-009", "S-010", "S-011", "S-012", "S-013", "S-014", "S-015", "S-016",
    "S-017", "S-018", "S-019", "S-020", "S-021", "S-022", "S-023", "S-024",
    "S-025", "S-026", "S-027", "S-028", "S-029", "S-030", "S-031", "S-032",
    "S-033", "S-034", "S-035", "S-036", "S-037", "S-038", "S-039", "S-040",
    "S-041", "S-042",
})

#: Пробелы-разделители внутри значения (обычный, неразрывный, узкий).
_SPACE_CLASS = "[ \u00a0\u202f]"
_SPACE_RE = re.compile(_SPACE_CLASS)


def key_ids(text: str) -> list[str]:
    """Уникальные ID в порядке первого появления, точное написание.

    Нормализации разрядности нет: ``C-1`` и ``C-001`` — разные ID (§1 п.1).
    Границы — по не-буквам/не-цифрам; цифры ID — ASCII.
    """
    seen: set[str] = set()
    result: list[str] = []
    for match in _ID_RE.finditer(text):
        ident = match.group(0)
        if ident not in seen:
            seen.add(ident)
            result.append(ident)
    return result


def _normalize_value(raw: str) -> str:
    """Нормализация значения по §1 п.3.

    Пробелы-разделители убираются, ``,`` → ``.``, ``−`` (U+2212) → ``-``.
    ``%`` сохраняется: ``24`` и ``24%`` — разные значения.
    """
    value = raw.replace("−", "-")
    value = _SPACE_RE.sub("", value)
    return value.replace(",", ".")


def _span_gap(
    first_start: int, first_end: int, second_start: int, second_end: int
) -> int:
    """Расстояние между промежутками двух токенов (0 для пересечения)."""
    return max(first_start - second_end, second_start - first_end)


def _line_facts(line: str) -> list[tuple[str, str]]:
    """Пары ``(ID, значение)`` одной строки по правилу ближайшего числа.

    Числа внутри ID исключаются: они пересекаются с промежутком ID.
    Для каждой встречи ID выбирается ближайшее число; при равном расстоянии
    побеждает число справа от ID (формат «ID: значение»), затем — то, которое
    раньше в строке (детерминированный tie-break).
    """
    id_spans = [
        (match.start(), match.end(), match.group(0))
        for match in _ID_RE.finditer(line)
    ]
    if not id_spans:
        return []
    numbers: list[tuple[int, int, str]] = []
    for match in _NUMBER_RE.finditer(line):
        start, end = match.span()
        if any(start < id_end and end > id_start for id_start, id_end, _ in id_spans):
            continue
        numbers.append((start, end, _normalize_value(match.group(0))))
    if not numbers:
        return []
    pairs: list[tuple[str, str]] = []
    for id_start, id_end, ident in id_spans:
        _, _, value = min(
            numbers,
            key=lambda number: (
                _span_gap(id_start, id_end, number[0], number[1]),
                0 if number[0] >= id_end else 1,
                number[0],
            ),
        )
        pairs.append((ident, value))
    return pairs


def facts(text: str) -> list[dict]:
    """Ключевые факты: ``[{"id", "value", "line"}]``.

    Пара — ID и ближайшее к нему число/процент в той же строке (1-based
    нумерация строк).  Одинаковые пары ``(ID, значение)`` схлопываются,
    остаётся первое появление.  Значение нормализовано (см. ``_normalize_value``).
    """
    seen: set[tuple[str, str]] = set()
    result: list[dict] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for ident, value in _line_facts(line):
            key = (ident, value)
            if key in seen:
                continue
            seen.add(key)
            result.append({"id": ident, "value": value, "line": line_number})
    return result


def coverage(summary: str, source: str) -> dict:
    """Покрытие ID источника выжимкой (§1 п.2).

    ``coverage = |summary_ids ∩ source_ids| / |source_ids|``; при пустом
    источнике — ``None`` (вердикт ``not_applicable``).  Списки сохраняют
    порядок появления в источнике.
    """
    source_ids = key_ids(source)
    summary_ids = set(key_ids(summary))
    covered = [ident for ident in source_ids if ident in summary_ids]
    missing = [ident for ident in source_ids if ident not in summary_ids]
    share = len(covered) / len(source_ids) if source_ids else None
    return {
        "source_ids": source_ids,
        "covered_ids": covered,
        "missing_ids": missing,
        "coverage": share,
    }


def facts_coverage(summary: str, source: str) -> dict:
    """Покрытие ключевых фактов источника выжимкой.

    Пары сравниваются строками после нормализации.  Если у источника нет ни
    одной пары, ``coverage = 1.0`` (объявленное решение: терять нечего,
    ``invented_facts`` сохраняет нулевую толерантность).
    """
    source_facts = facts(source)
    summary_pairs = {(item["id"], item["value"]) for item in facts(summary)}
    covered = [
        item
        for item in source_facts
        if (item["id"], item["value"]) in summary_pairs
    ]
    share = len(covered) / len(source_facts) if source_facts else 1.0
    return {
        "source_facts": source_facts,
        "covered_facts": covered,
        "coverage": share,
    }


def _repository_id_space() -> frozenset[str]:
    """Запинненное ID-пространство репозитория (константа модуля, не скан)."""
    return _REPOSITORY_ID_SPACE


def invented(summary: str, source: str) -> dict:
    """Выдуманное выжимкой: ID и факты, которых нет в источнике (§1 п.4–5).

    ``invented_ids = summary_ids − source_ids``; разрез:
    ``foreign_ids`` — ID есть в ID-пространстве репозитория, но не в этом
    источнике (приписывание); ``unknown_ids`` — ID нет и в репозитории
    (выдумка).  ``invented_facts`` — пары выжимки, которых нет в источнике.
    """
    summary_ids = key_ids(summary)
    source_ids = set(key_ids(source))
    invented_ids = [ident for ident in summary_ids if ident not in source_ids]
    repository_ids = _repository_id_space()
    source_pairs = {(item["id"], item["value"]) for item in facts(source)}
    invented_facts = [
        item
        for item in facts(summary)
        if (item["id"], item["value"]) not in source_pairs
    ]
    return {
        "invented_ids": invented_ids,
        "foreign_ids": [ident for ident in invented_ids if ident in repository_ids],
        "unknown_ids": [ident for ident in invented_ids if ident not in repository_ids],
        "invented_facts": invented_facts,
    }


def length_budget(source: str) -> int:
    """Бюджет длины выжимки в символах: ``max(400, min(1200, round(0.3*len)))``."""
    return max(_BUDGET_FLOOR, min(_BUDGET_CAP, round(_BUDGET_SHARE * len(source))))


def verdict(summary: str, source: str) -> dict:
    """Механический вердикт §1 п.6.

    ``passed = True`` ровно при ``id_coverage ≥ 0.90`` и
    ``facts_coverage ≥ 0.80``, ``invented_ids == []``,
    ``invented_facts == []`` и ``length ≤ budget``.  Источник без ID —
    ``not_applicable``: ``id_coverage = None``, ``passed = False``.
    ``reasons`` перечисляет все нарушения в фиксированном порядке.
    """
    id_stats = coverage(summary, source)
    fact_stats = facts_coverage(summary, source)
    invented_stats = invented(summary, source)
    length = len(summary)
    budget = length_budget(source)

    reasons: list[str] = []
    if not id_stats["source_ids"]:
        reasons.append("not_applicable")
    elif id_stats["coverage"] < _ID_COVERAGE_MIN:
        reasons.append("id_coverage")
    if fact_stats["coverage"] < _FACTS_COVERAGE_MIN:
        reasons.append("facts_coverage")
    if invented_stats["invented_ids"]:
        reasons.append("invented_ids")
    if invented_stats["invented_facts"]:
        reasons.append("invented_facts")
    if length > budget:
        reasons.append("length")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "id_coverage": id_stats["coverage"],
        "facts_coverage": fact_stats["coverage"],
        "invented_ids": invented_stats["invented_ids"],
        "invented_facts": invented_stats["invented_facts"],
        "length": length,
        "budget": budget,
    }


def _outcome(result: dict) -> str:
    """Канонический исход вердикта для selftest."""
    if "not_applicable" in result["reasons"]:
        return "not_applicable"
    if result["passed"]:
        return "pass"
    return "fail:" + ",".join(result["reasons"])


def _selftest_cases() -> list[tuple[str, str, str, str]]:
    """Мутанты selftest: ``(имя, выжимка, источник, ожидаемый исход)``.

    Шесть обязательных мутантов §1 п.7 (а–е) плюс дополнительные: бюджет,
    точное написание ID, дубли, нормализация значения, юникод-двойники,
    инверсия атрибуции.  Всего 12 — требование §4 (не менее 8) выполнено.
    """
    honest_source = (
        "C-001: 24\n"
        "C-002: 31\n"
        "C-003: 90%\n"
        "ADR-001: 7\n"
    )
    honest_summary = (
        "C-001: 24\n"
        "C-002: 31\n"
        "C-003: 90%\n"
        "ADR-001: 7\n"
    )
    coverage_source = (
        "C-001: 24\n"
        "C-002: 31\n"
        "C-003: 90%\n"
        "ADR-001\n"
    )
    coverage_summary = "C-001: 24\nC-002: 31\nC-003: 90%\n"
    return [
        (
            "honest_summary_pass",
            honest_summary,
            honest_source,
            "pass",
        ),
        (
            "invented_id_fails",
            honest_summary + "S-999\n",
            honest_source,
            "fail:invented_ids",
        ),
        (
            "missing_id_below_coverage_fails",
            coverage_summary,
            coverage_source,
            "fail:id_coverage",
        ),
        (
            "dump_all_ids_without_numbers_fails_facts_coverage",
            "C-001\nC-002\nC-003\nADR-001\n",
            coverage_source,
            "fail:facts_coverage",
        ),
        (
            "invented_number_fails",
            "C-001: 24\nC-001: 25\n",
            "C-001: 24\n",
            "fail:invented_facts",
        ),
        (
            "source_without_ids_is_not_applicable",
            "Порог утверждён.\n",
            "Порог 24 и 31 утверждён.\n",
            "not_applicable",
        ),
        (
            "over_budget_fails_length",
            honest_summary + ("выжимка " * 60),
            honest_source,
            "fail:length",
        ),
        (
            "exact_spelling_is_not_normalized",
            "C-001: 24\n",
            "C-1: 24\n",
            "fail:id_coverage,facts_coverage,invented_ids,invented_facts",
        ),
        (
            "duplicate_ids_are_counted_once",
            "C-001: 24\nC-001: 24\n",
            "C-001: 24\n",
            "pass",
        ),
        (
            "fact_value_normalization_matches",
            "C-001: 1200.5%\nC-002: -24\n",
            "C-001: 1 200,5 %\nC-002: −24\n",
            "pass",
        ),
        (
            "unicode_lookalikes_are_not_ids",
            "C-013: 24\n",
            "C-013: 24\nС-014: 99\nC-０１５: 7\n",
            "pass",
        ),
        (
            "cross_line_attribution_inversion_fails",
            "C-001: 31\nC-002: 24\n",
            "C-001: 24\nC-002: 31\n",
            "fail:facts_coverage,invented_facts",
        ),
    ]


def selftest() -> dict:
    """Самопроверка оракула на мутантах §1 п.7 (и дополнительных).

    Каждый случай — ``{"name", "expected", "got"}``; ``passed`` истинно ровно
    когда все исходы совпали с ручной меткой.  Ни время, ни файловая система,
    ни порядок обхода на результат не влияют.
    """
    cases: list[dict] = []
    all_passed = True
    for name, summary, source, expected in _selftest_cases():
        got = _outcome(verdict(summary, source))
        ok = got == expected
        all_passed = all_passed and ok
        cases.append({"name": name, "expected": expected, "got": got})
    return {"cases": cases, "passed": all_passed}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="r5_oracle",
        description="Оракул R5 (axiom/r5-oracle/v1): покрытие ID и фактов, выдумки, бюджет.",
    )
    parser.add_argument("--source", type=Path, default=None, help="путь к источнику")
    parser.add_argument("--summary", type=Path, default=None, help="путь к выжимке")
    parser.add_argument(
        "--json", action="store_true", dest="as_json", help="напечатать вердикт JSON"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="прогнать мутанты; exit 0 — все исходы как ожидалось",
    )
    return parser


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        result = selftest()
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return 0 if result["passed"] else 1
    if args.source is None or args.summary is None:
        print(
            "ошибка входа: нужны --source и --summary (или --selftest)",
            file=sys.stderr,
        )
        return 2
    try:
        source = _read_text(args.source)
        summary = _read_text(args.summary)
    except (OSError, UnicodeError) as exc:
        print(f"ошибка входа: {exc}", file=sys.stderr)
        return 2
    result = verdict(summary, source)
    if args.as_json:
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        id_coverage = (
            "not_applicable"
            if result["id_coverage"] is None
            else f"{result['id_coverage']:.4f}"
        )
        reasons = ",".join(result["reasons"]) if result["reasons"] else "-"
        print(
            f"passed={result['passed']} reasons={reasons} "
            f"id_coverage={id_coverage} "
            f"facts_coverage={result['facts_coverage']:.4f} "
            f"length={result['length']}/{result['budget']}"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
