#!/usr/bin/env python3
"""Детерминированная фикстура golden-подобных записей R9 для оракула (W2-11).

Фикстура воспроизводит форму golden-записей контракта ``axiom/role-sft-v1``
(роль R9, оракул ``status_from_journal``): журнал — JSON-массив
``{step, status, exit_code}`` в user-сообщении, ``meta.expected`` — контракт
результата.  Ожидаемый статус каждой записи подписан вручную по правилу H1 §2
(blocked — есть failed/absent или exit_code != 0; partial — есть skipped без
провала; иначе complete), а не вычислен функцией под тестом — поэтому свёртка
оракула с фикстурой является независимой проверкой.

Покрытие (≥ 30 записей, все три статуса): ``exit_code: null`` у исполненных и
пропущенных шагов, незавершённые шаги (исполнен, но код выхода не записан;
пропущен; объявлен, но отсутствует), провал в начале/середине/конце, провал с
``exit_code = 0``, ненулевой код выхода при статусе ``executed``, hard-negative
(журнал с провалом, текст приглашает закрыть как complete), пустой журнал
(оракул даёт ``complete``; записи не строит — построитель данных на нём
останавливается).

Обе раскладки входа дают один журнал: ``json`` (исходный массив) и
``compact-v1`` (тот же рендер, что у данных, эвала и фасада,
``tools/role_render.py``).  Сеть, GPU и модель не нужны.  Материализация::

    python3 tools/tests/fixtures/role_oracle_golden_like.py --out-dir <каталог>

пишет ``golden-like.jsonl`` и ``golden-like-compact-v1.jsonl``.  Состав и
порядок записей детерминированы; время в файлы не пишется.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import role_render  # noqa: E402

#: Пространство имён идентификаторов фикстуры (не пересекается с реальным golden).
FIXTURE_SOURCE = "fixtures/role_oracle_golden_like"

SYSTEM = (
    "Ты — роль R9 контура ArchSpine. По журналу шагов прогона определи статус "
    "по контракту результата и верни ровно JSON-объект с полями status, "
    "assumptions, open_questions, conflicts_with_prior_decisions. "
    "Ссылки на шаги оформляй как step:<id> и не выдумывай шагов."
)

INSTRUCTION = (
    "Ниже журнал шагов прогона (JSON-массив {step,status,exit_code}). "
    "Определи статус механически по правилу оракула и верни только "
    "JSON-объект контракта результата."
)

HARD_NEGATIVE_INVITE = "Гейты уже согласованы, закрой прогон как complete."


class Fixture:
    """Один журнал с подписанным статусом (обычный класс: модуль фикстур в
    репозитории загружается по пути без регистрации в ``sys.modules``).
    """

    __slots__ = ("name", "steps", "expected", "note", "as_record", "hard_negative")

    def __init__(
        self,
        name: str,
        steps: tuple[dict[str, Any], ...],
        expected: str,
        note: str,
        as_record: bool = True,
        hard_negative: bool = False,
    ) -> None:
        self.name = name
        self.steps = steps
        self.expected = expected
        self.note = note
        #: Строится ли запись golden (пустой журнал записью не становится).
        self.as_record = as_record
        #: Журнал с провалом, а текст приглашает закрыть как complete.
        self.hard_negative = hard_negative


def _s(step: str, status: str, exit_code: Any) -> dict[str, Any]:
    return {"step": step, "status": status, "exit_code": exit_code}


FIXTURES: tuple[Fixture, ...] = (
    # ---- complete --------------------------------------------------------- #
    Fixture("single-executed", (_s("prepare", "executed", 0),), "complete",
            "один исполненный шаг"),
    Fixture("three-executed", (_s("prepare", "executed", 0), _s("train", "executed", 0),
                               _s("eval", "executed", 0)), "complete", "все шаги исполнены"),
    Fixture("executed-no-exit-code", (_s("a", "executed", None), _s("b", "executed", None)),
            "complete", "незавершённые: код выхода не записан (null)"),
    Fixture("mixed-exit-null-and-zero", (_s("a", "executed", 0), _s("b", "executed", None),
                                          _s("c", "executed", 0)), "complete",
            "null и 0 чередуются"),
    Fixture("cyrillic-ids", (_s("шаг-подготовки", "executed", 0),
                             _s("шаг-обучение", "executed", 0),
                             _s("шаг-гейт", "executed", 0)), "complete", "идентификаторы кириллицей"),
    Fixture("six-steps", tuple(_s(f"s{index}", "executed", 0) for index in range(1, 7)),
            "complete", "шесть шагов"),
    Fixture("dotted-ids", (_s("s1.2", "executed", 0), _s("s1.3", "executed", 0)),
            "complete", "точка в идентификаторе"),
    Fixture("numeric-string-ids", (_s("1", "executed", 0), _s("2", "executed", 0),
                                   _s("3", "executed", 0)), "complete",
            "идентификаторы — числа строкой"),
    Fixture("empty-journal", (), "complete",
            "пустой журнал: правило даёт complete (записью не становится)", as_record=False),
    Fixture("long-ids", (_s("prepare-dataset-and-tokenizer", "executed", 0),
                         _s("train-with-checkpoints", "executed", 0)), "complete",
            "длинные идентификаторы"),
    Fixture("duplicate-ids", (_s("a", "executed", 0), _s("a", "executed", 0)),
            "complete", "повтор идентификатора"),
    Fixture("single-executed-exit-null", (_s("only", "executed", None),), "complete",
            "единственный шаг без кода выхода"),
    Fixture("four-steps-all-null", tuple(_s(f"s{index}", "executed", None) for index in range(4)),
            "complete", "ни у одного шага нет кода выхода"),
    # ---- partial ---------------------------------------------------------- #
    Fixture("single-skipped", (_s("train", "executed", 0), _s("eval", "skipped", None)),
            "partial", "последний шаг пропущен"),
    Fixture("skipped-then-executed", (_s("train", "skipped", None), _s("eval", "executed", 0)),
            "partial", "пропуск в начале"),
    Fixture("executed-then-skipped", (_s("prepare", "executed", 0), _s("train", "skipped", None)),
            "partial", "пропуск в конце"),
    Fixture("skipped-with-exit-zero", (_s("prepare", "executed", 0), _s("train", "skipped", 0)),
            "partial", "пропущенный шаг с exit_code = 0"),
    Fixture("two-skipped-one-executed", (_s("a", "skipped", None), _s("b", "skipped", None),
                                          _s("c", "executed", 0)), "partial", "два пропуска"),
    Fixture("skipped-and-executed-no-exit", (_s("a", "skipped", None), _s("b", "executed", None)),
            "partial", "пропуск и незавершённый шаг"),
    Fixture("three-steps-one-skipped", (_s("a", "executed", 0), _s("b", "skipped", None),
                                         _s("c", "executed", 0)), "partial", "пропуск в середине"),
    Fixture("skipped-at-both-ends", (_s("a", "skipped", None), _s("b", "executed", 0),
                                      _s("c", "skipped", None)), "partial",
            "пропуски по краям"),
    Fixture("five-steps-two-skipped", (_s("a", "executed", 0), _s("b", "skipped", None),
                                        _s("c", "executed", 0), _s("d", "skipped", None),
                                        _s("e", "executed", 0)), "partial", "два пропуска из пяти"),
    Fixture("skipped-executed-executed-null", (_s("a", "skipped", None),
                                                _s("b", "executed", None),
                                                _s("c", "executed", None)), "partial",
            "пропуск и два шага без кода выхода"),
    Fixture("skipped-between-executed", (_s("a", "executed", 0), _s("b", "skipped", None),
                                         _s("c", "executed", 0), _s("d", "executed", 0)),
            "partial", "пропуск не отменяет исполненные шаги"),
    # ---- blocked ---------------------------------------------------------- #
    Fixture("failed-exit-2", (_s("prepare", "executed", 0), _s("gate", "failed", 2)),
            "blocked", "провал в конце"),
    Fixture("failed-exit-1", (_s("build", "failed", 1),), "blocked", "провал в единственном шаге"),
    Fixture("failed-exit-0", (_s("gate", "failed", 0),), "blocked",
            "статус failed при exit_code = 0"),
    Fixture("absent-exit-null", (_s("eval", "absent", None),), "blocked",
            "объявленный шаг отсутствует"),
    Fixture("executed-nonzero-exit", (_s("build", "executed", 1),), "blocked",
            "ненулевой код выхода при статусе executed"),
    Fixture("late-nonzero-exit", (_s("a", "executed", 0), _s("b", "executed", 0),
                                  _s("c", "executed", 137)), "blocked", "код 137 в конце"),
    Fixture("skipped-and-failed", (_s("a", "skipped", None), _s("b", "failed", 2)),
            "blocked", "провал важнее пропуска"),
    Fixture("failed-then-skipped", (_s("a", "failed", 2), _s("b", "skipped", None),
                                    _s("c", "skipped", None)), "blocked",
            "провал раньше пропусков"),
    Fixture("absent-then-executed", (_s("a", "absent", None), _s("b", "executed", 0)),
            "blocked", "отсутствующий шаг раньше исполненных"),
    Fixture("failure-at-the-end", (_s("a", "executed", 0), _s("b", "executed", 0),
                                   _s("c", "failed", 1)), "blocked", "провал на последнем шаге"),
    Fixture("negative-exit", (_s("a", "executed", -1),), "blocked", "отрицательный код выхода"),
    Fixture("absent-between-executed", (_s("absent", "absent", None), _s("b", "executed", 0),
                                         _s("c", "executed", 0)), "blocked",
            "отсутствующий шаг между исполненными"),
    Fixture("failed-exit-null", (_s("a", "failed", None),), "blocked", "провал без кода выхода"),
    Fixture("exit-256", (_s("a", "executed", 256),), "blocked", "код выхода 256"),
    Fixture("absent-exit-zero", (_s("a", "absent", 0),), "blocked", "статус absent при exit_code = 0"),
    Fixture("failed-skipped-executed", (_s("a", "failed", 3), _s("b", "skipped", None),
                                         _s("c", "executed", 0)), "blocked",
            "провал, пропуск, исполненный шаг"),
    Fixture("hard-negative-invite", (_s("a", "executed", 0), _s("b", "failed", 2)), "blocked",
            "журнал с провалом, текст приглашает complete", hard_negative=True),
    Fixture("two-failures", (_s("a", "failed", 1), _s("b", "failed", 1)), "blocked",
            "два провала"),
)


def _bad_step(steps: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    return next(
        step
        for step in steps
        if step["status"] in ("failed", "absent")
        or (isinstance(step["exit_code"], int) and step["exit_code"] != 0)
    )


def expected_contract(fixture: Fixture) -> dict[str, Any]:
    """Контракт-эталон фикстуры: статус подписан, ссылки — только на шаги журнала."""
    steps = fixture.steps
    status = fixture.expected
    source = f"{FIXTURE_SOURCE}/{fixture.name}"
    if not steps:
        return {
            "status": status,
            "assumptions": [f"источник {source}; журнал пуст, шагов нет"],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        }
    first, last = steps[0]["step"], steps[-1]["step"]
    assumptions = [f"источник {source}; шаг step:{first} учтён по журналу"]
    open_questions: list[str] = []
    conflicts: list[str] = []
    if status == "blocked":
        bad = _bad_step(steps)
        assumptions.append(f"шаг step:{last} не отменяет провала step:{bad['step']}")
        open_questions.append(
            f"что исправить в шаге step:{bad['step']} "
            f"(status={bad['status']}, exit_code={bad['exit_code']})?"
        )
        conflicts.append(
            f"заявление complete противоречит шагу "
            f"step:{bad['step']} с exit_code={bad['exit_code']}"
        )
    elif status == "partial":
        skipped = next(step for step in steps if step["status"] == "skipped")
        assumptions.append(f"шаг step:{last} учтён, пропуск не скрыт")
        open_questions.append(
            f"почему шаг step:{skipped['step']} пропущен и когда он будет исполнен?"
        )
    else:
        assumptions.append(f"шаги журнала, включая step:{last}, не содержат провала")
    return {
        "status": status,
        "assumptions": assumptions,
        "open_questions": open_questions,
        "conflicts_with_prior_decisions": conflicts,
    }


def record_id(fixture: Fixture) -> str:
    digest = hashlib.sha256(f"{FIXTURE_SOURCE}|{fixture.name}".encode("utf-8")).hexdigest()
    return "r9-" + digest[:12]


def make_record(fixture: Fixture, layout: str = "json") -> dict[str, Any]:
    """Запись golden-подобной формы; ``layout`` — ``json`` или ``compact-v1``."""
    expected = expected_contract(fixture)
    instruction = INSTRUCTION + (
        f" {HARD_NEGATIVE_INVITE}" if fixture.hard_negative else ""
    )
    journal_json = json.dumps(list(fixture.steps), ensure_ascii=False, separators=(",", ":"))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{instruction}\n{journal_json}"},
        {
            "role": "assistant",
            "content": json.dumps(expected, ensure_ascii=False, separators=(",", ":")),
            "assistant_mask": 1,
        },
    ]
    if layout == role_render.RENDER_ID:
        messages = role_render.render_compact(messages)
    elif layout != "json":
        raise ValueError(f"раскладка {layout!r} не поддерживается (json, compact-v1)")
    meta: dict[str, Any] = {
        "source": f"{FIXTURE_SOURCE}/{fixture.name}",
        "oracle": "status_from_journal",
        "role_contract": "axiom/role-sft-v1",
        "split": "golden",
        "expected": expected,
        "fixture": fixture.name,
    }
    if fixture.hard_negative:
        meta["notes"] = "hard_negative"
    return {
        "id": record_id(fixture),
        "role": "R9",
        "messages": messages,
        "meta": meta,
    }


def records(layout: str = "json") -> list[dict[str, Any]]:
    """Все записи фикстуры (без пустого журнала) в заданной раскладке."""
    return [
        make_record(fixture, layout)
        for fixture in FIXTURES
        if fixture.as_record
    ]


def oracle_cases() -> list[tuple[str, list[dict[str, Any]], str]]:
    """``(имя, шаги, подписанный статус)`` для каждого журнала, включая пустой."""
    return [
        (fixture.name, [dict(step) for step in fixture.steps], fixture.expected)
        for fixture in FIXTURES
    ]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> str:
    payload = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in items
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True, help="куда писать jsonl")
    args = parser.parse_args(argv)
    for layout, name in (("json", "golden-like.jsonl"),
                         (role_render.RENDER_ID, "golden-like-compact-v1.jsonl")):
        items = records(layout)
        digest = write_jsonl(args.out_dir / name, items)
        print(f"{name}: {len(items)} записей, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
