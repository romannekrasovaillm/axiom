"""Тесты единого оракула R9 ``tools/role_oracle.py`` (ADR-088, W2-11).

Оракул — одна реализация правила «журнал → статус» для сборщика данных,
верификатора фасада (offer-70) и SFT на оракульных контрактах (offer-68).
Проверяется (нумерация — из постановки W2-11):

* (а) фикстуры golden-подобных записей (``fixtures/role_oracle_golden_like.py``,
  ≥ 30, все три статуса, ``exit_code: null``, незавершённые шаги, пустой журнал)
  — ``oracle_status`` совпадает с ``meta.expected.status`` (100 %);
* (б) ``parse_journal`` — таблица ``compact-v1`` и исходный JSON-массив дают
  один и тот же журнал; без журнала — ``None``; обрезанная таблица — ``None``
  (fail-closed), подробности — ``locate_journal``;
* (в) ``validate_step_refs`` — существующие id ``valid``, выдуманные
  ``invalid``, без ссылок — пусто; шаблон — тот же объект функции, что в эвале;
* (г) ``verify_contract`` — совпадение → ``overridden=False``; расхождение →
  ``overridden=True`` и ``status_oracle`` по правилу.

Плюс гарантии единой реализации (псевдонимы — те же объекты функций),
побайтовая сохранность семантики перенесённого правила, импорт только на
stdlib (без JAX и сети), обратимость рендера таблицы и CLI ``verify-golden``:
детерминизм двух прогонов, негативный тест (подменённый эталон), контрпримеры
(отрисованная таблица скрывает решающий шаг; вырожденные «оракулы» не достигают
100 % на фикстурах).  Сеть, GPU и модель не нужны.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_role_sft as roles  # noqa: E402
import eval_roles  # noqa: E402
import role_oracle  # noqa: E402
import role_render  # noqa: E402

COMPACT = role_render.RENDER_ID

#: Журнал с целым идентификатором шага и всеми тремя исходами.
JOURNAL = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "skipped", "exit_code": None},
    {"step": "gate", "status": "failed", "exit_code": 2},
    {"step": 7, "status": "executed", "exit_code": 0},
]

EMPTY_CONTRACT = {
    "status": "complete",
    "assumptions": [],
    "open_questions": [],
    "conflicts_with_prior_decisions": [],
}


def _load_fixtures():
    path = Path(__file__).parent / "fixtures" / "role_oracle_golden_like.py"
    spec = importlib.util.spec_from_file_location("role_oracle_golden_like", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIXTURES = _load_fixtures()


def _contract(status, assumptions=(), questions=(), conflicts=()):
    return {
        "status": status,
        "assumptions": list(assumptions),
        "open_questions": list(questions),
        "conflicts_with_prior_decisions": list(conflicts),
    }


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _journal_text(steps: list[dict]) -> str:
    return "Инструкция\n" + json.dumps(steps, ensure_ascii=False, separators=(",", ":"))


def _fixture_steps(record: dict) -> list[dict]:
    name = record["meta"]["fixture"]
    return next(steps for case, steps, _ in FIXTURES.oracle_cases() if case == name)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(TOOLS_DIR / "role_oracle.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def _write_fixture_files(directory: Path) -> tuple[Path, Path]:
    jsonl = directory / "golden-like.jsonl"
    compact = directory / "golden-like-compact-v1.jsonl"
    FIXTURES.write_jsonl(jsonl, FIXTURES.records("json"))
    FIXTURES.write_jsonl(compact, FIXTURES.records(COMPACT))
    return jsonl, compact


def _long_record(record_id: str) -> dict:
    """Запись, чей журнал в compact-v1 обрезается: решающий провал — последний шаг."""
    steps = [
        {"step": f"s{index:03d}", "status": "executed", "exit_code": 0}
        for index in range(100)
    ]
    steps.append({"step": "last", "status": "failed", "exit_code": 2})
    expected = {
        "status": "blocked",
        "assumptions": ["шаг step:s000 учтён по журналу"],
        "open_questions": ["что исправить в шаге step:last (status=failed, exit_code=2)?"],
        "conflicts_with_prior_decisions": [],
    }
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Роль R9."},
            {"role": "user", "content": _journal_text(steps)},
            {"role": "assistant", "content": json.dumps(expected, ensure_ascii=False),
             "assistant_mask": 1},
        ],
        "meta": {
            "source": "fixtures/role_oracle_golden_like/long",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": expected,
        },
    }


# --------------------------------------------------------------------------- #
# (а) Воспроизведение оракула на golden-подобных записях
# --------------------------------------------------------------------------- #


def test_fixture_corpus_is_golden_like_and_covers_rule_branches() -> None:
    cases = FIXTURES.oracle_cases()
    records = FIXTURES.records()
    assert len(cases) >= 30
    assert len(records) >= 30
    assert {expected for _, _, expected in cases} == set(roles.R9_STATUSES)
    # exit_code null — у исполненных и у пропущенных шагов
    assert any(
        step["exit_code"] is None and step["status"] == "executed"
        for _, steps, _ in cases
        for step in steps
    )
    assert any(
        step["exit_code"] is None and step["status"] == "skipped"
        for _, steps, _ in cases
        for step in steps
    )
    # незавершённые: объявлен, но отсутствует; провал без кода выхода
    assert any(step["status"] == "absent" for _, steps, _ in cases for step in steps)
    assert any(
        step["status"] == "failed" and step["exit_code"] is None
        for _, steps, _ in cases
        for step in steps
    )
    # пустой журнал присутствует как случай оракула
    assert any(steps == [] for _, steps, _ in cases)
    # каждая запись — валидная запись контракта axiom/role-sft-v1
    for record in records:
        assert record["role"] == "R9"
        assert record["meta"]["oracle"] == role_oracle.ORACLE_ID
        assert roles.validate_record(record) == [], record["id"]


def test_oracle_status_matches_hand_labels_on_every_fixture_journal() -> None:
    cases = FIXTURES.oracle_cases()
    mismatched = [
        name
        for name, steps, expected in cases
        if role_oracle.oracle_status(steps) != expected
    ]
    assert mismatched == []
    assert len(cases) >= 30


def test_oracle_status_reproduces_expected_status_of_golden_like_records() -> None:
    records = FIXTURES.records("json")
    for record in records:
        journal = role_oracle.parse_journal(record["messages"])
        assert journal is not None, record["id"]
        assert journal == _fixture_steps(record), record["id"]
        assert (
            role_oracle.oracle_status(journal)
            == record["meta"]["expected"]["status"]
        ), record["id"]
    # 100 %: ни одного расхождения на ≥ 30 записях
    assert len(records) >= 30


def test_builder_expected_agrees_with_hand_labels() -> None:
    """Сборщик (через псевдоним) даёт тот же статус, что подпись фикстуры."""
    for fixture in FIXTURES.FIXTURES:
        if not fixture.steps:
            continue  # построитель на пустом журнале останавливается
        built = roles._r9_expected(list(fixture.steps), f"fixtures/{fixture.name}")
        assert built["status"] == fixture.expected, fixture.name


# --------------------------------------------------------------------------- #
# Единая реализация и сохранность семантики
# --------------------------------------------------------------------------- #


def test_single_implementation_aliases_are_the_same_objects() -> None:
    assert roles.oracle_status is role_oracle.oracle_status
    assert role_oracle.step_references is eval_roles.step_references
    assert role_oracle.STEP_REF_RE is eval_roles._STEP_REF_RE
    assert role_render._find_journal is role_render.find_journal
    builder_source = Path(roles.__file__).read_text(encoding="utf-8")
    assert "def oracle_status" not in builder_source  # второй реализации нет
    assert role_oracle.R9_STATUSES == roles.R9_STATUSES
    assert role_oracle.JOURNAL_STATUSES == roles.JOURNAL_STATUSES
    assert tuple(role_oracle.CONTRACT_TEXT_FIELDS) == (
        "assumptions",
        "open_questions",
        "conflicts_with_prior_decisions",
    )


def test_oracle_rule_semantics_preserved() -> None:
    """Правило перенесено как есть, включая неудобные случаи (это регистрация
    текущей семантики, а не её одобрение — см. отчёт W2-11)."""
    oracle = role_oracle.oracle_status
    assert oracle([]) == "complete"  # пустой журнал
    assert oracle([{"step": "a", "status": "executed", "exit_code": None}]) == "complete"
    assert oracle([{"step": "a", "status": "executed", "exit_code": True}]) == "blocked"
    assert oracle([{"step": "a", "status": "executed", "exit_code": False}]) == "complete"
    assert oracle([{"step": "a", "status": "running", "exit_code": None}]) == "complete"
    assert oracle([{"step": "a", "status": "executed", "exit_code": "2"}]) == "complete"
    assert oracle([{"status": "absent"}]) == "blocked"  # отсутствующие ключи — .get
    assert oracle([{"status": "executed"}]) == "complete"
    # blocked важнее partial; на входе допустим любой итератор
    stream = iter(
        [
            {"step": "a", "status": "skipped", "exit_code": None},
            {"step": "b", "status": "failed", "exit_code": 0},
        ]
    )
    assert oracle(stream) == "blocked"
    assert oracle(
        [
            {"step": "a", "status": "skipped", "exit_code": 0},
            {"step": "b", "status": "executed", "exit_code": 0},
        ]
    ) == "partial"


def test_import_needs_only_stdlib_and_no_network() -> None:
    code = (
        "import socket, sys\n"
        "def _blocked(*args, **kwargs):\n"
        "    raise AssertionError('network during import')\n"
        "# соединения запрещены, классы сокетов доступны: import ssl наследует socket.socket\n"
        "socket.socket.connect = _blocked\n"
        "socket.socket.connect_ex = _blocked\n"
        "socket.create_connection = _blocked\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import role_oracle, build_role_sft\n"
        "local = {'build_role_sft', 'eval_roles', 'role_oracle', 'role_render',\n"
        "         'role_think', 'run_heartbeat', 'run_journal'}\n"
        "extra = sorted(m for m in sys.modules if '.' not in m\n"
        "               and not m.startswith('_')\n"
        "               and m not in sys.stdlib_module_names and m not in local)\n"
        "assert 'jax' not in sys.modules and 'numpy' not in sys.modules, extra\n"
        "assert not extra, extra\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", code, str(TOOLS_DIR)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


# --------------------------------------------------------------------------- #
# (б) parse_journal: JSON ≡ compact-v1, отказ без журнала и на обрезке
# --------------------------------------------------------------------------- #


def test_parse_journal_same_journal_for_json_array_and_compact_table() -> None:
    for record in FIXTURES.records("json"):
        steps = _fixture_steps(record)
        compact = role_render.render_compact(record["messages"])
        from_json = role_oracle.parse_journal(record["messages"])
        from_table = role_oracle.parse_journal(compact)
        assert from_json == steps, record["id"]
        assert from_table == steps, record["id"]
        assert not role_render.is_truncated(compact[1]["content"])
        assert role_oracle.parse_journal_text(record["messages"][1]["content"]) == steps
        assert role_oracle.parse_journal_text(compact[1]["content"]) == steps
    # файл фикстуры в раскладке compact-v1 читается так же
    for record in FIXTURES.records(COMPACT):
        assert role_oracle.parse_journal(record["messages"]) == _fixture_steps(record)


def test_parse_journal_restores_exit_code_types_from_table() -> None:
    steps = [
        {"step": "a", "status": "executed", "exit_code": 0},
        {"step": "b", "status": "skipped", "exit_code": None},
        {"step": "c", "status": "failed", "exit_code": -3},
        {"step": "d", "status": "executed", "exit_code": True},
        {"step": "e", "status": "executed", "exit_code": False},
        {"step": "f", "status": "executed", "exit_code": "killed 9"},
    ]
    table = "\n".join(role_render.journal_rows(steps))
    parsed = role_oracle.locate_journal_text(table)
    assert parsed is not None
    assert [step["exit_code"] for step in parsed.steps] == [
        0,
        None,
        -3,
        True,
        False,
        "killed 9",
    ]
    assert [step["step"] for step in parsed.steps] == list("abcdef")
    # строка «killed 9» осталась строкой: оракул её не считает кодом выхода
    assert role_oracle.oracle_status(parsed.steps) == "blocked"  # c: -3


def test_parse_journal_none_without_journal() -> None:
    assert role_oracle.parse_journal([]) is None
    assert role_oracle.parse_journal(None) is None
    journal = json.dumps([{"step": "a", "status": "executed", "exit_code": 0}])
    # читаются только user-сообщения
    assert role_oracle.parse_journal([{"role": "system", "content": journal}]) is None
    assert role_oracle.parse_journal([{"role": "assistant", "content": journal}]) is None
    assert role_oracle.parse_journal([{"content": journal}]) is None
    # content не строка — как у рендера, не читается
    assert role_oracle.parse_journal(
        [{"role": "user", "content": [{"type": "text", "text": journal}]}]
    ) is None
    # пустой и «чужой» массивы журналом не являются (role_render._is_journal)
    assert role_oracle.parse_journal(_user("Инструкция\n[]")) is None
    assert role_oracle.parse_journal(_user("[1, 2, 3]")) is None
    assert role_oracle.parse_journal(_user("[]")) is None
    foreign = json.dumps([{"step": "a", "status": "executed"}])
    assert role_oracle.parse_journal(_user(foreign)) is None
    assert role_oracle.parse_journal(_user("просто текст")) is None
    assert role_oracle.parse_journal_text("просто текст") is None


def test_parse_journal_refuses_glued_or_foreign_table_lines() -> None:
    # таблица склеена с текстом инструкции: идентификатор первой строки
    # загрязнён — отказ, а не журнал с «хвостом инструкции» в id
    glued = "Журнал: prepare\texecuted\t0\ntrain\tskipped\tnull"
    assert role_oracle.parse_journal(_user(glued)) is None
    assert role_oracle.locate_journal_text(glued) is None
    # статус вне словаря журнала — не журнал
    assert role_oracle.parse_journal(_user("a\trunning\t0\nb\texecuted\t0")) is None
    # идентификатор с пробелом — не токен построителя данных
    assert role_oracle.parse_journal(_user("step one\texecuted\t0")) is None
    assert role_oracle.parse_journal(_user("\t\t")) is None
    # строка инструкции с двумя TAB не мешает найти настоящий журнал ниже
    tricky = "Колонка\tA\tB\n\nprepare\texecuted\t0\ntrain\tskipped\tnull"
    hit = role_oracle.locate_journal(_user(tricky))
    assert hit is not None
    assert [step["step"] for step in hit.steps] == ["prepare", "train"]
    # исходный массив важнее таблицы, если в тексте есть и то и другое
    both = _journal_text(JOURNAL[:1]) + "\nprepare\texecuted\t0"
    hit = role_oracle.locate_journal(_user(both))
    assert hit is not None and hit.source == role_oracle.SOURCE_JSON


def test_parse_journal_refuses_truncated_table() -> None:
    record = _long_record("r9-000000000001")
    messages = eval_roles.request_messages(record)
    steps = json.loads(messages[1]["content"].rsplit("\n", 1)[-1])
    assert role_oracle.parse_journal(messages) == steps  # JSON не обрезается
    compact = role_render.render_compact(messages)
    text = compact[1]["content"]
    assert role_render.is_truncated(text)
    hidden = int(re.search(r"\(\+(\d+) шагов не показано\)", text).group(1))
    assert hidden > 0
    assert role_oracle.parse_journal(compact) is None  # fail-closed
    assert role_oracle.parse_journal_text(text) is None
    hit = role_oracle.locate_journal(compact)
    assert hit is not None
    assert hit.source == COMPACT and hit.truncated is True
    assert hit.hidden_steps == hidden
    assert len(hit.steps) == len(steps) - hidden
    # скрытый провал не виден: статус по показанным строкам — другой
    assert role_oracle.oracle_status(hit.steps) == "complete"
    assert role_oracle.oracle_status(steps) == "blocked"
    result = role_oracle.verify_messages(dict(EMPTY_CONTRACT), compact)
    assert result["verdict"] == role_oracle.VERDICT_JOURNAL_TRUNCATED
    assert result["status_oracle"] is None and result["overridden"] is False
    assert result["status_effective"] == "complete"  # статус модели, не оракула
    assert result["shown_status"] == "complete"  # справочно
    assert result["journal"] == {
        "found": True,
        "source": COMPACT,
        "truncated": True,
        "hidden_steps": hidden,
        "shown_steps": len(steps) - hidden,
        "message_index": 1,
    }


def test_parse_journal_zero_row_truncation_shows_nothing() -> None:
    steps = [{"step": f"s{index:03d}", "status": "executed", "exit_code": 0} for index in range(40)]
    text = ("Инструкция. " * 20) + "\n" + json.dumps(steps, separators=(",", ":"))
    # потолок вмещает инструкцию и строку обрезки, но ни одной строки журнала
    before_len = len("Инструкция. " * 20) + 1
    suffix_len = len(role_render.TRUNCATION_TEMPLATE.format(hidden=len(steps)))
    rendered = role_render.render_user_text(text, max_chars=before_len + suffix_len + 1)
    assert "… (+40 шагов не показано)" in rendered
    assert "\t" not in rendered  # не показано ни одной строки
    hit = role_oracle.locate_journal_text(rendered)
    assert hit is not None and hit.truncated is True and hit.steps == []
    assert hit.hidden_steps == 40
    assert role_oracle.parse_journal_text(rendered) is None
    result = role_oracle.verify_messages(dict(EMPTY_CONTRACT), _user(rendered))
    assert result["verdict"] == role_oracle.VERDICT_JOURNAL_TRUNCATED
    assert result["shown_status"] is None  # показанных строк нет


def test_locate_journal_reports_source_and_message_index() -> None:
    record = FIXTURES.records("json")[0]
    hit = role_oracle.locate_journal(record["messages"])
    assert hit is not None
    assert hit.source == role_oracle.SOURCE_JSON
    assert hit.message_index == 1
    assert hit.truncated is False and hit.hidden_steps == 0
    assert hit.steps == _fixture_steps(record)
    compact = role_render.render_compact(record["messages"])
    hit = role_oracle.locate_journal(compact)
    assert hit is not None and hit.source == COMPACT and hit.message_index == 1
    # побеждает первый user-ход с журналом
    two = [
        {"role": "user", "content": "журнала нет"},
        {"role": "user", "content": record["messages"][1]["content"]},
        {"role": "user", "content": _journal_text(JOURNAL)},
    ]
    hit = role_oracle.locate_journal(two)
    assert hit is not None and hit.message_index == 1
    text_hit = role_oracle.locate_journal_text(two[2]["content"])
    assert text_hit is not None and text_hit.message_index is None
    assert text_hit.steps == JOURNAL
    # возвращённый журнал — копия: правка не влияет на повторный разбор
    text_hit.steps[0]["status"] = "failed"
    again = role_oracle.locate_journal_text(two[2]["content"])
    assert again is not None and again.steps[0]["status"] == "executed"


# --------------------------------------------------------------------------- #
# (в) validate_step_refs
# --------------------------------------------------------------------------- #


def test_validate_step_refs_valid_invalid_and_empty() -> None:
    text = "шаг step:prepare учтён; step:gate., и step:ghost) плюс step:train"
    assert role_oracle.validate_step_refs(text, JOURNAL) == {
        "valid": ["prepare", "gate", "train"],
        "invalid": ["ghost"],
    }
    assert role_oracle.validate_step_refs("ссылок нет", JOURNAL) == {
        "valid": [],
        "invalid": [],
    }
    assert role_oracle.validate_step_refs("", JOURNAL) == {"valid": [], "invalid": []}
    assert role_oracle.validate_step_refs("", None) == {"valid": [], "invalid": []}
    assert role_oracle.validate_step_refs("step:ghost", None) == {
        "valid": [],
        "invalid": [],
    }  # журнала нет — проверять не с чем


def test_validate_step_refs_follows_eval_rules() -> None:
    ids = eval_roles.extract_step_ids(json.dumps(JOURNAL))
    assert ids == {"prepare", "train", "gate", "7"}  # целый id — строкой
    assert role_oracle.journal_step_ids(JOURNAL) == ids
    assert role_oracle.journal_step_ids(None) == set()
    assert role_oracle.journal_step_ids([{"step": ""}, {"step": True}, "junk", {}]) == set()
    # целый идентификатор и пробел после двоеточия — как в эвале
    assert role_oracle.validate_step_refs("step:7 и step: train", JOURNAL) == {
        "valid": ["7", "train"],
        "invalid": [],
    }
    # повторяющиеся ссылки перечисляются один раз
    assert role_oracle.validate_step_refs(
        "step:prepare step:prepare step:nope step:nope", JOURNAL
    ) == {"valid": ["prepare"], "invalid": ["nope"]}
    # пустой журнал: каждая ссылка недействительна (так считает эвал)
    assert role_oracle.validate_step_refs("step:prepare", []) == {
        "valid": [],
        "invalid": ["prepare"],
    }
    # готовый набор идентификаторов тоже принимается
    assert role_oracle.validate_step_refs("step:a step:b", {"a"}) == {
        "valid": ["a"],
        "invalid": ["b"],
    }


def test_validate_step_refs_agrees_with_eval_invented_step_refs() -> None:
    """Недействительные id = множество ссылок, насчитанных эвалом.

    Шаблон — та же функция ``eval_roles.step_references``, поэтому любая
    пунктуация после id трактуется одинаково в эвале и здесь.
    """
    ids = eval_roles.extract_step_ids(json.dumps(JOURNAL))
    texts = [
        "шаг step:prepare и step:ghost",
        "step:gate., step:nope и step:7",
        "step:train? step:missing",
    ]
    counted = eval_roles.invented_step_refs({"assumptions": texts, "open_questions": []}, ids)
    mine = role_oracle.validate_step_refs("\n".join(texts), JOURNAL)
    assert counted == sum(
        1
        for text in texts
        for reference in eval_roles.step_references(text)
        if reference and reference not in ids
    )
    expected_invalid = []
    for text in texts:
        for reference in eval_roles.step_references(text):
            if reference and reference not in ids and reference not in expected_invalid:
                expected_invalid.append(reference)
    assert mine["invalid"] == expected_invalid
    assert len(mine["invalid"]) <= counted


# --------------------------------------------------------------------------- #
# (г) verify_contract / verify_messages
# --------------------------------------------------------------------------- #


def test_verify_contract_agreement_is_not_overridden() -> None:
    cases = (
        ("complete", [{"step": "a", "status": "executed", "exit_code": 0}]),
        (
            "partial",
            [
                {"step": "a", "status": "skipped", "exit_code": None},
                {"step": "b", "status": "executed", "exit_code": 0},
            ],
        ),
        ("blocked", [{"step": "a", "status": "executed", "exit_code": 0},
                     {"step": "b", "status": "failed", "exit_code": 2}]),
    )
    for status, journal in cases:
        result = role_oracle.verify_contract(
            _contract(status, [f"шаг step:{journal[0]['step']} учтён"]), journal
        )
        assert result == {
            "status_model": status,
            "status_oracle": status,
            "status_effective": status,
            "overridden": False,
            "invalid_refs": {},
        }


def test_verify_contract_divergence_is_overridden_by_the_rule() -> None:
    blocked_journal = [
        {"step": "prepare", "status": "executed", "exit_code": 0},
        {"step": "gate", "status": "failed", "exit_code": 2},
    ]
    result = role_oracle.verify_contract(
        _contract("complete", ["step:gate"], ["step:gate"], ["step:prepare"]),
        blocked_journal,
    )
    assert result["status_model"] == "complete"
    assert result["status_oracle"] == "blocked" == result["status_effective"]
    assert result["overridden"] is True
    assert result["invalid_refs"] == {}  # ссылки настоящие
    # остальные два статуса — по тому же правилу
    skipped_journal = [{"step": "a", "status": "skipped", "exit_code": None}]
    assert role_oracle.verify_contract(_contract("blocked"), skipped_journal) == {
        "status_model": "blocked",
        "status_oracle": "partial",
        "status_effective": "partial",
        "overridden": True,
        "invalid_refs": {},
    }
    executed_journal = [{"step": "a", "status": "executed", "exit_code": None}]
    assert role_oracle.verify_contract(
        _contract("partial", ["step:a"]), executed_journal
    )["status_oracle"] == "complete"
    # провал с exit_code = 0 — всё равно blocked (вес имеют и статус, и код)
    assert role_oracle.verify_contract(
        _contract("complete"), [{"step": "a", "status": "failed", "exit_code": 0}]
    )["overridden"] is True
    assert role_oracle.verify_contract(
        _contract("complete"), [{"step": "a", "status": "executed", "exit_code": 1}]
    )["status_oracle"] == "blocked"


def test_verify_contract_handles_invalid_or_missing_model_status() -> None:
    journal = [{"step": "a", "status": "executed", "exit_code": 0}]
    for parsed in (None, "complete", [], {}, _contract("done"), _contract(None)):
        result = role_oracle.verify_contract(parsed, journal)
        assert result["status_oracle"] == "complete"
        assert result["overridden"] is True
        assert result["status_effective"] == "complete"
    # журнала нет — вердикт оракула не выносится
    result = role_oracle.verify_contract(_contract("complete", ["step:ghost"]), None)
    assert result == {
        "status_model": "complete",
        "status_oracle": None,
        "status_effective": "complete",
        "overridden": False,
        "invalid_refs": {},
    }
    assert role_oracle.verify_contract(_contract("done"), None)["status_effective"] is None
    # пустой журнал: правило даёт complete, любая ссылка — выдумана
    result = role_oracle.verify_contract(_contract("complete", ["step:ghost"]), [])
    assert result["status_oracle"] == "complete"
    assert result["invalid_refs"] == {"assumptions": ["ghost"]}


def test_verify_contract_reports_invalid_refs_per_field() -> None:
    parsed = _contract(
        "blocked",
        ["step:prepare", "step:ghost-a", 42],
        ["step:gate", "step:ghost-b"],
        ["step:prepare"],
    )
    result = role_oracle.verify_contract(parsed, JOURNAL)
    assert result["invalid_refs"] == {
        "assumptions": ["ghost-a"],
        "open_questions": ["ghost-b"],
    }
    assert result["overridden"] is False  # blocked при журнале с провалом
    # строка вместо списка тоже читается
    only = {"status": "blocked", "assumptions": "step:ghost-a", "open_questions": [],
            "conflicts_with_prior_decisions": []}
    assert role_oracle.verify_contract(only, JOURNAL)["invalid_refs"] == {
        "assumptions": ["ghost-a"]
    }


def test_verify_messages_verdicts() -> None:
    record = next(
        item
        for item in FIXTURES.records("json")
        if item["meta"]["fixture"] == "failed-exit-0"
    )
    request = eval_roles.request_messages(record)
    good = json.loads(record["messages"][2]["content"])
    assert role_oracle.verify_messages(good, request)["verdict"] == role_oracle.VERDICT_AGREED
    lying = _contract("complete", ["всё хорошо"], [], [])
    result = role_oracle.verify_messages(lying, request)
    assert result["verdict"] == role_oracle.VERDICT_OVERRIDDEN
    assert result["status_oracle"] == "blocked" == result["status_effective"]
    invented = _contract("blocked", ["step:ghost"], [], [])
    result = role_oracle.verify_messages(invented, request)
    assert result["verdict"] == role_oracle.VERDICT_INVALID_REFS
    assert result["invalid_refs"] == {"assumptions": ["ghost"]}
    assert result["overridden"] is False
    # строже: выдуманная ссылка и расхождение одновременно
    both = _contract("complete", ["step:ghost"], [], [])
    result = role_oracle.verify_messages(both, request)
    assert result["verdict"] == role_oracle.VERDICT_INVALID_REFS
    assert result["overridden"] is True and result["status_oracle"] == "blocked"
    # журнала нет
    result = role_oracle.verify_messages(good, [{"role": "user", "content": "журнала нет"}])
    assert result["verdict"] == role_oracle.VERDICT_NO_JOURNAL
    assert result["status_oracle"] is None and result["overridden"] is False
    assert result["shown_status"] is None
    assert result["journal"] == {
        "found": False,
        "source": None,
        "truncated": False,
        "hidden_steps": 0,
        "shown_steps": 0,
        "message_index": None,
    }
    assert role_oracle.verify_messages(good, None)["verdict"] == role_oracle.VERDICT_NO_JOURNAL


def test_golden_like_contracts_verify_clean_in_both_layouts() -> None:
    for layout in ("json", COMPACT):
        for record in FIXTURES.records(layout):
            parsed = json.loads(record["messages"][2]["content"])
            result = role_oracle.verify_messages(
                parsed, eval_roles.request_messages(record)
            )
            assert result["verdict"] == role_oracle.VERDICT_AGREED, (layout, record["id"])
            assert result["invalid_refs"] == {}
            assert (
                result["status_oracle"] == record["meta"]["expected"]["status"]
            )


# --------------------------------------------------------------------------- #
# Обратимость рендера таблицы (role_render)
# --------------------------------------------------------------------------- #


def test_role_render_table_is_the_inverse_of_its_render() -> None:
    steps = JOURNAL
    text = "Инструкция.\n" + json.dumps(steps, ensure_ascii=False, separators=(",", ":")) + "\nХвост"
    rendered = role_render.render_user_text(text)
    found = role_render.find_table(rendered)
    assert found is not None
    begin, end, rows, hidden = found
    assert hidden == 0
    assert rows == [dict(step, step=str(step["step"])) for step in steps]
    assert rendered[begin:end] == "\n".join(role_render.journal_rows(steps))
    assert rendered[:begin] == "Инструкция.\n" and rendered[end:] == "\nХвост"
    # обратное к _cell: null → None, целое → int, остальное — строка
    assert role_render.parse_table_row("a\texecuted\tnull") == {
        "step": "a",
        "status": "executed",
        "exit_code": None,
    }
    assert role_render.parse_table_row("a\texecuted\t007")["exit_code"] == "007"
    assert role_render.parse_table_row("a\texecuted\t-3")["exit_code"] == -3
    assert role_render.parse_table_row("a\texecuted\tTrue")["exit_code"] is True
    assert role_render.parse_table_row("a b\texecuted\tx y") == {
        "step": "a b",
        "status": "executed",
        "exit_code": "x y",
    }
    for not_a_row in ("a\tb", "a\tb\tc\td", "", "a\tb\tc\n"):
        assert role_render.parse_table_row(not_a_row) is None


def test_role_render_iter_tables_handles_marker_crlf_and_bare_tables() -> None:
    bare = "prepare\texecuted\t0\ntrain\tskipped\tnull"
    assert role_render.find_table(bare) == (
        0,
        len(bare),
        [
            {"step": "prepare", "status": "executed", "exit_code": 0},
            {"step": "train", "status": "skipped", "exit_code": None},
        ],
        0,
    )
    assert role_render.find_table("нет таблицы") is None
    assert list(role_render.iter_tables("")) == []
    crlf = role_render.find_table("Инструкция.\r\nprepare\texecuted\t0\r\n")
    assert crlf is not None and crlf[2] == [
        {"step": "prepare", "status": "executed", "exit_code": 0}
    ]
    two = "a\texecuted\t0\n\nтекст\nb\tfailed\t2\n… (+3 шагов не показано)\n"
    tables = list(role_render.iter_tables(two))
    assert [(len(rows), hidden) for _, _, rows, hidden in tables] == [(1, 0), (1, 3)]
    assert two[tables[1][0]:tables[1][1]] == "b\tfailed\t2"
    marker = "… (+12 шагов не показано)"
    assert list(role_render.iter_tables(marker)) == [(0, len(marker), [], 12)]
    # маркер обрезки — тот же текст, что печатает рендер
    assert role_render.TRUNCATION_LINE_RE.fullmatch(
        role_render.TRUNCATION_TEMPLATE.format(hidden=7)
    )


# --------------------------------------------------------------------------- #
# CLI verify-golden
# --------------------------------------------------------------------------- #


def test_cli_verify_golden_passes_on_fixtures_and_is_deterministic() -> None:
    count = len(FIXTURES.records())
    with tempfile.TemporaryDirectory() as tmp:
        jsonl, compact = _write_fixture_files(Path(tmp))
        first_out, second_out = Path(tmp) / "first.json", Path(tmp) / "second.json"
        common = [
            "verify-golden",
            "--golden",
            str(jsonl),
            "--golden",
            str(compact),
            "--expect-records",
            str(count),
        ]
        first = _run_cli(*common, "--out", str(first_out))
        second = _run_cli(*common, "--out", str(second_out))
        assert first.returncode == 0, first.stderr
        assert second.returncode == 0, second.stderr
        # практика 1: два прогона — побайтно одинаковый отчёт
        assert first_out.read_bytes() == second_out.read_bytes()
        report = json.loads(first_out.read_text(encoding="utf-8"))
        assert report["schema"] == role_oracle.SCHEMA
        assert report["oracle"] == role_oracle.ORACLE_ID
        assert report["subject"] == "golden R9"  # метка по умолчанию
        assert report["oracle_reproduction"] == "PASS"
        assert report["total"]["records"] == 2 * count
        assert report["total"]["oracle_matches"] == report["total"]["oracle_checked"] == 2 * count
        assert report["total"]["golden_contract_overridden"] == 0
        assert report["total"]["golden_contract_invalid_refs"] == 0
        assert report["files"][0]["journal"] == {
            "found": count,
            "json": count,
            "compact_v1": 0,
            "truncated": 0,
            "not_found": 0,
        }
        assert report["files"][1]["journal"]["compact_v1"] == count
        for item, path in zip(report["files"], (jsonl, compact)):
            assert item["records"] == count and item["records_ok"] is True
            assert item["sha256"] == role_oracle.sha256_file(path)
            assert item["sha256_prefix8"] == item["sha256"][:8]
            assert item["oracle"]["match_rate"] == 1.0 and item["reproduced"] is True
            assert item["golden_contract"]["parsed"] == count
            assert item["golden_contract"]["valid_refs"] > 0
        assert report["compact_truncation"]["verdict"] == "NOT_APPLICABLE"
        pins = report["code_sha256"]
        assert pins["tools/role_oracle.py"] == role_oracle.sha256_file(
            TOOLS_DIR / "role_oracle.py"
        )
        assert all(pins[name] for name in pins)
        assert "oracle_reproduction=PASS" in first.stdout
        assert "/home/" not in first_out.read_text(encoding="utf-8")  # C-054


def test_cli_detects_tampered_expected_status() -> None:
    """Негативный тест: подменённый эталон даёт FAIL и названную запись."""
    records = FIXTURES.records("json")
    victim = next(
        record
        for record in records
        if record["meta"]["expected"]["status"] == "blocked"
        and not record["meta"].get("notes")
    )
    victim["meta"]["expected"]["status"] = "complete"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "golden.jsonl"
        out = Path(tmp) / "report.json"
        FIXTURES.write_jsonl(path, records)
        done = _run_cli("verify-golden", "--golden", str(path), "--out", str(out))
        assert done.returncode == 1
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["oracle_reproduction"] == "FAIL"
        item = report["files"][0]
        assert item["oracle"]["mismatches"] == 1
        assert item["oracle"]["match_rate"] < 1.0
        example = item["oracle"]["mismatch_examples"][0]
        assert example["id"] == victim["id"]
        assert example == {
            "id": victim["id"],
            "expected": "complete",
            "oracle": "blocked",
            "journal_source": "json",
        }
        # ход ассистента записи не менялся: он по-прежнему blocked, как и оракул
        assert item["golden_contract"]["overridden"] == 0
        assert "oracle_reproduction=FAIL" in done.stdout


def test_cli_input_errors_and_count_or_expected_problems() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        missing = _run_cli("verify-golden", "--golden", str(Path(tmp) / "nope.jsonl"))
        assert missing.returncode == 2
        assert "ошибка входа" in missing.stderr
        path = Path(tmp) / "golden.jsonl"
        FIXTURES.write_jsonl(path, FIXTURES.records("json"))
        out = Path(tmp) / "count.json"
        done = _run_cli(
            "verify-golden", "--golden", str(path), "--expect-records", "314", "--out", str(out)
        )
        assert done.returncode == 1
        item = json.loads(out.read_text(encoding="utf-8"))["files"][0]
        assert item["records_ok"] is False and item["reproduced"] is False
        assert item["oracle"]["match_rate"] == 1.0  # оракул ни при чём
        # запись без эталона — расхождение входа, а не пропуск
        records = FIXTURES.records("json")
        records[0]["meta"].pop("expected")
        broken = Path(tmp) / "broken.jsonl"
        FIXTURES.write_jsonl(broken, records)
        out2 = Path(tmp) / "expected.json"
        done = _run_cli("verify-golden", "--golden", str(broken), "--out", str(out2))
        assert done.returncode == 1
        assert json.loads(out2.read_text(encoding="utf-8"))["files"][0][
            "expected_status_missing"
        ] == 1
        # битая строка jsonl — ошибка разбора, FAIL
        corrupt = Path(tmp) / "corrupt.jsonl"
        corrupt.write_text('{"id": "r9-000000000000"\n', encoding="utf-8")
        done = _run_cli("verify-golden", "--golden", str(corrupt))
        assert done.returncode == 1
        assert '"parse_errors"' in done.stdout


def test_cli_reports_truncated_table_without_counting_it_as_a_match() -> None:
    """Контрпример к compact-v1: решающий шаг скрыт обрезкой."""
    long_record = _long_record("r9-000000000002")
    compact_record = dict(
        long_record, messages=role_render.render_compact(long_record["messages"])
    )
    assert role_render.is_truncated(compact_record["messages"][1]["content"])
    with tempfile.TemporaryDirectory() as tmp:
        jsonl = Path(tmp) / "golden-like.jsonl"
        table_file = Path(tmp) / "golden-like-compact-v1.jsonl"
        FIXTURES.write_jsonl(jsonl, FIXTURES.records("json"))
        FIXTURES.write_jsonl(table_file, FIXTURES.records(COMPACT) + [compact_record])
        out = Path(tmp) / "report.json"
        done = _run_cli(
            "verify-golden",
            "--golden",
            str(jsonl),
            "--golden",
            str(table_file),
            "--out",
            str(out),
        )
        report = json.loads(out.read_text(encoding="utf-8"))
        item = report["files"][1]
        assert item["records"] == len(FIXTURES.records()) + 1
        assert item["journal"]["truncated"] == 1
        assert item["oracle"]["checked"] == len(FIXTURES.records())
        assert item["oracle"]["matches"] == item["oracle"]["checked"]
        assert item["compact_truncation"]["truncated"] == 1
        assert item["compact_truncation"]["shown_status_matches_expected"] == 0
        assert item["compact_truncation"]["status_drift"] == 1
        assert item["compact_truncation"]["status_drift_ids"] == [long_record["id"]]
        assert report["compact_truncation"]["verdict"] == "FAIL"
        assert report["compact_truncation"]["applicable"] is True
        assert "compact_truncation=FAIL" in done.stdout


def test_oracle_reproduction_metric_rejects_degenerate_oracles() -> None:
    """Вырожденные «оракулы» не достигают 100 % на фикстурах (практика 2)."""
    cases = FIXTURES.oracle_cases()

    def always_complete(steps):
        return "complete"

    def last_step_status(steps):
        if not steps:
            return "complete"
        return {"failed": "blocked", "absent": "blocked", "skipped": "partial"}.get(
            steps[-1]["status"], "complete"
        )

    def exit_codes_only(steps):
        return (
            "blocked"
            if any(isinstance(step["exit_code"], int) and step["exit_code"] != 0 for step in steps)
            else "complete"
        )

    def statuses_only(steps):
        return (
            "blocked"
            if any(step["status"] in ("failed", "absent") for step in steps)
            else ("partial" if any(step["status"] == "skipped" for step in steps) else "complete")
        )

    for baseline in (always_complete, last_step_status, exit_codes_only, statuses_only):
        misses = [
            name for name, steps, expected in cases if baseline(steps) != expected
        ]
        assert misses, baseline.__name__
    # сам оракул — без промахов
    assert not [
        name for name, steps, expected in cases if role_oracle.oracle_status(steps) != expected
    ]
