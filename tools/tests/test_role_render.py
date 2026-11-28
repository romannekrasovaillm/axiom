"""Тесты общего рендерера входа ролей ``tools/role_render.py`` (ADR-082 §3).

Контракт ``compact-v1``: первый JSON-массив объектов ``{step,status,exit_code}``
в user-сообщении заменяется плоской таблицей ``step<TAB>status<TAB>exit_code``;
при превышении ``max_chars`` — обрезка только по целым строкам и последняя
строка ``… (+N шагов не показано)``; остальной текст user сохраняется,
system/assistant не трогаются, нет массива — копия без изменений; рендер
побайтово детерминирован.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import role_render  # noqa: E402

STEPS = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "skipped", "exit_code": None},
    {"step": "gate", "status": "failed", "exit_code": 2},
]

SYSTEM = {"role": "system", "content": "Системная инструкция роли."}
ASSISTANT = {
    "role": "assistant",
    "content": '{"status":"complete"}',
    "assistant_mask": 1,
}


def _journal(steps: list[dict] | None = None) -> str:
    return json.dumps(
        STEPS if steps is None else steps,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _messages(user: str) -> list[dict]:
    return [dict(SYSTEM), {"role": "user", "content": user}, dict(ASSISTANT)]


def test_render_is_byte_deterministic_and_does_not_mutate_input() -> None:
    messages = _messages("Инструкция.\n" + _journal())
    original = copy.deepcopy(messages)
    first = role_render.render_compact(messages)
    second = role_render.render_compact(messages)
    assert json.dumps(first, ensure_ascii=False) == json.dumps(
        second, ensure_ascii=False
    )
    assert messages == original
    assert first is not messages
    assert first[1] is not messages[1]


def test_replaces_first_journal_with_flat_table() -> None:
    user = "Инструкция.\n" + _journal()
    rendered = role_render.render_compact(_messages(user))
    assert rendered[0] == SYSTEM
    assert rendered[2] == ASSISTANT
    assert rendered[1]["content"] == (
        "Инструкция.\n"
        "prepare\texecuted\t0\n"
        "train\tskipped\tnull\n"
        "gate\tfailed\t2"
    )
    assert not role_render.is_truncated(rendered[1]["content"])


def test_truncates_by_whole_lines_and_counts_hidden_steps() -> None:
    steps = [
        {"step": f"шаг-{index:02d}", "status": "executed", "exit_code": index}
        for index in range(40)
    ]
    user = "Журнал:\n" + _journal(steps)
    rendered = role_render.render_compact(_messages(user), max_chars=120)
    content = rendered[1]["content"]
    assert len(content) <= 120
    assert role_render.is_truncated(content)
    lines = content.splitlines()
    assert lines[0] == "Журнал:"
    match = re.fullmatch(r"… \(\+(\d+) шагов не показано\)", lines[-1])
    assert match is not None, lines[-1]
    hidden = int(match.group(1))
    rows = role_render.journal_rows(steps)
    kept = lines[1:-1]
    # Обрезка только по целым строкам: показанные строки — префикс таблицы.
    assert kept == rows[: len(kept)]
    assert 0 < len(kept) < len(rows)
    assert hidden == len(rows) - len(kept)


def test_without_journal_array_returns_unchanged_copy() -> None:
    user = (
        "Просто текст без журнала.\n"
        '[{"finding_id": "F-aaaaaaaaaaaa", "rule": "R-TODO"}]'
    )
    messages = _messages(user)
    rendered = role_render.render_compact(messages)
    assert rendered == messages
    assert rendered[1] is not messages[1]
    assert rendered[1]["content"] == user


def test_only_first_journal_array_is_rendered() -> None:
    first = [{"step": "a", "status": "executed", "exit_code": 0}]
    second = [{"step": "b", "status": "failed", "exit_code": 1}]
    user = "Первый:\n" + _journal(first) + "\nВторой:\n" + _journal(second)
    content = role_render.render_compact(_messages(user))[1]["content"]
    assert "a\texecuted\t0" in content
    assert content.endswith("Второй:\n" + _journal(second))
    assert "b\tfailed\t1" not in content


def test_cyrillic_steps_and_flat_cells() -> None:
    steps = [
        {"step": "проверка-«ёлка»", "status": "failed", "exit_code": 2},
        {"step": "tab\tinside\nline", "status": "executed", "exit_code": 0},
    ]
    content = role_render.render_compact(_messages(_journal(steps)))[1]["content"]
    lines = content.splitlines()
    assert lines[0] == "проверка-«ёлка»\tfailed\t2"
    # TAB/перевод строки внутри значения не ломают плоскую строку таблицы.
    assert lines[1] == "tab inside line\texecuted\t0"


def test_foreign_and_empty_arrays_are_not_rendered() -> None:
    findings = [
        {"finding_id": "F-aaaaaaaaaaaa", "rule": "R-TODO", "file": "docs/x.md"}
    ]
    for user in (
        "FINDINGS:\n" + json.dumps(findings, ensure_ascii=False),
        "Пустой журнал: []",
        "Шаги без ключа status: " + json.dumps([{"step": "a", "exit_code": 0}]),
    ):
        assert role_render.render_compact(_messages(user))[1]["content"] == user


def test_large_budget_keeps_all_rows() -> None:
    content = role_render.render_compact(
        _messages(_journal()), max_chars=10_000
    )[1]["content"]
    assert not role_render.is_truncated(content)
    assert content.splitlines() == role_render.journal_rows(STEPS)
