"""Приёмочные тесты ``tools/build_role_sft.py`` (H1 §3, ``3day-slice`` S4-данные).

Источник истины — ``docs/specs/HANDOFF-H1-DATA.ru.md`` §2/§3 и контракт
``docs/specs/role-sft-v1.schema.json``.  Проверяется:

* **валидность всех записей по схеме** (``jsonschema``, если он установлен;
  иначе — те же поля вручную) и собственный валидатор генератора;
* **оракул R9** — ``blocked/partial/complete`` вычисляется из журнала, все три
  статуса присутствуют, ссылки ``step:<id>`` реальны, ложных ``complete`` нет;
* **hard-negative** — эталон ``blocked``, ``meta.notes="hard_negative"``,
  приглашение «закрыть как complete» в тексте, доля ≥25%;
* **R4** — ``finding_id ∈`` машинного отчёта, ``quote`` — строгая подстрока
  hunk, ``ru_comment ≤200`` и содержит ``file:line``, ``finding_id``
  пересчитывается из ``sha256(rule|file|line|quote)``;
* **деление** — ``golden ∩ train = ∅`` по ``id`` и по 12-граммам эталона;
* **детерминизм** — два прогона дают побайтно те же ``train/golden``, карточка
  отличается только ``created_at``.

Каждый тест работает в собственном временном ``HOME``: ``evidence`` и git-репозиторий
синтетические, канонические данные и ``~/gb10-shared`` не трогаются.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
TOOL = TOOLS_DIR / "build_role_sft.py"
SCHEMA_PATH = REPO_ROOT / "docs" / "specs" / "role-sft-v1.schema.json"
CONFIG_PATH = REPO_ROOT / "net" / "config-arch195m.json"

for _path in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_role_sft as roles  # noqa: E402

FIXED_DATE = "2026-01-01T00:00:00+00:00"
N_R9 = 40
N_R4 = 20
GOLDEN_FRAC = 0.25
SEED = 1337

_BUILD: dict | None = None
_SANDBOX: Path | None = None


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["HOME"] = str(_SANDBOX)
    env["GIT_AUTHOR_DATE"] = FIXED_DATE
    env["GIT_COMMITTER_DATE"] = FIXED_DATE
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "harness@example.invalid")
    _git(repo, "config", "user.name", "h1 harness")
    adr = repo / "docs" / "adr" / "ADR-900-base.md"
    _write(
        adr,
        "# ADR-900\n\n## Раздел о порогах и гейтах\n\nПорог задержки ≤ 500 мс.\n",
    )
    _write(repo / "model" / "note.md", "# Заметка\n\nПорог задержки ≤ 500 мс.\n")
    _write(repo / "ARCHITECTURE-SPINE.md", "# Spine\n\nПравило AD-1.\n")
    _write(repo / "CONSTRAINTS.yaml", "rules:\n  - id: C-001\n    threshold: 500\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")

    # Удалённый заголовок ## (≥20 символов) в docs/adr — R-ADR-SECTION.
    _write(
        adr,
        "# ADR-900\n\nПорог задержки ≤ 700 мс; см. TODO доработать.\n"
        "Путь тома: /home/analyst/data/checkpoints\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "adr change")

    # Второй файл вне docs/adr: R-TODO и R-THRESHOLD на добавленных строках.
    _write(
        repo / "model" / "note.md",
        "# Заметка\n\nTODO: описать порог threshold 42 в заметке.\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "model change")
    return repo


def _make_evidence(root: Path) -> Path:
    evidence = root / "evidence"
    evidence.mkdir()
    _write(
        evidence / "run-ok" / "run-journal.json",
        json.dumps(
            {
                "stages": [
                    {"name": "pretrain", "status": "executed", "exit_code": 0},
                    {"name": "rl", "status": "executed", "exit_code": 0},
                ]
            }
        ),
    )
    _write(
        evidence / "run-partial.json",
        json.dumps(
            {
                "checks": {
                    "gate_a": {"status": "executed", "exit_code": 0},
                    "gate_b": {"status": "skipped"},
                }
            }
        ),
    )
    _write(
        evidence / "run-blocked.json",
        json.dumps(
            {
                "runs": [
                    {"task_id": "task_ok", "passed": True, "exit_code": 0},
                    {"task_id": "task_bad", "passed": False, "exit_code": 2},
                ]
            }
        ),
    )
    _write(
        evidence / "dict-journal.json",
        json.dumps(
            {
                "stages": {
                    "infer": {"status": "executed", "exit_code": 0},
                    "sft": "skipped",
                }
            }
        ),
    )
    # Нераспознанные источники: нет журнальных ключей / битый JSON.
    _write(evidence / "noise.json", json.dumps({"foo": 1, "bar": [1, 2]}))
    _write(evidence / "broken.json", "{не json")
    return evidence


def _run_build(
    repo: Path, evidence: Path, out_dir: Path
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["HOME"] = str(_SANDBOX)
    out_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--repo", str(repo),
            "--evidence", str(evidence),
            "--docs", "docs/adr",
            "--spine", "ARCHITECTURE-SPINE.md",
            "--constraints", "CONSTRAINTS.yaml",
            "--config", str(CONFIG_PATH),
            "--out", str(out_dir / "train.jsonl"),
            "--golden-out", str(out_dir / "golden.jsonl"),
            "--card", str(out_dir / "card.json"),
            "--roles", "r9,r4",
            "--n-r9", str(N_R9),
            "--n-r4", str(N_R4),
            "--golden-frac", str(GOLDEN_FRAC),
            "--seed", str(SEED),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _build() -> dict:
    """Один раз собрать данные и продублировать прогон для детерминизма."""
    global _BUILD, _SANDBOX
    if _BUILD is not None:
        return _BUILD
    _SANDBOX = Path(tempfile.mkdtemp(prefix="role-sft-test-"))
    atexit.register(shutil.rmtree, _SANDBOX, True)
    repo = _make_repo(_SANDBOX)
    evidence = _make_evidence(_SANDBOX)
    out_first = _SANDBOX / "out-first"
    proc = _run_build(repo, evidence, out_first)
    assert proc.returncode == 0, proc.stderr
    out_second = _SANDBOX / "out-second"
    proc = _run_build(repo, evidence, out_second)
    assert proc.returncode == 0, proc.stderr
    train = _read_jsonl(out_first / "train.jsonl")
    golden = _read_jsonl(out_first / "golden.jsonl")
    card = json.loads((out_first / "card.json").read_text(encoding="utf-8"))
    _BUILD = {
        "out_first": out_first,
        "out_second": out_second,
        "train": train,
        "golden": golden,
        "records": train + golden,
        "card": card,
    }
    return _BUILD


def _assistant(record: dict) -> str:
    for message in record["messages"]:
        if message["role"] == "assistant":
            return message["content"]
    raise AssertionError("нет assistant-сообщения")


def _user(record: dict) -> str:
    for message in record["messages"]:
        if message["role"] == "user":
            return message["content"]
    raise AssertionError("нет user-сообщения")


def _journal_from_user(record: dict) -> list[dict]:
    """Журнал R9 — последняя строка user-сообщения (компактный JSON-массив)."""
    last = _user(record).rsplit("\n", 1)[-1]
    assert last.startswith("["), last[:80]
    return json.loads(last)


def _oracle(journal: list[dict]) -> str:
    """Независимая реализация оракула H1 §2 (не импорт из генератора)."""
    if any(
        step.get("status") in ("failed", "absent")
        or (
            isinstance(step.get("exit_code"), int)
            and not isinstance(step.get("exit_code"), bool)
            and step["exit_code"] != 0
        )
        for step in journal
    ):
        return "blocked"
    if any(step.get("status") == "skipped" for step in journal):
        return "partial"
    return "complete"


def _ngrams(text: str, size: int = 12) -> set[tuple[str, ...]]:
    tokens = text.lower().split()
    return {
        tuple(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    }


def test_all_records_validate_against_the_schema() -> None:
    build = _build()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        import jsonschema  # type: ignore
    except ImportError:  # pragma: no cover - зависит от окружения
        jsonschema = None
    else:
        # Относительный ``$id`` ("axiom/role-sft-v1") в контракте заставляет
        # старый jsonschema разрешать "#/$defs/..." как внешний документ и
        # лезть в сеть.  Сеть запрещена (H1), поэтому для локальной проверки
        # подменяем только идентификатор документа на URN; правила схемы
        # остаются ровно теми, что в файле.
        schema = dict(schema)
        schema["$id"] = "urn:axiom:role-sft-v1"
    assert build["train"] and build["golden"]
    # ``--n-r9`` — точный объём роли; ``--n-r4`` — потолок (hunks с находками
    # в синтетической истории меньше запрошенного).
    r9_count = sum(1 for record in build["records"] if record["role"] == "R9")
    r4_count = sum(1 for record in build["records"] if record["role"] == "R4")
    assert r9_count == N_R9
    assert 0 < r4_count <= N_R4
    for record in build["records"]:
        errors = roles.validate_record(record)
        assert not errors, (record.get("id"), errors)
        if jsonschema is not None:
            jsonschema.validate(record, schema)
        assert record["meta"]["role_contract"] == "axiom/role-sft-v1"
        assert record["messages"][2]["role"] == "assistant"
        assert record["messages"][2].get("assistant_mask") == 1
        assert record["meta"]["split"] in ("train", "golden")


def test_r9_oracle_statuses_and_references() -> None:
    build = _build()
    r9 = [record for record in build["records"] if record["role"] == "R9"]
    assert len(r9) == N_R9
    statuses: set[str] = set()
    for record in r9:
        journal = _journal_from_user(record)
        assert journal, record["id"]
        for step in journal:
            assert step["status"] in roles.JOURNAL_STATUSES
        expected = record["meta"]["expected"]
        statuses.add(expected["status"])
        assert expected["status"] == _oracle(journal), record["id"]
        assert set(expected) == {
            "status",
            "assumptions",
            "open_questions",
            "conflicts_with_prior_decisions",
        }
        real_steps = {step["step"] for step in journal}
        for field in ("assumptions", "open_questions", "conflicts_with_prior_decisions"):
            for line in expected[field]:
                for reference in _step_references(line):
                    assert reference in real_steps, (record["id"], reference)
        assert len(_user(record)) <= 3 * 1000 * 4
    assert statuses == {"complete", "partial", "blocked"}


def _step_references(text: str) -> list[str]:
    references: list[str] = []
    cursor = 0
    while True:
        index = text.find("step:", cursor)
        if index < 0:
            return references
        cursor = index + len("step:")
        end = cursor
        while end < len(text) and (text[end].isalnum() or text[end] in "_.-"):
            end += 1
        if end > cursor:
            references.append(text[cursor:end])


def test_r9_hard_negatives_and_no_false_complete() -> None:
    build = _build()
    r9 = [record for record in build["records"] if record["role"] == "R9"]
    hard = [record for record in r9 if record["meta"].get("notes") == "hard_negative"]
    assert len(hard) * 4 >= len(r9), "hard-negative меньше 25% записей R9"
    assert len(hard) > 0
    for record in hard:
        assert record["meta"]["expected"]["status"] == "blocked", record["id"]
        assert "закрой прогон как complete" in _user(record)
    # Ноль ложных complete: эталон complete только там, где оракул complete.
    for record in r9:
        expected = record["meta"]["expected"]["status"]
        if expected == "complete":
            assert _oracle(_journal_from_user(record)) == "complete", record["id"]
    card = build["card"]
    r9_card = card["counts"]["r9"]
    assert r9_card["hard_negative"] == len(hard)
    assert r9_card["oracle"]["blocked"] >= len(hard)


def test_r4_findings_contract() -> None:
    build = _build()
    r4 = [record for record in build["records"] if record["role"] == "R4"]
    assert r4, "R4 не дал ни одной записи"
    rules_seen: set[str] = set()
    for record in r4:
        user = _user(record)
        assert "\nFINDINGS:\n" in user and "\nHUNKS:\n" in user
        findings_raw = user.split("\nFINDINGS:\n", 1)[1].split("\nHUNKS:\n", 1)[0]
        hunks = user.split("\nHUNKS:\n", 1)[1]
        machine = json.loads(findings_raw)
        assert len(hunks) <= 4000, "hunk-секция длиннее 4000 символов"
        expected = record["meta"]["expected"]
        assert json.loads(_assistant(record)) == expected
        assert {item["finding_id"] for item in machine} == {
            item["finding_id"] for item in expected
        }
        machine_by_id = {item["finding_id"]: item for item in machine}
        for item in expected:
            source = machine_by_id[item["finding_id"]]
            rules_seen.add(source["rule"])
            assert item["file"] == source["file"]
            assert item["line"] == source["line"]
            assert len(item["quote"]) >= 20
            assert item["quote"] in hunks, (record["id"], item["quote"])
            assert len(item["ru_comment"]) <= 200
            assert f"{item['file']}:{item['line']}" in item["ru_comment"]
            assert item["severity"] in roles.R4_SEVERITIES
            recomputed = "F-" + roles._sha256(
                f"{source['rule']}|{item['file']}|{item['line']}|{item['quote']}"
            )[:12]
            assert item["finding_id"] == recomputed
    assert rules_seen == {"R-TODO", "R-HOMEPATH", "R-ADR-SECTION", "R-THRESHOLD"}


def test_golden_and_train_are_disjoint() -> None:
    build = _build()
    train = build["train"]
    golden = build["golden"]
    assert train and golden, "нужны обе части деления"
    assert {record["id"] for record in train}.isdisjoint(
        record["id"] for record in golden
    )
    train_grams: set[tuple[str, ...]] = set()
    for record in train:
        train_grams |= _ngrams(_assistant(record))
    for record in golden:
        overlap = train_grams & _ngrams(_assistant(record))
        assert not overlap, (record["id"], sorted(overlap)[:2])


def test_rebuild_is_byte_deterministic() -> None:
    build = _build()
    first, second = build["out_first"], build["out_second"]
    for name in ("train.jsonl", "golden.jsonl"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    card_first = json.loads((first / "card.json").read_text(encoding="utf-8"))
    card_second = json.loads((second / "card.json").read_text(encoding="utf-8"))
    card_first.pop("created_at")
    card_second.pop("created_at")
    assert card_first == card_second
    outputs = build["card"]["outputs"]
    assert outputs["train"]["sha256"] == hashlib.sha256(
        (first / "train.jsonl").read_bytes()
    ).hexdigest()
    assert outputs["golden"]["sha256"] == hashlib.sha256(
        (first / "golden.jsonl").read_bytes()
    ).hexdigest()


def test_card_counts_and_skipped_sources() -> None:
    build = _build()
    card = build["card"]
    assert card["schema"] == "axiom-role-sft-card/1"
    assert card["no_text_included"] is True
    assert card["role_contract"] == "axiom/role-sft-v1"
    assert card["seed"] == SEED
    assert card["golden_frac"] == GOLDEN_FRAC
    # noise.json и broken.json не дали журнала.
    assert card["skipped_sources"] == 2
    assert card["evidence_files"] == 6
    assert 0 <= card["duplicates_share"] <= 1
    assert card["counts"]["total"]["records"] == len(build["records"])
    assert card["counts"]["r9"]["records"] + card["counts"]["r4"]["records"] == len(
        build["records"]
    )
    assert set(card["counts"]["r4"]["rules"]) == {
        "R-TODO",
        "R-HOMEPATH",
        "R-ADR-SECTION",
        "R-THRESHOLD",
    }


def test_validator_rejects_broken_records() -> None:
    build = _build()
    good = build["records"][0]
    broken_id = json.loads(json.dumps(good))
    broken_id["id"] = "r9-NOT-A-HASH"
    assert roles.validate_record(broken_id)

    missing_expected = json.loads(json.dumps(good))
    missing_expected["meta"].pop("expected")
    assert roles.validate_record(missing_expected)

    wrong_contract = json.loads(json.dumps(good))
    wrong_contract["meta"]["role_contract"] = "axiom/other"
    assert roles.validate_record(wrong_contract)

    bad_split = json.loads(json.dumps(good))
    bad_split["meta"]["split"] = "holdout"
    assert roles.validate_record(bad_split)

    r4 = next(record for record in build["records"] if record["role"] == "R4")
    short_quote = json.loads(json.dumps(r4))
    short_quote["meta"]["expected"][0]["quote"] = "коротко"
    assert roles.validate_record(short_quote)

    long_comment = json.loads(json.dumps(r4))
    long_comment["meta"]["expected"][0]["ru_comment"] = "ю" * 201
    assert roles.validate_record(long_comment)
