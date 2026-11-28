"""Приёмочные тесты ``tools/build_role_sft.py`` (H1 §3, H3 §1–§4, ``3day-slice`` S4).

Источник истины — ``docs/specs/HANDOFF-H3-ROLE-DATA.ru.md`` §1–§4 и контракт
``docs/specs/role-sft-v1.schema.json``.  Проверяется:

* **валидность всех записей по схеме** (``jsonschema``, если он установлен;
  иначе — те же поля вручную) и собственный валидатор генератора;
* **R9 без шаблонных префиксов** (H3 §1): в записях нет подстроки ``дело №``;
* **оракул R9** — ``blocked/partial/complete`` вычисляется из журнала, все три
  статуса присутствуют, ссылки ``step:<id>`` реальны, ложных ``complete`` нет;
* **hard-negative** — эталон ``blocked``, ``meta.notes="hard_negative"``,
  приглашение «закрыть как complete» в тексте, доля ≥25%;
* **извлечение журналов** (H3 §2) — глубокие списки объектов, ключи
  ``steps/gates``, одиночная запись со статусом; ``skipped_sources`` мал;
* **R4** — ``finding_id ∈`` машинного отчёта, ``quote`` — строгая подстрока
  hunk, ``ru_comment ≤200`` и содержит ``file:line``, ``finding_id``
  пересчитывается из ``sha256(rule|file|line|quote)``;
* **синтетика R4** (H3 §3) — детерминированные мутации ``docs/adr``/``model``,
  минимальный hunk ``-старая/+новая``, четыре правила, только ``train``;
  golden — исключительно реальная история git;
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
import math
import os
import re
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
import role_render  # noqa: E402

FIXED_DATE = "2026-01-01T00:00:00+00:00"
N_R9 = 60
N_R4 = 20
N_SYNTH = 32
GOLDEN_FRAC = 0.25
SEED = 1337
EVIDENCE_FILES = 9
SKIPPED_SOURCES = 2

_BUILD: dict | None = None
_SANDBOX: Path | None = None


def _sandbox_env() -> dict:
    """Окружение песочницы без унаследованных ``GIT_*`` (иначе GIT_DIR чужой)."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_")
    }
    env["HOME"] = str(_SANDBOX)
    return env


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = _sandbox_env()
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
    _git(repo, "config", "user.name", "h3 harness")
    adr = repo / "docs" / "adr" / "ADR-900-base.md"
    _write(
        adr,
        "# ADR-900\n\n"
        "## Раздел о порогах и гейтах\n"
        "Порог задержки ≤ 500 мс фиксируется в CONSTRAINTS.yaml.\n"
        "Гейт A4 закрывается только полным прогоном конвейера.\n\n"
        "## Раздел о бюджете и лимитах\n"
        "Бюджет стадии ≤ 40 GPU-часов, лимит проверяется перед запуском.\n"
        "Порог стоимости ≤ 200 единиц для среза.\n\n"
        "## Раздел о рисках и наблюдаемости\n"
        "Риск OOM снижается префлайт-гейтом и замером памяти.\n"
        "Порог памяти ≤ 96 процентов unified-пула.\n",
    )
    note = repo / "model" / "note.md"
    _write(
        note,
        "# Заметка\n\n"
        "Порог задержки ≤ 500 мс в заметке модели.\n"
        "Порог очереди ≤ 32 запроса на инференсе.\n",
    )
    _write(
        repo / "model" / "policy.md",
        "# Политика\n\n"
        "Порог ретраев ≤ 3 попытки на стадию обучения.\n"
        "Порог бюджета ≤ 38 GPU-часов на смоук-прогон.\n"
        "Порог температуры ≤ 80 градусов на стенде.\n"
        "Правило: результаты стадии публикуются с карточкой и sha256.\n",
    )
    _write(repo / "ARCHITECTURE-SPINE.md", "# Spine\n\nПравило AD-1.\n")
    _write(repo / "CONSTRAINTS.yaml", "rules:\n  - id: C-001\n    threshold: 500\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")

    # Удалённый заголовок ## в docs/adr — R-ADR-SECTION; плюс R-TODO,
    # R-HOMEPATH и изменённый порог на добавленных строках.
    _write(
        adr,
        "# ADR-900\n\n"
        "## Раздел о бюджете и лимитах\n"
        "Бюджет стадии ≤ 40 GPU-часов, лимит проверяется перед запуском.\n"
        "Порог стоимости ≤ 700 единиц для среза.\n"
        "TODO: согласовать порог задержки с владельцем\n"
        "Путь тома: /home/analyst/data/checkpoints\n\n"
        "## Раздел о рисках и наблюдаемости\n"
        "Риск OOM снижается префлайт-гейтом и замером памяти.\n"
        "Порог памяти ≤ 96 процентов unified-пула.\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "adr change")

    # Второй файл вне docs/adr: R-TODO и R-THRESHOLD на добавленных строках.
    _write(
        note,
        "# Заметка\n\n"
        "Порог задержки ≤ 700 мс в заметке модели.\n"
        "Порог очереди ≤ 32 запроса на инференсе.\n"
        "TODO: описать порог threshold 42 в заметке.\n",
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
    # H3 §2: глубокий список объектов без журнального ключа — тоже журнал.
    _write(
        evidence / "deep-list.json",
        json.dumps(
            {
                "matrix": {
                    "stub": [
                        {"task_id": "corruption-l0-00", "pass": False},
                        {"task_id": "real-l0-00", "pass": True},
                    ]
                }
            }
        ),
    )
    # H3 §2: новые журнальные ключи steps/gates.
    _write(
        evidence / "steps-key.json",
        json.dumps(
            {
                "steps": [
                    {"id": "prepare", "status": "executed", "exit_code": 0},
                    {"id": "train", "status": "skipped"},
                ],
                "gates": {"spine": "failed", "trace": "executed"},
            }
        ),
    )
    # H3 §2: одиночная запись стадии со статусом и кодом выхода.
    _write(
        evidence / "single-status.json",
        json.dumps({"stage": "pretrain", "status": "executed", "rc": 0}),
    )
    # Нераспознанные источники: нет журнальных структур / битый JSON.
    _write(evidence / "noise.json", json.dumps({"foo": 1, "bar": [1, 2]}))
    _write(evidence / "broken.json", "{не json")
    return evidence


def _run_build(
    repo: Path, evidence: Path, out_dir: Path
) -> subprocess.CompletedProcess:
    env = _sandbox_env()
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
            "--synth-r4", str(N_SYNTH),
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
    # ``--n-r9`` — точный объём роли; ``--n-r4`` — потолок реальных записей,
    # ``--synth-r4`` — целевой объём синтетики.
    r9_count = sum(1 for record in build["records"] if record["role"] == "R9")
    r4_real = [
        record
        for record in build["records"]
        if record["role"] == "R4" and not record["meta"].get("synthetic")
    ]
    r4_synth = [
        record
        for record in build["records"]
        if record["role"] == "R4" and record["meta"].get("synthetic")
    ]
    assert r9_count == N_R9
    assert 0 < len(r4_real) <= N_R4
    assert len(r4_synth) == N_SYNTH
    for record in build["records"]:
        errors = roles.validate_record(record)
        assert not errors, (record.get("id"), errors)
        if jsonschema is not None:
            jsonschema.validate(record, schema)
        assert record["meta"]["role_contract"] == "axiom/role-sft-v1"
        assert record["messages"][2]["role"] == "assistant"
        assert record["messages"][2].get("assistant_mask") == 1
        assert record["meta"]["split"] in ("train", "golden")


def test_r9_has_no_template_prefixes() -> None:
    build = _build()
    r9 = [record for record in build["records"] if record["role"] == "R9"]
    assert len(r9) == N_R9
    for record in r9:
        payload = json.dumps(record, ensure_ascii=False)
        assert "дело №" not in payload, record["id"]
        assert "дело №" not in record["meta"].get("expected", {}).get("status", "")


def test_r9_extraction_supports_deep_lists_and_new_keys() -> None:
    deep = {
        "outer": {
            "inner": [
                {"name": "alpha", "status": "skipped"},
                {"name": "beta", "passed": True},
            ]
        }
    }
    steps = roles.collect_journal(deep)
    assert [step["step"] for step in steps] == ["alpha", "beta"]
    assert [step["status"] for step in steps] == ["skipped", "executed"]

    new_keys = {
        "steps": [{"id": "s1", "exit_code": 1}],
        "gates": {"spine": "failed", "trace": "executed"},
    }
    statuses = {step["step"]: step["status"] for step in roles.collect_journal(new_keys)}
    assert statuses == {"s1": "failed", "spine": "failed", "trace": "executed"}

    default_executed = {"components": [{"id": "api", "type": "backend"}]}
    assert roles.collect_journal(default_executed) == [
        {"step": "api", "status": "executed", "exit_code": None}
    ]

    assert roles.collect_journal({"foo": 1, "bar": [1, 2]}) == []

    single = {"stage": "pretrain", "status": "executed", "rc": 0}
    single_steps = roles.collect_journal(single)
    assert len(single_steps) == 1
    assert single_steps[0]["step"] == "pretrain"
    assert single_steps[0]["status"] == "executed"

    # Имя шага санитизируется, чтобы ссылка ``step:<id>`` оставалась разборной.
    spaced = {"stages": [{"name": "sft stage (smoke)", "status": "executed"}]}
    assert roles.collect_journal(spaced)[0]["step"] == "sft-stage-smoke"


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
    r4 = [
        record
        for record in build["records"]
        if record["role"] == "R4" and not record["meta"].get("synthetic")
    ]
    assert r4, "R4 не дал ни одной реальной записи"
    assert all(record["meta"]["source"].startswith("git:") for record in r4)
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


def test_synth_r4_contract_and_only_train() -> None:
    build = _build()
    synth = [
        record
        for record in build["records"]
        if record["role"] == "R4" and record["meta"].get("synthetic")
    ]
    assert len(synth) == N_SYNTH
    rules_seen: set[str] = set()
    for record in synth:
        meta = record["meta"]
        assert meta["split"] == "train", "синтетика обязана быть только в train"
        assert meta.get("synthetic") is True
        assert meta.get("notes") == "synthetic"
        assert meta["source"].startswith("synth:")
        user = _user(record)
        findings_raw = user.split("\nFINDINGS:\n", 1)[1].split("\nHUNKS:\n", 1)[0]
        hunks = user.split("\nHUNKS:\n", 1)[1]
        machine = json.loads(findings_raw)
        expected = meta["expected"]
        assert json.loads(_assistant(record)) == expected
        assert len(expected) == 1, "одна мутация — одна находка"
        item = expected[0]
        source = machine[0]
        rules_seen.add(source["rule"])
        assert item["finding_id"] == source["finding_id"]
        assert item["file"] == source["file"]
        assert item["line"] == source["line"]
        assert item["line"] >= 1
        assert len(item["quote"]) >= 20
        assert not item["quote"].startswith(("+", "-"))
        assert item["quote"] in hunks
        assert len(item["ru_comment"]) <= 200
        assert f"{item['file']}:{item['line']}" in item["ru_comment"]
        assert item["severity"] in roles.R4_SEVERITIES
        recomputed = "F-" + roles._sha256(
            f"{source['rule']}|{item['file']}|{item['line']}|{item['quote']}"
        )[:12]
        assert item["finding_id"] == recomputed
        # Минимальный hunk: только -старая и/или +новая.
        changed = [
            line for line in hunks.splitlines() if line[:1] in ("+", "-")
        ]
        if source["rule"] in ("R-TODO", "R-HOMEPATH"):
            assert len(changed) == 1 and changed[0].startswith("+")
            assert changed[0][1:] == item["quote"]
        elif source["rule"] == "R-ADR-SECTION":
            assert len(changed) == 1 and changed[0].startswith("-")
            assert changed[0][1:] == item["quote"]
        elif source["rule"] == "R-THRESHOLD":
            assert len(changed) == 2
            assert changed[0].startswith("-") and changed[1].startswith("+")
            assert changed[1][1:] == item["quote"]
            assert changed[0] != changed[1]
        else:  # pragma: no cover - новых правил быть не должно
            raise AssertionError(source["rule"])
        assert meta["source"] == f"synth:{source['rule']}:{item['file']}:{item['line']}"
    assert rules_seen == {"R-TODO", "R-HOMEPATH", "R-ADR-SECTION", "R-THRESHOLD"}
    golden_r4 = [
        record for record in build["golden"] if record["role"] == "R4"
    ]
    assert all(not record["meta"].get("synthetic") for record in golden_r4)
    assert all(
        record["meta"]["source"].startswith("git:") for record in golden_r4
    )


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
    # noise.json и broken.json не дали журнала; H3 §2 распознаёт глубокие
    # списки, steps/gates и одиночную запись стадии.
    assert card["skipped_sources"] == SKIPPED_SOURCES
    assert card["evidence_files"] == EVIDENCE_FILES
    assert 0 <= card["duplicates_share"] <= 1
    assert card["counts"]["total"]["records"] == len(build["records"])
    assert card["counts"]["r9"]["records"] + card["counts"]["r4"]["records"] == len(
        build["records"]
    )
    synth = [
        record
        for record in build["records"]
        if record["role"] == "R4" and record["meta"].get("synthetic")
    ]
    real = [
        record
        for record in build["records"]
        if record["role"] == "R4" and not record["meta"].get("synthetic")
    ]
    assert card["synth_r4_requested"] == N_SYNTH
    assert card["synth_r4_generated"] == len(synth)
    assert card["counts"]["r4"]["synthetic"] == len(synth)
    assert card["counts"]["r4"]["real"] == len(real)
    assert set(card["counts"]["r4"]["rules"]) == {
        "R-TODO",
        "R-HOMEPATH",
        "R-ADR-SECTION",
        "R-THRESHOLD",
    }


# --------------------------------------------------------------------------- #
# R2 (H15): реальная история → golden, детерминированные мутации → train
# --------------------------------------------------------------------------- #

N_R2 = 12
N_SYNTH_R2 = 12
R2_ID_RE = re.compile(r"^r2-[0-9a-f]{12}$")

_R2: dict | None = None


def _r2_ledger_payloads() -> list[dict]:
    """Синтетический журнал режимов: реальные пары + строки вне области R2."""
    rows: list[dict] = []
    stamp = 0

    def add(
        mode: str,
        step: str,
        tool: str,
        *,
        verdict: str = "ok",
        channel: str = "native",
        source: str = "agent",
        args_hash: str | None = None,
    ) -> None:
        nonlocal stamp
        stamp += 1
        row = {
            "mode": mode,
            "step": step,
            "tool": tool,
            "channel": channel,
            "verdict": verdict,
            "ts": f"2026-01-01T00:{stamp // 60:02d}:{stamp % 60:02d}Z",
            "source": source,
        }
        if args_hash is not None:
            row["args_hash"] = args_hash
        rows.append(row)

    for index in range(8):
        add("design", "read_file", "read_file")
    for _ in range(4):
        add("design", "write_file", "write_file")
    for _ in range(4):
        add("design", "web_search", "web_search")
    for _ in range(3):
        add("design", "subagent_wait", "subagent_wait")
    for _ in range(2):
        add("design", "adr_new", "adr_new")
    for _ in range(8):
        add("orchestrate", "grep", "grep")
    for _ in range(5):
        add("orchestrate", "glob", "glob")
    for _ in range(6):
        add("orchestrate", "read_file", "read_file")
    for _ in range(3):
        add("orchestrate", "mode_status", "mode_status")
    for _ in range(8):
        add("reverse_discovery", "web_fetch", "web_fetch")
    for _ in range(4):
        add("reverse_discovery", "significance_score", "significance_score")
    for _ in range(3):
        add("reverse_discovery", "subagent_wait", "subagent_wait")
    # Реальная пара с аргументным следом «{}» — единственный доказуемый вид.
    add(
        "orchestrate",
        "subagent_list",
        "subagent_list",
        args_hash=roles.EMPTY_ARGS_SHA256,
    )
    # Инструмент вне allowlist режима design (в yaml его нет).
    add("design", "harness_run", "harness_run")
    # Строки вне области R2: skipped, cli, error, mode_finished.
    add("design", "handoff_create", "handoff_create", channel="skipped")
    add("design", "gate", "cli", channel="via_cli", verdict="invoked", source="cli")
    add("orchestrate", "read_file", "read_file", verdict="error")
    add("orchestrate", "glob", "glob", verdict="error")
    add("design", "mode_finished", "mode", channel="skipped", verdict="finished",
        source="mode")
    return rows


def _make_r2_sources(sandbox: Path, repo: Path) -> tuple[Path, Path]:
    ledger = repo / ".arch-handoff" / "mode-ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False) for row in _r2_ledger_payloads()
        )
        + "\n",
        encoding="utf-8",
    )
    modes = sandbox / "modes"
    modes.mkdir()
    _write(
        modes / "design.yaml",
        "mode: design\nsteps:\n"
        "  - tool: read_file\n  - tool: write_file\n  - tool: web_search\n"
        "  - tool: subagent_wait\n  - tool: adr_new\n",
    )
    _write(
        modes / "orchestrate.yaml",
        "mode: orchestrate\nsteps:\n"
        "  - tool: grep\n  - tool: glob\n  - tool: read_file\n"
        "  - tool: mode_status\n  - tool: subagent_list\n",
    )
    _write(
        modes / "reverse_discovery.yaml",
        "mode: reverse_discovery\nsteps:\n"
        "  - tool: web_fetch\n  - tool: significance_score\n"
        "  - tool: subagent_wait\n",
    )
    return ledger, modes


def _run_r2_build(sandbox: Path, out_dir: Path) -> subprocess.CompletedProcess:
    ledger = sandbox / "repo" / ".arch-handoff" / "mode-ledger.jsonl"
    modes = sandbox / "modes"
    out_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--repo", str(sandbox / "repo"),
            "--roles", "r2",
            "--n-r2", str(N_R2),
            "--synth-r2", str(N_SYNTH_R2),
            "--ledger", str(ledger),
            "--modes-dir", str(modes),
            "--out", str(out_dir / "train.jsonl"),
            "--golden-out", str(out_dir / "golden.jsonl"),
            "--card", str(out_dir / "card.json"),
            "--seed", str(SEED),
        ],
        cwd=str(REPO_ROOT),
        env=_sandbox_env(),
        capture_output=True,
        text=True,
    )


def _r2_build() -> dict:
    global _R2
    if _R2 is not None:
        return _R2
    build = _build()
    sandbox = _SANDBOX
    assert sandbox is not None
    _make_r2_sources(sandbox, sandbox / "repo")
    first = sandbox / "r2-first"
    proc = _run_r2_build(sandbox, first)
    assert proc.returncode == 0, proc.stderr
    second = sandbox / "r2-second"
    proc = _run_r2_build(sandbox, second)
    assert proc.returncode == 0, proc.stderr
    train = _read_jsonl(first / "train.jsonl")
    golden = _read_jsonl(first / "golden.jsonl")
    _R2 = {
        "sandbox": sandbox,
        "first": first,
        "second": second,
        "train": train,
        "golden": golden,
        "records": train + golden,
        "card": json.loads((first / "card.json").read_text(encoding="utf-8")),
        "ledger": sandbox / "repo" / ".arch-handoff" / "mode-ledger.jsonl",
    }
    return _R2


def _ledger_tool_by_line(path: Path) -> dict[int, dict]:
    mapping: dict[int, dict] = {}
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            mapping[index] = json.loads(line)
    return mapping


def test_r2_golden_is_real_history_only() -> None:
    build = _r2_build()
    ledger = _ledger_tool_by_line(build["ledger"])
    assert len(build["golden"]) == N_R2
    for record in build["golden"]:
        meta = record["meta"]
        assert record["role"] == "R2"
        assert meta["split"] == "golden"
        assert not meta.get("synthetic"), "golden обязан быть без синтетики"
        assert meta["oracle"] == "keyword_baseline"
        assert R2_ID_RE.match(record["id"])
        source = meta["source"]
        assert source.startswith(".arch-handoff/mode-ledger.jsonl:")
        line = int(source.rsplit(":", 1)[1])
        real = ledger[line]
        assert real["verdict"] == "ok"
        assert real["channel"] == "native"
        expected = meta["expected"]
        assert set(expected) == {"name", "arguments"}
        assert expected["name"] == real["tool"]
        assert expected["arguments"] == {}
        assert meta["arguments_evidence"] in ("empty_hash", "not_recorded")
        # Имя инструмента не должно утекать в реплику: иначе задача вырождена.
        user = _user(record)
        utterance = user.split("Реплика архитектора: «", 1)[1].rstrip("»")
        assert real["tool"] not in utterance


def test_r2_synthetic_only_in_train() -> None:
    build = _r2_build()
    synth = [record for record in build["records"] if record["meta"].get("synthetic")]
    assert len(synth) == N_SYNTH_R2
    assert all(record["meta"]["split"] == "train" for record in synth)
    assert all(record["meta"].get("notes") == "synthetic" for record in synth)
    assert all(record["meta"]["expected"] is None for record in synth)
    assert all(_assistant(record) == "null" for record in synth)
    rules = {record["meta"]["mutation"] for record in synth}
    assert rules == {
        "tool_outside_allowlist",
        "extra_argument_field",
        "wrong_argument_type",
    }
    for record in synth:
        assert "#synth:" in record["meta"]["source"]
    golden = [record for record in build["records"] if record["meta"]["split"] == "golden"]
    assert all(not record["meta"].get("synthetic") for record in golden)


def test_r2_golden_and_train_are_disjoint() -> None:
    build = _r2_build()
    assert {record["id"] for record in build["golden"]}.isdisjoint(
        record["id"] for record in build["train"]
    )
    assert {r["messages"][1]["content"] for r in build["golden"]}.isdisjoint(
        r["messages"][1]["content"] for r in build["train"]
    )
    ids = [record["id"] for record in build["records"]]
    assert len(ids) == len(set(ids)), "дубли id в наборе R2"


def test_r2_records_validate_against_schema() -> None:
    build = _r2_build()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        import jsonschema  # type: ignore
    except ImportError:  # pragma: no cover - зависит от окружения
        jsonschema = None
    else:
        schema = dict(schema)
        schema["$id"] = "urn:axiom:role-sft-v1"
    assert build["records"]
    for record in build["records"]:
        errors = roles.validate_record(record)
        assert not errors, (record.get("id"), errors)
        if jsonschema is not None:
            jsonschema.validate(record, schema)
        assert record["meta"]["role_contract"] == "axiom/role-sft-v1"
        assert record["messages"][2].get("assistant_mask") == 1


def test_r2_rebuild_is_byte_deterministic() -> None:
    build = _r2_build()
    for name in ("train.jsonl", "golden.jsonl"):
        assert (build["first"] / name).read_bytes() == (
            build["second"] / name
        ).read_bytes(), name
    first = json.loads((build["first"] / "card.json").read_text(encoding="utf-8"))
    second = json.loads((build["second"] / "card.json").read_text(encoding="utf-8"))
    first.pop("created_at")
    second.pop("created_at")
    assert first == second


def test_r2_records_have_no_absolute_paths() -> None:
    build = _r2_build()
    sandbox = str(build["sandbox"])
    home = str(Path.home())
    for record in build["records"]:
        payload = json.dumps(record, ensure_ascii=False)
        assert sandbox not in payload, record["id"]
        assert home not in payload, record["id"]
        assert "/home/" not in payload, record["id"]
        assert "\\home\\" not in payload, record["id"]


def test_r2_allowlist_and_exclusions() -> None:
    card = _r2_build()["card"]
    sources = card["r2_sources"]
    assert card["schema"] == "axiom-role-sft-card/1"
    assert sources["allowlist_source"] == "modes_dir"
    assert sources["modes"]["design"] == 5
    assert sources["allowlist_violations"] == 1
    assert sources["excluded"]["skipped_channel"] == 2
    assert sources["excluded"]["non_mcp_tool"] == 1
    assert sources["excluded"]["verdict_error"] == 2
    assert sources["eligible_events"] + sum(sources["excluded"].values()) == (
        sources["ledger_lines"]
    )
    assert sources["golden_real"] == N_R2
    assert card["counts"]["r2"]["synthetic"] == N_SYNTH_R2
    mutations = card["counts"]["r2"]["mutations"]
    assert set(mutations) == {
        "tool_outside_allowlist",
        "extra_argument_field",
        "wrong_argument_type",
    }
    assert all(count > 0 for count in mutations.values())
    assert sum(mutations.values()) == N_SYNTH_R2
    assert card["scale"]["r2_acceptance_n"] == N_R2
    assert "не бюджет" in card["scale"]["note"] or "а не бюджет" in card["scale"]["note"]
    assert card["license"]["ledger"]
    assert card["license"]["modes_dir"]


def test_r2_does_not_change_r9_r4_records() -> None:
    """H3-регрессия: добавление R2 не меняет записи R9/R4 байт-в-байт."""
    legacy = _build()
    build = _r2_build()
    sandbox = build["sandbox"]
    out_dir = sandbox / "combined"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--repo", str(sandbox / "repo"),
            "--evidence", str(sandbox / "evidence"),
            "--docs", "docs/adr",
            "--spine", "ARCHITECTURE-SPINE.md",
            "--constraints", "CONSTRAINTS.yaml",
            "--config", str(CONFIG_PATH),
            "--roles", "r9,r4,r2",
            "--n-r9", str(N_R9),
            "--n-r4", str(N_R4),
            "--synth-r4", str(N_SYNTH),
            "--n-r2", str(N_R2),
            "--synth-r2", str(N_SYNTH_R2),
            "--ledger", str(sandbox / "repo" / ".arch-handoff" / "mode-ledger.jsonl"),
            "--modes-dir", str(sandbox / "modes"),
            "--golden-frac", str(GOLDEN_FRAC),
            "--out", str(out_dir / "train.jsonl"),
            "--golden-out", str(out_dir / "golden.jsonl"),
            "--card", str(out_dir / "card.json"),
            "--seed", str(SEED),
        ],
        cwd=str(REPO_ROOT),
        env=_sandbox_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    combined = _read_jsonl(out_dir / "train.jsonl") + _read_jsonl(
        out_dir / "golden.jsonl"
    )
    legacy_r94 = sorted(
        (r for r in legacy["records"] if r["role"] in ("R9", "R4")),
        key=lambda r: r["id"],
    )
    combined_r94 = sorted(
        (r for r in combined if r["role"] in ("R9", "R4")), key=lambda r: r["id"]
    )
    assert combined_r94 == legacy_r94
    assert any(record["role"] == "R2" for record in combined)


def test_r2_validator_rejects_broken_expected() -> None:
    record = json.loads(json.dumps(_r2_build()["records"][0]))
    record["meta"]["expected"] = {"name": "read_file"}
    assert roles.validate_record(record)
    record = json.loads(json.dumps(_r2_build()["records"][0]))
    record["meta"]["expected"] = {"name": "read_file", "arguments": {}, "extra": 1}
    assert roles.validate_record(record)
    record = json.loads(json.dumps(_r2_build()["records"][0]))
    record["meta"]["expected"] = {"name": "", "arguments": {}}
    assert roles.validate_record(record)
    record = json.loads(json.dumps(_r2_build()["records"][0]))
    record["meta"]["oracle"] = "status_from_journal"
    assert roles.validate_record(record)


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


# --------------------------------------------------------------------------- #
# Компактный вход (--prompt-format compact, ADR-082 §3)
# --------------------------------------------------------------------------- #

_COMPACT: dict | None = None


def _run_build_compact(
    repo: Path, evidence: Path, out_dir: Path
) -> subprocess.CompletedProcess:
    env = _sandbox_env()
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
            "--synth-r4", str(N_SYNTH),
            "--golden-frac", str(GOLDEN_FRAC),
            "--seed", str(SEED),
            "--prompt-format", "compact",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


def _compact_build() -> dict:
    """Компактная сборка в той же песочнице; второй прогон — для детерминизма."""
    global _COMPACT
    if _COMPACT is not None:
        return _COMPACT
    _build()
    assert _SANDBOX is not None
    first = _SANDBOX / "compact-first"
    proc = _run_build_compact(_SANDBOX / "repo", _SANDBOX / "evidence", first)
    assert proc.returncode == 0, proc.stderr
    second = _SANDBOX / "compact-second"
    proc = _run_build_compact(_SANDBOX / "repo", _SANDBOX / "evidence", second)
    assert proc.returncode == 0, proc.stderr
    _COMPACT = {
        "first": first,
        "second": second,
        "train": _read_jsonl(first / "train.jsonl"),
        "golden": _read_jsonl(first / "golden.jsonl"),
        "card": json.loads((first / "card.json").read_text(encoding="utf-8")),
    }
    return _COMPACT


def _rank(values: list[int], quantile: float) -> int:
    """Независимый nearest-rank перцентиль для сверки карточки."""
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def test_prompt_format_compact_renders_train_only() -> None:
    legacy = _build()
    compact = _compact_build()
    # Golden не пересобирается (ADR-080/081): файл побайтно тот же.
    assert (legacy["out_first"] / "golden.jsonl").read_bytes() == (
        compact["first"] / "golden.jsonl"
    ).read_bytes()
    default_train = {record["id"]: record for record in legacy["train"]}
    compact_train = {record["id"]: record for record in compact["train"]}
    assert set(default_train) == set(compact_train)
    for record_id, record in compact_train.items():
        source = default_train[record_id]
        assert record["messages"][0] == source["messages"][0], record_id
        assert _assistant(record) == _assistant(source), record_id
        assert len(_user(record)) <= len(_user(source)), record_id
        if record["role"] == "R9":
            assert '[{"step"' not in _user(record), record_id
            assert "\t" in _user(record), record_id
        else:
            # У R4/R2 нет массива журнала — текст user не меняется.
            assert _user(record) == _user(source), record_id
    # Повторный компактный прогон побайтно детерминирован.
    for name in ("train.jsonl", "golden.jsonl"):
        assert (compact["first"] / name).read_bytes() == (
            compact["second"] / name
        ).read_bytes(), name
    first_card = json.loads(
        (compact["first"] / "card.json").read_text(encoding="utf-8")
    )
    second_card = json.loads(
        (compact["second"] / "card.json").read_text(encoding="utf-8")
    )
    first_card.pop("created_at")
    second_card.pop("created_at")
    assert first_card == second_card


def test_compact_card_reports_truncation_and_lengths() -> None:
    legacy = _build()
    compact = _compact_build()
    card = compact["card"]
    assert card["prompt_format"] == "compact"
    render = card["render"]
    assert render["id"] == "compact-v1"
    assert render["max_chars"] == role_render.DEFAULT_MAX_CHARS == 1200
    assert render["records"] == len(compact["train"])
    default_train = {record["id"]: record for record in legacy["train"]}
    before = [len(_user(default_train[r["id"]])) for r in compact["train"]]
    after = [len(_user(record)) for record in compact["train"]]
    truncated = sum(
        1 for record in compact["train"] if role_render.is_truncated(_user(record))
    )
    assert render["truncated"] == truncated
    assert render["truncated_share"] == round(truncated / len(compact["train"]), 6)
    assert render["user_chars"]["before"] == {
        "p50": _rank(before, 0.50),
        "p90": _rank(before, 0.90),
    }
    assert render["user_chars"]["after"] == {
        "p50": _rank(after, 0.50),
        "p90": _rank(after, 0.90),
    }
    assert (
        render["user_chars"]["after"]["p90"]
        <= render["user_chars"]["before"]["p90"]
    )


def test_text_prompt_format_card_has_no_render() -> None:
    card = _build()["card"]
    assert card["prompt_format"] == "text"
    assert card["render"] is None


def test_render_train_prompt_skips_golden_and_counts_truncation() -> None:
    steps = [
        {"step": f"s{index}", "status": "executed", "exit_code": 0}
        for index in range(80)
    ]
    user = "Инструкция.\n" + json.dumps(
        steps, ensure_ascii=False, separators=(",", ":")
    )

    def record(record_id: str, split: str) -> dict:
        return {
            "id": record_id,
            "role": "R9",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": user},
                {"role": "assistant", "content": "{}", "assistant_mask": 1},
            ],
            "meta": {"split": split},
        }

    train_record = record("r9-aaaaaaaaaaaa", "train")
    golden_record = record("r9-bbbbbbbbbbbb", "golden")
    stats = roles.render_train_prompt(
        [train_record, golden_record], max_chars=200
    )
    assert stats["id"] == "compact-v1"
    assert stats["max_chars"] == 200
    assert stats["records"] == 1
    assert stats["truncated"] == 1
    assert stats["truncated_share"] == 1.0
    rendered = _user(train_record)
    assert role_render.is_truncated(rendered)
    assert len(rendered) <= 200
    assert "\t" in rendered
    assert _user(golden_record) == user
    assert stats["user_chars"]["before"] == {"p50": len(user), "p90": len(user)}
    assert stats["user_chars"]["after"] == {
        "p50": len(rendered),
        "p90": len(rendered),
    }
