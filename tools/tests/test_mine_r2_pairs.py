"""Приёмочные тесты ``tools/mine_r2_pairs.py`` (H15 §5, критерии A4/A5).

Источник истины — ``docs/specs/HANDOFF-H15-R2-ROLE-DATA.ru.md`` §5 и контракт
``docs/specs/role-sft-v1.schema.json``.  Проверяется:

* **A4 (дословность)**: реплика каждой golden-записи совпадает байт-в-байт с
  содержимым записи ``kind:user`` по адресу ``meta.source`` (``файл:строка``);
  составных цитат нет — реплика ровно один блок журнала;
* **A5 (отдельный сплит отказа)**: golden содержит реальные ``null``
  (``notes="real_refusal"``) и ноль синтетики; синтетические мутации идут
  только в файл ``golden_refusal`` и не пересекаются с golden по id;
* позитивные записи несут **реальные значения аргументов** (включая случай,
  когда журнал пишет аргументы JSON-строкой);
* allowlist позитивной записи содержит вызванный инструмент, allowlist
  записи отказа — не содержит (fail-closed);
* записи валидны по контракту (собственный валидатор + jsonschema, если
  установлен); абсолютных путей в записях нет;
* ``golden ∩ train = ∅`` по id и по 12-граммам эталона;
* фильтры реплик (длина, домашний путь, кавычки-ёлочки, реплика называет
  инструмент, аргументы вне схемы) считаются честно;
* **детерминизм**: два прогона дают побайтно те же три jsonl, карточка
  отличается только ``created_at``.

Все тесты работают в собственном временном каталоге: сессии и журнал
режимов синтетические, живые ``~/.arch-harness/sessions`` не читаются.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent

for _path in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_role_sft as roles  # noqa: E402
import mine_r2_pairs as miner  # noqa: E402

SEED = 1337
GOLDEN_FRAC = 0.5
REPLICA_LIMIT = 400
REFUSAL_MIN = 6

R2_UTTERANCE_RE = re.compile(r"Реплика архитектора:\s*«([^»]*)»", re.DOTALL)
R2_ALLOWLIST_RE = re.compile(r"Разрешённые инструменты:\s*([^\n]+)")
R2_MODE_RE = re.compile(r"Режим:\s*([^\n]+)")


def _session_line(path: Path, line: int) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            if number == line:
                return json.loads(raw.strip())
    raise AssertionError(f"{path}:{line}: записи нет")


def _records(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _user(content: str, ts: str = "2026-11-26T10:00:00+03:00") -> str:
    return json.dumps({"kind": "user", "content": content, "ts": ts}, ensure_ascii=False)


def _assistant(
    calls: list[dict], ts: str = "2026-11-26T10:00:05+03:00", content: str = ""
) -> str:
    return json.dumps(
        {
            "kind": "assistant",
            "content": content,
            "tool_calls": calls,
            "ts": ts,
        },
        ensure_ascii=False,
    )


def _call(name: str, arguments) -> dict:
    return {"id": f"call_{name}", "name": name, "arguments": arguments}


def _make_case(root: Path) -> dict[str, Path]:
    """Синтетические журналы сессий и журнал режимов под все проверки."""
    repo = root / "repo"
    sessions = repo / "sessions"
    repo.mkdir(parents=True)
    sessions.mkdir()

    # Сессия 1: позитив read_file с реальными аргументами; вторая реплика
    # называет инструмент (grep) — должна отфильтроваться.
    _write(
        sessions / "s1.jsonl",
        [
            "# ArchSpine (banking edition) v0.8.8 · журнал сессии",
            _user("Прочитай файл со спецификацией и опирайся на него."),
            _assistant([_call("read_file", {"path": "docs/spec.md"})]),
            _user("Запусти grep по коду и покажи совпадения."),
            _assistant([_call("grep", {"pattern": " spine", "path": "net"})]),
        ],
    )
    # Сессия 2: вызов bash — вне всех режимов журнала, реальный отказ.
    _write(
        sessions / "s2.jsonl",
        [
            _user("Покажи содержимое каталога и перечисли файлы."),
            _assistant([_call("bash", {"command": "ls -la"})]),
        ],
    )
    # Сессия 3: аргументы JSON-строкой; фильтры — короткая реплика, реплика с
    # домашним путём, реплика с кавычками-ёлочками, длинная реплика.
    _write(
        sessions / "s3.jsonl",
        [
            _user("Сохрани разбор в файл с заметками."),
            _assistant(
                [_call("write_file", json.dumps({"path": "notes.md", "content": "разбор"}))]
            ),
            _user("ок"),
            _assistant([_call("read_file", {"path": "x"})]),
            _user("Открой файл из /home/testuser/reports и покажи его."),
            _assistant([_call("read_file", {"path": "/home/testuser/reports/x.md"})]),
            _user("Прочитай раздел «Замечания» и выпиши пункты."),
            _assistant([_call("read_file", {"path": "docs/z.md"})]),
            _user("П" * 600),
            _assistant([_call("read_file", {"path": "docs/y.md"})]),
        ],
    )
    # Сессия 4: аргументы вне схемы контракта (поле sudo) — отбраковка.
    _write(
        sessions / "s4.jsonl",
        [
            _user("Прочитай спецификацию и выпиши требования."),
            _assistant([_call("read_file", {"path": "a.md", "sudo": True})]),
        ],
    )
    # Сессия 5: инструмент легален в режиме (verdict=ok), но схемы нет
    # нигде — отбраковка «легален без схемы».
    _write(
        sessions / "s5.jsonl",
        [
            _user("Загрузи страницу по ссылке и принеси текст."),
            _assistant([_call("mystery_tool", {"anything": 1})]),
        ],
    )
    # Сессии 6–8: больше пар, чтобы хэш-деление train/golden было устойчивым
    # (4 записи могли случайно уйти все в train — деление детерминированное,
    # но не гарантированное на малом объёме).
    _write(
        sessions / "s6.jsonl",
        [
            _user("Покажи, что лежит в рабочем каталоге проекта."),
            _assistant([_call("bash", {"command": "ls"})]),
            _user("Перечисли изменившиеся файлы ветки."),
            _assistant([_call("bash", {"command": "git status"})]),
        ],
    )
    _write(
        sessions / "s7.jsonl",
        [
            _user("Открой спецификацию требований и выпиши пункты."),
            _assistant([_call("read_file", {"path": "docs/req.md"})]),
            _user("Покажи содержимое реестра решений."),
            _assistant([_call("read_file", {"path": "docs/adr.md"})]),
        ],
    )
    _write(
        sessions / "s8.jsonl",
        [
            _user("Просканируй код на совпадения с образцом."),
            _assistant([_call("grep", {"pattern": "spine", "path": "net"})]),
            _user("Сохрани протокол встречи в файл."),
            _assistant([_call("write_file", {"path": "proto.md", "content": "протокол"})]),
        ],
    )

    ledger = repo / "ledger.jsonl"
    ledger_lines = []
    for _ in range(3):
        ledger_lines.append(
            json.dumps(
                {
                    "mode": "design",
                    "step": "read",
                    "tool": "read_file",
                    "channel": "native",
                    "verdict": "ok",
                    "ts": "2026-11-22T13:49:01+00:00",
                }
            )
        )
    for _ in range(2):
        ledger_lines.append(
            json.dumps(
                {
                    "mode": "design",
                    "step": "write",
                    "tool": "write_file",
                    "channel": "native",
                    "verdict": "ok",
                    "ts": "2026-11-22T13:50:01+00:00",
                }
            )
        )
    for _ in range(5):
        ledger_lines.append(
            json.dumps(
                {
                    "mode": "orchestrate",
                    "step": "search",
                    "tool": "grep",
                    "channel": "native",
                    "verdict": "ok",
                    "ts": "2026-11-22T13:51:01+00:00",
                }
            )
        )
    # Событие mystery_tool — легальное (ok), но без схемы: пара отбракуется.
    ledger_lines.append(
        json.dumps(
            {
                "mode": "design",
                "step": "mystery",
                "tool": "mystery_tool",
                "channel": "native",
                "verdict": "ok",
                "ts": "2026-11-22T13:52:01+00:00",
            }
        )
    )
    ledger.write_text("\n".join(ledger_lines) + "\n", encoding="utf-8")
    return {"repo": repo, "sessions": sessions, "ledger": ledger}


def _run(case: dict[str, Path], out_dir: Path, refusal_min: int = REFUSAL_MIN) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    card = miner.mine(
        [
            "--repo",
            str(case["repo"]),
            "--sessions",
            str(case["sessions"]),
            "--ledger",
            str(case["ledger"]),
            "--out",
            str(out_dir / "train.jsonl"),
            "--golden-out",
            str(out_dir / "golden.jsonl"),
            "--refusal-out",
            str(out_dir / "refusal.jsonl"),
            "--card",
            str(out_dir / "card.json"),
            "--golden-frac",
            str(GOLDEN_FRAC),
            "--replica-char-limit",
            str(REPLICA_LIMIT),
            "--refusal-min",
            str(refusal_min),
            "--seed",
            str(SEED),
        ]
    )
    return card


def test_positive_records_carry_real_arguments(tmp_path):
    case = _make_case(tmp_path)
    card = _run(case, tmp_path / "out")
    positives = [
        record
        for record in _records(tmp_path / "out" / "train.jsonl")
        + _records(tmp_path / "out" / "golden.jsonl")
        if record["meta"].get("expected") is not None
    ]
    assert positives, "позитивные записи не произведены"
    read_args = {
        record["meta"]["expected"]["arguments"]["path"]: record
        for record in positives
        if record["meta"]["expected"]["name"] == "read_file"
    }
    assert "docs/spec.md" in read_args, "пара read_file/docs/spec.md потеряна"
    read_record = read_args["docs/spec.md"]
    assert read_record["meta"]["expected"]["arguments"] == {"path": "docs/spec.md"}
    assert read_record["meta"]["arguments_evidence"] == "recorded"
    # Аргументы JSON-строкой журнала разбираются в реальные значения.
    write_record = next(
        record
        for record in positives
        if record["meta"]["expected"]["name"] == "write_file"
        and record["meta"]["expected"]["arguments"].get("path") == "notes.md"
    )
    assert write_record["meta"]["expected"]["arguments"] == {
        "path": "notes.md",
        "content": "разбор",
    }


def test_golden_replicas_are_verbatim(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    golden = _records(tmp_path / "out" / "golden.jsonl")
    assert golden, "golden пуст"
    for record in golden:
        assert record["meta"].get("synthetic") is None, "синтетика в golden (A5)"
        match = R2_UTTERANCE_RE.search(record["messages"][1]["content"])
        assert match, f"{record['id']}: реплика не разбирается"
        replica = match.group(1)
        source = record["meta"]["source"]
        path_part, _, line_part = source.rpartition(":")
        session_file = tmp_path / "repo" / path_part
        user_record = _session_line(session_file, int(line_part))
        assert replica == user_record["content"], (
            f"{record['id']}: реплика golden не дословная (A4)"
        )
        assert record["meta"]["replica_sha256"] == roles._sha256(replica)


def test_golden_train_disjoint_by_id_and_ngrams(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    train = _records(tmp_path / "out" / "train.jsonl")
    golden = _records(tmp_path / "out" / "golden.jsonl")
    train_ids = {record["id"] for record in train}
    golden_ids = {record["id"] for record in golden}
    assert train_ids and golden_ids
    assert not train_ids & golden_ids

    def grams(records):
        result = set()
        for record in records:
            for message in record["messages"]:
                if message["role"] == "assistant":
                    result |= roles.text_ngrams(message["content"])
        return result

    assert not grams(train) & grams(golden)


def test_real_refusals_in_golden_and_allowlist_excludes_tool(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    golden = _records(tmp_path / "out" / "golden.jsonl")
    real_refusals = [
        record
        for record in golden
        if record["meta"].get("notes") == "real_refusal"
    ]
    assert real_refusals, "в golden нет реальных отказов (A5: null_share=0)"
    for record in real_refusals:
        assert record["meta"]["expected"] is None
        assert record["meta"]["refusal_reason"] == "tool_outside_allowlist"
        allowlist_match = R2_ALLOWLIST_RE.search(record["messages"][1]["content"])
        assert allowlist_match, "allowlist не разбирается"
        allowlist = {name.strip() for name in allowlist_match.group(1).split(",")}
        tool = record["meta"]["step"] or _tool_from_record(record)
        assert tool not in allowlist, "инструмент отказа внутри allowlist"
    train_refusals = [
        record
        for record in _records(tmp_path / "out" / "train.jsonl")
        if record["meta"].get("notes") == "real_refusal"
    ]
    assert train_refusals, "в train нет реальных отказов для обучения fail-closed"


def _tool_from_record(record: dict) -> str:
    expected = record["meta"].get("expected")
    if isinstance(expected, dict):
        return expected["name"]
    return "bash"


def test_positive_allowlist_and_mode_from_ledger(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    positives = [
        record
        for record in _records(tmp_path / "out" / "train.jsonl")
        + _records(tmp_path / "out" / "golden.jsonl")
        if record["meta"].get("expected") is not None
    ]
    for record in positives:
        user = record["messages"][1]["content"]
        allowlist_match = R2_ALLOWLIST_RE.search(user)
        mode_match = R2_MODE_RE.search(user)
        assert allowlist_match and mode_match
        allowlist = {name.strip() for name in allowlist_match.group(1).split(",")}
        assert record["meta"]["expected"]["name"] in allowlist
        # read_file: 3 события в design против 0 в orchestrate → design.
        if record["meta"]["expected"]["name"] == "read_file":
            assert mode_match.group(1).strip() == "design"


def test_golden_refusal_split_is_synthetic_and_separate(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    refusal = _records(tmp_path / "out" / "refusal.jsonl")
    golden = _records(tmp_path / "out" / "golden.jsonl")
    golden_ids = {record["id"] for record in golden}
    assert len(refusal) >= 3, "сплит golden_refusal слишком мал"
    for record in refusal:
        assert record["meta"]["synthetic"] is True
        assert record["meta"]["notes"] == "golden_refusal"
        assert record["meta"]["expected"] is None
        assert record["meta"]["mutation"] in miner.REFUSAL_MUTATION_RULES
        assert record["id"] not in golden_ids
        # Мутация — продолжение реальной реплики, а не подмена блока.
        base_replica = record["meta"].get("replica_sha256")
        assert base_replica
    mutations = {record["meta"]["mutation"] for record in refusal}
    assert mutations, "правила мутаций не покрыты"


def test_all_records_valid_by_contract(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    all_records = (
        _records(tmp_path / "out" / "train.jsonl")
        + _records(tmp_path / "out" / "golden.jsonl")
        + _records(tmp_path / "out" / "refusal.jsonl")
    )
    assert all_records
    for record in all_records:
        assert roles.validate_record(record) == []
        assert record["meta"]["role_contract"] == roles.ROLE_CONTRACT
        assert record["role"] == "R2"
        assert record["meta"]["oracle"] == "keyword_baseline"
    try:
        import jsonschema  # type: ignore

        schema = json.loads(
            (REPO_ROOT / "docs" / "specs" / "role-sft-v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        # Относительный ``$id`` ("axiom/role-sft-v1") заставляет старый
        # jsonschema разрешать "#/$defs/..." как внешний документ и лезть в
        # сеть.  Сеть запрещена (H1), поэтому для локальной проверки подменяем
        # только идентификатор документа на URN — как в
        # test_build_role_sft.py; правила схемы остаются теми, что в файле.
        schema = dict(schema)
        schema["$id"] = "urn:axiom:role-sft-v1"
        for record in all_records:
            jsonschema.validate(record, schema)
    except ImportError:
        pass


def test_no_absolute_paths_in_records(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out")
    for name in ("train.jsonl", "golden.jsonl", "refusal.jsonl"):
        text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        assert "/home/" not in text and "/Users/" not in text


def test_filters_counted_honestly(tmp_path):
    case = _make_case(tmp_path)
    card = _run(case, tmp_path / "out")
    filters = card["filters"]
    assert filters.get("replica_too_short") == 1
    assert filters.get("replica_too_long") == 1
    assert filters.get("replica_homepath") == 1
    assert filters.get("replica_guillemets") == 1
    assert filters.get("replica_names_tool") == 1
    assert filters.get("arguments_off_contract") == 1
    assert filters.get("tool_without_schema") == 1


def test_card_fields_and_hashes(tmp_path):
    case = _make_case(tmp_path)
    card = _run(case, tmp_path / "out")
    assert card["schema"] == miner.MINER_CARD_SCHEMA
    counts = card["counts"]
    assert counts["total_records"] == counts["train"] + counts["golden"]
    assert counts["golden_real_refusals"] > 0
    assert card["read_stats"]["sessions"] == 8
    assert card["read_stats"]["sessions_with_pairs"] == 8
    for key, name in (
        ("train", "train.jsonl"),
        ("golden", "golden.jsonl"),
        ("golden_refusal", "refusal.jsonl"),
    ):
        import hashlib

        payload = (tmp_path / "out" / name).read_bytes()
        assert card["outputs"][key]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert card["outputs"][key]["records"] == len(_records(tmp_path / "out" / name))


def test_determinism_byte_identical(tmp_path):
    case = _make_case(tmp_path)
    _run(case, tmp_path / "out-a")
    _run(case, tmp_path / "out-b")
    for name in ("train.jsonl", "golden.jsonl", "refusal.jsonl"):
        a = (tmp_path / "out-a" / name).read_bytes()
        b = (tmp_path / "out-b" / name).read_bytes()
        assert a == b, f"{name}: повторный прогон не побайтно тот же"
    card_a = json.loads((tmp_path / "out-a" / "card.json").read_text(encoding="utf-8"))
    card_b = json.loads((tmp_path / "out-b" / "card.json").read_text(encoding="utf-8"))
    card_a.pop("created_at")
    card_b.pop("created_at")
    assert card_a == card_b


def test_main_exit_code_zero(tmp_path):
    case = _make_case(tmp_path)
    out = tmp_path / "out-cli"
    out.mkdir()
    code = miner.main(
        [
            "--repo",
            str(case["repo"]),
            "--sessions",
            str(case["sessions"]),
            "--ledger",
            str(case["ledger"]),
            "--out",
            str(out / "train.jsonl"),
            "--golden-out",
            str(out / "golden.jsonl"),
            "--refusal-out",
            str(out / "refusal.jsonl"),
            "--card",
            str(out / "card.json"),
            "--golden-frac",
            "0.5",
            "--refusal-min",
            "3",
            "--seed",
            "42",
        ]
    )
    assert code == 0
    assert (out / "golden.jsonl").exists()
