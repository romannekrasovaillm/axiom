"""Тесты сборки «мысль + контроль» ``tools/build_role_think_sft.py`` (ADR-086).

Проверяется:

* соответствие ``id``/порядка в ``train-think.jsonl`` и ``train-control.jsonl``;
* R9-контракт контроля минимален и совпадает с оракулом по журналу; для R2
  контроль — исходный ответ дословно; think-ход = ``<think>…</think>`` +
  контракт контроля;
* манифест считает долю ``null`` для R2, статусы R9, токены мысли и полного
  хода (stdlib-токенизатор ``build_sft_mix.TokenizerV2`` через ``--tokenizer``),
  ``golden ∩ train`` по id;
* ``verify`` ловит порчу байта, незакрытый ``<think>`` и пересечение с golden;
* детерминизм: две сборки дают побайтно те же файлы и манифест.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_role_think_sft as bs  # noqa: E402
import teacher_think as tt  # noqa: E402

R2_ANSWER_CALL = json.dumps(
    {"name": "read_file", "arguments": {"path": "README.md"}},
    ensure_ascii=False,
)
R2_THINK_CALL = (
    "Выбираю read_file: реплика просит прочитать файл README.md. "
    "Аргумент path взят из реплики; остальные аргументы — по умолчанию из схемы."
)
R2_THINK_NULL = "Инструмент вне allowlist режима, поэтому вызывать нечего."

R9_STEPS_PARTIAL = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "skipped", "exit_code": None},
]
R9_STEPS_BLOCKED = [
    {"step": "build", "status": "failed", "exit_code": 2},
    {"step": "test", "status": "executed", "exit_code": 0},
]
R9_THINK_PARTIAL = (
    "В журнале два шага: prepare исполнен, train пропущен без провала. "
    "Пропуск даёт частичный статус.\nВывод: статус partial."
)
R9_THINK_BLOCKED = (
    "Шаг build провалился с кодом 2, поэтому статус blocked, "
    "и шаг test это не отменяет.\nВывод: статус blocked."
)


# --------------------------------------------------------------------------- #
# Фикстуры записей (верифицированные мысли учителя)
# --------------------------------------------------------------------------- #


def base_r2_record(
    record_id: str,
    *,
    answer: str = R2_ANSWER_CALL,
    think: str = R2_THINK_CALL,
    accepted: bool = True,
) -> dict[str, Any]:
    parsed = json.loads(answer)
    user = (
        "Реплика архитектора: «Прочитай файл README.md.»\n"
        "Разрешённые инструменты: read_file, write_file\n"
        "Схемы инструментов: read_file{path:string}, write_file{path:string, content:string}"
    )
    record: dict[str, Any] = {
        "id": record_id,
        "role": "R2",
        "messages": [
            {"role": "system", "content": "Ты — роль R2 контура ArchSpine."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": {
            "source": ".arch-handoff/mode-ledger.jsonl:1",
            "oracle": "keyword_baseline",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
            "expected": parsed,
        },
    }
    if accepted:
        record["think"] = think
        record["meta"]["teacher"] = {
            "model": "stub-teacher",
            "prompt_version": "think-v1",
            "accepted": True,
            "reject_reason": None,
            "attempts": 1,
            "hindsight_warning": False,
        }
    return record


def base_r9_record(
    record_id: str,
    *,
    steps: list[dict[str, Any]],
    status: str,
    think: str,
    accepted: bool = True,
) -> dict[str, Any]:
    answer = tt.minimal_r9_contract(status)
    journal = json.dumps(steps, ensure_ascii=False, separators=(",", ":"))
    record: dict[str, Any] = {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Ты — роль R9 контура ArchSpine."},
            {
                "role": "user",
                "content": "Ниже журнал шагов прогона.\n" + journal,
            },
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": {
            "source": "evidence/run.json",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
            "expected": json.loads(answer),
        },
    }
    if accepted:
        record["think"] = think
        record["meta"]["teacher"] = {
            "model": "stub-teacher",
            "prompt_version": "think-v1",
            "accepted": True,
            "reject_reason": None,
            "attempts": 1,
            "hindsight_warning": False,
        }
    return record


def make_tokenizer(path: Path) -> Path:
    """Минимальный byte-level BPE (пустые merges): валиден для TokenizerV2."""
    import build_sft_mix

    table = build_sft_mix.bytes_to_unicode()  # byte -> symbol
    vocab = {symbol: byte for byte, symbol in table.items()}
    payload = {
        "model": {"type": "bpe", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"content": "<pad>", "id": 260},
            {"content": "<bos>", "id": 261},
            {"content": "<eos>", "id": 262},
            {"content": "<unk>", "id": 263},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sample_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Два входных файла (проверка повторяемого --input), golden и токенизатор."""
    r2_call = base_r2_record("r2-aaaaaaaaaaaa")
    r2_null = base_r2_record(
        "r2-bbbbbbbbbbbb", answer="null", think=R2_THINK_NULL
    )
    r9_partial = base_r9_record(
        "r9-cccccccccccc",
        steps=R9_STEPS_PARTIAL,
        status="partial",
        think=R9_THINK_PARTIAL,
    )
    r9_blocked = base_r9_record(
        "r9-dddddddddddd",
        steps=R9_STEPS_BLOCKED,
        status="blocked",
        think=R9_THINK_BLOCKED,
    )
    first = write_jsonl(tmp_path / "in-1.jsonl", [r2_call, r9_partial])
    second = write_jsonl(tmp_path / "in-2.jsonl", [r2_null, r9_blocked])
    golden = write_jsonl(
        tmp_path / "golden.jsonl",
        [
            {
                "id": "r9-ffffffffffff",
                "role": "R9",
                "messages": [{"role": "user", "content": "golden"}],
                "meta": {"split": "golden"},
            }
        ],
    )
    tokenizer = make_tokenizer(tmp_path / "tokenizer.json")
    return first, second, golden, tokenizer


def build_argv(
    first: Path,
    second: Path,
    out_dir: Path,
    *,
    golden: Optional[Path],
    tokenizer: Optional[Path],
) -> list[str]:
    argv = [
        "build",
        "--input",
        str(first),
        "--input",
        str(second),
        "--out",
        str(out_dir),
    ]
    if golden is not None:
        argv.extend(["--golden", str(golden)])
    if tokenizer is not None:
        argv.extend(["--tokenizer", str(tokenizer)])
    argv.append("--json")
    return argv


def assistant_content(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message["role"] == "assistant":
            return str(message["content"])
    raise AssertionError("нет assistant-сообщения")


# --------------------------------------------------------------------------- #
# 1. id/порядок, контракты контроля и think-ход
# --------------------------------------------------------------------------- #


def test_build_ids_order_and_contracts(tmp_path):
    first, second, golden, tokenizer = sample_inputs(tmp_path)
    out_dir = tmp_path / "out"
    code = bs.main(
        build_argv(first, second, out_dir, golden=golden, tokenizer=tokenizer)
    )
    assert code == 0

    think_records = read_jsonl(out_dir / "train-think.jsonl")
    control_records = read_jsonl(out_dir / "train-control.jsonl")
    assert [r["id"] for r in think_records] == [
        "r2-aaaaaaaaaaaa",
        "r9-cccccccccccc",
        "r2-bbbbbbbbbbbb",
        "r9-dddddddddddd",
    ]
    assert [r["id"] for r in think_records] == [r["id"] for r in control_records]
    assert all("think" not in record for record in think_records)

    expected_thoughts = {
        "r2-aaaaaaaaaaaa": R2_THINK_CALL,
        "r2-bbbbbbbbbbbb": R2_THINK_NULL,
        "r9-cccccccccccc": R9_THINK_PARTIAL,
        "r9-dddddddddddd": R9_THINK_BLOCKED,
    }
    by_id_think = {record["id"]: record for record in think_records}
    by_id_control = {record["id"]: record for record in control_records}
    for record_id, think_record in by_id_think.items():
        control_content = assistant_content(by_id_control[record_id])
        think_content = assistant_content(think_record)
        assert think_content.startswith("<think>\n")
        assert think_content.endswith("</think>\n" + control_content)
        thought = expected_thoughts[record_id]
        assert think_content == f"<think>\n{thought}\n</think>\n{control_content}"

    # R2-контроль — исходный ответ дословно.
    assert assistant_content(by_id_control["r2-aaaaaaaaaaaa"]) == R2_ANSWER_CALL
    assert assistant_content(by_id_control["r2-bbbbbbbbbbbb"]) == "null"
    # R9-контроль — минимальный контракт оракула (компактный JSON).
    assert assistant_content(by_id_control["r9-cccccccccccc"]) == (
        '{"status":"partial","assumptions":[],"open_questions":[],'
        '"conflicts_with_prior_decisions":[]}'
    )
    assert assistant_content(by_id_control["r9-dddddddddddd"]) == (
        '{"status":"blocked","assumptions":[],"open_questions":[],'
        '"conflicts_with_prior_decisions":[]}'
    )
    # Провенанс мысли — у обеих записей.
    for record in think_records + control_records:
        assert record["meta"]["think_source"] == {
            "teacher_model": "stub-teacher",
            "prompt_version": "think-v1",
        }


# --------------------------------------------------------------------------- #
# 2. Манифест: доли null, статусы R9, токены, sha256, golden
# --------------------------------------------------------------------------- #


def test_manifest_counts_null_statuses_and_tokens(tmp_path):
    first, second, golden, tokenizer = sample_inputs(tmp_path)
    out_dir = tmp_path / "out"
    assert (
        bs.main(build_argv(first, second, out_dir, golden=golden, tokenizer=tokenizer))
        == 0
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "axiom-role-think-sft-manifest/1"
    assert manifest["records_by_role"] == {"r2": 2, "r9": 2}
    assert manifest["r9_status_counts"] == {
        "complete": 0,
        "partial": 1,
        "blocked": 1,
    }
    assert manifest["r2_null"] == {"null": 1, "calls": 1, "null_share": 0.5}
    assert manifest["skipped"] == {"missing_think": 0, "other_role": 0}

    for key, name in (("train_think", "train-think.jsonl"), ("train_control", "train-control.jsonl")):
        payload = (out_dir / name).read_bytes()
        entry = manifest["outputs"][key]
        assert entry["path"] == name
        assert entry["sha256"] == hashlib.sha256(payload).hexdigest()
        assert entry["bytes"] == len(payload)
        assert entry["records"] == 4

    think_tokens = manifest["think_tokens"]
    assert think_tokens["n"] == 4
    assert 0 < think_tokens["p50"] <= think_tokens["p95"] <= think_tokens["max"]
    assert "TokenizerV2" in think_tokens["measure"]
    turn = manifest["turn_tokens"]
    assert turn["think"]["p95"] >= turn["control"]["p95"]
    assert turn["think"]["n"] == turn["control"]["n"] == 4
    assert manifest["think_chars"]["n"] == 4

    assert manifest["golden"]["status"] == "clean"
    assert manifest["golden"]["overlap_by_id"] == 0
    assert manifest["golden"]["ids"] == ["r9-ffffffffffff"]
    assert manifest["tokenizer"]["sha256"] is not None
    assert manifest["checks"]["ids_and_order_match"] is True
    assert manifest["checks"]["golden_overlap_by_id"] == 0


def test_build_refuses_golden_leak(tmp_path):
    first, second, _golden, tokenizer = sample_inputs(tmp_path)
    leaking = write_jsonl(
        tmp_path / "leaking.jsonl",
        [
            {
                "id": "r2-aaaaaaaaaaaa",
                "role": "R2",
                "messages": [{"role": "user", "content": "x"}],
                "meta": {"split": "golden"},
            }
        ],
    )
    out_dir = tmp_path / "out-leak"
    code = bs.main(
        build_argv(first, second, out_dir, golden=leaking, tokenizer=tokenizer)
    )
    assert code == 2
    assert not (out_dir / "train-think.jsonl").exists()
    assert not (out_dir / "manifest.json").exists()


def test_build_skips_records_without_think(tmp_path):
    accepted = base_r2_record("r2-aaaaaaaaaaaa")
    rejected = base_r2_record("r2-bbbbbbbbbbbb", accepted=False)
    other_role = {
        "id": "r4-eeeeeeeeeeee",
        "role": "R4",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "[]", "assistant_mask": 1},
        ],
        "meta": {
            "source": "git:x",
            "oracle": "finding_id_and_quote",
            "role_contract": "axiom/role-sft-v1",
            "split": "train",
        },
    }
    input_path = write_jsonl(
        tmp_path / "in.jsonl", [accepted, rejected, other_role]
    )
    out_dir = tmp_path / "out"
    code = bs.main(
        [
            "build",
            "--input",
            str(input_path),
            "--out",
            str(out_dir),
            "--tokenizer",
            str(make_tokenizer(tmp_path / "tokenizer.json")),
        ]
    )
    assert code == 0
    assert len(read_jsonl(out_dir / "train-think.jsonl")) == 1
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["skipped"] == {"missing_think": 1, "other_role": 1}
    assert manifest["golden"]["status"] == "not_checked"


def test_build_rejects_unverified_r9_think(tmp_path):
    broken = base_r9_record(
        "r9-cccccccccccc",
        steps=R9_STEPS_PARTIAL,
        status="partial",
        think="Мысль без вывода оракула.\nВывод: статус complete.",
    )
    input_path = write_jsonl(tmp_path / "in.jsonl", [broken])
    out_dir = tmp_path / "out"
    code = bs.main(
        [
            "build",
            "--input",
            str(input_path),
            "--out",
            str(out_dir),
        ]
    )
    assert code == 2
    assert not (out_dir / "train-think.jsonl").exists()


# --------------------------------------------------------------------------- #
# 3. verify: чистая сборка, порча байта, незакрытый <think>, golden
# --------------------------------------------------------------------------- #


def test_verify_passes_clean_build_and_catches_byte_corruption(tmp_path):
    first, second, golden, tokenizer = sample_inputs(tmp_path)
    out_dir = tmp_path / "out"
    assert (
        bs.main(build_argv(first, second, out_dir, golden=golden, tokenizer=tokenizer))
        == 0
    )
    report_code = bs.main(["verify", str(out_dir), "--json"])
    assert report_code == 0
    report = bs.verify(out_dir, [])[0]
    assert report["status"] == "ok"
    assert report["golden_source"] == "manifest"
    assert all(check["ok"] is not False for check in report["checks"])

    path = out_dir / "train-think.jsonl"
    text = path.read_text(encoding="utf-8")
    assert "Выбираю read_file" in text
    path.write_text(
        text.replace("Выбираю read_file", "Выбирaю read_file", 1),
        encoding="utf-8",
    )
    report, code = bs.verify(out_dir, [])
    assert code == 1 and report["status"] == "fail"
    assert "outputs.train_think.sha256" in report["failed"]


def test_verify_catches_unclosed_think_even_with_matching_manifest(tmp_path):
    first, second, golden, tokenizer = sample_inputs(tmp_path)
    out_dir = tmp_path / "out"
    assert (
        bs.main(build_argv(first, second, out_dir, golden=golden, tokenizer=tokenizer))
        == 0
    )
    think_path = out_dir / "train-think.jsonl"
    records = read_jsonl(think_path)
    content = assistant_content(records[0])
    records[0]["messages"][2]["content"] = content.replace("</think>\n", "", 1)
    write_jsonl(think_path, records)
    _patch_manifest_output(out_dir, "train_think", think_path)

    report, code = bs.verify(out_dir, [])
    assert code == 1
    assert "think_blocks_closed" in report["failed"]


def _patch_manifest_output(root: Path, key: str, path: Path) -> None:
    """Подложить в манифест хеш подменённого файла — проверка не только sha."""
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = path.read_bytes()
    manifest["outputs"][key]["sha256"] = hashlib.sha256(data).hexdigest()
    manifest["outputs"][key]["bytes"] = len(data)
    manifest["outputs"][key]["records"] = len(
        [line for line in data.splitlines() if line.strip()]
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )


def test_verify_detects_golden_intersection(tmp_path):
    first, second, _golden, tokenizer = sample_inputs(tmp_path)
    out_dir = tmp_path / "out"
    assert (
        bs.main(build_argv(first, second, out_dir, golden=None, tokenizer=tokenizer))
        == 0
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["golden"]["status"] == "not_checked"

    leak = write_jsonl(
        tmp_path / "golden-leak.jsonl",
        [
            {
                "id": "r9-cccccccccccc",
                "role": "R9",
                "messages": [{"role": "user", "content": "x"}],
                "meta": {"split": "golden"},
            }
        ],
    )
    report, code = bs.verify(out_dir, [leak])
    assert code == 1
    assert "golden.overlap_by_id" in report["failed"]
    assert report["golden_source"] == "args"


# --------------------------------------------------------------------------- #
# 4. Детерминизм 2×
# --------------------------------------------------------------------------- #


def test_rebuild_is_byte_deterministic(tmp_path):
    first, second, golden, tokenizer = sample_inputs(tmp_path)
    out_first = tmp_path / "out-first"
    out_second = tmp_path / "out-second"
    assert (
        bs.main(
            build_argv(first, second, out_first, golden=golden, tokenizer=tokenizer)
        )
        == 0
    )
    assert (
        bs.main(
            build_argv(first, second, out_second, golden=golden, tokenizer=tokenizer)
        )
        == 0
    )
    for name in ("train-think.jsonl", "train-control.jsonl", "manifest.json"):
        assert (out_first / name).read_bytes() == (
            out_second / name
        ).read_bytes(), name
    manifest = json.loads(
        (out_first / "manifest.json").read_text(encoding="utf-8")
    )
    assert "created_at" not in manifest
