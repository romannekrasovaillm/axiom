"""W2-1: продюсер journal.json в eval_roles/run_rl_roles и заморозка проверок.

Проверяется механически, без GPU и без сети:

* stub-прогон ``eval_roles`` оставляет ``<run>/journal.json``, который
  проходит оба стража (C-066 heartbeat и C-071 XLA-пин);
* ``run_rl_roles`` (ZeroProvider) оставляет терминальный журнал прогона рядом
  со ``stage-journal.json`` и тоже проходит оба стража;
* словарь терминальных статусов продюсера и честность XLA-блока: значения
  берутся из ``os.environ``, а необъявленное помечается ``declared=false``;
* ``--run-dir`` переносит журнал, не меняя CLI-семантику ``--out``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_run_env_pin  # noqa: E402
import check_run_heartbeat  # noqa: E402
import eval_roles  # noqa: E402
import run_journal  # noqa: E402
import run_rl_roles as rl  # noqa: E402


# --------------------------------------------------------------------------- #
# Фикстуры контракта axiom/role-sft-v1
# --------------------------------------------------------------------------- #


def _r9_answer() -> dict:
    return {
        "status": "complete",
        "assumptions": [],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def _golden(tmp: Path) -> tuple[Path, Path]:
    golden = {
        "id": "r9-0123456789ab",
        "role": "R9",
        "messages": [
            {"role": "user", "content": "Журнал: [{\"step\": 1, \"exit_code\": 0}]"},
            {
                "role": "assistant",
                "content": json.dumps(_r9_answer(), ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": "complete"},
        },
    }
    golden_path = _write_jsonl(tmp / "golden.jsonl", [golden])
    stub_path = _write_jsonl(
        tmp / "stub.jsonl",
        [{"id": golden["id"], "content": json.dumps(_r9_answer(), ensure_ascii=False)}],
    )
    return golden_path, stub_path


def _assert_checkers_pass(runs_dir: Path) -> None:
    heartbeat = check_run_heartbeat.run(runs_dir)
    assert heartbeat["status"] == "pass", heartbeat["findings"]
    env = check_run_env_pin.run(runs_dir)
    assert env["status"] == "pass", env["findings"]


# --------------------------------------------------------------------------- #
# eval_roles: журнал прогона
# --------------------------------------------------------------------------- #


def test_eval_roles_stub_writes_journal_valid_for_both_guards(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "probe"
    golden_path, stub_path = _golden(tmp_path)
    code = eval_roles.main(
        [
            "--golden",
            str(golden_path),
            "--roles",
            "r9",
            "--n",
            "1",
            "--out",
            str(run_dir / "acceptance.json"),
            "--stub-responses",
            str(stub_path),
        ]
    )
    assert code == 0
    journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
    assert journal["schema"] == run_journal.SCHEMA
    assert journal["tool"] == "eval_roles"
    assert journal["status"] == "completed"
    assert "mechanics_only" in journal["reason"]
    assert journal["started_at"] and journal["finished_at"]
    assert journal["backend"]["xla_preallocate"] in (True, False)
    assert isinstance(journal["backend"]["xla_autotune_level"], int)
    assert journal["backend"]["xla_compile_cache"] in (False, "") or isinstance(
        journal["backend"]["xla_compile_cache"], str
    )
    _assert_checkers_pass(tmp_path / "runs")
    heartbeat = json.loads((run_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert heartbeat["status"] == "done"
    assert heartbeat["phase"]


def test_eval_roles_input_error_leaves_terminal_journal(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "probe"
    code = eval_roles.main(
        [
            "--golden",
            str(tmp_path / "missing.jsonl"),
            "--roles",
            "r9",
            "--n",
            "1",
            "--out",
            str(run_dir / "acceptance.json"),
        ]
    )
    assert code == 2
    journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
    assert journal["status"] == "failed"
    assert "input_error" in journal["reason"]
    _assert_checkers_pass(tmp_path / "runs")


def test_eval_roles_run_dir_overrides_out_location(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "probe"
    out_dir = tmp_path / "artifacts"
    golden_path, stub_path = _golden(tmp_path)
    code = eval_roles.main(
        [
            "--golden",
            str(golden_path),
            "--roles",
            "r9",
            "--n",
            "1",
            "--out",
            str(out_dir / "acceptance.json"),
            "--run-dir",
            str(run_dir),
            "--stub-responses",
            str(stub_path),
        ]
    )
    assert code == 0
    assert (run_dir / "journal.json").is_file()
    assert not (out_dir / "journal.json").exists()
    _assert_checkers_pass(tmp_path / "runs")


# --------------------------------------------------------------------------- #
# run_rl_roles: журнал прогона
# --------------------------------------------------------------------------- #


def _rl_train(tmp: Path) -> Path:
    record = {
        "id": "r9-1",
        "role": "R9",
        "messages": [
            {"role": "user", "content": "Отчёт по журналу: []"},
            {
                "role": "assistant",
                "content": json.dumps(_r9_answer(), ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": "complete"},
        },
    }
    return _write_jsonl(tmp / "train.jsonl", [record])


def test_run_rl_roles_writes_terminal_journal_valid_for_both_guards(
    tmp_path: Path,
) -> None:
    args = rl.parse_args(
        [
            "--train",
            str(_rl_train(tmp_path)),
            "--repo-root",
            str(tmp_path),
            "--out",
            "out",
            "--provider",
            "zero",
            "--preflight-gate",
            "off",
            "--steps",
            "1",
            "--prompts-per-step",
            "1",
            "--group-size",
            "1",
        ]
    )
    journal, code = rl.run_stage(args)
    assert code == 0
    run_journal_path = tmp_path / "out" / "journal.json"
    payload = json.loads(run_journal_path.read_text(encoding="utf-8"))
    assert payload["tool"] == "run_rl_roles"
    assert payload["status"] == "not_measured"
    assert payload["reason"].startswith("stage_status=no_viable_groups")
    assert payload["stage_journal"] == "out/stage-journal.json"
    assert (tmp_path / "out" / "stage-journal.json").is_file()
    _assert_checkers_pass(tmp_path)


def test_run_rl_roles_run_dir_override(tmp_path: Path) -> None:
    args = rl.parse_args(
        [
            "--train",
            str(_rl_train(tmp_path)),
            "--repo-root",
            str(tmp_path),
            "--out",
            "out",
            "--run-dir",
            "journals/probe",
            "--provider",
            "zero",
            "--preflight-gate",
            "off",
            "--steps",
            "1",
            "--prompts-per-step",
            "1",
            "--group-size",
            "1",
        ]
    )
    journal, code = rl.run_stage(args)
    assert code == 0
    assert (tmp_path / "journals" / "probe" / "journal.json").is_file()
    assert not (tmp_path / "out" / "journal.json").exists()
    assert (tmp_path / "out" / "stage-journal.json").is_file()
    _assert_checkers_pass(tmp_path / "journals")


# --------------------------------------------------------------------------- #
# XLA-блок и терминальный словарь
# --------------------------------------------------------------------------- #


def test_env_block_declares_facts_not_intentions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "XLA_FLAGS",
        "JAX_COMPILATION_CACHE_DIR",
        "JAX_PERSISTENT_CACHE_DIR",
        "AXIOM_MEM_CAP_GIB",
    ):
        monkeypatch.delenv(name, raising=False)
    block = run_journal.env_block()
    assert block["declared"] is False
    assert block["xla_mem_fraction"] is None
    assert block["xla_mem_fraction_declared"] is False
    assert block["xla_preallocate"] is True  # дефолт JAX, но...
    assert block["xla_preallocate_declared"] is False  # ...не выдан за пин
    assert block["xla_preallocate_source"] == "jax_default"
    assert block["xla_autotune_source"] == "jax_default"
    assert block["xla_compile_cache"] is False
    assert block["xla_compile_cache_declared"] is False

    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/tmp/jax-cache")
    monkeypatch.setenv("AXIOM_MEM_CAP_GIB", "32")
    block = run_journal.env_block()
    assert block["declared"] is True
    assert block["xla_mem_fraction"] == 0.25
    assert block["xla_preallocate"] is False
    assert block["xla_autotune_level"] == 0
    assert block["xla_compile_cache"] == "/tmp/jax-cache"
    assert block["mem_cap_gib"] == 32.0
    # Стражи принимают блок как есть (full XLA-пин, terminal-статус).
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "journal.json").write_text(
        json.dumps(
            {
                "schema": run_journal.SCHEMA,
                "status": run_journal.STATUS_COMPLETED,
                "backend": block,
            }
        ),
        encoding="utf-8",
    )
    assert check_run_env_pin.run(tmp_path)["status"] == "pass"
    assert check_run_heartbeat.run(tmp_path)["status"] == "pass"


def test_unknown_status_is_failed_fail_closed(tmp_path: Path) -> None:
    journal = run_journal.RunJournal(tmp_path / "run", tool="probe")
    journal.start("start")
    journal.finish("выдуманный_успех")
    payload = json.loads((tmp_path / "run" / "journal.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["warnings"]


@pytest.mark.parametrize(
    "status",
    ["completed", "failed", "not_measured", "stopped_no_delta"],
)
def test_terminal_status_vocabulary(status: str) -> None:
    assert run_journal.is_terminal(status)
    assert check_run_heartbeat.is_terminal(status)


def test_non_terminal_status_requires_heartbeat() -> None:
    assert not run_journal.is_terminal("running")
    assert not check_run_heartbeat.is_terminal("running")
