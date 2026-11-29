"""Тесты сравнимости эвал-артефактов и гейта ADR-084 §5.

Политика: одинаковые пины (значениями) — ``comparable``; другой чекпойнт,
golden или seed — ``not_comparable`` (exit 2).  В режиме ``ab`` чекпойнты
обязаны различаться; ADR-084 §5 принимает только рост ``status_match`` при
``json_valid`` не хуже, ``false_complete=0`` и ``invented_step_refs`` не хуже.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_eval_comparability as comparability  # noqa: E402

BASE_TREE = "834fe52e"
BASE_SHA = "a" * 64


def _report(
    *,
    tree_hash: str = BASE_TREE,
    ckpt_sha: str = BASE_SHA,
    step: int = 4000,
    golden_sha: str = "c" * 64,
    seed: int = 1337,
    json_valid: float = 0.973333,
    status_match: float = 0.946667,
    false_complete: int = 4,
    invented: int = 174,
    n: int = 150,
    measured_n: int = 150,
    errors: int = 0,
    acceptance_status: str = "FAIL",
    acceptance_eligible: bool = True,
) -> dict:
    return {
        "schema": "axiom-role-acceptance/1",
        "acceptance_status": acceptance_status,
        "acceptance_eligible": acceptance_eligible,
        "n": n,
        "n_min": 150,
        "requested_roles": ["R9"],
        "seed": seed,
        "pins": {
            "backend": "gpu",
            "precision": "highest",
            "determinism": "xla_gpu_deterministic_ops",
            "seed": seed,
            "temperature": 0.0,
            "decode_guard": "r9",
            "render": "compact-v1",
            "server_prompt_format": "tokens",
            "checkpoint": {
                "path": f"/models/step-{step}",
                "tree_hash": tree_hash,
                "sha256": ckpt_sha,
                "step": step,
            },
            "tokenizer_sha256": "b" * 64,
            "golden": {"sha256": golden_sha},
            "code_sha256": {"tools/eval_roles.py": "d" * 64},
        },
        "roles": {
            "R9": {
                "status": acceptance_status,
                "n": n,
                "measured_n": measured_n,
                "errors": errors,
                "json_valid": json_valid,
                "status_match": status_match,
                "false_complete": false_complete,
                "invented_step_refs": invented,
            }
        },
    }


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _run(
    tmp_path: Path,
    baseline: dict,
    candidate: dict,
    *extra: str,
) -> tuple[int, dict | None]:
    base_path = _write(tmp_path, "baseline.json", baseline)
    cand_path = _write(tmp_path, "candidate.json", candidate)
    out_path = tmp_path / "verdict.json"
    code = comparability.main(
        [
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_path),
            "--out",
            str(out_path),
            *extra,
        ]
    )
    report = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else None
    )
    return code, report


def test_identity_same_pins_is_comparable(tmp_path: Path) -> None:
    code, report = _run(tmp_path, _report(), _report(), "--mode", "identity")
    assert code == 0
    assert report is not None
    assert report["comparable"] is True
    assert report["verdict"] == "comparable"
    assert report["reasons"] == []


def test_identity_other_checkpoint_is_not_comparable(tmp_path: Path) -> None:
    code, report = _run(
        tmp_path,
        _report(),
        _report(tree_hash="deadbeef", ckpt_sha="e" * 64, step=10),
        "--mode",
        "identity",
    )
    assert code == 2
    assert report is not None
    assert report["comparable"] is False
    assert report["verdict"] == "not_comparable"
    assert any("checkpoint_mismatch" in item for item in report["reasons"])


def test_identity_other_golden_is_not_comparable(tmp_path: Path) -> None:
    code, report = _run(
        tmp_path,
        _report(),
        _report(golden_sha="f" * 64),
        "--mode",
        "identity",
    )
    assert code == 2
    assert report is not None
    assert any("field_mismatch:golden_sha256" in item for item in report["reasons"])


def test_identity_other_seed_is_not_comparable(tmp_path: Path) -> None:
    code, report = _run(
        tmp_path, _report(), _report(seed=7), "--mode", "identity"
    )
    assert code == 2
    assert report is not None
    assert any("field_mismatch:seed" in item for item in report["reasons"])


def test_ab_different_checkpoint_is_comparable(tmp_path: Path) -> None:
    code, report = _run(
        tmp_path,
        _report(),
        _report(tree_hash="aa11bb22", ckpt_sha="e" * 64, step=10),
        "--mode",
        "ab",
    )
    assert code == 0
    assert report is not None
    assert report["comparable"] is True
    assert report["checkpoint"]["same"] is False


def test_ab_same_checkpoint_is_not_comparable(tmp_path: Path) -> None:
    code, report = _run(tmp_path, _report(), _report(), "--mode", "ab")
    assert code == 2
    assert report is not None
    assert any("checkpoint_same" in item for item in report["reasons"])


def test_ab_missing_checkpoint_sha_is_not_comparable(tmp_path: Path) -> None:
    baseline = _report()
    candidate = _report(tree_hash="aa11bb22", step=10)
    candidate["pins"]["checkpoint"]["sha256"] = None
    code, report = _run(tmp_path, baseline, candidate, "--mode", "ab")
    assert code == 2
    assert report is not None
    assert any(
        "checkpoint_identity_incomplete" in item for item in report["reasons"]
    )


def test_not_measured_artifact_is_not_comparable(tmp_path: Path) -> None:
    baseline = _report()
    candidate = _report(
        tree_hash="aa11bb22", ckpt_sha="e" * 64, step=10,
        measured_n=32, errors=118, acceptance_status="NOT_MEASURED",
        acceptance_eligible=False,
    )
    code, report = _run(tmp_path, baseline, candidate, "--mode", "ab")
    assert code == 2
    assert report is not None
    assert any("not_measured:candidate" in item for item in report["reasons"])


def test_adr084_accept_when_all_criteria_hold(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        json_valid=0.98,
        status_match=0.96,
        false_complete=0,
        invented=120,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 0
    assert report is not None
    assert report["adr084"]["accepted"] is True
    assert report["verdict"] == "accept"
    assert all(check["passed"] for check in report["adr084"]["checks"])


def test_adr084_rejects_equal_status_match(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        json_valid=0.98,
        status_match=0.946667,
        false_complete=0,
        invented=120,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 1
    assert report is not None
    assert report["adr084"]["accepted"] is False
    assert report["verdict"] == "reject"
    failed = {
        check["name"]
        for check in report["adr084"]["checks"]
        if not check["passed"]
    }
    assert failed == {"status_match_strictly_higher"}


def test_adr084_rejects_false_complete(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        json_valid=0.98,
        status_match=0.96,
        false_complete=1,
        invented=120,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 1
    assert report is not None
    failed = {
        check["name"]
        for check in report["adr084"]["checks"]
        if not check["passed"]
    }
    assert "false_complete_zero" in failed


def test_adr084_rejects_more_invented_step_refs(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        json_valid=0.98,
        status_match=0.96,
        false_complete=0,
        invented=200,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 1
    assert report is not None
    failed = {
        check["name"]
        for check in report["adr084"]["checks"]
        if not check["passed"]
    }
    assert failed == {"invented_step_refs_not_worse"}


def test_adr084_rejects_lower_json_valid(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        json_valid=0.95,
        status_match=0.96,
        false_complete=0,
        invented=120,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 1
    assert report is not None
    failed = {
        check["name"]
        for check in report["adr084"]["checks"]
        if not check["passed"]
    }
    assert failed == {"json_valid_not_worse"}


def test_adr084_not_applicable_when_not_comparable(tmp_path: Path) -> None:
    candidate = _report(
        tree_hash="aa11bb22",
        ckpt_sha="e" * 64,
        step=10,
        golden_sha="f" * 64,
    )
    code, report = _run(
        tmp_path, _report(), candidate, "--mode", "ab", "--adr084"
    )
    assert code == 2
    assert report is not None
    assert report["adr084"]["evaluated"] is False
    assert report["verdict"] == "not_comparable"


def test_selftest_passes() -> None:
    assert comparability.main(["--selftest"]) == 0
