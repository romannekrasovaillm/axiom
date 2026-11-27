"""Тесты прибора «PPL без идентичности среза — не число» (``tools/check_ppl_identity.py``).

Сценарии (ТЗ на находку адверсариального ревью 27.11.2026):

* (а) корректный отчёт base/after с совпадающей идентичностью — PASS (exit 0);
* (б) base/after с разными ``n_texts`` — ``slice_mismatch``, exit 1;
* (в) отчёт без ``n_tokens`` — ``missing_identity``;
* (г) отчёт со словом «clean» без ``leak_check`` — ``clean_unsupported``;
* (д) пустой ``evidence/`` — exit 2 (не PASS);
* (е) ``.jsonl`` фактов датчиков не сканируются;
* (ж) нечитаемый JSON — находка, а не молчаливый пропуск.

Дополнительно закреплены: протокол-блок уровнем выше записи с числом её не
подменяет (так ``evidence/facts/axiom-evals-2026-11-27.json`` краснеет именно
``missing_identity``), подтверждение чистоты через ``leak_check.overlap_count``
и через ``leak_check.fact_ref`` на S-016 (с проверкой ПОСЛЕДНЕЙ записи), строгие
типы (bool не int), CLI-контракт ``--repo/--json/--quiet``.

Фикстуры синтетические (``tmp_path``): реальные ``evidence/**`` не трогаются.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_ppl_identity as ppl  # noqa: E402

TOOL = TOOLS_DIR / "check_ppl_identity.py"


# --------------------------------------------------------------------------- #
# Фикстуры
# --------------------------------------------------------------------------- #


def _identity(**overrides):
    """Полная идентичность среза одной стороны (base/after)."""
    values = {
        "holdout": "eval_holdout-v1.jsonl",
        "holdout_sha256": "2772e424efa9fbfa9f8f17c89e90dfd0cc2ed5f12b1731abc70c7aa139c76b57",
        "n_texts": 64,
        "n_tokens": 61781,
        "batch_size": 2,
        "add_bos": True,
    }
    values.update(overrides)
    return values


def _side(ppl_value, **overrides):
    """Запись с PPL-числом и идентичностью в одном объекте."""
    side = {"ppl": ppl_value}
    side.update(_identity(**overrides))
    return side


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _run(tmp_path: Path, data, name: str = "report.json"):
    _write_json(tmp_path / "evidence" / name, data)
    return ppl.check_repo(tmp_path)


def _codes(report) -> list[str]:
    return [finding["code"] for finding in report["findings"]]


def _write_facts(repo: Path, records: list[dict]) -> Path:
    path = repo / "evidence" / "facts" / "S-016.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return path


# --------------------------------------------------------------------------- #
# (а) Корректный отчёт base/after — PASS
# --------------------------------------------------------------------------- #


def test_matching_base_after_passes(tmp_path: Path):
    data = {"comparison": {"base": _side(203.53), "after": _side(410.20)}}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_PASS == 0
    assert report["schema"] == "axiom-ppl-identity/1"
    assert report["passed"] is True
    assert report["checked_files"] == 1
    assert report["findings"] == []


def test_single_ppl_with_identity_passes(tmp_path: Path):
    code, report = _run(tmp_path, {"block": _side(203.53)})
    assert code == ppl.EXIT_PASS
    assert report["findings"] == []


def test_holdout_name_alone_suffices(tmp_path: Path):
    side = _side(203.53)
    del side["holdout_sha256"]
    code, report = _run(tmp_path, {"block": side})
    assert code == ppl.EXIT_PASS
    assert report["findings"] == []


# --------------------------------------------------------------------------- #
# (б) Разные срезы у сторон — slice_mismatch
# --------------------------------------------------------------------------- #


def test_slice_mismatch_n_texts(tmp_path: Path):
    data = {"comparison": {"base": _side(203.53, n_texts=64), "after": _side(410.20, n_texts=20)}}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_FINDINGS == 1
    assert report["passed"] is False
    assert _codes(report) == ["slice_mismatch"]
    detail = report["findings"][0]["detail"]
    assert "n_texts" in detail
    assert "64" in detail and "20" in detail


def test_slice_mismatch_holdout_kind(tmp_path: Path):
    base = _side(1.0)
    del base["holdout_sha256"]  # пин только именем набора
    after = _side(2.0)
    del after["holdout"]  # пин только sha256 — другая природа идентичности
    code, report = _run(tmp_path, {"comparison": {"base": base, "after": after}})

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["slice_mismatch"]
    assert "holdout/holdout_sha256" in report["findings"][0]["detail"]


# --------------------------------------------------------------------------- #
# (в) Неполная идентичность — missing_identity
# --------------------------------------------------------------------------- #


def test_missing_n_tokens_is_missing_identity(tmp_path: Path):
    side = _side(203.53)
    del side["n_tokens"]
    code, report = _run(tmp_path, {"block": side})

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["missing_identity"]
    assert "n_tokens" in report["findings"][0]["detail"]


def test_bool_is_not_int(tmp_path: Path):
    """JSON true в n_texts или 1 в add_bos — не идентичность (строгие типы)."""
    data = {
        "a": _side(1.0, n_texts=True),
        "b": _side(2.0, add_bos=1),
    }
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["missing_identity"]
    detail = report["findings"][0]["detail"]
    assert "n_texts" in detail and "add_bos" in detail


def test_parent_protocol_block_does_not_substitute(tmp_path: Path):
    """Протокол-блок над base/after не засчитывается записям с числом.

    Так ``evidence/facts/axiom-evals-2026-11-27.json`` краснеет именно
    ``missing_identity``: у сторон нет holdout_sha256/n_tokens как полей.
    """
    data = {
        "ppl_holdout": {
            **_identity(n_texts=20, n_tokens=17257, batch_size=1),
            "base": {"ppl": 1190.709343445527},
            "after_sft_20_steps": {"ppl": 2607.4950229976516},
        }
    }
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["missing_identity"]
    detail = report["findings"][0]["detail"]
    assert "ppl_holdout.base" in detail
    assert "ppl_holdout.after_sft_20_steps" in detail


# --------------------------------------------------------------------------- #
# (г) Заявление о чистоте без подтверждения — clean_unsupported
# --------------------------------------------------------------------------- #


def test_clean_word_without_leak_check(tmp_path: Path):
    data = {"ppl_clean_holdout": {"base": _side(203.53), "after": _side(410.20)}}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["clean_unsupported"]
    assert "ppl_clean_holdout" in report["findings"][0]["detail"]


def test_russian_clean_word_triggers(tmp_path: Path):
    data = {"чистый_holdout": _side(203.53)}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["clean_unsupported"]


def test_clean_supported_by_overlap_count_zero(tmp_path: Path):
    data = {"ppl_clean_holdout": _side(203.53), "leak_check": {"overlap_count": 0}}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_PASS
    assert report["findings"] == []


def test_clean_supported_by_fact_ref(tmp_path: Path):
    repo = tmp_path
    _write_facts(
        repo,
        [
            {"fact": "overlap_count", "status": "ok", "value": 0},
            {"fact": "holdout_sha256", "status": "ok", "value": "b59195df"},
        ],
    )
    data = {
        "ppl_clean_holdout": _side(203.53),
        "leak_check": {"fact_ref": "evidence/facts/S-016.jsonl"},
    }
    code, report = _run(repo, data)

    assert code == ppl.EXIT_PASS
    assert report["findings"] == []


def test_fact_ref_uses_last_overlap_record(tmp_path: Path):
    """Последняя запись overlap_count решает: unverified после ok — не подтверждение."""
    repo = tmp_path
    _write_facts(
        repo,
        [
            {"fact": "overlap_count", "status": "ok", "value": 0},
            {"fact": "overlap_count", "status": "unverified", "value": None},
        ],
    )
    data = {
        "ppl_clean_holdout": _side(203.53),
        "leak_check": {"fact_ref": "evidence/facts/S-016.jsonl"},
    }
    code, report = _run(repo, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["clean_unsupported"]


def test_fact_ref_to_foreign_file_is_unsupported(tmp_path: Path):
    repo = tmp_path
    foreign = repo / "evidence" / "facts" / "S-999.jsonl"
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_text(
        json.dumps({"fact": "overlap_count", "status": "ok", "value": 0}) + "\n",
        encoding="utf-8",
    )
    data = {
        "ppl_clean_holdout": _side(203.53),
        "leak_check": {"fact_ref": "evidence/facts/S-999.jsonl"},
    }
    code, report = _run(repo, data)

    assert code == ppl.EXIT_FINDINGS
    assert _codes(report) == ["clean_unsupported"]


def test_axiom_evals_shape_is_red(tmp_path: Path):
    """Форма реального отчёта 27.11: и missing_identity, и clean_unsupported."""
    data = {
        "evals": {
            "ppl_clean_holdout": {
                "holdout": "~/gb10-shared/datasets/eval/eval_holdout-v1.jsonl (sha256 2772e424, 2 760 текстов; из них 20)",
                "n_texts": 20,
                "n_tokens": 17257,
                "add_bos": True,
                "batch_size": 1,
                "base": {"checkpoint": "feda38cc", "ppl": 1190.709343445527},
                "after_sft_20_steps": {"checkpoint": "d4fef175", "ppl": 2607.4950229976516},
            }
        }
    }
    code, report = _run(tmp_path, data, name="axiom-evals-2026-11-27.json")

    assert code == ppl.EXIT_FINDINGS
    assert sorted(_codes(report)) == ["clean_unsupported", "missing_identity"]
    assert report["findings"][0]["file"] == "evidence/axiom-evals-2026-11-27.json"


# --------------------------------------------------------------------------- #
# (д) Нечего проверять — exit 2 (не PASS)
# --------------------------------------------------------------------------- #


def test_empty_evidence_is_exit_2(tmp_path: Path):
    (tmp_path / "evidence").mkdir()
    code, report = ppl.check_repo(tmp_path)

    assert code == ppl.EXIT_CANNOT == 2
    assert report["passed"] is False
    assert report["checked_files"] == 0
    assert report["findings"] == []
    assert report["skipped"]


def test_missing_evidence_dir_is_exit_2(tmp_path: Path):
    code, report = ppl.check_repo(tmp_path)
    assert code == ppl.EXIT_CANNOT
    assert report["passed"] is False


def test_no_ppl_numbers_is_exit_2(tmp_path: Path):
    """JSON без PPL — «нечего проверять»: не PASS, а fail-closed код 2."""
    _write_json(tmp_path / "evidence" / "misc.json", {"schema": "x", "n": 1})
    code, report = ppl.check_repo(tmp_path)

    assert code == ppl.EXIT_CANNOT
    assert report["checked_files"] == 0
    assert report["passed"] is False


def test_non_numeric_ppl_is_skipped_not_finding(tmp_path: Path):
    """Честное «PPL не исполнен» (строка) — skipped, а не missing_identity."""
    data = {"evals": {"ppl": "не исполнен: нет .npy нужного токенизатора"}}
    code, report = _run(tmp_path, data)

    assert code == ppl.EXIT_CANNOT
    assert report["findings"] == []
    assert report["checked_files"] == 0
    assert report["skipped"][0]["file"] == "evidence/report.json"


# --------------------------------------------------------------------------- #
# (е) Записи датчиков .jsonl не сканируются
# --------------------------------------------------------------------------- #


def test_sensor_fact_jsonl_not_scanned(tmp_path: Path):
    _write_json(tmp_path / "evidence" / "ok.json", {"block": _side(1.0)})
    facts = tmp_path / "evidence" / "facts"
    facts.mkdir(parents=True)
    # Если бы сканировался — дал бы missing_identity: ppl без идентичности.
    (facts / "S-016.jsonl").write_text(json.dumps({"ppl": 999.0}) + "\n", encoding="utf-8")

    code, report = ppl.check_repo(tmp_path)

    assert code == ppl.EXIT_PASS
    assert report["checked_files"] == 1
    assert report["findings"] == []
    assert report["skipped"] == []


# --------------------------------------------------------------------------- #
# (ж) Нечитаемый JSON — находка, а не пропуск
# --------------------------------------------------------------------------- #


def test_unreadable_json_is_finding(tmp_path: Path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "broken.json").write_text("{не json", encoding="utf-8")

    code, report = ppl.check_repo(tmp_path)

    assert code == ppl.EXIT_FINDINGS
    assert report["passed"] is False
    assert len(report["findings"]) == 1
    assert report["findings"][0]["file"] == "evidence/broken.json"
    assert report["findings"][0]["code"] == "missing_identity"
    assert "не читается" in report["findings"][0]["detail"]


# --------------------------------------------------------------------------- #
# CLI-контракт
# --------------------------------------------------------------------------- #


def test_cli_json_quiet_and_exit_code(tmp_path: Path):
    _write_json(tmp_path / "evidence" / "bad.json", {"block": {"ppl": 1.0}})
    out = tmp_path / "out" / "ppl-identity.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--repo",
            str(tmp_path),
            "--json",
            str(out),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 1
    assert proc.stdout == ""
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == "axiom-ppl-identity/1"
    assert report["passed"] is False
    assert [finding["code"] for finding in report["findings"]] == ["missing_identity"]


def test_cli_pass_exit_zero(tmp_path: Path):
    _write_json(tmp_path / "evidence" / "ok.json", {"block": _side(1.0)})
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["passed"] is True
