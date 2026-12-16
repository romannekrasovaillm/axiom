#!/usr/bin/env python3
"""Тесты finding-42 (контракт рецепта финального SFT) и finding-43 (sha/n fail-fast в read_rows).

  pytest training/test_final_recipe_and_manifest.py -q
  (в песочнице без pytest — вызывать test_*-функции напрямую локальным runner'ом)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data_manifest_guard as DMG  # noqa: E402
import final_recipe_check as FRC  # noqa: E402

STATE = HERE / "results" / "ax199_abstain_final.json"
WATCHER = HERE / "watch_spark_then_sft.sh"


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- finding-42: контракт рецепта финала ----------
def test_final_state_contract_and_watcher():
    d = json.loads(STATE.read_text(encoding="utf-8"))
    assert d["verdict"] != "STOP", "устаревший STOP не должен управлять финальной цепочкой"
    assert isinstance(d["recipe_extra_for_final"], list) and d["recipe_extra_for_final"]
    assert d["lr_schedule_for_final"] == "cosine"
    assert d["think_mix_for_final"] == 0.5
    assert "abstain_train_clean.jsonl" in d["recipe_extra_for_final"]
    # старая запись STOP сохранена в history (аудит решения)
    assert any(h.get("verdict") == "STOP" for h in d.get("history", []))
    rec, errs = FRC.parse_recipe(str(STATE), str(HERE / "data"), require_files=False)
    assert not errs, errs
    assert rec["LRS"] == "cosine" and rec["TMIX"] == "0.5"
    assert rec["EXTRA"] == ",".join(d["recipe_extra_for_final"])
    # watcher использует общий валидатор и fail-fast (не читает ключ с дефолтом const/пустой extra)
    w = WATCHER.read_text(encoding="utf-8")
    assert "final_recipe_check.py --require-files" in w
    assert "exit 4" in w
    assert "extra_for_final') or []" not in w  # старый молчаливый fallback убран


def test_final_recipe_check_fail_fast_cases():
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "extra.jsonl").write_text("{}\n", encoding="utf-8")
        base = {"recipe_extra_for_final": ["extra.jsonl"], "lr_schedule_for_final": "cosine", "think_mix_for_final": 0.5}
        _write(t / "ok.json", base)
        assert FRC.parse_recipe(str(t / "ok.json"), td, require_files=True)[1] == []
        # legacy-ключ extra_for_final
        legacy = dict(base); legacy["extra_for_final"] = legacy.pop("recipe_extra_for_final")
        _write(t / "legacy.json", legacy)
        assert FRC.parse_recipe(str(t / "legacy.json"), td)[0]["EXTRA"] == "extra.jsonl"
        # нет lr_schedule_for_final -> ошибка (не молчаливый const)
        bad = dict(base); bad.pop("lr_schedule_for_final")
        _write(t / "nolr.json", bad)
        errs = FRC.parse_recipe(str(t / "nolr.json"), td)[1]
        assert any("lr_schedule_for_final" in e for e in errs), errs
        # невалидное расписание
        bad = dict(base); bad["lr_schedule_for_final"] = "linear"
        _write(t / "badlr.json", bad)
        assert FRC.parse_recipe(str(t / "badlr.json"), td)[1]
        # STOP — устаревшее
        bad = dict(base); bad["verdict"] = "STOP"
        _write(t / "stop.json", bad)
        assert any("STOP" in e for e in FRC.parse_recipe(str(t / "stop.json"), td)[1])
        # пустой extra без recipe_is_base — ошибка; с recipe_is_base=true — ок
        bad = dict(base); bad["recipe_extra_for_final"] = []
        _write(t / "empty.json", bad)
        assert FRC.parse_recipe(str(t / "empty.json"), td)[1]
        bad["recipe_is_base"] = True
        _write(t / "base.json", bad)
        rec, errs = FRC.parse_recipe(str(t / "base.json"), td)
        assert not errs and rec["EXTRA"] == ""
        # отсутствующий файл данных ловится при require_files
        bad = dict(base); bad["recipe_extra_for_final"] = ["missing.jsonl"]
        _write(t / "miss.json", bad)
        assert not FRC.parse_recipe(str(t / "miss.json"), td)[1]
        assert any("missing.jsonl" in e for e in FRC.parse_recipe(str(t / "miss.json"), td, require_files=True)[1])


# ---------- finding-43: fail-fast sha256/row-count в DMG.read_rows ----------
def _toy_data_dir(root: Path) -> tuple[Path, bytes]:
    d = root / "data"
    d.mkdir()
    for f in ("sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl"):
        (d / f).write_text("", encoding="utf-8")
    row = {"id": "toy/1", "role": "r2_call", "prompt": "p", "target": "{}", "thought": ""}
    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    (d / "extra_toy.jsonl").write_bytes(raw)
    man = {"files": {"extra_toy.jsonl": {"n": 1, "sha256": hashlib.sha256(raw).hexdigest()}}}
    (d / "manifest_clean.json").write_text(json.dumps(man), encoding="utf-8")
    return d, raw


def test_read_rows_verifies_manifest_and_records_fingerprint():
    old_dir = DMG.DATA_DIR
    with tempfile.TemporaryDirectory() as td:
        d, raw = _toy_data_dir(Path(td))
        DMG.DATA_DIR = d
        try:
            rows = DMG.read_rows(("extra_toy.jsonl",))
            assert len(rows) == 1 and rows[0]["id"] == "toy/1"
            assert DMG.READ_FINGERPRINTS["extra_toy.jsonl"]["sha256"] == hashlib.sha256(raw).hexdigest()
            assert DMG.READ_FINGERPRINTS["extra_toy.jsonl"]["n"] == 1
        finally:
            DMG.DATA_DIR = old_dir


def test_read_rows_fail_fast_on_sha_and_count_mismatch():
    old_dir = DMG.DATA_DIR
    with tempfile.TemporaryDirectory() as td:
        d, raw = _toy_data_dir(Path(td))
        DMG.DATA_DIR = d
        try:
            # подмена содержимого — как инцидент r4_extra v1->v2 (3872 vs 3572)
            (d / "extra_toy.jsonl").write_bytes(raw.replace(b'"p"', b'"p2"'))
            try:
                DMG.read_rows(("extra_toy.jsonl",))
                raise AssertionError("ожидался RuntimeError sha256 mismatch")
            except RuntimeError as e:
                assert "manifest sha256 mismatch" in str(e)
            # вернули sha, но число строк в манифесте другое
            (d / "extra_toy.jsonl").write_bytes(raw)
            man = json.loads((d / "manifest_clean.json").read_text())
            man["files"]["extra_toy.jsonl"]["n"] = 2
            (d / "manifest_clean.json").write_text(json.dumps(man))
            try:
                DMG.read_rows(("extra_toy.jsonl",))
                raise AssertionError("ожидался RuntimeError row-count mismatch")
            except RuntimeError as e:
                assert "manifest row-count mismatch" in str(e)
        finally:
            DMG.DATA_DIR = old_dir


def test_read_rows_strict_manifest_flag():
    old_dir = DMG.DATA_DIR
    old_strict = os.environ.get("AXIOM_STRICT_MANIFEST")
    with tempfile.TemporaryDirectory() as td:
        d, _ = _toy_data_dir(Path(td))
        (d / "unlisted.jsonl").write_text('{"id":"u/1","role":"r2_call","prompt":"p","target":"{}"}\n', encoding="utf-8")
        DMG.DATA_DIR = d
        os.environ["AXIOM_STRICT_MANIFEST"] = "1"
        try:
            try:
                DMG.read_rows(("unlisted.jsonl",))
                raise AssertionError("ожидался RuntimeError no manifest entry")
            except RuntimeError as e:
                assert "no manifest entry" in str(e)
        finally:
            DMG.DATA_DIR = old_dir
            if old_strict is None:
                os.environ.pop("AXIOM_STRICT_MANIFEST", None)
            else:
                os.environ["AXIOM_STRICT_MANIFEST"] = old_strict


def test_base_clean_files_match_manifest_clean():
    """Фактические базовые clean-файлы в worktree сходятся с manifest_clean.json (после fix-18)."""
    old_dir = DMG.DATA_DIR
    DMG.DATA_DIR = HERE / "data"
    try:
        rows = DMG.read_rows(())
        assert len(rows) == 197 + 944 + 1694 == 2835
    finally:
        DMG.DATA_DIR = old_dir


# ---------- finding-44 (часть): манифест артефакта ----------
def test_artifact_manifest_required_fields_and_sha():
    import artifact_manifest as AM
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "run.pkl").write_bytes(b"weights-bytes")
        (t / "tok.json").write_text('{"vocab":1}', encoding="utf-8")
        (t / "cfg.json").write_text('{"hidden":768}', encoding="utf-8")
        dd = t / "data"; dd.mkdir()
        (dd / "manifest_clean.json").write_text('{"files":{}}', encoding="utf-8")
        res = {"ckpt": "/ckpt", "epochs": 2, "lr": 3e-4, "seed": 1337, "extra_data": ["a.jsonl"],
               "data_files": {"a.jsonl": {"sha256": "x" * 64, "n": 1}},
               "eval_after": {"n": 131, "acc": 0.9, "by_role": {"r2_call": "1/1"}, "rows": [{"big": "drop"}]}}
        mp, man = AM.write_artifact_manifest(t / "run.pkl", res, tokenizer_path=t / "tok.json",
                                             config_path=t / "cfg.json", data_dir=dd, extra=("a.jsonl",))
        assert mp.exists() and mp.name == "run.pkl.manifest.json"
        for k in AM.REQUIRED_MANIFEST_FIELDS:
            assert man.get(k), k
        assert man["weights_sha256"] == hashlib.sha256(b"weights-bytes").hexdigest()
        assert man["tokenizer_sha256"] == hashlib.sha256(b'{"vocab":1}').hexdigest()
        assert man["config_sha256"] == hashlib.sha256(b'{"hidden":768}').hexdigest()
        assert man["data_manifest_sha256"] and man["data_mix_id"].startswith("sft-A-turnkey:a.jsonl")
        assert man["eval_after"] == {"n": 131, "acc": 0.9, "by_role": {"r2_call": "1/1"}}  # rows не тащим
        assert json.loads(mp.read_text(encoding="utf-8"))["weights_sha256"] == man["weights_sha256"]
        try:
            AM.build_artifact_manifest(t / "missing.pkl", res, tokenizer_path=t / "tok.json",
                                       config_path=t / "cfg.json", data_dir=dd)
            raise AssertionError("ожидался FileNotFoundError")
        except FileNotFoundError:
            pass
