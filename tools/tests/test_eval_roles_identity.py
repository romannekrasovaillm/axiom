"""Тесты пинов идентичности чекпойнта в отчёте приёмки (LSN-ebf28aa5).

Отчёт обязан нести шаг и sha256 чекпойнта, sha256 токенизатора и раскладку —
значениями, а не только путями.  Поля необязательны для вердикта приёмки, но
их отсутствие делает артефакт непригодным для A/B-сравнения.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pins(tmp_path: Path, *extra: str) -> dict:
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id":"r9-1"}\n', encoding="utf-8")
    parser = eval_roles.build_parser()
    argv = [
        "--golden",
        str(golden),
        "--backend",
        "gpu",
        "--precision",
        "highest",
        "--determinism",
        "xla_gpu_deterministic_ops",
        "--ckpt-tree-hash",
        "834fe52e",
        "--decode-guard",
        "r9",
        *extra,
    ]
    args = parser.parse_args(argv)
    return eval_roles.build_pins(
        args, golden, _sha256(golden), args.seed, ["r9"]
    )


def _checkpoint(tmp_path: Path, name: str = "sft_step_4000") -> Path:
    ckpt = tmp_path / name
    ckpt.mkdir()
    (ckpt / "manifest.json").write_text(
        json.dumps({"checkpoint_hash": "834fe52e", "format": "orbax"}),
        encoding="utf-8",
    )
    return ckpt


def _tokenizer_dir(tmp_path: Path) -> Path:
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.model").write_bytes(b"tokenizer-bytes")
    return tokenizer


def test_identity_pins_from_checkpoint_and_tokenizer_files(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path)
    tokenizer = _tokenizer_dir(tmp_path)
    pins = _pins(
        tmp_path,
        "--ckpt",
        str(ckpt),
        "--tokenizer",
        str(tokenizer),
    )
    assert pins["checkpoint"]["tree_hash"] == "834fe52e"
    assert pins["checkpoint"]["sha256"] == _sha256(ckpt / "manifest.json")
    assert pins["checkpoint"]["step"] == 4000
    assert pins["tokenizer_sha256"] == _sha256(tokenizer / "tokenizer.model")
    assert pins["layout"] == {
        "prompt_version": "chat-v1",
        "prompt_format": "tokens",
        "render": "none",
        "render_max_chars": eval_roles.DEFAULT_RENDER_MAX_CHARS,
    }
    assert pins["identity"]["complete"] is True
    assert pins["identity"]["missing"] == []
    # Добавленные поля не меняют прежний вердикт полноты пинов.
    assert pins["complete"] is True


def test_identity_step_from_step_000123_directory(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, name="step-000123")
    pins = _pins(tmp_path, "--ckpt", str(ckpt))
    assert pins["checkpoint"]["step"] == 123
    assert pins["checkpoint"]["sha256"] == _sha256(ckpt / "manifest.json")


def test_identity_explicit_sha_and_step_override_path(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path, name="step-000123")
    pins = _pins(
        tmp_path,
        "--ckpt",
        str(ckpt),
        "--ckpt-sha256",
        "deadbeef",
        "--ckpt-step",
        "7",
        "--tokenizer-sha256",
        "cafebabe",
    )
    assert pins["checkpoint"]["sha256"] == "deadbeef"
    assert pins["checkpoint"]["step"] == 7
    assert pins["tokenizer_sha256"] == "cafebabe"
    assert pins["identity"]["complete"] is True


def test_identity_missing_checkpoint_sha_is_reported(tmp_path: Path) -> None:
    ckpt = tmp_path / "step-000010"
    ckpt.mkdir()
    tokenizer = _tokenizer_dir(tmp_path)
    pins = _pins(
        tmp_path,
        "--ckpt",
        str(ckpt),
        "--tokenizer",
        str(tokenizer),
    )
    assert pins["checkpoint"]["sha256"] is None
    assert pins["checkpoint"]["step"] == 10
    assert pins["identity"]["complete"] is False
    assert "checkpoint.sha256" in pins["identity"]["missing"]
    # Приёмочные пины (backend/precision/determinism/ckpt/tree_hash/tokenizer)
    # по-прежнему полны — отчёт остаётся замером, но не A/B-доказательством.
    assert pins["complete"] is True


def test_identity_tokenizer_file_is_hashed(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"single-file-tokenizer")
    pins = _pins(tmp_path, "--tokenizer", str(tokenizer))
    assert pins["tokenizer_sha256"] == _sha256(tokenizer)
    assert pins["identity"]["complete"] is False  # нет ckpt
    assert "checkpoint.path" in pins["identity"]["missing"]
