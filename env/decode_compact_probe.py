#!/usr/bin/env python3
"""CPU-замер компактного guard-декода (миссия 2026-11-28, ADR-082 §2).

Что меряется **механически** (stdlib, без JAX/GPU/чекпоинта):

* сериализация golden-ответов R9: компактная (``separators=(",", ":")``) против
  прежней whitespace-терпимой (``", "``/``": "``); доля токенов — оценка
  ``len/4``, если не задан ``--tokenizer-dir``;
* приём golden-ответов грамматикой роли (``json_valid``/``schema_valid``);
* стресс из ``--stress`` вариантов «модель хочет пробелы и повторы»:
  прежнее правило (union no-repeat по всему префиксу + whitespace-терпимая
  грамматика) против текущего (грамматика выше бана, бан только в строке,
  компактная грамматика) — считается число ``grammar_deadlock``.

Модель на CPU **не измеряется**: на это нужен GB10 (AD-7), поэтому отчёт
несёт ``model_measured: false`` и точную команду прогона в ``gpu_command``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env import pocket_server  # noqa: E402

TOKEN_OFFSET = 16
EOS_ID = 0
VOCAB_SIZE = 400
DEFAULT_GOLDEN = (
    REPO_ROOT / "evidence" / "sft-r9-2026-11-28" / "raw-pairs-step1408.jsonl"
)
DEFAULT_N_REPEAT = 4


def _token_table() -> dict[int, bytes]:
    """Однобайтовые токены + eos: детерминированная таблица без чекпоинта."""
    return {TOKEN_OFFSET + byte: bytes((byte,)) for byte in range(256)}


def _index() -> "pocket_server._TokenIndex":
    global _CACHED_INDEX
    if _CACHED_INDEX is None:
        _CACHED_INDEX = pocket_server._TokenIndex(
            _token_table(),
            VOCAB_SIZE,
            EOS_ID,
            exclude_ids=frozenset({EOS_ID, 1, 2}),
        )
    return _CACHED_INDEX


_CACHED_INDEX: Optional["pocket_server._TokenIndex"] = None


def _ids(data: bytes) -> list[int]:
    return [TOKEN_OFFSET + byte for byte in data]


def _golden(path: Path) -> list[dict[str, Any]]:
    """Ожидаемые R9-объекты из двух форматов: raw-pairs (``expected``) и
    роль-записи ``axiom/role-sft-v1`` (``meta.expected``)."""
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected: list[dict[str, Any]] = []
    for row in rows:
        value = row.get("expected")
        if not isinstance(value, dict):
            meta = row.get("meta")
            value = meta.get("expected") if isinstance(meta, dict) else None
        if isinstance(value, dict):
            expected.append(value)
    if not expected:
        raise SystemExit(f"в {path} нет expected/meta.expected (R9-контракт)")
    return expected


def _structural_whitespace(text: str) -> list[str]:
    found: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in " \t\r\n":
            found.append(char)
    return found


def _space_after_separators(text: str, variant: int) -> str:
    """Вставить незначащий whitespace после ``:`` и ``,`` вне строк."""
    ws = (" ", "  ", "\t", "\n", "\r\n")[variant % 5]
    out: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        out.append(char)
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in ":," and variant % 3 != 0:
            out.append(ws)
    return "".join(out)


def _decode_compact(script: list[int], n_repeat: int) -> dict[str, Any]:
    grammar = pocket_server.RoleJsonGrammar("r9", _schema())
    decoder = pocket_server._RoleGuardDecoder(grammar, _index(), n_repeat)
    prompt = [7, 8]
    out: list[int] = []
    cursor = 0
    for _ in range(512):
        try:
            banned = decoder._banned(prompt + out, len(prompt))
        except pocket_server._GuardDeadlock:
            return {"deadlock": True, "text": _text(out), "accepting": False}
        nxt = _pick(script, cursor, banned)
        cursor = _next_cursor(script, cursor, banned)
        if nxt is None:
            return {"deadlock": False, "text": _text(out), "accepting": grammar.accepting}
        out.append(nxt)
    return {"deadlock": False, "text": _text(out), "accepting": grammar.accepting}


def _decode_legacy(script: list[int], n_repeat: int) -> dict[str, Any]:
    """Прежнее поведение до правки: whitespace-терпимая грамматика + union-бан."""
    grammar = pocket_server.RoleJsonGrammar("r9", _schema(), compact=False)
    prompt = [7, 8]
    out: list[int] = []
    cursor = 0
    for _ in range(512):
        allowed = grammar.allowed_ids(_index())
        banned = set(range(VOCAB_SIZE)) - set(allowed)
        if n_repeat >= 2:
            banned |= pocket_server._banned_next_tokens(
                prompt + out, n_repeat, VOCAB_SIZE
            )
        if len(banned) >= VOCAB_SIZE:
            return {"deadlock": True, "text": _text(out), "accepting": False}
        nxt = _pick(script, cursor, banned)
        cursor = _next_cursor(script, cursor, banned)
        if nxt is None:
            return {"deadlock": False, "text": _text(out), "accepting": grammar.accepting}
        if not grammar.feed(_token_table()[nxt]):
            return {
                "deadlock": False,
                "text": _text(out),
                "accepting": grammar.accepting,
                "violation": True,
            }
        out.append(nxt)
    return {"deadlock": False, "text": _text(out), "accepting": grammar.accepting}


def _pick(script: list[int], cursor: int, banned: set[int]) -> Optional[int]:
    for candidate in script[cursor:]:
        if candidate not in banned:
            return candidate
    return None


def _next_cursor(script: list[int], cursor: int, banned: set[int]) -> int:
    for offset, candidate in enumerate(script[cursor:]):
        if candidate not in banned:
            return cursor + offset + 1
    return len(script)


def _text(out: list[int]) -> str:
    return bytes(token - TOKEN_OFFSET for token in out).decode(
        "utf-8", errors="replace"
    )


def _schema() -> dict[str, Any]:
    path = REPO_ROOT / "docs" / "specs" / "role-sft-v1.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _tokens(text: str, tokenizer_path: Optional[Path]) -> tuple[int, str]:
    """(токенов, источник): реальный BPE, если задан файл, иначе len/4."""
    adapter = _tokenizer(tokenizer_path)
    if adapter is not None:
        return len(adapter.encode(text)), "tokenizer"
    return max(1, (len(text) + 3) // 4), "estimate_len4"


def _tokenizer(tokenizer_path: Optional[Path]):
    """Адаптер BPE по файлу ``tokenizer.json`` (пин сверяется вызывающим)."""
    global _CACHED_TOKENIZER
    if tokenizer_path is None or not tokenizer_path.is_file():
        return None
    if _CACHED_TOKENIZER is None:
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import build_sft_mix  # noqa: E402

        _CACHED_TOKENIZER = pocket_server._TokenizerAdapter(
            build_sft_mix.TokenizerV2(tokenizer_path), "probe"
        )
    return _CACHED_TOKENIZER


_CACHED_TOKENIZER = None
_CACHED_REAL_INDEX = None


def _real_index(adapter) -> "pocket_server._TokenIndex":
    global _CACHED_REAL_INDEX
    if _CACHED_REAL_INDEX is None:
        _CACHED_REAL_INDEX = pocket_server._TokenIndex(
            adapter.token_bytes(),
            int(adapter.vocab_size),
            int(adapter.eos_id),
            exclude_ids=frozenset(adapter._added_tokens) | {int(adapter.eos_id)},
        )
    return _CACHED_REAL_INDEX


def _reference_maskable(compact_texts: list[str], adapter) -> dict[str, Any]:
    """Каждый токен эталона допущен маской — на реальном словаре (48k)."""
    index = _real_index(adapter)
    schema = _schema()
    checked = 0
    for text in compact_texts:
        grammar = pocket_server.RoleJsonGrammar("r9", schema)
        for token_id in adapter.encode(text):
            if token_id not in grammar.allowed_ids(index):
                return {"ok": False, "blocked_token": int(token_id), "checked": checked}
            data = index.bytes_by_id.get(int(token_id))
            if data is None or not grammar.feed(data):
                return {"ok": False, "blocked_token": int(token_id), "checked": checked}
            checked += 1
        if not grammar.accepting:
            return {"ok": False, "blocked_token": None, "checked": checked}
    return {"ok": True, "checked": checked}


def _measure_serialization(golden: list[dict], tokenizer_path: Optional[Path]) -> dict:
    compact_rows: list[dict] = []
    spaced_rows: list[dict] = []
    compact_texts: list[str] = []
    schema = _schema()
    for expected in golden:
        compact = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
        spaced = json.dumps(expected, ensure_ascii=False)
        compact_texts.append(compact)
        grammar = pocket_server.RoleJsonGrammar("r9", schema)
        accepts = grammar.feed(compact.encode("utf-8")) and grammar.accepting
        compact_tokens, source = _tokens(compact, tokenizer_path)
        spaced_tokens, _ = _tokens(spaced, tokenizer_path)
        # Компактная грамматика обязана отвергнуть spaced-сериализацию.
        spaced_grammar = pocket_server.RoleJsonGrammar("r9", schema)
        spaced_rejected = not (
            spaced_grammar.feed(spaced.encode("utf-8")) and spaced_grammar.accepting
        )
        compact_rows.append(
            {
                "chars": len(compact),
                "tokens": compact_tokens,
                "schema_valid": bool(accepts and json.loads(compact) == expected),
                "structural_ws": len(_structural_whitespace(compact)),
                "spaced_rejected": spaced_rejected,
            }
        )
        spaced_rows.append(
            {
                "chars": len(spaced),
                "tokens": spaced_tokens,
                "structural_ws": len(_structural_whitespace(spaced)),
            }
        )
    adapter = _tokenizer(tokenizer_path)
    maskable = (
        _reference_maskable(compact_texts, adapter)
        if adapter is not None
        else {"ok": None, "checked": 0}
    )
    n = len(compact_rows)
    return {
        "n": n,
        "token_source": source,
        "reference_maskable_on_real_vocab": maskable,
        "spaced_all_rejected": all(row["spaced_rejected"] for row in compact_rows),
        "compact": {
            "json_valid": sum(1 for row in compact_rows if row["schema_valid"]) / n,
            "avg_tokens": sum(row["tokens"] for row in compact_rows) / n,
            "max_tokens": max(row["tokens"] for row in compact_rows),
            "structural_ws_chars": sum(row["structural_ws"] for row in compact_rows),
        },
        "spaced": {
            "avg_tokens": sum(row["tokens"] for row in spaced_rows) / n,
            "structural_ws_chars": sum(row["structural_ws"] for row in spaced_rows),
        },
    }


def _measure_stress(
    golden: list[dict], variants: int, n_repeat: int
) -> dict[str, Any]:
    legacy_deadlock = 0
    compact_deadlock = 0
    legacy_accepting = 0
    compact_accepting = 0
    compact_ws = 0
    for variant in range(variants):
        expected = golden[variant % len(golden)]
        compact = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
        script = _ids(_space_after_separators(compact, variant).encode("utf-8"))
        legacy = _decode_legacy(script, n_repeat)
        new = _decode_compact(script, n_repeat)
        legacy_deadlock += int(legacy["deadlock"])
        compact_deadlock += int(new["deadlock"])
        legacy_accepting += int(bool(legacy["accepting"]))
        compact_accepting += int(bool(new["accepting"]))
        compact_ws += len(_structural_whitespace(new["text"]))
    return {
        "variants": variants,
        "n_repeat_ngram": n_repeat,
        "legacy_grammar_deadlock": legacy_deadlock,
        "compact_grammar_deadlock": compact_deadlock,
        "legacy_accepting": legacy_accepting,
        "compact_accepting": compact_accepting,
        "compact_structural_ws_chars": compact_ws,
    }


def build_report(
    golden_path: Path, variants: int, tokenizer_path: Optional[Path] = None
) -> dict[str, Any]:
    golden = _golden(golden_path)
    serialization = _measure_serialization(golden, tokenizer_path)
    stress = _measure_stress(golden, variants, DEFAULT_N_REPEAT)
    tokenizer_info: dict[str, Any] = {"path": None, "sha256": None}
    if tokenizer_path is not None and tokenizer_path.is_file():
        import hashlib

        tokenizer_info = {
            "path": str(tokenizer_path),
            "sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "note": "пин сверяем с evidence/sft-v1-2026-11-26/stage-journal.json#/tokenizer.hash",
        }
    return {
        "schema": "axiom/decode-compact-probe/1",
        "subject": "decoder_stack_cpu",
        "model_measured": False,
        "gpu_used": False,
        "gpu_note": "прогон на GB10 запрещён (AD-7: sft-r9-v2d); "
        "модельные числа — только после освобождения GPU",
        "golden": {
            "path": str(golden_path),
            "n": serialization["n"],
            "note": "n=50 требует ~/gb10-shared/datasets/roles/roles-v1-s1337 "
            "(на CPU-хосте нет); это частичный замер",
        },
        "tokenizer": tokenizer_info,
        "serialization": serialization,
        "stress": stress,
        "verdict": {
            "compact_json_valid": serialization["compact"]["json_valid"],
            "grammar_deadlock": stress["compact_grammar_deadlock"],
            "avg_tokens": serialization["compact"]["avg_tokens"],
            "within_120_tokens": serialization["compact"]["avg_tokens"] <= 120,
        },
        "gpu_command": {
            "server": "python3 env/pocket_server.py --config-path net/config-arch195m.json "
            "--ckpt ~/gb10-shared/checkpoints/sft-checkpoints/<step> "
            "--tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer "
            "--decode-guard r9 --no-repeat-ngram 4 --prompt-format tokens --port 8098",
            "eval": "python3 tools/eval_roles.py --base-url http://127.0.0.1:8098 "
            "--golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl "
            "--roles r9 --n 50 --out ~/gb10-shared/runs/<run>/eval-r9-50.json",
        },
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--stress", type=int, default=200)
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="tokenizer.json (tokenizers-json/v1), напр. "
        ".scratch/pipeline-v6/tok48k/variantB/tokenizer.json — пин 03277bf1…",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="каталог с tokenizer.model (пиннутый ~/gb10-shared/.../tokenizer)",
    )
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args(argv)
    if args.tokenizer:
        tokenizer_path: Optional[Path] = Path(args.tokenizer)
    elif args.tokenizer_dir:
        tokenizer_path = Path(args.tokenizer_dir) / "tokenizer.model"
    else:
        tokenizer_path = None
    report = build_report(Path(args.golden), int(args.stress), tokenizer_path)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_path:
        Path(args.json_path).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
