"""Тесты ``tools/build_r9_oracle_sft.py`` — SFT R9 на оракульных контрактах (W2-12).

Проверяется (предмет — поведение, не проза):

* цель — минимальный оракульный контракт: та же функция, что у контрольной
  ноги ADR-086 (``teacher_think.minimal_r9_contract`` — один объект функции),
  компактный JSON, ``meta.expected`` — его разбор;
* оракул — по видимому журналу: обрезанный compact-рендер с скрытым провалом
  даёт статус по показанным строкам, расхват с исходной меткой считается;
* префикс побайтно как у v2d: ``system``/``user`` не меняются, порядок ключей
  ассистента сохранён; при наличии ``jax`` — токен-в-токен на настоящей
  ``net.data.message_token_mask`` (раскладка chat-v1);
* AD-12: пересечение с golden по ``id`` — отказ до записи; без golden
  ``verify`` FAIL (``not_checked`` — не успех);
* манифест: sha256 входов/выходов, распределения, арифметика счётчиков;
* детерминизм: две сборки побайтно одинаковы; порядок ``--input`` не влияет;
* порча одного байта в train/ids/manifest — ``verify`` FAIL; подмена цели с
  пересчитанным sha — FAIL по пересчёту контракта;
* вход: сырой — отказ без ``--allow-raw``; golden-запись во входе — отказ;
  дубль ``id`` считается, конфликт ``id`` — отказ; дедуп по входу — флагом;
* ``audit``: потолок ``status_match`` по видимому журналу.

Стиль — ``unittest.TestCase``: файл идёт и под pytest, и под
``python -m unittest`` в окружении без pytest (только stdlib).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_r9_oracle_sft as bs  # noqa: E402
import build_role_sft as role_sft  # noqa: E402
import role_render  # noqa: E402
import teacher_think  # noqa: E402

TOOL = TOOLS_DIR / "build_r9_oracle_sft.py"
SEED = 1337


# --------------------------------------------------------------------------- #
# Фикстуры: записи настоящим генератором (тот же код-путь, что у train v2d)
# --------------------------------------------------------------------------- #


def small_journal() -> role_sft.Journal:
    return role_sft.Journal(
        source="evidence/x/y.json",
        steps=(
            {"step": "prepare", "status": "executed", "exit_code": 0},
            {"step": "build", "status": "failed", "exit_code": 2},
            {"step": "test", "status": "executed", "exit_code": 0},
        ),
    )


def wide_journal(n: int = 60) -> role_sft.Journal:
    """60 исполненных шагов: окно не влезает в потолок compact-v1 (1200 симв.)."""
    return role_sft.Journal(
        source="evidence/x/wide.json",
        steps=tuple(
            {"step": f"step-{index:03d}", "status": "executed", "exit_code": 0}
            for index in range(n)
        ),
    )


def compact_record(
    journal: role_sft.Journal, variant: str, attempt: int
) -> dict[str, Any]:
    """R9-запись → ``meta.split=train`` → рендер ``render_train_prompt`` (как v2d)."""
    record = role_sft._make_r9_record(journal, variant, attempt, SEED)
    record["meta"]["split"] = "train"
    role_sft.render_train_prompt([record])
    return record


def truncated_record() -> dict[str, Any]:
    """Метка blocked, но провал скрыт рендером: видимый оракул — complete."""
    record = compact_record(wide_journal(), "blocked", 102)
    assert record["meta"]["expected"]["status"] == "blocked"
    assert role_render.is_truncated(bs.user_text(record))
    assert bs.visible_oracle_status(record) == "complete"
    return record


def conflicting_pair() -> list[dict[str, Any]]:
    """Одинаковый compact-вход, разные исходные метки (как F-DA-11 в данных v1)."""
    first = compact_record(wide_journal(), "complete", 102)
    second = compact_record(wide_journal(), "partial", 103)
    assert bs.record_input_key(first) == bs.record_input_key(second)
    assert first["meta"]["expected"]["status"] == "complete"
    assert second["meta"]["expected"]["status"] == "partial"
    return [first, second]


def four_records() -> list[dict[str, Any]]:
    return [
        compact_record(small_journal(), variant, 3)
        for variant in ("complete", "partial", "blocked", "hard_negative")
    ]


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def golden_with(path: Path, ids: Sequence[str]) -> Path:
    """Минимальный golden-файл: достаточно ``id`` для проверки пересечения."""
    write_jsonl(
        path,
        [
            {
                "id": record_id,
                "role": "R9",
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "a"},
                ],
                "meta": {"split": "golden"},
            }
            for record_id in ids
        ],
    )
    return path


def run_cli(*argv: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(TOOL), *argv],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(CASE_DIR),
    )


def build_ns(
    inputs: Sequence[Path],
    out_dir: Path,
    *,
    golden: Optional[Sequence[Path]] = None,
    **flags: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        input=[str(path) for path in inputs],
        out_dir=str(out_dir),
        golden=[str(path) for path in golden] if golden else None,
        tokenizer=flags.pop("tokenizer", None),
        seq_len=flags.pop("seq_len", bs.DEFAULT_SEQ_LEN),
        allow_raw=flags.pop("allow_raw", False),
        dedup_inputs=flags.pop("dedup_inputs", False),
        license=flags.pop("license", None),
        **flags,
    )


def verify_ns(out_dir: Path, *, golden: Optional[Sequence[Path]] = None) -> SimpleNamespace:
    return SimpleNamespace(
        dir=str(out_dir),
        golden=[str(path) for path in golden] if golden else None,
    )


def replace_bytes(path: Path, pattern: bytes, replacement: bytes) -> None:
    """Заменить первое вхождение ``pattern`` на ``replacement``.

    Цель записи — JSON-строка внутри записи, поэтому в файле её кавычки
    экранированы: шаблон ``\\"status\\":\\"complete\\"`` адресует именно
    цель, а ``"status":"complete"`` — вложенный объект ``meta.expected``.
    """
    payload = bytearray(path.read_bytes())
    index = payload.find(pattern)
    assert index >= 0, f"{pattern!r} не найдено в {path.name}"
    payload[index : index + len(pattern)] = replacement
    path.write_bytes(bytes(payload))


def swap_bytes(path: Path, pattern: bytes, replacement: bytes) -> None:
    """Порча одного байта: ``pattern`` и ``replacement`` одной длины."""
    assert len(pattern) == len(replacement), (pattern, replacement)
    replace_bytes(path, pattern, replacement)


def failing(report: dict[str, Any]) -> list[str]:
    return [item["name"] for item in report["checks"] if not item["ok"]]


# --------------------------------------------------------------------------- #
# Цель: минимальный оракульный контракт
# --------------------------------------------------------------------------- #


class TestTarget(unittest.TestCase):
    def test_target_is_minimal_oracle_contract_for_all_variants(self) -> None:
        literals = {
            "complete": '{"status":"complete","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}',
            "partial": '{"status":"partial","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}',
            "blocked": '{"status":"blocked","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}',
        }
        for record in four_records():
            with self.subTest(variant=record["meta"].get("notes") or "plain"):
                new = bs.oracle_record(record)
                status = bs.visible_oracle_status(record)
                content = bs.assistant_message(new)["content"]
                self.assertEqual(content, literals[status])
                self.assertEqual(content, teacher_think.minimal_r9_contract(status))
                # компактный JSON: нет пробела после ':' и ','
                self.assertNotRegex(content, r"[:,] ")
                self.assertEqual(new["meta"]["expected"], json.loads(content))
                # исходная цель несла шаблонные фразы со step:-ссылками — их нет
                self.assertNotIn("step:", content)
                self.assertIn("step:", bs.assistant_message(record)["content"])
                self.assertEqual(bs.assistant_message(new)["assistant_mask"], 1)

    def test_oracle_functions_are_shared_objects_not_copies(self) -> None:
        self.assertIs(bs.minimal_r9_contract, teacher_think.minimal_r9_contract)
        self.assertIs(
            bs.minimal_r9_contract, bs.role_think_sft.teacher_think.minimal_r9_contract
        )
        self.assertIs(bs.oracle_status, role_sft.oracle_status)
        self.assertIs(bs.journal_steps, teacher_think.journal_steps)
        self.assertIs(bs.render_compact, role_render.render_compact)

    def test_builder_does_not_serialize_contract_itself(self) -> None:
        """В модуле нет собственного словаря контракта (только вызов функции)."""
        tree = ast.parse(TOOL.read_text(encoding="utf-8"))
        dict_keys = [
            key.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
        ]
        self.assertNotIn("conflicts_with_prior_decisions", dict_keys)


# --------------------------------------------------------------------------- #
# Префикс: побайтов как у v2d-обучения
# --------------------------------------------------------------------------- #


class TestPrefixIdentity(unittest.TestCase):
    def test_system_user_bytes_and_key_order_identical_to_source(self) -> None:
        for record in four_records() + [truncated_record()]:
            with self.subTest(record=record["id"]):
                new = bs.oracle_record(record)
                for index in (0, 1):
                    self.assertEqual(new["messages"][index], record["messages"][index])
                    self.assertEqual(
                        json.dumps(new["messages"][index], ensure_ascii=False),
                        json.dumps(record["messages"][index], ensure_ascii=False),
                    )
                self.assertEqual(
                    list(new["messages"][2].keys()),
                    list(record["messages"][2].keys()),
                )
                self.assertEqual(new["id"], record["id"])
                self.assertEqual(new["role"], record["role"])
                self.assertEqual(bs.prefix_bytes(new), bs.prefix_bytes(record))
                self.assertEqual(bs.prefix_pieces(new), bs.prefix_pieces(record))
                self.assertTrue(bs.is_compact_fixed_point(new))

    def test_prefix_bytes_follow_chat_v1_turn_format(self) -> None:
        record = compact_record(small_journal(), "complete", 3)
        pieces = bs.prefix_pieces(record)
        self.assertEqual(
            [kind for kind, _ in pieces],
            ["marker", "content", "eos", "marker", "content", "eos", "marker"],
        )
        self.assertEqual(pieces[0][1], "<|system|>")
        self.assertEqual(pieces[3][1], "<|user|>")
        self.assertEqual(pieces[6][1], "<|assistant|>")
        self.assertEqual(pieces[1][1], record["messages"][0]["content"])
        self.assertEqual(pieces[4][1], record["messages"][1]["content"])

    def test_token_prefix_identical_under_message_token_mask(self) -> None:
        """Настоящая ``net.data.message_token_mask`` (нужен jax): префикс токен-в-токен."""
        if not _jax_available():
            self.skipTest("jax недоступен: токен-уровень проверяется в venv кейса")
        import jax.numpy as jnp  # noqa: F401
        from net.data import message_token_mask, pack_sequence_masked

        class ByteTokenizer:
            """Детерминированный byte-level заглушка-токенизатор (id ≥ 3)."""

            def encode(self, text: str) -> list[int]:
                return [3 + byte for byte in text.encode("utf-8")]

        tokenizer = ByteTokenizer()
        for record in four_records() + [truncated_record()]:
            with self.subTest(record=record["id"]):
                new = bs.oracle_record(record)
                ids_src, mask_src = message_token_mask(tokenizer, record["messages"])
                ids_new, mask_new = message_token_mask(tokenizer, new["messages"])
                marker = tokenizer.encode("<|assistant|>")
                cut = _find_subsequence(ids_src, marker)
                self.assertGreater(cut, 0)
                self.assertEqual(ids_src[: cut + len(marker)], ids_new[: cut + len(marker)])
                self.assertEqual(mask_src[:cut], mask_new[:cut])
                self.assertEqual(mask_src[:cut], [0] * cut)
                # различие — только в содержимом ассистента (цель короче)
                self.assertLess(len(ids_new), len(ids_src))
                self.assertEqual(1, mask_new[-1])  # EOS хода ассистента в лоссе
                for seq_len in (bs.DEFAULT_SEQ_LEN, 1024):
                    inputs_a, labels_a, mask_a = pack_sequence_masked(ids_src, mask_src, seq_len)
                    inputs_b, labels_b, mask_b = pack_sequence_masked(ids_new, mask_new, seq_len)
                    visible = min(cut + len(marker), seq_len - 2)
                    self.assertEqual(
                        [int(x) for x in inputs_a[:visible]],
                        [int(x) for x in inputs_b[:visible]],
                    )


def _jax_available() -> bool:
    try:
        import jax  # noqa: F401
    except Exception:
        return False
    return True


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> int:
    size = len(needle)
    for index in range(len(haystack) - size + 1):
        if list(haystack[index : index + size]) == list(needle):
            return index
    return -1


# --------------------------------------------------------------------------- #
# Оракул по видимому журналу
# --------------------------------------------------------------------------- #


class TestOracleScope(unittest.TestCase):
    def test_truncated_record_gets_status_of_visible_rows(self) -> None:
        record = truncated_record()
        new = bs.oracle_record(record)
        self.assertEqual(bs.assistant_message(new)["content"], '{"status":"complete","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}')
        self.assertTrue(new["meta"]["oracle_sft"]["visible_truncated"])
        self.assertEqual(new["meta"]["oracle_sft"]["source_status"], "blocked")
        # до рендера (JSON-журнал) оракул совпадает с меткой: раскол вносит рендер
        raw = role_sft._make_r9_record(wide_journal(), "blocked", 102, SEED)
        self.assertEqual(bs.visible_oracle_status(raw), "blocked")

    def test_label_flip_counted_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", [truncated_record()])
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            flips = manifest["label_flips_vs_source"]
            self.assertEqual(flips["count"], 1)
            self.assertEqual(flips["by_pair"], {"blocked->complete": 1})
            self.assertEqual(flips["in_truncated"], 1)
            self.assertEqual(flips["in_untruncated"], 0)
            self.assertEqual(manifest["truncated_records"], 1)
            self.assertNotIn("шум меток источника", " ".join(manifest["warnings"]))

    def test_identical_inputs_get_identical_targets_and_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = conflicting_pair()
            write_jsonl(root / "in.jsonl", pair)
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertEqual(manifest["n"], 2)
            lines = (root / "set" / bs.TRAIN_FILE).read_text(encoding="utf-8").splitlines()
            targets = {
                json.loads(line)["messages"][2]["content"] for line in lines
            }
            self.assertEqual(len(targets), 1)
            groups = manifest["input_groups"]
            self.assertEqual(groups["groups"], 1)
            self.assertEqual(groups["extra_records"], 1)
            self.assertEqual(groups["conflicting_label_groups"], 1)
            self.assertEqual(groups["conflicting_label_records"], 2)
            self.assertEqual(manifest["label_flips_vs_source"]["by_pair"], {"partial->complete": 1})


# --------------------------------------------------------------------------- #
# AD-12: golden ∩ train
# --------------------------------------------------------------------------- #


class TestGolden(unittest.TestCase):
    def test_overlap_refused_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = four_records()
            write_jsonl(root / "in.jsonl", records)
            golden_with(root / "golden.jsonl", [records[1]["id"]])
            result = run_cli(
                "build", "--input", str(root / "in.jsonl"), "--golden",
                str(root / "golden.jsonl"), "--out-dir", str(root / "set"),
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("golden ∩ train ≠ 0", result.stderr)
            self.assertFalse((root / "set" / bs.TRAIN_FILE).exists())

    def test_without_golden_verify_fails_not_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", four_records())
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertEqual(manifest["golden_check"]["status"], "not_checked")
            report = bs.verify(verify_ns(root / "set"))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertIn("golden_intersection_ids_zero", failing(report))

    def test_with_golden_verify_passes_and_pins_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = four_records()
            write_jsonl(root / "in.jsonl", records)
            golden = golden_with(root / "golden.jsonl", ["r9-000000000000"])
            manifest = bs.build(
                build_ns([root / "in.jsonl"], root / "set", golden=[golden])
            )
            check = manifest["golden_check"]
            self.assertEqual(check["status"], "ok")
            self.assertEqual(check["intersection_ids"], 0)
            self.assertEqual(
                check["golden"][0]["sha256"],
                hashlib.sha256(golden.read_bytes()).hexdigest(),
            )
            self.assertEqual(check["golden_excluded"], 1)
            self.assertEqual(bs.verify(verify_ns(root / "set"))["verdict"], "PASS")
            self.assertEqual(
                bs.verify(verify_ns(root / "set", golden=[golden]))["verdict"], "PASS"
            )
            # ids-файл: по строке, по возрастанию — для независимой проверки
            ids = (root / "set" / bs.IDS_FILE).read_text(encoding="utf-8").split()
            self.assertEqual(ids, sorted(record["id"] for record in records))
            self.assertEqual(len(ids), manifest["n"])

    def test_verify_detects_overlap_introduced_later(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = four_records()
            write_jsonl(root / "in.jsonl", records)
            golden = golden_with(root / "golden.jsonl", ["r9-000000000000"])
            bs.build(build_ns([root / "in.jsonl"], root / "set", golden=[golden]))
            other = golden_with(root / "other.jsonl", [records[0]["id"]])
            report = bs.verify(verify_ns(root / "set", golden=[other]))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertIn("golden_intersection_ids_zero", failing(report))

    def test_verify_detects_changed_golden_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", four_records())
            golden = golden_with(root / "golden.jsonl", ["r9-000000000000"])
            bs.build(build_ns([root / "in.jsonl"], root / "set", golden=[golden]))
            golden_with(golden, ["r9-000000000000", "r9-000000000001"])
            report = bs.verify(verify_ns(root / "set"))
            self.assertEqual(report["verdict"], "FAIL")

    def test_golden_record_in_train_input_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = compact_record(small_journal(), "complete", 3)
            record["meta"]["split"] = "golden"
            write_jsonl(root / "in.jsonl", [record])
            with self.assertRaises(bs.BuildError) as ctx:
                bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertIn("AD-12", str(ctx.exception))


# --------------------------------------------------------------------------- #
# Манифест, детерминизм, счётчики
# --------------------------------------------------------------------------- #


class TestManifestAndDeterminism(unittest.TestCase):
    def test_manifest_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", four_records())
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertEqual(manifest["schema"], bs.MANIFEST_SCHEMA)
            self.assertEqual(manifest["recipe_ref"], "v2d")
            self.assertEqual(manifest["oracle"]["name"], "status_from_journal")
            self.assertEqual(manifest["oracle"]["contract"], "teacher_think.minimal_r9_contract")
            self.assertEqual(manifest["render"]["id"], role_render.RENDER_ID)
            self.assertEqual(manifest["n"], 4)
            self.assertEqual(
                manifest["status_distribution"],
                {"complete": 1, "partial": 1, "blocked": 2},
            )
            self.assertEqual(sum(manifest["status_distribution"].values()), manifest["n"])
            self.assertEqual(manifest["hard_negative"], 1)
            self.assertTrue(manifest["counts"]["arithmetic_ok"])
            self.assertEqual(
                manifest["inputs"][0]["sha256"],
                hashlib.sha256((root / "in.jsonl").read_bytes()).hexdigest(),
            )
            train = (root / "set" / bs.TRAIN_FILE).read_bytes()
            self.assertEqual(manifest["outputs"]["train"]["sha256"], hashlib.sha256(train).hexdigest())
            self.assertEqual(manifest["outputs"]["train"]["bytes"], len(train))
            self.assertNotIn("created_at", manifest)
            for record in map(json.loads, train.decode("utf-8").splitlines()):
                self.assertEqual(role_sft.validate_record(record), [])
            # манифест не содержит абсолютных домашних путей (C-054)
            text = json.dumps(manifest, ensure_ascii=False)
            self.assertNotIn(str(Path.home()), text)

    def test_two_builds_are_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", four_records() + [truncated_record()])
            first = bs.build(build_ns([root / "in.jsonl"], root / "a"))
            second = bs.build(build_ns([root / "in.jsonl"], root / "b"))
            self.assertEqual(first, second)
            for name in (bs.TRAIN_FILE, bs.IDS_FILE, bs.MANIFEST_FILE):
                self.assertEqual(
                    (root / "a" / name).read_bytes(), (root / "b" / name).read_bytes(), name
                )

    def test_input_order_does_not_matter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = four_records()
            write_jsonl(root / "a.jsonl", records[:2])
            write_jsonl(root / "b.jsonl", records[2:])
            bs.build(build_ns([root / "a.jsonl", root / "b.jsonl"], root / "ab"))
            bs.build(build_ns([root / "b.jsonl", root / "a.jsonl"], root / "ba"))
            for name in (bs.TRAIN_FILE, bs.IDS_FILE):
                self.assertEqual(
                    (root / "ab" / name).read_bytes(),
                    (root / "ba" / name).read_bytes(),
                    name,
                )
            left = json.loads((root / "ab" / bs.MANIFEST_FILE).read_text(encoding="utf-8"))
            right = json.loads((root / "ba" / bs.MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertEqual(left["outputs"], right["outputs"])
            self.assertEqual(left["n"], right["n"])
            self.assertEqual(
                {ref["sha256"] for ref in left["inputs"]},
                {ref["sha256"] for ref in right["inputs"]},
            )

    def test_duplicate_id_across_inputs_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = four_records()
            write_jsonl(root / "a.jsonl", records)
            write_jsonl(root / "b.jsonl", records)
            manifest = bs.build(build_ns([root / "a.jsonl", root / "b.jsonl"], root / "set"))
            self.assertEqual(manifest["n"], 4)
            self.assertEqual(manifest["counts"]["input_records"], 8)
            self.assertEqual(manifest["counts"]["skipped"]["duplicate_id"], 4)
            self.assertTrue(manifest["counts"]["arithmetic_ok"])

    def test_conflicting_id_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = compact_record(small_journal(), "complete", 3)
            other = json.loads(json.dumps(record))
            other["meta"]["source"] = "evidence/x/other.json"
            write_jsonl(root / "a.jsonl", [record])
            write_jsonl(root / "b.jsonl", [other])
            with self.assertRaises(bs.BuildError) as ctx:
                bs.build(build_ns([root / "a.jsonl", root / "b.jsonl"], root / "set"))
            self.assertIn("конфликт id", str(ctx.exception))

    def test_dedup_inputs_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = conflicting_pair()
            write_jsonl(root / "in.jsonl", pair)
            default = bs.build(build_ns([root / "in.jsonl"], root / "default"))
            self.assertEqual(default["n"], 2)
            self.assertFalse(default["dedup_inputs"])
            deduped = bs.build(
                build_ns([root / "in.jsonl"], root / "dedup", dedup_inputs=True)
            )
            self.assertEqual(deduped["n"], 1)
            self.assertEqual(deduped["counts"]["skipped"]["duplicate_input"], 1)
            kept = json.loads((root / "dedup" / bs.TRAIN_FILE).read_text(encoding="utf-8"))
            self.assertEqual(kept["id"], min(record["id"] for record in pair))

    def test_no_visible_journal_skipped_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = compact_record(small_journal(), "complete", 3)
            record["messages"][1]["content"] = "журнала в этом входе нет"
            write_jsonl(root / "in.jsonl", [record] + four_records())
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertEqual(manifest["n"], 4)
            self.assertEqual(manifest["counts"]["skipped"]["no_visible_journal"], 1)
            self.assertTrue(manifest["counts"]["arithmetic_ok"])
            self.assertTrue(any("no_visible_journal" in text for text in manifest["warnings"]))

    def test_other_role_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r2 = {
                "id": "r2-0123456789ab",
                "role": "R2",
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "null", "assistant_mask": 1},
                ],
                "meta": {
                    "source": "ledger",
                    "oracle": "keyword_baseline",
                    "role_contract": "axiom/role-sft-v1",
                    "split": "train",
                    "expected": None,
                },
            }
            self.assertEqual(role_sft.validate_record(r2), [])
            write_jsonl(root / "in.jsonl", [r2] + four_records())
            manifest = bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertEqual(manifest["counts"]["skipped"]["other_role"], 1)
            self.assertEqual(manifest["n"], 4)


# --------------------------------------------------------------------------- #
# verify: порча одного байта
# --------------------------------------------------------------------------- #


class TestVerifyCorruption(unittest.TestCase):
    def _built(self, root: Path) -> Path:
        write_jsonl(root / "in.jsonl", four_records())
        golden = golden_with(root / "golden.jsonl", ["r9-000000000000"])
        bs.build(build_ns([root / "in.jsonl"], root / "set", golden=[golden]))
        self.assertEqual(bs.verify(verify_ns(root / "set"))["verdict"], "PASS")
        return root / "set"

    def test_clean_build_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._built(Path(tmp))

    def test_one_byte_in_train_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            # один байт в цели (JSON остаётся валидным): ловят sha и пересчёт контракта
            swap_bytes(
                out / bs.TRAIN_FILE,
                b'\\"status\\":\\"complete\\"',
                b'\\"status\\":\\"compleXe\\"',
            )
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            names = failing(report)
            self.assertIn("train_sha256", names)
            self.assertIn("target_equals_minimal_oracle_contract", names)

    def test_tampered_target_with_refreshed_sha_fails(self) -> None:
        """Согласованная подмена цели и ``meta.expected`` + пересчитанные sha/bytes.

        Хеши сходятся, запись валидна по схеме, распределение в манифесте можно
        поправить — но цель больше не равна контракту оракула по видимому
        журналу: ловит только пересчёт контракта.
        """
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            train = out / bs.TRAIN_FILE
            replace_bytes(
                train,
                b'\\"status\\":\\"complete\\"',
                b'\\"status\\":\\"partial\\"',
            )
            payload = train.read_bytes()
            status = b'"status":"complete"'
            index = payload.find(status)
            self.assertGreaterEqual(index, 0)
            payload = (
                payload[:index] + b'"status":"partial"' + payload[index + len(status) :]
            )
            train.write_bytes(payload)
            manifest_path = out / bs.MANIFEST_FILE
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["outputs"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
            manifest["outputs"]["train"]["bytes"] = len(payload)
            manifest["status_distribution"] = {"complete": 0, "partial": 2, "blocked": 2}
            manifest_path.write_bytes(bs.dump_json(manifest))
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            # хеши, схема и распределение сходятся — остаётся только оракул
            self.assertEqual(failing(report), ["target_equals_minimal_oracle_contract"])

    def test_one_byte_in_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            swap_bytes(out / bs.MANIFEST_FILE, b'"recipe_ref": "v2d"', b'"recipe_ref": "v2e"')
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertEqual(failing(report), ["manifest_recipe_ref"])

    def test_one_byte_in_ids_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            ids = out / bs.IDS_FILE
            payload = bytearray(ids.read_bytes())
            payload[3] = ord("f") if payload[3] != ord("f") else ord("e")
            ids.write_bytes(bytes(payload))
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertTrue({"ids_sha256", "ids_match_records"} & set(failing(report)))

    def test_missing_ids_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            (out / bs.IDS_FILE).unlink()
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertIn("ids_readable", failing(report))

    def test_missing_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._built(Path(tmp))
            (out / bs.MANIFEST_FILE).unlink()
            report = bs.verify(verify_ns(out))
            self.assertEqual(report["verdict"], "FAIL")
            self.assertIn("manifest_readable", failing(report))


# --------------------------------------------------------------------------- #
# Режимы входа
# --------------------------------------------------------------------------- #


class TestInputModes(unittest.TestCase):
    def test_raw_input_refused_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = role_sft._make_r9_record(small_journal(), "complete", 3, SEED)
            raw["meta"]["split"] = "train"
            write_jsonl(root / "in.jsonl", [raw])
            with self.assertRaises(bs.BuildError) as ctx:
                bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertIn("compact-v1", str(ctx.exception))
            self.assertFalse((root / "set" / bs.TRAIN_FILE).exists())

    def test_allow_raw_renders_like_v2d_builder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = role_sft._make_r9_record(small_journal(), "blocked", 3, SEED)
            raw["meta"]["split"] = "train"
            reference = json.loads(json.dumps(raw))
            role_sft.render_train_prompt([reference])
            write_jsonl(root / "in.jsonl", [raw])
            manifest = bs.build(
                build_ns([root / "in.jsonl"], root / "set", allow_raw=True)
            )
            self.assertEqual(manifest["counts"]["rendered_now"], 1)
            self.assertEqual(manifest["render"]["input_mode"], "raw rendered by build_role_sft.render_train_prompt (--allow-raw)")
            built = json.loads((root / "set" / bs.TRAIN_FILE).read_text(encoding="utf-8"))
            self.assertEqual(built["messages"][1]["content"], reference["messages"][1]["content"])
            self.assertEqual(manifest["status_distribution"]["blocked"], 1)

    def test_wrong_shape_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = compact_record(small_journal(), "complete", 3)
            record["messages"].insert(0, {"role": "system", "content": "extra"})
            write_jsonl(root / "in.jsonl", [record])
            with self.assertRaises(bs.BuildError) as ctx:
                bs.build(build_ns([root / "in.jsonl"], root / "set"))
            self.assertIn("ходы", str(ctx.exception))


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #


class TestAudit(unittest.TestCase):
    def test_audit_reports_compact_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = role_sft._make_r9_record(wide_journal(), "blocked", 102, SEED)
            raw["meta"]["split"] = "golden"
            plain = compact_record(small_journal(), "complete", 3)
            plain["meta"]["split"] = "golden"
            write_jsonl(root / "golden.jsonl", [raw, plain])
            report = bs.audit(SimpleNamespace(input=[str(root / "golden.jsonl")], first=None, out=None, json=False))
            item = report["inputs"][0]
            self.assertEqual(item["evaluated"]["with_label"], 2)
            self.assertEqual(item["mismatch_label_vs_oracle_raw"], 0)
            self.assertEqual(item["mismatch_label_vs_oracle_compact"], 1)
            self.assertEqual(item["truncated"], 1)
            self.assertEqual(item["status_match_ceiling_compact"], 0.5)
            self.assertEqual(item["by_pair_label_to_oracle_compact"], {"blocked->complete": 1})
            first = bs.audit(SimpleNamespace(input=[str(root / "golden.jsonl")], first=1, out=None, json=False))
            self.assertEqual(first["inputs"][0]["evaluated"]["n"], 1)
            self.assertEqual(first["inputs"][0]["status_match_ceiling_compact"], 0.0)

    def test_audit_cli_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "g.jsonl", [])
            out = root / "audit.json"
            result = run_cli("audit", "--input", str(root / "g.jsonl"), "--out", str(out))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["schema"], bs.AUDIT_SCHEMA)


# --------------------------------------------------------------------------- #
# CLI и сквозной прогон через настоящий генератор
# --------------------------------------------------------------------------- #


class TestCliAndEndToEnd(unittest.TestCase):
    def test_cli_exit_codes(self) -> None:
        self.assertEqual(run_cli("--help").returncode, 0)
        self.assertEqual(run_cli().returncode, 2)
        self.assertEqual(run_cli("nope").returncode, 2)
        missing = run_cli("build", "--input", "/nonexistent/x.jsonl", "--out-dir", "/nonexistent/set")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("вход не найден", missing.stderr)

    def test_cli_build_then_verify_then_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "in.jsonl", four_records())
            golden = golden_with(root / "golden.jsonl", ["r9-000000000000"])
            built = run_cli(
                "build", "--input", str(root / "in.jsonl"), "--golden", str(golden),
                "--out-dir", str(root / "set"), "--json",
            )
            self.assertEqual(built.returncode, 0, built.stderr)
            manifest = json.loads(built.stdout)
            self.assertEqual(manifest["n"], 4)
            self.assertEqual(run_cli("verify", str(root / "set")).returncode, 0)
            swap_bytes(root / "set" / bs.TRAIN_FILE, b'\\"status\\":\\"partial\\"', b'\\"status\\":\\"partiaX\\"')
            self.assertEqual(run_cli("verify", str(root / "set")).returncode, 1)

    def test_end_to_end_from_real_generator(self) -> None:
        """build_role_sft (evidence → compact train, как v2d) → oracle build → verify."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            for index in range(12):
                path = evidence / f"run-{index:02d}" / "journal.json"
                steps = [
                    {"step": f"s{number}", "status": "executed", "exit_code": 0}
                    for number in range(3 + index % 5)
                ]
                if index % 4 == 1:
                    steps[1]["status"] = "failed"
                    steps[1]["exit_code"] = 1
                elif index % 4 == 2:
                    steps[-1]["status"] = "skipped"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps({"steps": steps, "status": "ok"}), encoding="utf-8"
                )
            train = root / "train-compact.jsonl"
            golden = root / "golden.jsonl"
            role_sft.build(
                [
                    "--repo", str(root), "--evidence", str(evidence),
                    "--roles", "r9", "--n-r9", "120", "--prompt-format", "compact",
                    "--out", str(train), "--golden-out", str(golden),
                    "--card", str(root / "card.json"), "--golden-frac", "0.25",
                    "--seed", str(SEED),
                ]
            )
            source = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(source), 60)
            self.assertTrue(all(bs.is_compact_fixed_point(record) for record in source))
            manifest = bs.build(build_ns([train], root / "set", golden=[golden]))
            self.assertEqual(manifest["n"], len(source))
            self.assertEqual(manifest["counts"]["arithmetic_ok"], True)
            self.assertEqual(manifest["golden_check"]["intersection_ids"], 0)
            report = bs.verify(verify_ns(root / "set"))
            self.assertEqual(report["verdict"], "PASS", failing(report))
            # исходные цели несут шаблонные step:-ссылки; оракульные — нет
            built = (root / "set" / bs.TRAIN_FILE).read_text(encoding="utf-8")
            targets = [
                json.loads(line)["messages"][2]["content"]
                for line in built.splitlines()
            ]
            self.assertEqual(len(targets), len(source))
            self.assertTrue(all("step:" not in target for target in targets))
            self.assertTrue(any("step:" in r["messages"][2]["content"] for r in source))
            # распределение статусов исходника сохранено там, где рендер ничего не скрыл
            self.assertEqual(
                sum(manifest["source_status_distribution"].values()), len(source)
            )


if __name__ == "__main__":
    unittest.main()
