"""Тесты ``tools/write_sft_roles_journal.py`` — журнал ``sft_roles`` из нативного.

Предмет: каждое поле производного журнала — копия значения из источника
(нативный журнал SFT, манифест оракульного набора, смета), согласованность
проверяется до записи, противоречие — отказ без файла.  Контракт полей —
тот же проверщик ``tools/check_stage_journal.py`` (в процессе и через CLI).

Стиль — ``unittest.TestCase`` (идёт и под pytest, и под ``python -m unittest``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_stage_journal  # noqa: E402
import write_sft_roles_journal as wj  # noqa: E402

TOOL = TOOLS_DIR / "write_sft_roles_journal.py"
RUN_REF = "axiom-sft-r9-v3-oracle"
TRAIN_SHA = "a" * 64
TREE_HASH = "b" * 64
REAL_V2E = CASE_DIR / "evidence" / "runs" / "axiom-sft-r9-v2e" / "stage-journal.json"


def native_journal(**overrides: Any) -> dict[str, Any]:
    journal = {
        "schema": "sft-stage-journal/v1",
        "stage": "sft",
        "status": "executed",
        "scale": "smoke",
        "run_ref": "evidence/runs/axiom-sft-r9-v3-oracle/stage-journal.json",
        "seed": 1337,
        "steps": 4000,
        "qat_weights": "on",
        "backend": {"platform": "gpu", "determinism_pinned": True},
        "dataset_card": {"sha256": TRAIN_SHA, "lines": 100},
        "tokenizer": {"hash": "c" * 64, "format": "tokenizers-json/v1"},
        "pool": {
            "docs": 100, "sequences": 100, "seq_len": 512, "tokens": 40000,
            "tokens_per_step": 511, "masked_tokens": 2500, "mask_ratio": 0.06,
            "epochs_over_pool": 1.0, "shuffle_seed": 1337,
        },
        "optimizer": {"name": "muon", "lr": 0.0002, "schedule": "cosine", "warmup_ratio": 0.03},
        "model_config": {
            "preset": "l3-full", "vocab_size": 48000, "hidden": 768, "num_layers": 8,
            "dtype": "bf16", "config_source": "net/config-arch195m.json", "config_sha256": "d" * 64,
        },
        "base_checkpoint": "~/gb10-shared/checkpoints/axiom-40m/step-00001221",
        "base_tree_hash": "e" * 64,
        "periodic_checkpoints": {
            "save_every": 200, "keep_last": 3,
            "canonical": "~/gb10-shared/checkpoints/sft-ckpt-v3-oracle",
        },
        "checkpoint": {
            "path": "~/gb10-shared/ckpt-v3-oracle/axiom-sft-r9-v3-oracle",
            "canonical": "~/gb10-shared/checkpoints/sft-ckpt-v3-oracle",
            "format": "orbax", "tree_hash": TREE_HASH, "roundtrip_ok": True,
        },
        "tokens_seen": 2040000,
        "loss_first": 6.9,
        "loss_last": 0.05,
        "wall_clock_s": 3600.0,
        "gpu_hours_actual": 1.0,
        "budget": {"run_ref": "sft-smoke-2026-11-29", "estimate_present": False},
    }
    journal.update(overrides)
    return journal


def oracle_manifest(**overrides: Any) -> dict[str, Any]:
    manifest = {
        "schema": "axiom-r9-oracle-sft-manifest/1",
        "recipe_ref": "v2d",
        "n": 100,
        "outputs": {"train": {"sha256": TRAIN_SHA, "records": 100}},
        "golden_check": {"status": "ok", "golden_excluded": 314},
        "license": ["internal: фикстура"],
        "render": {"id": "compact-v1"},
        "oracle": {"contract": "teacher_think.minimal_r9_contract", "name": "status_from_journal"},
    }
    manifest.update(overrides)
    return manifest


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class _Sandbox:
    """Временный «репозиторий» с нативным журналом, манифестом и сметой."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.native = write_json(root / "evidence/runs/x/stage-journal.json", native_journal())
        self.manifest = write_json(root / "set/manifest.json", oracle_manifest())
        self.budget = write_json(
            root / "evidence/budget" / f"{RUN_REF}.json",
            {
                "schema": "budget-estimate/v1", "run_ref": RUN_REF,
                "gpu_hours_estimate": 2.6, "usd_estimate": 0.0, "limit_usd": 0.0,
            },
        )

    def derive(self, **kwargs: Any) -> dict[str, Any]:
        args = dict(
            run_ref=RUN_REF, variant="V2", roles=["r9"], budget_ref=RUN_REF, repo_root=self.root
        )
        args.update(kwargs)
        return wj.derive(self.native, self.manifest, **args)


class TestDerive(unittest.TestCase):
    def test_journal_is_copy_of_sources_and_passes_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            journal = box.derive()
            native = json.loads(box.native.read_text(encoding="utf-8"))
            self.assertEqual(journal["schema"], wj.JOURNAL_SCHEMA)
            self.assertEqual(journal["stage"], "sft_roles")
            self.assertEqual(journal["stage_set_version"], "v2")
            self.assertEqual(journal["run_ref"], RUN_REF)
            self.assertEqual(journal["variant"], "V2")
            self.assertEqual(journal["roles"], ["r9"])
            # копии значений нативного журнала
            for key in ("status", "tokens_seen", "loss_first", "loss_last", "seed", "qat_weights", "steps"):
                self.assertEqual(journal[key], native[key], key)
            self.assertEqual(journal["checkpoint"]["path"], native["checkpoint"]["canonical"])
            self.assertEqual(journal["checkpoint"]["tree_hash"], TREE_HASH)
            self.assertEqual(journal["gpu_hours"], native["gpu_hours_actual"])
            self.assertEqual(journal["wall_clock_s"], native["wall_clock_s"])
            self.assertEqual(journal["seq_len"], 512)
            self.assertEqual(journal["optimizer"], native["optimizer"])
            self.assertEqual(journal["tokenizer"]["hash"], "c" * 64)
            self.assertEqual(journal["base_tree_hash"], "e" * 64)
            # копии манифеста
            self.assertEqual(journal["dataset_card"]["sha256"], TRAIN_SHA)
            self.assertEqual(journal["dataset_card"]["train"], 100)
            self.assertEqual(journal["dataset_card"]["golden_excluded"], 314)
            self.assertEqual(journal["dataset_card"]["licenses"], ["internal: фикстура"])
            self.assertEqual(journal["dataset_card"]["recipe_ref"], "v2d")
            # копия сметы
            self.assertEqual(journal["budget_hours"], 2.6)
            self.assertTrue(journal["budget"]["estimate_present"])
            self.assertTrue(journal["budget"]["within_limit"])
            self.assertEqual(journal["budget"]["estimate_path"], f"evidence/budget/{RUN_REF}.json")
            # провенанс
            self.assertEqual(journal["provenance"]["native_journal"]["path"], "evidence/runs/x/stage-journal.json")
            self.assertEqual(journal["provenance"]["native_budget_run_ref"], "sft-smoke-2026-11-29")
            findings, warnings = wj.check(journal)
            self.assertEqual(findings, [])
            self.assertEqual([item["field"] for item in warnings], ["scale"])

    def test_over_budget_is_reported_not_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(box.native, native_journal(gpu_hours_actual=3.5))
            journal = box.derive()
            self.assertFalse(journal["budget"]["within_limit"])
            findings, _ = wj.check(journal)
            self.assertEqual([item["field"] for item in findings], ["gpu_hours"])

    def test_loss_not_fallen_is_finding_not_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(box.native, native_journal(loss_first=0.02, loss_last=0.9))
            journal = box.derive()
            self.assertEqual(journal["loss_first"], 0.02)
            findings, _ = wj.check(journal)
            self.assertEqual([item["field"] for item in findings], ["loss_first/loss_last"])

    def test_sha_mismatch_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(box.manifest, oracle_manifest(outputs={"train": {"sha256": "0" * 64, "records": 100}}))
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("не на оракульном наборе", str(ctx.exception))

    def test_record_count_mismatch_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(box.manifest, oracle_manifest(n=99))
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("число записей train расходится", str(ctx.exception))

    def test_golden_not_measured_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(box.manifest, oracle_manifest(golden_check={"status": "not_checked"}))
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("AD-12", str(ctx.exception))

    def test_missing_budget_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            box.budget.unlink()
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("смета", str(ctx.exception))

    def test_budget_for_other_run_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive(budget_ref="axiom-sft-r9-v2e")
            self.assertIn("смета", str(ctx.exception))

    def test_absolute_path_refused_with_field_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            write_json(
                box.native,
                native_journal(checkpoint={
                    "path": "/home/someone/x", "canonical": "/home/someone/y",
                    "tree_hash": TREE_HASH, "roundtrip_ok": True,
                }),
            )
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("checkpoint.path='/home/someone/y'", str(ctx.exception))

    def test_roundtrip_not_ok_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            native = native_journal()
            native["checkpoint"]["roundtrip_ok"] = False
            write_json(box.native, native)
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("roundtrip", str(ctx.exception))

    def test_invalid_variant_and_wrong_schema_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            with self.assertRaises(wj.DeriveError):
                box.derive(variant="V9")
            write_json(box.native, native_journal(schema="other/1"))
            with self.assertRaises(wj.DeriveError) as ctx:
                box.derive()
            self.assertIn("schema=", str(ctx.exception))

    def test_native_schema_pinned_to_runner_constant(self) -> None:
        import run_sft_smoke as runner  # noqa: E402  (импортируется без jax)

        self.assertEqual(wj.NATIVE_SCHEMA, runner.JOURNAL_SCHEMA)

    @unittest.skipUnless(REAL_V2E.is_file(), "журнал v2e не смонтирован")
    def test_real_v2e_journal_yields_pass_with_honest_warnings(self) -> None:
        """Журнал v2e (FAIL ×10 у проверщика как sft) → производный sft_roles PASS."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # копия под тем же относительным путём: репозиторий теста — временный
            copied = root / "evidence" / "runs" / "axiom-sft-r9-v2e" / "stage-journal.json"
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REAL_V2E, copied)
            native = json.loads(copied.read_text(encoding="utf-8"))
            manifest = write_json(
                root / "manifest.json",
                oracle_manifest(
                    n=native["dataset_card"]["lines"],
                    outputs={"train": {
                        "sha256": native["dataset_card"]["sha256"],
                        "records": native["dataset_card"]["lines"],
                    }},
                ),
            )
            write_json(
                root / "evidence/budget" / f"{RUN_REF}.json",
                {"schema": "budget-estimate/v1", "run_ref": RUN_REF, "gpu_hours_estimate": 2.6},
            )
            journal = wj.derive(
                copied, manifest, run_ref=RUN_REF, variant="V2", roles=["r9"],
                budget_ref=RUN_REF, repo_root=root,
            )
            self.assertEqual(journal["checkpoint"]["tree_hash"], native["checkpoint"]["tree_hash"])
            self.assertEqual(journal["provenance"]["native_journal"]["path"], "evidence/runs/axiom-sft-r9-v2e/stage-journal.json")
            self.assertEqual(
                journal["provenance"]["native_journal"]["sha256"],
                hashlib.sha256(REAL_V2E.read_bytes()).hexdigest(),
            )
            findings, warnings = wj.check(journal)
            self.assertEqual(findings, [])
            self.assertEqual(
                sorted(item["field"] for item in warnings),
                ["backend.determinism_pinned", "scale"],
            )
            # а сам нативный журнал контракту sft_roles не соответствует
            native_findings, _ = check_stage_journal.check_journal(native, "sft_roles")
            self.assertGreaterEqual(len(native_findings), 10)


class TestCli(unittest.TestCase):
    def _run(self, *argv: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            [sys.executable, str(TOOL), *argv], capture_output=True, text=True,
            env=env, cwd=str(CASE_DIR),
        )

    def test_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            out = box.root / "out" / "j.json"
            ok = self._run(
                "--native", str(box.native), "--manifest", str(box.manifest),
                "--run-ref", RUN_REF, "--repo", str(box.root), "--out", str(out), "--json",
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            report = json.loads(ok.stdout)
            self.assertEqual(report["verdict"], "PASS")
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["stage"], "sft_roles")
            box.budget.unlink()
            refused = self._run(
                "--native", str(box.native), "--manifest", str(box.manifest),
                "--run-ref", RUN_REF, "--repo", str(box.root), "--out", str(box.root / "out" / "no.json"),
            )
            self.assertEqual(refused.returncode, 2)
            self.assertFalse((box.root / "out" / "no.json").exists())
            checker = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "check_stage_journal.py"), "--stage", "sft_roles", str(out)],
                capture_output=True, text=True,
            )
            self.assertEqual(checker.returncode, 0, checker.stdout + checker.stderr)

    def test_default_output_next_to_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            box = _Sandbox(Path(tmp))
            result = self._run(
                "--native", str(box.native), "--manifest", str(box.manifest),
                "--run-ref", RUN_REF, "--repo", str(box.root),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((box.native.parent / "sft_roles-journal.json").is_file())
            # нативный журнал не переписан
            self.assertEqual(
                json.loads(box.native.read_text(encoding="utf-8"))["stage"], "sft"
            )


if __name__ == "__main__":
    unittest.main()
