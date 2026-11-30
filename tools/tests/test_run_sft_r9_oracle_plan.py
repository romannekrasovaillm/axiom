"""Тесты ``tools/run_sft_r9_oracle.sh`` — план эксперимента B (W2-12).

Предмет — поведение плана, а не его текст:

* ``--dry-run`` печатает команды и НЕ запускает ничего: ``nvidia-smi``, ``flock``,
  ``curl``, ``ln``, ``setsid``, ``timeout``, python — ловушки на PATH, каждая
  пишет в маркер; маркер обязан остаться пустым, файлы прогона — несозданными;
* живой режим: занятый лок кампании → код 3 до всякого запуска нагрузки
  (AD-7), карта занята → код 4;
* живой режим со свободным локом: SFT запускается ровно с аргументами рецепта
  v2d (seq 512, 4000 шагов, lr 2e-4, save-every 200, база step-00001221,
  пины XLA/JAX) — обёртка над python перехватывает GPU-команды, CPU-инструменты
  (verify набора, аудит, смета) исполняются настоящими;
* ``--only accept`` без журнала стадии → код 5; неверные аргументы → код 2.

Стиль — ``unittest.TestCase`` (идёт и под pytest, и под ``python -m unittest``).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_r9_oracle_sft as bs  # noqa: E402
import build_role_sft as role_sft  # noqa: E402

SCRIPT = TOOLS_DIR / "run_sft_r9_oracle.sh"
BUDGET_REF = "axiom-sft-r9-v3-oracle"
REAL_PYTHON = sys.executable


def _which(name: str) -> str:
    found = shutil.which(name)
    assert found, f"в системе нет {name}"
    return found


def write_stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_stubs(root: Path, marker: Path) -> Path:
    """Каталог с ловушками на PATH: каждая запись пишет имя и аргументы в маркер."""
    stubs = root / "stubs"
    stubs.mkdir(parents=True, exist_ok=True)
    record = f'printf \'%s\\t%s\\n\' "{{NAME}}" "$*" >> "{marker}"\n'

    def stub(name: str, body: str) -> None:
        write_stub(stubs / name, record.replace("{NAME}", name) + body)

    stub("nvidia-smi", 'echo "0"\nexit 0\n')
    stub("pgrep", "exit 1\n")
    stub("curl", "exit 22\n")
    stub("flock", 'exit "${PLAN_FLOCK_RC:-1}"\n')
    for name in ("ln", "mkdir", "rm", "sha256sum"):
        stub(name, f'exec {_which(name)} "$@"\n')
    stub("setsid", 'exec "$@"\n')
    # args: --kill-after=60 <сек> <команда…> — снять первые два и исполнить
    stub("timeout", 'shift 2\nexec "$@"\n')
    # обёртка над python: GPU-команды перехватывает, остальное исполняет
    pybin = root / "pybin"
    pybin.mkdir(parents=True, exist_ok=True)
    write_stub(
        pybin / "python",
        record.replace("{NAME}", "python")
        + 'case "${1:-}" in\n'
        "  tools/run_sft_smoke.py|tools/eval_roles.py|-u)\n"
        '    printf \'%s\\t%s\\t%s\\t%s\\n\' "python-env" "${NET_JAX_BACKEND:-}" '
        '"${JAX_PLATFORMS:-}" "${XLA_FLAGS:-}" >> "' + str(marker) + '"\n'
        "    exit 0 ;;\n"
        "esac\n"
        f'exec {REAL_PYTHON} "$@"\n',
    )
    return stubs


def compact_record(journal: role_sft.Journal, variant: str, attempt: int) -> dict[str, Any]:
    record = role_sft._make_r9_record(journal, variant, attempt, 1337)
    record["meta"]["split"] = "train"
    role_sft.render_train_prompt([record])
    return record


def make_stand(root: Path, *, with_golden: bool = True) -> dict[str, Path]:
    """Временный «стенд»: репозиторий с tools/ и сметой, ~/gb10-shared с набором."""
    repo = root / "repo"
    shared = root / "shared"
    (repo / "tools").parent.mkdir(parents=True)
    (repo / "tools").symlink_to(TOOLS_DIR, target_is_directory=True)
    (repo / "net").mkdir()
    shutil.copyfile(CASE_DIR / "net" / "config-arch195m.json", repo / "net" / "config-arch195m.json")
    (repo / "evidence" / "budget").mkdir(parents=True)
    shutil.copyfile(
        CASE_DIR / "evidence" / "budget" / f"{BUDGET_REF}.json",
        repo / "evidence" / "budget" / f"{BUDGET_REF}.json",
    )
    tokenizer_dir = shared / "datasets" / "axiom-slice-v1" / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    (tokenizer_dir / "tokenizer.model").write_bytes(b"stub")
    journal = role_sft.Journal(
        source="evidence/x/y.json",
        steps=(
            {"step": "prepare", "status": "executed", "exit_code": 0},
            {"step": "build", "status": "failed", "exit_code": 2},
            {"step": "test", "status": "executed", "exit_code": 0},
        ),
    )
    records = [compact_record(journal, variant, 3) for variant in ("complete", "partial", "blocked", "hard_negative")]
    source = shared / "raw" / "train-compact.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records),
        encoding="utf-8",
    )
    golden = shared / "datasets" / "roles" / "roles-v1-s1337" / "r9" / "golden.jsonl"
    golden.parent.mkdir(parents=True)
    golden.write_text(
        json.dumps({"id": "r9-000000000000", "role": "R9", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}], "meta": {"split": "golden"}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    dataset = shared / "datasets" / "roles" / "roles-r9-oracle-s1337" / "r9"
    build_args = ["build", "--input", str(source), "--out-dir", str(dataset)]
    if with_golden:
        build_args += ["--golden", str(golden)]
    bs.build(bs.parse_args(build_args))
    (shared / "checkpoints" / "axiom-40m" / "step-00001221").mkdir(parents=True)
    v2d = shared / "checkpoints" / "sft-checkpoints"
    v2d.mkdir(parents=True)
    (v2d / "manifest.json").write_text("{}", encoding="utf-8")
    return {"repo": repo, "shared": shared, "dataset": dataset, "golden": golden}


def run_plan(
    stand: dict[str, Path], stubs: Path, marker: Path, *extra: str, flock_rc: str = "1"
) -> subprocess.CompletedProcess:
    env = {
        "PATH": f"{stubs}:{os.environ.get('PATH', '')}",
        "HOME": str(root_home(stand)),
        "PLAN_STUB_MARKER": str(marker),
        "PLAN_FLOCK_RC": flock_rc,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [
            "bash", str(SCRIPT),
            "--repo", str(stand["repo"]),
            "--shared", str(stand["shared"]),
            "--python", str(stubs.parent / "pybin" / "python"),
            *extra,
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(CASE_DIR),
        timeout=120,
    )


def root_home(stand: dict[str, Path]) -> Path:
    # $HOME плана нигде не используется, кроме значений по умолчанию; задаём
    # отдельный пустой каталог, чтобы убедиться, что план туда не пишет.
    home = stand["shared"].parent / "home"
    home.mkdir(parents=True, exist_ok=True)
    return home


def marker_lines(marker: Path) -> list[list[str]]:
    if not marker.exists():
        return []
    return [line.split("\t") for line in marker.read_text(encoding="utf-8").splitlines()]


class TestPlan(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.marker = self.root / "marker.tsv"
        self.stubs = make_stubs(self.root, self.marker)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_prints_commands_and_launches_nothing(self) -> None:
        repo = self.root / "repo"
        shared = self.root / "shared"
        result = subprocess.run(
            [
                "bash", str(SCRIPT), "--dry-run",
                "--repo", str(repo), "--shared", str(shared),
                "--python", str(self.stubs.parent / "pybin" / "python"),
            ],
            capture_output=True, text=True,
            env={
                "PATH": f"{self.stubs}:{os.environ.get('PATH', '')}",
                "PLAN_STUB_MARKER": str(self.marker),
                "HOME": str(self.root / "home"),
            },
            cwd=str(CASE_DIR), timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        out = result.stdout
        for needle in (
            "build_r9_oracle_sft.py verify",
            "build_r9_oracle_sft.py audit",
            "--first 150",
            "check_budget_gate.py --preflight axiom-sft-r9-v3-oracle",
            "nvidia-smi --query-gpu=utilization.gpu",
            "flock -n 9",
            ".locks/axiom-r9-campaign-20261129.lock",
            "ln -sfn",
            "data/r9-train-oracle-v1.jsonl",
            "timeout --kill-after=60 6000 env NET_JAX_BACKEND=gpu JAX_PLATFORMS=cuda "
            "JAX_DEFAULT_MATMUL_PRECISION=highest XLA_FLAGS=--xla_gpu_deterministic_ops",
            "tools/run_sft_smoke.py --data data/r9-train-oracle-v1.jsonl",
            "--steps 4000 --seq-len 512",
            "--doc-chars 0 --lr 2e-4 --warmup-ratio 0.03 --seed 1337",
            "--qat-weights --ckpt-dir",
            "ckpt-v3-oracle/axiom-sft-r9-v3-oracle --save-every 200",
            "checkpoints/axiom-40m/step-00001221 --tokenizer",
            "write_sft_roles_journal.py",
            "--variant V2 --role r9",
            "check_stage_journal.py --stage sft_roles",
            "env.pocket_server",
            "--prompt-format tokens --role-render compact-v1 --decode-guard r9 "
            "--guard-temperature zero --no-repeat-ngram 4 --role-max-tokens 256 --think-budget 0",
            "tools/eval_roles.py",
            "--roles r9 --n 150 --min-n 150 --render facade",
            "--decode-guard r9 --role-max-tokens 256 --no-repeat-ngram 4",
            "--expect-golden-sha256 abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2",
            "check_eval_comparability.py",
            "--mode ab",
            "echo $! >",
            "kill -TERM -- -",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, out)
        self.assertEqual(out.count("env.pocket_server"), 2, "две ноги: v2d и v3-oracle")
        self.assertEqual(out.count("tools/eval_roles.py"), 2)
        self.assertIn("checkpoints/sft-ckpt-v3-oracle", out)
        self.assertNotIn("--role-verify", out, "флага --role-verify в фасаде нет — план не должен его содержать")
        self.assertNotIn("--render compact-v1 --timeout", out, "раскладку делает фасад (--render facade)")
        # ничего не запущено и ничего не создано
        self.assertEqual(marker_lines(self.marker), [])
        self.assertFalse(repo.exists())
        self.assertFalse(shared.exists())
        self.assertFalse((self.root / "home" / "axiom").exists())

    def test_dry_run_stage_selection_and_args(self) -> None:
        base = [
            "bash", str(SCRIPT), "--dry-run",
            "--repo", str(self.root / "repo"), "--shared", str(self.root / "shared"),
            "--python", str(self.stubs.parent / "pybin" / "python"),
        ]
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.root / "home")}
        accept = subprocess.run(base + ["--only", "accept"], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(accept.returncode, 0, accept.stderr)
        self.assertNotIn("run_sft_smoke.py", accept.stdout)
        self.assertIn("env.pocket_server", accept.stdout)
        sft = subprocess.run(base + ["--only", "sft"], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(sft.returncode, 0, sft.stderr)
        self.assertIn("run_sft_smoke.py", sft.stdout)
        self.assertNotIn("eval_roles.py", sft.stdout)
        bad = subprocess.run([*base, "--nope"], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(bad.returncode, 2)
        bad_only = subprocess.run(base + ["--only", "weird"], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(bad_only.returncode, 2)

    def test_live_busy_lock_refuses_before_any_launch(self) -> None:
        stand = make_stand(self.root)
        result = run_plan(stand, self.stubs, self.marker, flock_rc="1")
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("лок кампании занят", result.stderr)
        names = [line[0] for line in marker_lines(self.marker)]
        self.assertIn("nvidia-smi", names)
        self.assertIn("curl", names)
        self.assertIn("flock", names)
        for forbidden in ("ln", "setsid", "timeout", "sha256sum"):
            self.assertNotIn(forbidden, names, forbidden)
        # python звался только для CPU-инструментов (verify/аудит/смета), не для нагрузки
        python_calls = [line[1] for line in marker_lines(self.marker) if line[0] == "python"]
        self.assertTrue(python_calls)
        for call in python_calls:
            self.assertNotIn("run_sft_smoke.py", call)
            self.assertNotIn("pocket_server", call)
            self.assertNotIn("eval_roles.py", call)
        self.assertNotIn("python-env", names)
        self.assertTrue((stand["shared"] / ".locks" / "axiom-r9-campaign-20261129.lock").exists())

    def test_live_busy_gpu_refuses(self) -> None:
        stand = make_stand(self.root)
        write_stub(self.stubs / "nvidia-smi", 'echo "37"\nexit 0\n')
        result = run_plan(stand, self.stubs, self.marker, flock_rc="0")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("GPU занята", result.stderr)
        names = [line[0] for line in marker_lines(self.marker)]
        self.assertNotIn("flock", names)
        self.assertNotIn("setsid", names)

    def test_live_free_lock_launches_sft_with_v2d_recipe(self) -> None:
        """CPU-проверки — настоящие; SFT перехвачен обёрткой; без журнала — код 6."""
        stand = make_stand(self.root)
        result = run_plan(stand, self.stubs, self.marker, flock_rc="0")
        self.assertEqual(result.returncode, 6, result.stderr)
        self.assertIn("нативный журнал не сходится", result.stderr)
        lines = marker_lines(self.marker)
        self.assertIn("flock", [line[0] for line in lines])
        self.assertIn("ln", [line[0] for line in lines])
        link = stand["repo"] / "data" / "r9-train-oracle-v1.jsonl"
        self.assertTrue(link.is_symlink())
        self.assertEqual(
            os.path.realpath(link), os.path.realpath(stand["dataset"] / bs.TRAIN_FILE)
        )
        timeouts = [line for line in lines if line[0] == "timeout"]
        self.assertEqual(len(timeouts), 1)
        self.assertTrue(timeouts[0][1].startswith("--kill-after=60 6000 "), timeouts[0][1])
        sft = [line for line in lines if line[0] == "python" and "tools/run_sft_smoke.py" in line[1]]
        self.assertEqual(len(sft), 1, sft)
        argv = sft[0][1].split(" ")
        self.assertEqual(argv[0], "tools/run_sft_smoke.py")
        for flag, value in (
            ("--data", "data/r9-train-oracle-v1.jsonl"),
            ("--steps", "4000"),
            ("--seq-len", "512"),
            ("--doc-chars", "0"),
            ("--lr", "2e-4"),
            ("--warmup-ratio", "0.03"),
            ("--seed", "1337"),
            ("--save-every", "200"),
        ):
            with self.subTest(flag=flag):
                self.assertEqual(argv[argv.index(flag) + 1], value)
        manifest = json.loads((stand["dataset"] / bs.MANIFEST_FILE).read_text(encoding="utf-8"))
        self.assertEqual(argv[argv.index("--pool-docs") + 1], str(manifest["n"]))
        self.assertIn("--qat-weights", argv)
        self.assertEqual(argv[-1], "--json")
        self.assertEqual(
            argv[argv.index("--ckpt-dir") + 1],
            str(stand["shared"] / "ckpt-v3-oracle" / BUDGET_REF),
        )
        self.assertEqual(
            argv[argv.index("--resume-from") + 1],
            str(stand["shared"] / "checkpoints" / "axiom-40m" / "step-00001221"),
        )
        envs = [line for line in lines if line[0] == "python-env"]
        self.assertEqual(len(envs), 1)
        self.assertEqual(envs[0][1:], ["gpu", "cuda", "--xla_gpu_deterministic_ops"])
        # pid-файл был записан и убран после завершения; лог на месте
        run_out = stand["repo"] / "evidence" / "runs" / BUDGET_REF
        self.assertTrue((run_out / "sft.log").exists())
        self.assertFalse((run_out / "sft.pid").exists())
        # CPU-шаги до захвата карты исполнились настоящими инструментами
        self.assertTrue((stand["repo"] / "evidence" / "runs" / "eval-sft-r9-v3-oracle" / "golden-oracle-floor.json").exists())

    def test_live_unmeasured_golden_refuses_before_gpu(self) -> None:
        """Набор собран без --golden: verify с golden пройдёт, но манифест not_checked —
        отказ до захвата карты (иначе выводилка журнала отказала бы после SFT)."""
        stand = make_stand(self.root, with_golden=False)
        result = run_plan(stand, self.stubs, self.marker, flock_rc="0")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("golden ∩ train не измерен", result.stderr)
        names = [line[0] for line in marker_lines(self.marker)]
        self.assertNotIn("nvidia-smi", names)
        self.assertNotIn("flock", names)
        self.assertNotIn("setsid", names)

    def test_live_only_accept_without_journal_refuses(self) -> None:
        stand = make_stand(self.root)
        result = run_plan(stand, self.stubs, self.marker, "--only", "accept", flock_rc="0")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("нативный журнал стадии SFT", result.stderr)
        self.assertNotIn("setsid", [line[0] for line in marker_lines(self.marker)])


if __name__ == "__main__":
    unittest.main()
