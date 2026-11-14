"""Тесты ops/diag-45500.sh и ops/diag_45500_summary.py (ADR-060).

Проверяются ровно те свойства, которые заявлены в ТЗ:
  * ``bash -n`` и shellcheck (если доступен);
  * константы и wiring STOP/оценок/перезапуска;
  * ловушки EXIT/INT/TERM с перезапуском и отсутствие рекурсивного удаления;
  * ``--dry-run`` печатает план и не создаёт файлов;
  * разбор ``w_holdout.loss`` из pre/post и вердикты summary, включая
    ``inconclusive`` при битых/отсутствующих отчётах.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ops" / "diag-45500.sh"
HELPER = REPO_ROOT / "ops" / "diag_45500_summary.py"

SUMMARY_FIELDS = {
    "ckpt",
    "pre_loss",
    "post_loss",
    "delta",
    "verdict",
    "threshold",
    "ts",
}

RESTART_ENV = (
    "XLA_PYTHON_CLIENT_PREALLOCATE=false",
    "XLA_PYTHON_CLIENT_MEM_FRACTION=0.96",
    "JAX_COMPILATION_CACHE_DIR=/home/roman/.cache/jax_cc_0112",
    "TF_GPU_ALLOCATOR=cuda_malloc_async",
    "AXIOM_KDA_SOLVE=jax",
    "AXIOM_MLA_DENSE_FLASH=0",
    "AXIOM_KDA_CC_IMPL=jax",
    "AXIOM_GRAD_CKPT_POLICY=per_layer_block",
    "AXIOM_MASTER_DTYPE=bf16",
    "AXIOM_MASTER_COMP=kahan",
    "AXIOM_MLA_BWD_BF16=1",
    "AXIOM_CE_BF16=1",
    "AXIOM_COMPUTE_DTYPE=bf16",
    "AXIOM_MLA_PERSIST=1",
    "AXIOM_MTP_KDA_IMPL=campaign",
    "AXIOM_GEMM_FP8=1",
    "AXIOM_MOE_BWD=fused",
    "XLA_FLAGS=--xla_gpu_autotune_level=1",
)


@functools.lru_cache(maxsize=1)
def _summary_module():
    """Импортировать helper по пути (ops/ не пакет и не на sys.path)."""
    assert HELPER.is_file(), f"нет helper-модуля: {HELPER}"
    spec = importlib.util.spec_from_file_location("diag_45500_summary", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _script_text() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def _function_body(text: str, name: str) -> str:
    match = re.search(rf"(?ms)^{re.escape(name)}\(\)\s*\{{(.*?)^\}}", text)
    assert match is not None, f"нет функции {name}()"
    return match.group(1)


def _write_report(
    path: Path,
    loss: object,
    *,
    scope: str = "checkpoints",
    name: str = "step45500",
) -> Path:
    if scope == "checkpoints":
        document = {
            "schema": "axiom-eval-checkpoint/1",
            "checkpoints": {name: {"w_holdout": {"loss": loss, "ppl": 1.0}}},
        }
    else:
        document = {
            "schema": "axiom-eval-checkpoint/1",
            "entries": [{"name": name, "w_holdout": {"loss": loss, "ppl": 1.0}}],
        }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Статическая проверка скрипта
# --------------------------------------------------------------------------- #


def test_script_exists_and_executable() -> None:
    assert SCRIPT.is_file()
    assert SCRIPT.stat().st_mode & 0o111, "скрипт должен быть исполняемым"


def test_bash_syntax() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_shellcheck_warning_clean() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck недоступен в окружении")
    result = subprocess.run(
        [shellcheck, "-S", "warning", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_required_constants_match_spec() -> None:
    text = _script_text()
    expected_lines = (
        "RUN=/home/roman/gb10-shared/runs/axiom-long-pretrain-20261023/long-jax2-ab14050",
        "ORCH=/home/roman/axiom-run/overnight/long_jax2_ab_full.sh",
        "DIAG=/home/roman/axiom-run/diag-45500",
        "REPO=/home/roman/axiom",
        "PY=/home/roman/venv-axiom-0112/bin/python",
        "EVAL=$REPO/tools/eval_checkpoint.py",
        "DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy",
        "PRE=$DIAG/pre.bin",
        "POST=$DIAG/post.bin",
        "TARGET_STEP=45500",
        "PRE_THRESHOLD=4.365",
    )
    for line in expected_lines:
        assert re.search(rf"(?m)^{re.escape(line)}$", text), line
    assert "PRE_BYTES=4194304" in text
    assert "POST_BYTES=4194304" in text


def test_no_recursive_force_removal() -> None:
    flattened = re.sub(r"\s+", " ", _script_text())
    assert "rm -rf" not in flattened
    assert "rm -fr" not in flattened


def test_no_git_invocations_outside_comments() -> None:
    for number, line in enumerate(_script_text().splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        assert re.search(r"(?<![\w-])git\s", line) is None, f"строка {number}: {line}"


def test_trap_on_exit_int_term_calls_restart() -> None:
    text = _script_text()
    for signal_name in ("EXIT", "INT", "TERM"):
        assert (
            re.search(rf"(?m)^trap\s+.+\s{signal_name}\s*$", text) is not None
        ), f"нет trap ... {signal_name}"
    assert "restart_training" in _function_body(text, "cleanup_on_exit")
    assert "restart_training" in _function_body(text, "on_signal")


def test_error_exits_happen_after_trap() -> None:
    """Все аварийные exit — после установки ловушек (иначе нет перезапуска)."""
    text = _script_text()
    trap_position = text.index("trap 'cleanup_on_exit' EXIT")
    for match in re.finditer(r"(?m)^\s*exit\s+(\d+)\s*$", text):
        code = int(match.group(1))
        if code in (0, 64):  # dry-run и ошибка аргументов — до ловушек
            continue
        assert match.start() > trap_position, f"exit {code} до trap"


def test_stop_file_and_restart_wiring() -> None:
    text = _script_text()
    assert "STOP_FILE=$PRETRAIN_DIR/STOP" in text
    assert 'rm -f -- "$STOP_FILE"' in text
    assert 'bash "$ORCH"' in text
    for fragment in RESTART_ENV:
        assert fragment in text, fragment
    assert 'cp -al -- "$CKPT" "$dest"' in text
    assert "/home/roman/gb10-shared/diag-ckpts" in text


def test_eval_commands_match_contract() -> None:
    text = _script_text()
    assert 'timeout "$EVAL_TIMEOUT_SECS" env' in text
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION=0.9" in text
    assert '--ckpt "step${CKPT_STEP}=$CKPT"' in text
    assert '--domain-ids "$DOMAIN"' in text
    assert '--w-shard "$shard"' in text
    assert "--seq 2048" in text
    assert "--max-tokens 1048576" in text
    assert "--chunk-size 32" in text
    assert '--threshold "$PRE_THRESHOLD"' in text


def test_dry_run_prints_plan_and_touches_nothing(tmp_path: Path) -> None:
    result = subprocess.run(
        [str(SCRIPT), "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "DRY-RUN" in result.stdout
    assert "45500" in result.stdout
    assert "STOP" in result.stdout
    assert "перезапуск" in result.stdout.lower()
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# Разбор pre/post и summary
# --------------------------------------------------------------------------- #


def test_summary_no_degradation_checkpoints_schema(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.30)
    post = _write_report(tmp_path / "post.json", 4.32)

    summary = module.build_summary("/ckpt/step-00045500", pre, post, 4.365)

    assert set(summary) == SUMMARY_FIELDS
    assert summary["ckpt"] == "/ckpt/step-00045500"
    assert summary["pre_loss"] == pytest.approx(4.30)
    assert summary["post_loss"] == pytest.approx(4.32)
    assert summary["delta"] == pytest.approx(0.02)
    assert summary["threshold"] == pytest.approx(4.365)
    assert summary["verdict"] == "no_global_degradation"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", summary["ts"])


def test_summary_entries_schema_is_accepted(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.20, scope="entries")
    post = _write_report(tmp_path / "post.json", 4.21, scope="entries")

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "no_global_degradation"
    assert summary["pre_loss"] == pytest.approx(4.20)
    assert summary["post_loss"] == pytest.approx(4.21)


def test_summary_threshold_is_inclusive(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.365)
    post = _write_report(tmp_path / "post.json", 4.365)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "no_global_degradation"
    assert summary["delta"] == pytest.approx(0.0)


def test_summary_degradation_suspect_when_pre_above_threshold(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.40)
    post = _write_report(tmp_path / "post.json", 4.41)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "degradation_suspect"
    assert summary["delta"] == pytest.approx(0.01)


def test_summary_missing_report_is_inconclusive(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.30)
    errors: list[str] = []

    summary = module.build_summary("step", pre, tmp_path / "post.json", 4.365, errors=errors)

    assert summary["verdict"] == "inconclusive"
    assert summary["pre_loss"] == pytest.approx(4.30)
    assert summary["post_loss"] is None
    assert summary["delta"] is None
    assert errors and errors[0].startswith("post:")


def test_summary_malformed_report_is_inconclusive(tmp_path: Path) -> None:
    module = _summary_module()
    pre = tmp_path / "pre.json"
    pre.write_text("{not valid json", encoding="utf-8")
    post = _write_report(tmp_path / "post.json", 4.30)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "inconclusive"
    assert summary["pre_loss"] is None
    assert summary["post_loss"] == pytest.approx(4.30)


def test_summary_nonfinite_loss_is_inconclusive(tmp_path: Path) -> None:
    module = _summary_module()
    pre = tmp_path / "pre.json"
    pre.write_text(
        json.dumps({"checkpoints": {"step": {"w_holdout": {"loss": float("nan")}}}}),
        encoding="utf-8",
    )
    post = _write_report(tmp_path / "post.json", 4.30)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "inconclusive"


def test_summary_ambiguous_checkpoints_are_inconclusive(tmp_path: Path) -> None:
    module = _summary_module()
    pre = tmp_path / "pre.json"
    pre.write_text(
        json.dumps(
            {
                "checkpoints": {
                    "a": {"w_holdout": {"loss": 4.30}},
                    "b": {"w_holdout": {"loss": 4.40}},
                }
            }
        ),
        encoding="utf-8",
    )
    post = _write_report(tmp_path / "post.json", 4.30)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "inconclusive"


def test_summary_timestamp_is_utc(tmp_path: Path) -> None:
    module = _summary_module()
    pre = _write_report(tmp_path / "pre.json", 4.30)
    post = _write_report(tmp_path / "post.json", 4.31)
    moment = datetime(2026, 11, 14, 15, 30, tzinfo=timezone.utc)

    summary = module.build_summary("step", pre, post, 4.365, now=moment)

    assert summary["ts"] == "2026-11-14T15:30:00Z"


def test_summary_cli_writes_contract_file(tmp_path: Path) -> None:
    pre = _write_report(tmp_path / "pre.json", 4.30)
    post = _write_report(tmp_path / "post.json", 4.33)
    out = tmp_path / "nested" / "summary.json"

    result = subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "--ckpt",
            "/ckpt/step-00045500",
            "--pre",
            str(pre),
            "--post",
            str(post),
            "--threshold",
            "4.365",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    document = json.loads(out.read_text(encoding="utf-8"))
    assert set(document) == SUMMARY_FIELDS
    assert document["verdict"] == "no_global_degradation"
    assert document["delta"] == pytest.approx(0.03)
