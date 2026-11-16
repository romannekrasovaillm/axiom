"""Тесты ops/diag-transition-46500.sh и режима transition helper'а (ADR-060).

Проверяются ровно свойства, заявленные в ТЗ:
  * ``bash -n`` и shellcheck (если доступен);
  * точные константы, порядок шагов и pkill-шаблоны с якорем;
  * STOP создаётся до оценок и удаляется только в trap-перезапуске
    (``restart_training`` вызывается лишь из EXIT/INT/TERM), ``rm -rf`` и
    git-операций нет;
  * ``--dry-run`` печатает план и ничего не создаёт;
  * разбор сводки перехода W→Q на фикстурах: оба имени чекпоинтов,
    degrades_further / stable (границы включены) / improving / inconclusive;
  * режим diag-45500 helper'а остаётся совместимым.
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
SCRIPT = REPO_ROOT / "ops" / "diag-transition-46500.sh"
HELPER = REPO_ROOT / "ops" / "diag_45500_summary.py"

TRANSITION_FIELDS = {
    "ckpt",
    "pre_base",
    "pre_new",
    "delta_pre",
    "post_base",
    "post_new",
    "delta_post",
    "verdict",
    "ts",
}

LEGACY_FIELDS = {
    "ckpt",
    "pre_loss",
    "post_loss",
    "delta",
    "verdict",
    "threshold",
    "ts",
}

#: Базовые значения diag-45500 (evidence/monitoring/diag-45500-*.json).
BASE_PRE = 4.353675194084644
BASE_POST = 4.259066977538168


@functools.lru_cache(maxsize=1)
def _helper_module():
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


def _function_span(text: str, name: str) -> tuple[int, int]:
    match = re.search(rf"(?ms)^{re.escape(name)}\(\)\s*\{{(.*?)^\}}", text)
    assert match is not None, f"нет функции {name}()"
    return match.span()


def _write_report(
    path: Path,
    losses: dict[str, object],
    *,
    scope: str = "checkpoints",
) -> Path:
    """Отчёт ``axiom-eval-checkpoint/1`` с несколькими чекпоинтами."""
    if scope == "checkpoints":
        document = {
            "schema": "axiom-eval-checkpoint/1",
            "checkpoints": {
                name: {"w_holdout": {"loss": loss, "ppl": 1.0}}
                for name, loss in losses.items()
            },
        }
    else:
        document = {
            "schema": "axiom-eval-checkpoint/1",
            "entries": [
                {"name": name, "w_holdout": {"loss": loss, "ppl": 1.0}}
                for name, loss in losses.items()
            ],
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
        "DIAG=/home/roman/axiom-run/diag-transition-46500",
        "REPO=/home/roman/axiom",
        "PY=/home/roman/venv-axiom-0112/bin/python",
        "EVAL=$REPO/tools/eval_checkpoint.py",
        "DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy",
        "PRE=/home/roman/axiom-run/diag-45500/pre.bin",
        "POST=/home/roman/axiom-run/diag-45500/post.bin",
        "BASE_CKPT=/home/roman/gb10-shared/diag-ckpts/step-00044100",
        "TARGET_STEP=46500",
        "CKPT_MAX_STEP=46600",
        "DEGRADE_THRESHOLD=0.32",
        "IMPROVE_THRESHOLD=0.22",
        "MAX_TOKENS=524288",
        "PRE_BYTES=4194304",
        "POST_BYTES=4194304",
        "BASE_NAME=c44100",
        "STOP_WAIT_SECS=300",
        "ORCH_WAIT_SECS=120",
        "GPU_WAIT_SECS=120",
        "EVAL_TIMEOUT_SECS=1500",
        "RESTART_CHECK_SECS=60",
    )
    for line in expected_lines:
        # Значение фиксировано; хвостовой комментарий на строке допустим.
        assert re.search(rf"(?m)^{re.escape(line)}(?:\s+#.*)?$", text), line


def test_no_recursive_force_removal() -> None:
    flattened = re.sub(r"\s+", " ", _script_text())
    assert "rm -rf" not in flattened
    assert "rm -fr" not in flattened


def test_no_git_invocations_outside_comments() -> None:
    for number, line in enumerate(_script_text().splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        assert re.search(r"(?<![\w-])git\s", line) is None, f"строка {number}: {line}"


def test_traps_on_exit_int_term_call_restart_and_done() -> None:
    text = _script_text()
    assert re.search(r"(?m)^trap 'cleanup_on_exit' EXIT$", text) is not None
    assert re.search(r"(?m)^trap 'on_signal INT 130' INT$", text) is not None
    assert re.search(r"(?m)^trap 'on_signal TERM 143' TERM$", text) is not None

    cleanup = _function_body(text, "cleanup_on_exit")
    signal = _function_body(text, "on_signal")
    for body in (cleanup, signal):
        assert "restart_training" in body
        assert "mark_done" in body
        # Маркер done создаётся только после попытки перезапуска (ТЗ, п. 10).
        assert body.index("restart_training") < body.index("mark_done")


def test_restart_training_is_the_only_stop_remover() -> None:
    text = _script_text()
    lines = text.splitlines()
    removals = [
        (index, line)
        for index, line in enumerate(lines)
        if not line.lstrip().startswith("#")
        and "STOP_FILE" in line
        and re.search(r"\brm\b", line)
    ]
    assert len(removals) == 1, removals
    restart_start, restart_end = _function_span(text, "restart_training")
    offset = sum(len(line) + 1 for line in lines[: removals[0][0]])
    assert restart_start <= offset < restart_end, "rm STOP вне restart_training"

    # restart_training вызывается только из ловушек EXIT/INT/TERM.
    calls = [
        (index, line)
        for index, line in enumerate(lines)
        if re.match(r"^\s*restart_training\s*$", line)
    ]
    assert len(calls) == 2, calls
    trap_spans = [
        _function_span(text, "cleanup_on_exit"),
        _function_span(text, "on_signal"),
    ]
    for index, _ in calls:
        offset = sum(len(line) + 1 for line in lines[:index])
        assert any(start <= offset < end for start, end in trap_spans), (
            f"вызов restart_training вне ловушек: строка {index + 1}"
        )


def test_main_never_removes_stop_and_keeps_it_through_evals() -> None:
    text = _script_text()
    main_body = _function_body(text, "main")
    assert "rm " not in "\n".join(
        line for line in main_body.splitlines() if not line.lstrip().startswith("#")
    )
    assert "restart_training" not in main_body
    # STOP-файл создаётся в stop_trainer, который вызывается до оценок.
    stop_body = _function_body(text, "stop_trainer")
    assert ': >"$STOP_FILE"' in stop_body
    assert re.search(r"\brm\b", stop_body) is None


def test_step_order_stop_kill_gpu_backup_evals_summary() -> None:
    main_body = _function_body(_script_text(), "main")
    order = [
        "wait_for_checkpoint",
        "stop_trainer",
        "kill_orchestrator",
        "wait_gpu_free",
        "backup_checkpoint",
        'run_eval "$PRE"',
        'run_eval "$POST"',
        "compute_summary",
        "exit 0",
    ]
    positions = [main_body.index(fragment) for fragment in order]
    assert positions == sorted(positions), positions


def test_pkill_and_pgrep_patterns_are_anchored() -> None:
    text = _script_text()
    assert (
        "TRAINER_RE='^/home/roman/venv-axiom-0112/bin/python tools/pretrain_run[.]py'"
        in text
    )
    assert (
        'pkill -TERM -f "^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh"'
        in text
    )
    assert 'pgrep -f -- "$pattern"' in text
    # Собственный shell и сам pgrep/pkill исключаются из выдачи.
    assert '[ "$pid" = "$$" ]' in text
    assert "pgrep|pkill" in text
    # Каждый pkill обязан нести якорь ^ и литеральную точку [.].
    pkill_lines = [
        line
        for line in text.splitlines()
        if re.search(r"^\s*pkill\b", line) and not line.lstrip().startswith("#")
    ]
    assert pkill_lines
    for line in pkill_lines:
        assert "^" in line and "[.]" in line, line


def test_stop_creation_and_kill_are_ordered_in_functions() -> None:
    text = _script_text()
    stop_body = _function_body(text, "stop_trainer")
    kill_body = _function_body(text, "kill_orchestrator")
    assert ': >"$STOP_FILE"' in stop_body
    assert "trainer_alive" in stop_body
    assert (
        'pkill -TERM -f "^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh"'
        in kill_body
    )
    assert "trainer_alive" in kill_body and "orchestrator_alive" in kill_body
    # STOP не удаляется ни в одной из функций остановки.
    for body in (stop_body, kill_body):
        assert re.search(r"\brm\b.*STOP_FILE", body) is None


def test_gpu_check_contract() -> None:
    text = _script_text()
    assert "nvidia-smi --query-compute-apps=pid --format=csv,noheader" in text
    assert "GPU_POLL_SECS=5" in text
    body = _function_body(text, "wait_gpu_free")
    assert "return 0" in body
    assert "WARN: GPU занят" in body


def test_backup_contract() -> None:
    text = _script_text()
    assert 'cp -al -- "$CKPT" "$dest"' in text
    assert "/home/roman/gb10-shared/diag-ckpts" in text
    body = _function_body(text, "backup_checkpoint")
    assert '[ -d "$dest" ]' in body


def test_eval_commands_match_contract() -> None:
    text = _script_text()
    assert 'timeout --kill-after="$EVAL_KILL_AFTER_SECS" "$EVAL_TIMEOUT_SECS" env' in text
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in text
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION=0.9" in text
    assert '--ckpt "$BASE_NAME=$BASE_CKPT"' in text
    assert '--ckpt "c${CKPT_STEP}=$CKPT"' in text
    assert '--domain-ids "$DOMAIN"' in text
    assert '--w-shard "$shard"' in text
    assert "--seq 2048" in text
    assert '--max-tokens "$MAX_TOKENS"' in text
    assert "--chunk-size 32" in text
    assert "</dev/null" in text
    # После каждого вызова логируются rc и наличие отчёта.
    body = _function_body(text, "run_eval")
    assert "rc=$?" in body
    assert '[ -f "$out" ]' in body


def test_summary_fallback_has_transition_contract_fields() -> None:
    body = _function_body(_script_text(), "write_inconclusive_summary")
    for field in TRANSITION_FIELDS:
        assert f'"{field}"' in body, field
    assert '"verdict": "inconclusive"' in body


def test_summary_wiring_uses_both_checkpoint_names() -> None:
    text = _script_text()
    body = _function_body(text, "compute_summary")
    assert "--mode transition" in body
    assert '--base-name "$BASE_NAME"' in body
    assert '--new-name "c${CKPT_STEP}"' in body
    assert '--degrade-threshold "$DEGRADE_THRESHOLD"' in body
    assert '--improve-threshold "$IMPROVE_THRESHOLD"' in body
    assert '--out "$SUMMARY_JSON"' in body
    assert "write_inconclusive_summary" in body


def test_restart_launch_contract() -> None:
    text = _script_text()
    assert 'setsid nohup bash "$ORCH" >>"$RESTART_LOG" 2>&1 </dev/null &' in text
    body = _function_body(text, "restart_training")
    assert "training_alive" in body
    assert 'sleep "$RESTART_CHECK_SECS"' in body
    assert "перезапуск подтверждён" in body


# --------------------------------------------------------------------------- #
# --dry-run и аргументы
# --------------------------------------------------------------------------- #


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
    assert "46500" in result.stdout
    assert "STOP" in result.stdout
    assert "degrades_further" in result.stdout
    assert "improving" in result.stdout
    assert "перезапуск" in result.stdout.lower()
    assert list(tmp_path.iterdir()) == []


def test_dry_run_precedes_side_effects() -> None:
    text = _script_text()
    assert text.index("print_dry_run") < text.index('mkdir -p -- "$DIAG"')
    dry_run_case = text.index("--dry-run)")
    mkdir_position = text.index('mkdir -p -- "$DIAG"')
    assert dry_run_case < mkdir_position
    assert "exit 0" in text[dry_run_case:mkdir_position]


def test_unknown_argument_exits_64() -> None:
    result = subprocess.run(
        [str(SCRIPT), "--nonsense"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 64
    assert "неизвестный аргумент" in result.stderr


def test_dry_run_rejects_extra_arguments() -> None:
    result = subprocess.run(
        [str(SCRIPT), "--dry-run", "extra"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 64


# --------------------------------------------------------------------------- #
# Разбор сводки перехода W→Q
# --------------------------------------------------------------------------- #


def _transition_reports(
    tmp_path: Path,
    *,
    new_pre: object,
    new_post: object = 4.55,
    scope: str = "checkpoints",
) -> tuple[Path, Path]:
    pre = _write_report(
        tmp_path / "pre.json",
        {"c44100": BASE_PRE, "c46500": new_pre},
        scope=scope,
    )
    post = _write_report(
        tmp_path / "post.json",
        {"c44100": BASE_POST, "c46500": new_post},
        scope=scope,
    )
    return pre, post


def test_transition_degrades_further(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=4.68)

    summary = module.build_transition_summary(
        "/ckpt/step-00046500", pre, post, "c44100", "c46500"
    )

    assert set(summary) == TRANSITION_FIELDS
    assert summary["ckpt"] == "/ckpt/step-00046500"
    assert summary["pre_base"] == pytest.approx(BASE_PRE)
    assert summary["pre_new"] == pytest.approx(4.68)
    assert summary["delta_pre"] == pytest.approx(4.68 - BASE_PRE)
    assert summary["post_base"] == pytest.approx(BASE_POST)
    assert summary["post_new"] == pytest.approx(4.55)
    assert summary["delta_post"] == pytest.approx(4.55 - BASE_POST)
    assert summary["verdict"] == "degrades_further"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", summary["ts"])


@pytest.mark.parametrize("delta", [0.22, 0.32])
def test_transition_boundaries_are_stable(tmp_path: Path, delta: float) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=BASE_PRE + delta)

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["delta_pre"] == pytest.approx(delta)
    assert summary["verdict"] == "stable"


def test_transition_below_lower_bound_is_improving(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=BASE_PRE + 0.2199)

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["delta_pre"] == pytest.approx(0.2199)
    assert summary["verdict"] == "improving"


def test_transition_above_upper_bound_is_degrades_further(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=BASE_PRE + 0.3201)

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["verdict"] == "degrades_further"


def test_transition_entries_schema_is_accepted(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=4.60, scope="entries")

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["pre_new"] == pytest.approx(4.60)
    assert summary["delta_pre"] == pytest.approx(4.60 - BASE_PRE)
    assert summary["verdict"] == "stable"


def test_transition_missing_named_checkpoint_is_inconclusive(tmp_path: Path) -> None:
    module = _helper_module()
    pre = _write_report(tmp_path / "pre.json", {"c44100": BASE_PRE})
    post = _write_report(
        tmp_path / "post.json", {"c44100": BASE_POST, "c46500": 4.55}
    )
    errors: list[str] = []

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500", errors=errors
    )

    assert summary["pre_new"] is None
    assert summary["delta_pre"] is None
    # Post-половина разобрана полностью — она не зависит от pre_new.
    assert summary["delta_post"] == pytest.approx(4.55 - BASE_POST)
    assert summary["verdict"] == "inconclusive"
    assert errors and errors[0].startswith("pre_new")


def test_transition_missing_post_report_keeps_pre_verdict(tmp_path: Path) -> None:
    """Вердикт определён по delta_pre; post-половина остаётся null."""
    module = _helper_module()
    pre = _write_report(
        tmp_path / "pre.json", {"c44100": BASE_PRE, "c46500": 4.60}
    )
    errors: list[str] = []

    summary = module.build_transition_summary(
        "step",
        pre,
        tmp_path / "post.json",
        "c44100",
        "c46500",
        errors=errors,
    )

    assert summary["pre_base"] == pytest.approx(BASE_PRE)
    assert summary["pre_new"] == pytest.approx(4.60)
    assert summary["delta_pre"] == pytest.approx(4.60 - BASE_PRE)
    assert summary["post_base"] is None
    assert summary["post_new"] is None
    assert summary["delta_post"] is None
    assert summary["verdict"] == "stable"
    assert errors and errors[0].startswith("post_base")


def test_transition_malformed_report_is_inconclusive(tmp_path: Path) -> None:
    module = _helper_module()
    pre = tmp_path / "pre.json"
    pre.write_text("{not valid json", encoding="utf-8")
    post = _write_report(
        tmp_path / "post.json", {"c44100": BASE_POST, "c46500": 4.55}
    )

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["pre_base"] is None
    assert summary["verdict"] == "inconclusive"


def test_transition_nonfinite_loss_is_inconclusive(tmp_path: Path) -> None:
    module = _helper_module()
    pre = tmp_path / "pre.json"
    pre.write_text(
        json.dumps(
            {
                "checkpoints": {
                    "c44100": {"w_holdout": {"loss": BASE_PRE}},
                    "c46500": {"w_holdout": {"loss": float("nan")}},
                }
            }
        ),
        encoding="utf-8",
    )
    post = _write_report(
        tmp_path / "post.json", {"c44100": BASE_POST, "c46500": 4.55}
    )

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500"
    )

    assert summary["verdict"] == "inconclusive"


def test_transition_rejects_inverted_thresholds(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=4.60)

    with pytest.raises(ValueError):
        module.build_transition_summary(
            "step",
            pre,
            post,
            "c44100",
            "c46500",
            degrade_threshold=0.2,
            improve_threshold=0.3,
        )


def test_named_loss_supports_both_checkpoint_names(tmp_path: Path) -> None:
    module = _helper_module()
    report = _write_report(
        tmp_path / "report.json",
        {"c44100": BASE_PRE, "c46500": 4.68},
    )
    document = json.loads(report.read_text(encoding="utf-8"))

    assert module.extract_named_loss(document, "c44100") == pytest.approx(BASE_PRE)
    assert module.extract_named_loss(document, "c46500") == pytest.approx(4.68)


def test_legacy_mode_rejects_ambiguous_two_checkpoint_report(tmp_path: Path) -> None:
    """Legacy-разбор не угадывает запись: два чекпоинта → inconclusive."""
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=4.68)

    summary = module.build_summary("step", pre, post, 4.365)

    assert summary["verdict"] == "inconclusive"


def test_transition_timestamp_is_utc(tmp_path: Path) -> None:
    module = _helper_module()
    pre, post = _transition_reports(tmp_path, new_pre=4.60)
    moment = datetime(2026, 11, 16, 6, 45, tzinfo=timezone.utc)

    summary = module.build_transition_summary(
        "step", pre, post, "c44100", "c46500", now=moment
    )

    assert summary["ts"] == "2026-11-16T06:45:00Z"


def test_transition_cli_writes_contract_file(tmp_path: Path) -> None:
    pre, post = _transition_reports(tmp_path, new_pre=4.68)
    out = tmp_path / "nested" / "summary.json"

    result = subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "--mode",
            "transition",
            "--ckpt",
            "/ckpt/step-00046500",
            "--pre",
            str(pre),
            "--post",
            str(post),
            "--base-name",
            "c44100",
            "--new-name",
            "c46500",
            "--degrade-threshold",
            "0.32",
            "--improve-threshold",
            "0.22",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    document = json.loads(out.read_text(encoding="utf-8"))
    assert set(document) == TRANSITION_FIELDS
    assert document["verdict"] == "degrades_further"
    assert document["delta_pre"] == pytest.approx(4.68 - BASE_PRE)


def test_transition_cli_requires_checkpoint_names(tmp_path: Path) -> None:
    pre, post = _transition_reports(tmp_path, new_pre=4.60)

    result = subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "--mode",
            "transition",
            "--ckpt",
            "step",
            "--pre",
            str(pre),
            "--post",
            str(post),
            "--out",
            str(tmp_path / "summary.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--base-name" in result.stderr


def test_legacy_cli_mode_is_default_and_unchanged(tmp_path: Path) -> None:
    pre = _write_report(tmp_path / "pre.json", {"step45500": 4.30})
    post = _write_report(tmp_path / "post.json", {"step45500": 4.32})
    out = tmp_path / "summary.json"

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
    assert set(document) == LEGACY_FIELDS
    assert document["verdict"] == "no_global_degradation"
    assert document["delta"] == pytest.approx(0.02)
