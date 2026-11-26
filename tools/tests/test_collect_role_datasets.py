"""Приёмочные тесты ``tools/collect_role_datasets.py`` (ADR-078, ``stage_set v2``).

Проверяется то, что стадия ``sft_roles`` принимает как вход
(``docs/specs/SFT-ROLES-STAGE.delta.md`` §2):

* раскладка снапшота: ``<role>/train.jsonl``, ``<role>/golden.jsonl``,
  ``<role>/card.json``, ``mix/train.jsonl``, ``manifest.json``;
* карточка: ``sha256`` файлов, лицензии, сплиты, бюджет ADR-071 и честный
  дефицит записей до бюджета (n ≠ бюджет);
* изоляция golden: в train только ``split: train``, пересечений нет ни по id,
  ни по содержимому записи;
* детерминизм при том же сиде (хеши данных совпадают);
* ``--verify``: OK на целом снапшоте и FAIL на подменённом файле;
* отказ писать датасет внутрь репозитория (C-032/C-033);
* отказ роли R2 без журнала режимов (источник пуст — не выдумываем).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "collect_role_datasets.py"
FIXED_DATE = "2026-11-26T00:00:00+00:00"


def _env(sandbox: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["HOME"] = str(sandbox)
    return env


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = _env(repo.parent)
    env["GIT_AUTHOR_DATE"] = FIXED_DATE
    env["GIT_COMMITTER_DATE"] = FIXED_DATE
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "harness@example.invalid")
    _git(repo, "config", "user.name", "collect harness")
    adr = repo / "docs" / "adr" / "ADR-900-base.md"
    _write(
        adr,
        "# ADR-900\n\n"
        "## Пороги и гейты\n"
        "Порог задержки ≤ 500 мс фиксируется в CONSTRAINTS.yaml.\n"
        "Гейт закрывается только полным прогоном конвейера.\n\n"
        "## Бюджет и лимиты\n"
        "Бюджет стадии ≤ 40 GPU-часов, лимит проверяется перед запуском.\n"
        "Порог стоимости ≤ 200 единиц для среза.\n",
    )
    _write(
        repo / "model" / "policy.md",
        "# Политика\n\n"
        "Порог ретраев ≤ 3 попытки на стадию обучения.\n"
        "Порог бюджета ≤ 38 GPU-часов на смоук-прогон.\n",
    )
    _write(repo / "ARCHITECTURE-SPINE.md", "# Spine\n\nПравило AD-1.\n")
    _write(repo / "CONSTRAINTS.yaml", "rules:\n  - id: C-001\n    threshold: 500\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")

    _write(
        adr,
        "# ADR-900\n\n"
        "## Пороги и гейты\n"
        "Порог задержки ≤ 700 мс фиксируется в CONSTRAINTS.yaml.\n"
        "Гейт закрывается только полным прогоном конвейера.\n\n"
        "## Бюджет и лимиты\n"
        "Бюджет стадии ≤ 40 GPU-часов, лимит проверяется перед запуском.\n"
        "Порог стоимости ≤ 260 единиц для среза.\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "adr change")

    _write(
        repo / "model" / "policy.md",
        "# Политика\n\n"
        "Порог ретраев ≤ 5 попыток на стадию обучения.\n"
        "Порог бюджета ≤ 38 GPU-часов на смоук-прогон.\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "model change")
    return repo


def _make_evidence(repo: Path) -> Path:
    """Создать ``evidence`` ВНУТРИ репозитория: производитель ищет ``<repo>/evidence``."""
    evidence = repo / "evidence"
    evidence.mkdir()
    _write(
        evidence / "run-ok" / "run-journal.json",
        json.dumps(
            {
                "stages": [
                    {"name": "pretrain", "status": "executed", "exit_code": 0},
                    {"name": "rl", "status": "executed", "exit_code": 0},
                ]
            }
        ),
    )
    _write(
        evidence / "run-partial.json",
        json.dumps(
            {
                "checks": {
                    "gate_a": {"status": "executed", "exit_code": 0},
                    "gate_b": {"status": "skipped"},
                }
            }
        ),
    )
    _write(
        evidence / "run-blocked.json",
        json.dumps(
            {
                "runs": [
                    {"task_id": "task_ok", "passed": True, "exit_code": 0},
                    {"task_id": "task_bad", "passed": False, "exit_code": 2},
                ]
            }
        ),
    )
    return evidence


def _make_ledger(path: Path, events: int = 10) -> Path:
    steps = ["read_file", "write_file", "grep", "glob"]
    rows = []
    for index in range(events):
        step = steps[index % len(steps)]
        rows.append(
            {
                "mode": "design",
                "step": step,
                "tool": step,
                "channel": "native",
                "verdict": "ok",
                "ts": f"2026-01-01T00:00:{index:02d}Z",
                "source": "agent",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _run_collect(
    repo: Path,
    out_root: Path,
    snapshot: str,
    *,
    roles: str = "r9,r4,r2",
    seed: int = 1337,
    ledger: Path | None = None,
    extra: list[str] | None = None,
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(TOOL),
        "--repo",
        str(repo),
        "--roles",
        roles,
        "--out-root",
        str(out_root),
        "--snapshot",
        snapshot,
        "--seed",
        str(seed),
        "--n-r9",
        "40",
        "--n-r4",
        "0",
        "--synth-r4",
        "20",
        "--n-r2",
        "2",
        "--synth-r2",
        "4",
        "--quiet",
    ]
    if ledger is not None:
        cmd.extend(["--ledger", str(ledger)])
    if extra:
        cmd.extend(extra)
    return subprocess.run(
        cmd, capture_output=True, text=True, env=_env(repo.parent), timeout=900
    )


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("collect-role-datasets")
    repo = _make_repo(root)
    _make_evidence(repo)
    ledger = _make_ledger(root / "mode-ledger.jsonl")
    out_root = root / "datasets"
    first = _run_collect(repo, out_root, "t1", ledger=ledger)
    assert first.returncode == 0, first.stderr
    second = _run_collect(repo, out_root, "t2", ledger=ledger)
    assert second.returncode == 0, second.stderr
    return {
        "root": root,
        "repo": repo,
        "ledger": ledger,
        "out_root": out_root,
        "snapshot": out_root / "t1",
        "twin": out_root / "t2",
        "proc": first,
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_layout_matches_stage_contract(snapshots: dict) -> None:
    snapshot = snapshots["snapshot"]
    for name in ("manifest.json", "builder/card.json", "mix/train.jsonl"):
        assert (snapshot / name).is_file(), name
    for role in ("r2", "r9", "r4"):
        assert (snapshot / role / "train.jsonl").is_file(), role
        assert (snapshot / role / "golden.jsonl").is_file(), role
        assert (snapshot / role / "card.json").is_file(), role
    manifest = _read_json(snapshot / "manifest.json")
    assert manifest["schema"] == "axiom-role-datasets/1"
    assert manifest["stage"]["contract"] == "sft-roles"
    assert manifest["stage"]["stage_set"] == "v2"
    assert manifest["stage"]["train_only"] is True
    assert manifest["role_contract"] == "axiom/role-sft-v1"
    assert set(manifest["roles"]) == {"r2", "r9", "r4"}
    assert manifest["variants"]["V1"] == ["mix/train.jsonl"]


def test_cards_carry_sha256_licenses_and_budget(snapshots: dict) -> None:
    snapshot = snapshots["snapshot"]
    manifest = _read_json(snapshot / "manifest.json")
    budgets = {"r2": 8_000_000, "r9": 5_000_000, "r4": 5_000_000}
    for role, entry in manifest["roles"].items():
        card = _read_json(snapshot / role / "card.json")
        assert card["schema"] == "axiom-role-dataset-card/1"
        assert card["role"] == role.upper()
        assert card["stage"]["train_only"] is True
        assert card["sources"]["licenses"], role
        assert card["scale"]["budget_tokens"] == budgets[role]
        assert card["scale"]["deficit_records"] >= 0
        assert card["scale"]["epochs_for_budget"] is not None
        assert card["scale"]["epochs_for_budget"] == round(
            card["scale"]["budget_tokens"]
            / max(1, card["scale"]["tokens_all_estimate"]),
            2,
        )
        for split in ("train", "golden"):
            meta = card["files"][split]
            payload = (snapshot / meta["path"]).read_bytes()
            assert meta["sha256"] == hashlib.sha256(payload).hexdigest()
            assert meta["records"] == len(_read_jsonl(snapshot / meta["path"]))
        assert entry["card_sha256"] == hashlib.sha256(
            (snapshot / entry["card"]).read_bytes()
        ).hexdigest()
        journal_card = card["journal_card"]
        assert journal_card["sha256"] == card["files"]["train"]["sha256"]
        assert journal_card["train"] == card["splits"]["train"]
        assert journal_card["golden_excluded"] == card["splits"]["golden"]
        assert journal_card["licenses"] == card["sources"]["licenses"]
        assert journal_card["tokens_estimate"] == card["scale"][
            "tokens_train_estimate"
        ]


def test_train_is_train_only_and_roles_are_separated(snapshots: dict) -> None:
    snapshot = snapshots["snapshot"]
    all_ids: set[str] = set()
    for role in ("r2", "r9", "r4"):
        train = _read_jsonl(snapshot / role / "train.jsonl")
        golden = _read_jsonl(snapshot / role / "golden.jsonl")
        assert train, role
        for record in train:
            assert record["role"] == role.upper()
            assert record["meta"]["split"] == "train"
        for record in golden:
            assert record["role"] == role.upper()
            assert record["meta"]["split"] == "golden"
        role_ids = {record["id"] for record in train}
        assert role_ids.isdisjoint({record["id"] for record in golden})
        assert all_ids.isdisjoint(role_ids | {r["id"] for r in golden})
        all_ids |= role_ids | {r["id"] for r in golden}


def test_mix_equals_union_of_role_trains(snapshots: dict) -> None:
    snapshot = snapshots["snapshot"]
    mix = _read_jsonl(snapshot / "mix" / "train.jsonl")
    union = []
    for role in ("r2", "r9", "r4"):
        union.extend(_read_jsonl(snapshot / role / "train.jsonl"))
    assert [record["id"] for record in mix] == sorted(record["id"] for record in union)
    assert all(record["meta"]["split"] == "train" for record in mix)
    manifest = _read_json(snapshot / "manifest.json")
    assert manifest["mix"]["records"] == len(mix)


def test_manifest_links_variant_budgets_to_tokens(snapshots: dict) -> None:
    manifest = _read_json(snapshots["snapshot"] / "manifest.json")
    variant_budgets = manifest["variant_budgets"]
    assert variant_budgets["budgets_tokens"] == {
        "V1": 6_000_000,
        "V2-R2": 8_000_000,
        "V3": 2_000_000,
        "V4": 2_000_000,
    }
    assert set(variant_budgets["epochs_estimate"]) == {"V1", "V2-R2", "V3", "V4"}
    mix_tokens = manifest["mix"]["tokens_estimate"]
    assert variant_budgets["epochs_estimate"]["V1"] == round(
        6_000_000 / mix_tokens, 2
    )
    assert variant_budgets["tokens_available"]["V1"] == mix_tokens


def test_determinism_same_seed(snapshots: dict) -> None:
    first = _read_json(snapshots["snapshot"] / "manifest.json")
    second = _read_json(snapshots["twin"] / "manifest.json")
    assert first["totals"] == second["totals"]
    for role in ("r2", "r9", "r4"):
        assert (
            first["roles"][role]["train_sha256"]
            == second["roles"][role]["train_sha256"]
        )
        assert (
            first["roles"][role]["golden_sha256"]
            == second["roles"][role]["golden_sha256"]
        )
    assert first["mix"]["sha256"] == second["mix"]["sha256"]


def test_verify_accepts_clean_snapshot(snapshots: dict) -> None:
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--verify", str(snapshots["snapshot"])],
        capture_output=True,
        text=True,
        env=_env(snapshots["repo"].parent),
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    assert "verify OK" in proc.stderr


def test_verify_rejects_tampered_file(
    snapshots: dict, tmp_path: Path
) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(snapshots["snapshot"], broken)
    train = broken / "r9" / "train.jsonl"
    train.write_bytes(train.read_bytes() + b"\n")
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--verify", str(broken)],
        capture_output=True,
        text=True,
        env=_env(snapshots["repo"].parent),
        timeout=600,
    )
    assert proc.returncode == 1
    assert "sha256" in proc.stderr


def test_refuses_dataset_inside_repo(snapshots: dict) -> None:
    proc = _run_collect(
        snapshots["repo"],
        snapshots["repo"] / "data" / "roles",
        "inside",
        ledger=snapshots["ledger"],
    )
    assert proc.returncode == 2
    assert "внутри репозитория запрещены" in proc.stderr


def test_r2_without_ledger_fails_loudly(snapshots: dict) -> None:
    proc = _run_collect(
        snapshots["repo"],
        snapshots["out_root"],
        "no-ledger",
        roles="r2",
        extra=["--n-r9", "0", "--synth-r4", "0"],
    )
    assert proc.returncode == 2
    assert "ledger" in proc.stderr.lower() or "журнал" in proc.stderr.lower()


def test_meta_absolute_path_is_error_and_content_is_warning(
    snapshots: dict,
) -> None:
    sys.path.insert(0, str(TOOL.parent))
    import collect_role_datasets as collector  # noqa: PLC0415

    train = _read_jsonl(snapshots["snapshot"] / "r9" / "train.jsonl")
    record = json.loads(json.dumps(train[0], ensure_ascii=False))
    record["meta"]["source"] = "/home/analyst/secret-stand/evidence.json:1"
    report = collector._validate_bundle("r9", [record], [])
    assert report["errors"], "абсолютный путь в meta.source обязан ломать сборку"
    assert report["checks"]["absolute_paths_meta"] > 0

    record = json.loads(json.dumps(train[0], ensure_ascii=False))
    record["messages"][1]["content"] += "\nПуть тома: /home/analyst/data/checkpoints"
    report = collector._validate_bundle("r9", [record], [])
    assert not report["errors"], report["errors"]
    assert report["warnings"], "путь в content — предупреждение, не отказ"


def test_scale_reports_records_needed_for_budget(snapshots: dict) -> None:
    sys.path.insert(0, str(TOOL.parent))
    import collect_role_datasets as collector  # noqa: PLC0415

    train = _read_jsonl(snapshots["snapshot"] / "r9" / "train.jsonl")
    scale = collector._scale("r9", train, [])
    assert scale["budget_tokens"] == 5_000_000
    assert scale["tokens_train_estimate"] > 0
    assert scale["records_for_budget"] >= scale["train_records"]
    assert scale["deficit_records"] == (
        scale["records_for_budget"] - scale["train_records"]
    )
    assert 0.0 < scale["covered_frac"] < 1.0


def _make_miner_ledger(path: Path) -> Path:
    """Журнал режимов с инструментами, совпадающими с позитивными парами сессий."""
    tools = ["read_file", "write_file", "mode_resolve"]
    rows = []
    for index, tool in enumerate(tools * 4):
        rows.append(
            {
                "mode": "design",
                "step": tool,
                "tool": tool,
                "channel": "native",
                "verdict": "ok",
                "ts": f"2026-01-01T00:00:{index:02d}Z",
                "source": "agent",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _make_sessions(root: Path, positives: int = 40, refusals: int = 4) -> Path:
    """Журналы сессий: реальные пары «реплика → вызов» (positive + refusal)."""
    sessions = root / "sessions"
    sessions.mkdir()
    replicas = [
        "Спроектируй платёжный шлюз к СБП и перечисли шаги",
        "Составь план миграции данных и согласуй его с командой",
        "Проверь текущий режим и верни статус одним словом",
        "Разбери по шагам подключение нового хранилища",
    ]
    tools = ["read_file", "write_file", "mode_resolve", "read_file"]
    args = [
        {"path": "docs/adr/ADR-001.md", "offset": 0, "limit": 12},
        {"path": "docs/adr/ADR-002.md", "content": "текст"},
        {"mode": "design"},
        {"path": "docs/adr/ADR-003.md"},
    ]
    for index in range(positives):
        i = index % len(replicas)
        arg = json.loads(json.dumps(args[i]))
        if "limit" in arg:
            # Разные аргументы, чтобы ответы не совпали: иначе 12-граммовая
            # дедупликация демотирует golden-пары.
            arg["limit"] = 10 + index
        replica = f"{replicas[i]} (вариант {index})"
        session = sessions / f"pos-{index:03d}.jsonl"
        session.write_text(
            "\n".join(
                [
                    json.dumps(
                        {"kind": "user", "content": replica, "ts": "2026-01-01T00:00:00Z"},
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "kind": "assistant",
                            "tool_calls": [{"name": tools[i], "arguments": arg}],
                            "ts": "2026-01-01T00:00:01Z",
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    for index in range(refusals):
        session = sessions / f"ref-{index:03d}.jsonl"
        session.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "kind": "user",
                            "content": f"Запусти диагностику хоста и пришли вывод консоли (вариант {index})",
                            "ts": "2026-01-01T00:00:00Z",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "kind": "assistant",
                            "tool_calls": [{"name": "bash", "arguments": {"command": "ls -la"}}],
                            "ts": "2026-01-01T00:00:01Z",
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    return sessions


def test_r2_mined_from_sessions(tmp_path: Path) -> None:
    """Стык добытчика R2 со входом стадии: --r2-sessions → r2/train.jsonl снапшота."""
    root = tmp_path / "mined"
    root.mkdir()
    repo = _make_repo(root)
    _make_evidence(repo)
    ledger = _make_miner_ledger(root / "mode-ledger.jsonl")
    sessions = _make_sessions(root)
    out_root = root / "datasets"

    cmd = [
        sys.executable,
        str(TOOL),
        "--repo",
        str(repo),
        "--roles",
        "r2",
        "--out-root",
        str(out_root),
        "--snapshot",
        "mined",
        "--seed",
        "1337",
        "--golden-frac",
        "0.5",
        "--n-r9",
        "0",
        "--n-r4",
        "0",
        "--synth-r4",
        "0",
        "--n-r2",
        "0",
        "--synth-r2",
        "0",
        "--ledger",
        str(ledger),
        "--r2-sessions",
        str(sessions),
        "--r2-refusal-min",
        "2",
        "--quiet",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=_env(repo.parent), timeout=900
    )
    assert proc.returncode == 0, proc.stderr

    snapshot = out_root / "mined"
    train = _read_jsonl(snapshot / "r2" / "train.jsonl")
    golden = _read_jsonl(snapshot / "r2" / "golden.jsonl")
    refusal = _read_jsonl(snapshot / "r2" / "golden_refusal.jsonl")
    manifest = _read_json(snapshot / "manifest.json")

    assert train, "R2 train из сессий обязан быть непустым"
    assert golden, "R2 golden из сессий обязан быть непустым"
    assert refusal, "R2 golden_refusal из сессий обязан быть непустым"
    assert manifest["builder_card"] is None, "чистый mined-R2 не пишет builder/card.json"
    assert manifest["r2_miner_card"] is not None
    assert manifest["r2_miner_card"]["counts"]["source"] == "mine_r2_pairs"

    # A4: golden — реальные дословные реплики, без синтетики и шаблонов.
    for record in golden:
        assert not record["meta"].get("synthetic")
        assert record["meta"]["source"].startswith("~")
        assert "Реплика архитектора:" in record["messages"][1]["content"]

    # A5: отказный сплит — только синтетика с null-эталоном.
    for record in refusal:
        assert record["meta"]["synthetic"] is True
        assert record["meta"]["expected"] is None

    # Реальные отказы (инструмент вне allowlist) попадают в train/golden.
    all_records = train + golden
    assert any(r["meta"].get("expected") is None for r in all_records)

    verify = subprocess.run(
        [sys.executable, str(TOOL), "--verify", str(snapshot)],
        capture_output=True,
        text=True,
        env=_env(repo.parent),
        timeout=600,
    )
    assert verify.returncode == 0, verify.stderr
    assert "verify OK" in verify.stderr


def test_r2_mined_alongside_built_roles(tmp_path: Path) -> None:
    """Смешанный прогон: R2 из сессий + R9 из evidence в одном снапшоте."""
    root = tmp_path / "mixed"
    root.mkdir()
    repo = _make_repo(root)
    _make_evidence(repo)
    ledger = _make_miner_ledger(root / "mode-ledger.jsonl")
    sessions = _make_sessions(root, positives=200, refusals=10)
    out_root = root / "datasets"

    cmd = [
        sys.executable,
        str(TOOL),
        "--repo",
        str(repo),
        "--roles",
        "r2,r9",
        "--out-root",
        str(out_root),
        "--snapshot",
        "mixed",
        "--seed",
        "1337",
        "--golden-frac",
        "0.10",
        "--n-r9",
        "40",
        "--n-r4",
        "0",
        "--synth-r4",
        "0",
        "--n-r2",
        "0",
        "--synth-r2",
        "0",
        "--ledger",
        str(ledger),
        "--r2-sessions",
        str(sessions),
        "--r2-refusal-min",
        "20",
        "--quiet",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=_env(repo.parent), timeout=900
    )
    assert proc.returncode == 0, proc.stderr

    snapshot = out_root / "mixed"
    manifest = _read_json(snapshot / "manifest.json")
    r2_card = _read_json(snapshot / "r2" / "card.json")
    r9_card = _read_json(snapshot / "r9" / "card.json")

    assert manifest["builder_card"] is not None
    assert set(manifest["builder_card"]["records"]) == {"r9"}
    assert manifest["r2_miner_card"] is not None
    assert r2_card["sources"]["r2_source"] == "mine_r2_pairs"
    assert r9_card["sources"]["r2_source"] == "build_role_sft"
    assert any("сессий" in lic for lic in r2_card["sources"]["licenses"])
    assert (snapshot / "r2" / "golden_refusal.jsonl").is_file()
    assert not (snapshot / "r9" / "golden_refusal.jsonl").exists()

    verify = subprocess.run(
        [sys.executable, str(TOOL), "--verify", str(snapshot)],
        capture_output=True,
        text=True,
        env=_env(repo.parent),
        timeout=600,
    )
    assert verify.returncode == 0, verify.stderr
    assert "verify OK" in verify.stderr
