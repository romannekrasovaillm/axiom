"""Тесты писателя журнала стадии ``sft_roles`` (спека §3, ADR-078).

Проверяется:

* собранный журнал проходит **тот же** страж ``check_stage_journal`` (PASS);
* CLI пишет файл, и внешний вызов ``tools/check_stage_journal.py --stage
  sft_roles`` по нему возвращает 0;
* смета AD-8 обязательна: отсутствие файла или чужой ``run_ref`` — отказ;
* карточка без лицензий, неподнявшийся лосс и превышение GPU-часов — отказ;
* абсолютный путь чекпойнта запрещён (ADR-014 п. 8);
* повторная запись даёт побайтово тот же файл;
* ``--from-summary`` берёт значения из JSON прогона.

Синтетический журнал — валидная фикстура спеки §3; GPU не нужен.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_stage_journal  # noqa: E402
import write_sft_roles_journal as writer  # noqa: E402

RUN_REF = "axiom-sft-r9-v3-oracle"
TREE_HASH = "b" * 64


def _budget(tmp_path: Path, run_ref: str = RUN_REF, gpu_hours: float = 2.1) -> Path:
    path = tmp_path / "budget.json"
    path.write_text(
        json.dumps(
            {
                "schema": "budget-estimate/v1",
                "run_ref": run_ref,
                "gpu_type": "GB10",
                "gpu_hours_estimate": gpu_hours,
                "usd_estimate": 0.0,
                "limit_usd": 0.0,
                "budget_method": "ADR-072: 6·N·D с recompute; эмпирическая цена шага v2e",
                "stop_rule": "фиксированные 4000 шагов; превышение сметы — стоп",
                "approved_by": "architect — ADR-086 п. 6, offer-74",
                "created_at": "2026-11-29T20:40:00+03:00",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _card(tmp_path: Path, *, licenses: list[str] | None = None) -> Path:
    path = tmp_path / "card.json"
    payload = {
        "schema": "axiom-r9-oracle-sft-card/1",
        "splits": {"train": 3, "golden": 2},
        "golden_excluded": 2,
        "sha256": "a" * 64,
        "licenses": licenses if licenses is not None else ["private-corpus"],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _jsonl(tmp_path: Path, name: str, count: int) -> Path:
    path = tmp_path / name
    path.write_text("{}\n" * count, encoding="utf-8")
    return path


def _args(tmp_path: Path, budget: Path, card: Path, train: Path, golden: Path, out: Path) -> list[str]:
    return [
        "--run-ref",
        RUN_REF,
        "--variant",
        "V2",
        "--roles",
        "r9",
        "--dataset-card",
        str(card),
        "--train",
        str(train),
        "--golden",
        str(golden),
        "--tokens-seen",
        "2400000",
        "--loss-first",
        "1.5",
        "--loss-last",
        "0.4",
        "--seed",
        "1337",
        "--qat-weights",
        "off",
        "--checkpoint-path",
        "checkpoints/sft-roles-r9-oracle",
        "--checkpoint-tree-hash",
        TREE_HASH,
        "--gpu-hours",
        "1.9",
        "--wall-clock-s",
        "6840",
        "--budget",
        str(budget),
        "--out",
        str(out),
        "--json",
    ]


def _write(tmp_path: Path, **overrides) -> tuple[int, dict | None, Path]:
    budget = overrides.pop("budget", None) or _budget(tmp_path)
    card = overrides.pop("card", None) or _card(tmp_path)
    train = overrides.pop("train", None) or _jsonl(tmp_path, "train.jsonl", 3)
    golden = overrides.pop("golden", None) or _jsonl(tmp_path, "golden.jsonl", 2)
    out = overrides.pop("out", None) or (tmp_path / "stage-journal.json")
    args = _args(tmp_path, budget, card, train, golden, out)
    for index, value in overrides.items():
        # Замена значения аргумента по имени флага.
        flag = "--" + index.replace("_", "-")
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:
            args.extend([flag, str(value)])
    code = writer.main(args)
    journal = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
    return code, journal, out


def test_writer_produces_check_pass(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path)
    assert code == 0
    assert journal is not None
    assert journal["stage"] == "sft_roles"
    assert journal["stage_set_version"] == "v2"
    assert journal["dataset_card"]["train"] == 3
    assert journal["dataset_card"]["golden_excluded"] == 2
    findings, warnings = check_stage_journal.check_journal(journal, "sft_roles")
    assert findings == []
    assert warnings == []


def test_writer_cli_and_check_stage_journal_cli(tmp_path: Path) -> None:
    out = tmp_path / "stage-journal.json"
    budget = _budget(tmp_path)
    card = _card(tmp_path)
    train = _jsonl(tmp_path, "train.jsonl", 3)
    golden = _jsonl(tmp_path, "golden.jsonl", 2)
    assert writer.main(_args(tmp_path, budget, card, train, golden, out)) == 0
    assert check_stage_journal.main(["--stage", "sft_roles", str(out)]) == 0


def test_missing_budget_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, budget=tmp_path / "no-budget.json")
    assert code == 2
    assert journal is None


def test_budget_run_ref_mismatch_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, budget=_budget(tmp_path, run_ref="другой-прогон"))
    assert code == 2
    assert journal is None


def test_card_missing_licenses_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, card=_card(tmp_path, licenses=[]))
    assert code == 2
    assert journal is None


def test_loss_not_falling_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, loss_first=0.4, loss_last=0.5)
    assert code == 2
    assert journal is None


def test_gpu_hours_over_budget_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, gpu_hours=3.0)
    assert code == 2
    assert journal is None


def test_absolute_checkpoint_path_fails(tmp_path: Path) -> None:
    code, journal, _out = _write(tmp_path, checkpoint_path="/abs/checkpoints/role")
    assert code == 2
    assert journal is None


def test_deterministic_output(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    card = _card(tmp_path)
    train = _jsonl(tmp_path, "train.jsonl", 3)
    golden = _jsonl(tmp_path, "golden.jsonl", 2)
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    assert writer.main(_args(tmp_path, budget, card, train, golden, first)) == 0
    assert writer.main(_args(tmp_path, budget, card, train, golden, second)) == 0
    assert first.read_bytes() == second.read_bytes()


def test_from_summary_defaults(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    card = _card(tmp_path)
    train = _jsonl(tmp_path, "train.jsonl", 3)
    golden = _jsonl(tmp_path, "golden.jsonl", 2)
    summary = {
        "run_ref": RUN_REF,
        "variant": "V2",
        "roles": ["r9"],
        "dataset_card": str(card),
        "train": str(train),
        "golden": str(golden),
        "tokens_seen": 2400000,
        "loss_first": 1.5,
        "loss_last": 0.4,
        "seed": 1337,
        "qat_weights": "off",
        "checkpoint_path": "checkpoints/sft-roles-r9-oracle",
        "checkpoint_tree_hash": TREE_HASH,
        "gpu_hours": 1.9,
        "wall_clock_s": 6840,
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "stage-journal.json"
    code = writer.main(
        ["--from-summary", str(summary_path), "--budget", str(budget), "--out", str(out), "--json"]
    )
    assert code == 0
    journal = json.loads(out.read_text(encoding="utf-8"))
    assert journal["variant"] == "V2"
    assert journal["dataset_card"]["train"] == 3
    assert check_stage_journal.check_journal(journal, "sft_roles")[0] == []
