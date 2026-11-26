"""S-015 — обёртка калибровки ``env/calibrate.py`` (дельта C3).

Читает отчёт калибровки в двух схемах:

* **Track-2** (``evidence/track2-stage-a-*/calibration*.json``): ``metrics.pass_rate_L0..L3``,
  ``subject_of_measurement.{checkpoint_sha256,gguf_sha256,model_name_in_report}`` и ``defects``;
* **env-v1** (``python3 -m env.main calibrate``, ``calibration-<model>.json``):
  ``matrix.{<model>: [{level, pass, ...}]}`` и ``aggregate.pass_rate``. Доли ``pass``
  считаются по уровням ячеек, aggregate берётся из отчёта. Пин чекпойнта —
  ``pinning.model_checkpoint_sha256``; списка дефектов схема не несёт → ``defects``
  остаётся ``unverified`` (пустой список означал бы «дефектов не найдено»).

Документ Track-2 имеет приоритет (``metrics.pass_rate_L*``); env-v1 читается только
при его отсутствии и наличии ``matrix`` + ``aggregate.pass_rate``. Отчёта нет или
схема не распознана → ``unverified`` (не «0.0»). Расхождение пинов чекпойнта между
``subject_of_measurement`` и ``pinning`` — конфликт, а не выбор одного: ``unverified``.

Запуск::

    python3 -m tools.sensors.wrap_calibration [--report PATH] [--out-dir DIR]
    python3 -m tools.sensors.wrap_calibration --selftest
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from ._common import REPO_ROOT, config_subject, emit
from ._wrap import read_json

METHOD = "обёртка: отчёт калибровки env/calibrate.py (схемы Track-2 и env-v1)"

#: Уровни лестницы калибровки: ключей уровней в результате больше четырёх нет.
LEVELS: tuple[str, ...] = ("L0", "L1", "L2", "L3")

_TRACK2_KEYS: tuple[tuple[str, str], ...] = (
    ("pass_rate_L0", "L0"),
    ("pass_rate_L1", "L1"),
    ("pass_rate_L2", "L2"),
    ("pass_rate_L3", "L3"),
    ("aggregate_pass_rate", "aggregate"),
)


def _candidates() -> list[Path]:
    """Отчёты калибровки в порядке приоритета (track-2 раньше стаба)."""
    track2 = sorted(REPO_ROOT.glob("evidence/track2-stage-a-*/calibration*.json"))
    if track2:
        return track2
    generic = [
        p
        for p in sorted(REPO_ROOT.glob("evidence/calibration-*.json"))
        if "stub" not in p.name
    ]
    return generic


def _has_track2(metrics: dict[str, Any]) -> bool:
    """Признак документа Track-2: есть хотя бы один ``metrics.pass_rate_L*``."""
    return any(isinstance(key, str) and key.startswith("pass_rate_L") for key in metrics)


def _pass_rate_track2(metrics: dict[str, Any]) -> Optional[dict[str, Any]]:
    """pass_rate документа Track-2; ``null`` — значение не снято, не включается."""
    value: dict[str, Any] = {}
    for key, label in _TRACK2_KEYS:
        if metrics.get(key) is not None:
            value[label] = metrics[key]
    return value or None


def _pass_rate_env_v1(
    matrix: dict[str, Any], aggregate: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Доли ``pass`` по уровням ячеек ``matrix`` + aggregate из отчёта.

    Возвращает ``({level: rate, ..., "aggregate": rate}, неизвестные уровни)``.
    Уровни вне ``L0..L3`` в значение не попадают, но и не теряются молча:
    вызывающий перечисляет их в ``note``.
    """
    total: dict[str, int] = {}
    passed: dict[str, int] = {}
    for cells in matrix.values():
        if not isinstance(cells, list):
            continue
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            level = cell.get("level")
            if not isinstance(level, str) or not level:
                continue
            total[level] = total.get(level, 0) + 1
            if cell.get("pass"):
                passed[level] = passed.get(level, 0) + 1
    value: dict[str, Any] = {
        level: passed.get(level, 0) / total[level] for level in LEVELS if level in total
    }
    value["aggregate"] = aggregate.get("pass_rate")
    unknown = sorted(level for level in total if level not in LEVELS)
    return value, unknown


def measure(
    report_path: Optional[str | Path] = None,
    *,
    out_dir: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    path = Path(report_path) if report_path else None
    if path is None:
        candidates = _candidates()
        path = candidates[-1] if candidates else None
    data = read_json(path) if path else None

    pass_rate: Any = None
    pass_rate_note = "нет отчёта калибровки"
    checkpoint_sha: Optional[str] = None
    checkpoint_note = "нет отчёта калибровки"
    model_name = None
    defects: Any = None
    defects_note = "нет отчёта калибровки"

    if isinstance(data, dict):
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        matrix = data.get("matrix") if isinstance(data.get("matrix"), dict) else None
        aggregate = data.get("aggregate") if isinstance(data.get("aggregate"), dict) else {}
        subject = (
            data.get("subject_of_measurement")
            if isinstance(data.get("subject_of_measurement"), dict)
            else {}
        )
        pinning = data.get("pinning") if isinstance(data.get("pinning"), dict) else {}
        model_name = (
            subject.get("model_name_in_report")
            or subject.get("served_model_in_request")
            or data.get("model")
        )

        schema_notes: list[str] = []
        branch: Optional[str] = None
        if _has_track2(metrics):
            branch = "track2"
            pass_rate = _pass_rate_track2(metrics)
            if matrix is not None:
                schema_notes.append(
                    "двойная схема: metrics.pass_rate_L* и matrix одновременно — "
                    "выбран путь Track-2"
                )
        elif matrix is not None and aggregate.get("pass_rate") is not None:
            branch = "env_v1"
            pass_rate, unknown_levels = _pass_rate_env_v1(matrix, aggregate)
            if unknown_levels:
                schema_notes.append(
                    "неизвестные уровни (вне L0..L3), в pass_rate не включены: "
                    + ", ".join(unknown_levels)
                )
            defects_note = "env-v1 отчёт не несёт списка дефектов"

        if pass_rate is not None:
            pass_rate_note = "; ".join(schema_notes)
        elif branch == "track2":
            pass_rate_note = "в metrics нет снятых pass_rate_L* (null = не снято)"
        else:
            pass_rate_note = (
                "схема отчёта не распознана: нет metrics.pass_rate_L* "
                "и matrix+aggregate.pass_rate"
            )

        if branch == "track2":
            raw_defects = data.get("defects")
            if isinstance(raw_defects, list):
                defects = [d.get("id") if isinstance(d, dict) else str(d) for d in raw_defects]
                defects_note = ""
            else:
                defects_note = "в отчёте нет списка дефектов"
        elif branch is None:
            defects_note = "схема отчёта не распознана"

        # Пин чекпойнта: subject_of_measurement (Track-2) и pinning (env-v1).
        # Оба пина есть и расходятся — конфликт, а не выбор одного.
        subject_sha = subject.get("checkpoint_sha256") or subject.get("gguf_sha256") or None
        pinning_sha = pinning.get("model_checkpoint_sha256") or None
        if subject_sha and pinning_sha and subject_sha != pinning_sha:
            checkpoint_note = (
                "конфликт пинов чекпойнта: subject_of_measurement="
                f"{subject_sha!r}, pinning.model_checkpoint_sha256={pinning_sha!r}"
            )
        else:
            checkpoint_sha = subject_sha or pinning_sha
            checkpoint_note = (
                ""
                if checkpoint_sha
                else f"чекпойнт не запинен; внешняя модель={model_name!r}"
            )

    subject_pin = config_subject(
        checkpoint_path=None, device=device, run_ref=str(path) if path else None
    )
    written: dict[str, Any] = {}
    written["pass_rate"] = emit(
        "S-015", "pass_rate", pass_rate, unit="fraction", quality="wrapped",
        method=METHOD, subject=subject_pin, out_dir=out_dir,
        status="ok" if pass_rate is not None else "unverified",
        note=pass_rate_note,
    )
    written["model_checkpoint_sha256"] = emit(
        "S-015", "model_checkpoint_sha256", checkpoint_sha, unit="sha256", quality="wrapped",
        method=METHOD + f"; модель={model_name!r}", subject=subject_pin, out_dir=out_dir,
        status="ok" if checkpoint_sha else "unverified",
        note=checkpoint_note,
    )
    written["defects"] = emit(
        "S-015", "defects", defects, unit="list", quality="wrapped",
        method=METHOD, subject=subject_pin, out_dir=out_dir,
        status="ok" if defects is not None else "unverified",
        note=defects_note,
    )
    return written


def run_selftest() -> int:
    import json
    import tempfile

    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="s015-selftest-") as tmp:
        report = Path(tmp) / "calibration.json"
        report.write_text(
            json.dumps({
                "metrics": {"pass_rate_L0": 0.5, "aggregate_pass_rate": 0.5},
                "subject_of_measurement": {"gguf_sha256": "ab" * 32, "model_name_in_report": "ext"},
                "defects": [{"id": "DEF-1"}],
            }),
            encoding="utf-8",
        )
        written = measure(report, out_dir=tmp)
        checks.append(("pass_rate по уровням", written["pass_rate"]["value"]["L0"] == 0.5))
        checks.append(("чекпойнт запинен", written["model_checkpoint_sha256"]["value"] == "ab" * 32))
        checks.append(("дефекты перечислены", written["defects"]["value"] == ["DEF-1"]))

        env_report = Path(tmp) / "calibration-jaxlm.json"
        env_report.write_text(
            json.dumps({
                "model": "jaxlm",
                "model_seed": 7,
                "pinning": {"model_checkpoint_sha256": "cd" * 32},
                "matrix": {"jaxlm": [
                    {"task_id": "t0", "level": "L0", "pass": True},
                    {"task_id": "t1", "level": "L0", "pass": False},
                    {"task_id": "t2", "level": "L1", "pass": True},
                ]},
                "aggregate": {"pass_rate": 2 / 3},
            }),
            encoding="utf-8",
        )
        env_written = measure(env_report, out_dir=tmp)
        env_rate = env_written["pass_rate"]["value"]
        checks.append(("env-v1: доли по уровням", env_rate.get("L0") == 0.5 and env_rate.get("L1") == 1.0))
        checks.append(("env-v1: aggregate из отчёта", env_rate.get("aggregate") == 2 / 3))
        checks.append(("env-v1: пиннинг чекпойнта", env_written["model_checkpoint_sha256"]["status"] == "ok"))
        checks.append((
            "env-v1: defects unverified без списка",
            env_written["defects"]["status"] == "unverified"
            and env_written["defects"]["value"] is None,
        ))

        conflict_report = Path(tmp) / "calibration-conflict.json"
        conflict_report.write_text(
            json.dumps({
                "pinning": {"model_checkpoint_sha256": "cd" * 32},
                "subject_of_measurement": {"checkpoint_sha256": "ef" * 32},
                "matrix": {"m": [{"task_id": "t0", "level": "L0", "pass": True}]},
                "aggregate": {"pass_rate": 1.0},
            }),
            encoding="utf-8",
        )
        conflict = measure(conflict_report, out_dir=tmp)
        checks.append((
            "расхождение пинов → unverified",
            conflict["model_checkpoint_sha256"]["status"] == "unverified"
            and "конфликт" in conflict["model_checkpoint_sha256"]["note"],
        ))

        missing = measure(Path(tmp) / "nope.json", out_dir=tmp)
        checks.append(("нет отчёта → unverified", missing["pass_rate"]["status"] == "unverified"))
    ok = all(p for _, p in checks)
    for label, passed in checks:
        print(f"[selftest] {'PASS' if passed else 'FAIL'}: {label}")
    print(f"[selftest] {'PASS' if ok else 'FAIL'}: wrap_calibration")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="S-015: обёртка калибровки (ADR-037)")
    parser.add_argument("--report", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--selftest", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    written = measure(args.report, out_dir=args.out_dir, device=args.device)
    for name, rec in written.items():
        print(f"S-015 {name} = {rec['value']} [{rec['status']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
