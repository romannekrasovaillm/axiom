#!/usr/bin/env python3
"""C-070 — план стадии обязан быть исполнимым и однозначным (--selftest).

Почему страж существует
-----------------------
Внешний разбор (AXIOM_ArchSpine, 24.11) заметил первую половину: окно S1 в
ADR-074 — «3–5 ч» (два часа), арифметика того же ADR даёт «40M / 2000…3000 ≈
3,7–5,6 ч плюс компиляция», а гейт G5 требует наблюдения «дрейф ≤1,3× за 6 ч».
Проверка по репозиторию даёт третью величину: RUNBOOK-3DAY объявляет S1 как
«305 шагов × 32 768 ≈ 10M токенов» — то есть три документа называют три разных
размера одной стадии, и ни один не даёт 6 часов, которые требует G5.

Правило проверяет три вещи по декларативной карте (``tools/stage_plan_map.yaml``):

* ``stage-infeasible``        — цель по токенам не влезает в окно при нижнем темпе;
* ``gate-window-exceeds-stage`` — гейт требует наблюдения дольше, чем длится стадия
  (G5: 6 ч при окне 2 ч — такой гейт нельзя ни выполнить, ни опровергнуть);
* ``declarations-disagree``   — одна стадия объявлена в двух документах с разными
  целями (ADR-074: 30–50M; RUNBOOK: 10M).

Договор: ``0`` PASS, ``1`` FAIL. ``--selftest`` портит карту сценариями; итог
печатается как ``killed/total``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import miniyaml  # noqa: E402

CLASS_INFEASIBLE = "stage-infeasible"
CLASS_GATE = "gate-window-exceeds-stage"
CLASS_DISAGREE = "declarations-disagree"
CLASS_MAP = "map-unverifiable"

DEFAULT_MAP = TOOLS_DIR / "stage_plan_map.yaml"


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def evaluate(spec: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    stages = {str(s.get("id")): s for s in spec.get("stages") or [] if isinstance(s, dict)}
    for sid, stage in stages.items():
        window = float(stage.get("window_hours") or 0)
        rate_min = float(stage.get("rate_min") or 0)
        declarations = [d for d in stage.get("declarations") or [] if isinstance(d, dict)]
        targets = {float(d.get("target_tokens") or 0) for d in declarations}
        if len(targets) > 1:
            findings.append(
                _finding(
                    CLASS_DISAGREE,
                    sid,
                    f"цели расходятся: {sorted(int(t) for t in targets)} токенов "
                    f"({'; '.join(str(d.get('source')) for d in declarations)})",
                )
            )
        target = max(targets) if targets else 0.0
        if window > 0 and rate_min > 0 and target > 0:
            need = target / rate_min / 3600.0
            if need > window + 1e-9:
                findings.append(
                    _finding(
                        CLASS_INFEASIBLE,
                        sid,
                        f"цель {int(target)} токенов при {int(rate_min)} ток/с требует {need:.1f} ч, "
                        f"окно стадии — {window:.1f} ч",
                    )
                )
    for gate in spec.get("gates") or []:
        if not isinstance(gate, dict):
            continue
        stage = stages.get(str(gate.get("stage")))
        observe = float(gate.get("observe_hours") or 0)
        if stage is None or observe <= 0:
            continue
        window = float(stage.get("window_hours") or 0)
        if window > 0 and observe > window + 1e-9:
            findings.append(
                _finding(
                    CLASS_GATE,
                    str(gate.get("id")),
                    f"гейт требует наблюдения {observe:.1f} ч, окно стадии {stage.get('id')} — {window:.1f} ч",
                )
            )
    return findings


def load(path: Path) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    try:
        spec = miniyaml.load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, [_finding(CLASS_MAP, str(path), f"карта не читается: {exc}")]
    except Exception as exc:  # noqa: BLE001
        return None, [_finding(CLASS_MAP, str(path), f"карта не разбирается: {exc}")]
    if not isinstance(spec, dict) or not isinstance(spec.get("stages"), list):
        return None, [_finding(CLASS_MAP, str(path), "карта без списка stages")]
    return spec, []


def run(map_path: Path) -> dict[str, Any]:
    spec, findings = load(map_path)
    if spec is not None:
        findings.extend(evaluate(spec))
    return {
        "status": "pass" if not findings else "fail",
        "stages": len(spec.get("stages") or []) if spec else 0,
        "findings": findings,
        "map": str(map_path),
    }


# --- selftest ---------------------------------------------------------------

def _write(path: Path, spec: dict[str, Any]) -> None:
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")  # JSON ⊂ YAML


def selftest() -> int:
    ok_spec = {
        "stages": [
            {"id": "S1", "window_hours": 6, "rate_min": 2000, "rate_max": 3000,
             "declarations": [{"source": "a", "target_tokens": 30_000_000}]},
            {"id": "S2", "window_hours": 22, "rate_min": 2000,
             "declarations": [{"source": "b", "target_tokens": 150_000_000}]},
        ],
        "gates": [{"id": "G5", "stage": "S1", "observe_hours": 6}],
    }
    cases = [
        ("m1: согласованный план — PASS", ok_spec, None),
        ("m2: цель не влезает в окно",
         {**ok_spec, "stages": [{**ok_spec["stages"][0], "window_hours": 2}]}, CLASS_INFEASIBLE),
        ("m3: гейт длиннее окна стадии",
         {**ok_spec, "stages": [{**ok_spec["stages"][0], "window_hours": 2}],
          "gates": [{"id": "G5", "stage": "S1", "observe_hours": 6}]}, CLASS_GATE),
        ("m4: два документа — разные цели",
         {**ok_spec, "stages": [{**ok_spec["stages"][0],
                                 "declarations": [{"source": "a", "target_tokens": 40_000_000},
                                                  {"source": "b", "target_tokens": 10_000_000}]}]},
         CLASS_DISAGREE),
    ]
    holder = Path(tempfile.mkdtemp(prefix="c070-selftest-"))
    killed = total = 0
    try:
        for label, spec, expected in cases:
            total += 1
            path = holder / "map.yaml"
            _write(path, spec)
            report = run(path)
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: сценарий не разобран — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")
        total += 1
        missing = run(holder / "нет-такой-карты.yaml")
        if CLASS_MAP in {f["class"] for f in missing["findings"]}:
            killed += 1
        else:
            print("selftest: отсутствие карты не поймано")
        print(f"{killed}/{total} сценариев покрыто")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-070: план стадии исполни́м и однозначен")
    parser.add_argument("--map", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    report = run(Path(args.map) if args.map else DEFAULT_MAP)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-070: {report['status'].upper()} — стадий {report['stages']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
