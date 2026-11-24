#!/usr/bin/env python3
"""C-068 — телеметрия прогона обязана переживать отказ узла (--selftest).

Почему страж существует
-----------------------
24.11.2026 GB10 трижды падал под GPU-нагрузкой. В третьем прогоне (probe3) было
всё, что просило ревью: кэп памяти 0.33 (≈40 ГиБ), чекпойнты каждые 10 шагов,
монитор каждые 5 с. Не помогло — узел исчез с сети, и вместе с ним исчез
``monitor.log``: телеметрия писалась **на наблюдаемый узел**. У ревью остались
только снимки, снятые отдельными ssh-запросами. Наблюдаемость, живущая на
наблюдаемом объекте, — не наблюдаемость, а ещё одна жертва отказа.

Правило: у каждого нетерминального (или оборванного) прогона обязан быть
**внешний сток** — зеркало на другом хосте/сетевом томе, свежее не позже
``--max-age`` секунд. Терминальные прогоны (``status: done|failed|refused|
cancelled``) исключены: их след уже в артефактах.

Классы находок:
* ``telemetry-mirror-missing`` — нет внешнего зеркала для прогона;
* ``telemetry-mirror-stale``   — зеркало есть, но старше порога;
* ``telemetry-mirror-empty``   — зеркало пустое (ноль строк);
* ``run-no-journal``           — каталог прогона без журнала (нечем датировать).

Запуск::

    python3 tools/check_telemetry_offhost.py --runs-dir DIR --mirror DIR
        [--max-age 600] [--json] [--quiet] [--selftest]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent

CLASS_MISSING = "telemetry-mirror-missing"
CLASS_STALE = "telemetry-mirror-stale"
CLASS_EMPTY = "telemetry-mirror-empty"
CLASS_NO_JOURNAL = "run-no-journal"

TERMINAL = ("done", "refused", "failed", "cancelled")
DEFAULT_MAX_AGE = 600


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def _journal_status(run_dir: Path) -> Optional[str]:
    path = run_dir / "journal.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return str(data.get("status") or "").strip().lower()


def check_run(run_dir: Path, mirror_dir: Path, now: float, max_age: int) -> list[dict[str, Any]]:
    status = _journal_status(run_dir)
    if status is None:
        return [_finding(CLASS_NO_JOURNAL, str(run_dir), "нет журнала прогона — нечем датировать")]
    if status in TERMINAL:
        return []
    mirror = mirror_dir / f"{run_dir.name}.log"
    if not mirror.is_file():
        return [
            _finding(
                CLASS_MISSING,
                str(run_dir),
                f"нет внешнего зеркала {mirror.name}: телеметрия жила на наблюдаемом узле",
            )
        ]
    if mirror.stat().st_size == 0:
        return [_finding(CLASS_EMPTY, str(mirror), "зеркало пустое")]
    age = now - mirror.stat().st_mtime
    if age > max_age:
        return [
            _finding(
                CLASS_STALE,
                str(mirror),
                f"зеркало не обновлялось {int(age)} с (порог {max_age}) при нетерминальном прогоне",
            )
        ]
    return []


def run(runs_dir: Path, mirror_dir: Path, now: Optional[float] = None, max_age: int = DEFAULT_MAX_AGE) -> dict[str, Any]:
    now = time.time() if now is None else now
    findings: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return {"status": "pass", "runs": 0, "findings": findings, "runs_dir": str(runs_dir),
                "note": "каталога прогонов нет"}
    runs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    for run_dir in runs:
        findings.extend(check_run(run_dir, mirror_dir, now, max_age))
    return {
        "status": "pass" if not findings else "fail",
        "runs": len(runs),
        "findings": findings,
        "runs_dir": str(runs_dir),
        "mirror": str(mirror_dir),
    }


# --- selftest ---------------------------------------------------------------

def _mk_run(root: Path, name: str, status: str) -> Path:
    run_dir = root / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "journal.json").write_text(json.dumps({"run_ref": name, "status": status}), encoding="utf-8")
    return run_dir


def _mk_mirror(root: Path, name: str, age: float, lines: int = 3) -> Path:
    mirror_dir = root / "mirror"
    mirror_dir.mkdir(parents=True, exist_ok=True)
    path = mirror_dir / f"{name}.log"
    path.write_text("".join(f"line {i}\n" for i in range(lines)), encoding="utf-8")
    stamp = time.time() - age
    import os

    os.utime(path, (stamp, stamp))
    return path


def selftest() -> int:
    now = time.time()
    cases = [
        ("m1: нетерминальный прогон без зеркала", {("probe", "running", None, 3)}, CLASS_MISSING),
        ("m2: зеркало свежее — PASS", {("probe", "running", 30, 3)}, None),
        ("m3: зеркало устарело", {("probe", "running", 10_000, 3)}, CLASS_STALE),
        ("m4: зеркало пустое", {("probe", "running", 30, 0)}, CLASS_EMPTY),
        ("m5: терминальный прогон — зеркало не нужно", {("probe", "done", None, 0)}, None),
        ("m6: два прогона, один без зеркала", {("a", "running", 30, 2), ("b", "running", None, 0)}, CLASS_MISSING),
    ]
    holder = Path(tempfile.mkdtemp(prefix="c067-selftest-"))
    killed = total = 0
    try:
        for label, runs_spec, expected in cases:
            total += 1
            shutil.rmtree(holder / "case", ignore_errors=True)
            root = holder / "case"
            root.mkdir()
            for name, status, mirror_age, lines in runs_spec:
                _mk_run(root, name, status)
                if mirror_age is not None:
                    _mk_mirror(root, name, mirror_age, lines)
            report = run(root / "runs", root / "mirror", now=now)
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: сценарий не разобран — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")
        print(f"{killed}/{total} сценариев покрыто")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-068: телеметрия прогона переживает отказ узла")
    parser.add_argument("--runs-dir", default=None, help="каталог прогонов")
    parser.add_argument("--mirror", default=None, help="каталог внешних зеркал (<run>.log)")
    parser.add_argument("--max-age", type=int, default=DEFAULT_MAX_AGE, help="порог свежести зеркала, с")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    runs_dir = Path(args.runs_dir) if args.runs_dir else CASE_DIR / "evidence" / "runs"
    mirror = Path(args.mirror) if args.mirror else CASE_DIR / "evidence" / "telemetry"
    report = run(runs_dir, mirror, max_age=args.max_age)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-068: {report['status'].upper()} — прогонов {report['runs']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
