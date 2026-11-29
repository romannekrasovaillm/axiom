#!/usr/bin/env python3
"""C-071 — журнал прогона обязан объявлять XLA-окружение (--selftest).

Почему страж существует
-----------------------
24.11.2026 на GB10 было пять жёстких отказов. Первые четыре — с настройками JAX
по умолчанию; пятый случился, когда настройки вернули к дефолту. А единственный
прогон, который прошёл фазу компиляции, шёл с двумя нестандартными флагами
(``XLA_PYTHON_CLIENT_PREALLOCATE=false`` и ``--xla_gpu_autotune_level=0``) и дал
402–411 ток/с (0,105 TFLOP/s, host-bound). В журнале прогона при этом есть
``xla_mem_fraction``, но **нет** preallocate/autotune/compile-cache — значит
ни «упал», ни «выжил», ни измеренный темп нельзя приписать конфигурации: прогон
не говорит, с чем он шёл.

Правило: в ``journal.backend`` объявлены фактически действовавшие величины:

* ``xla_mem_fraction`` (или ``mem_cap_gib``) — уже требуется H9b/C-066;
* ``xla_preallocate`` — bool;
* ``xla_autotune_level`` — целое;
* ``xla_compile_cache`` — путь или bool.

Классы находок: ``run-env-unpinned`` (нет поля), ``run-env-unparsable``
(значение не того типа), ``run-no-journal`` (каталог без журнала),
``run-legacy-unverified`` (каталог из ``--legacy`` без журнала и без
терминального артефакта результата — список не прячет мёртвый прогон).

``--legacy FILE`` — заморозка каталогов, завершённых до появления продюсера
``journal.json`` (формат — ``tools/run_journal_legacy.py``).  Без флага
список не действует: старые каталоги без журнала остаются находками.

Запуск::

    python3 tools/check_run_env_pin.py --runs-dir DIR [--json] [--quiet] [--selftest] [--legacy FILE]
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
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_journal_legacy  # noqa: E402 — общий разбор заморозки (W2-1)

CLASS_UNPINNED = "run-env-unpinned"
CLASS_UNPARSABLE = "run-env-unparsable"
CLASS_NO_JOURNAL = "run-no-journal"
CLASS_LEGACY_UNVERIFIED = "run-legacy-unverified"


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def check_journal(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [_finding(CLASS_UNPARSABLE, str(path), f"журнал не читается: {exc}")]
    backend = data.get("backend")
    if not isinstance(backend, dict):
        return [_finding(CLASS_UNPINNED, str(path), "в журнале нет блока backend")]
    out: list[dict[str, Any]] = []
    if "xla_mem_fraction" not in backend and "mem_cap_gib" not in backend:
        out.append(_finding(CLASS_UNPINNED, str(path), "не объявлен предел памяти (xla_mem_fraction/mem_cap_gib)"))
    if not isinstance(backend.get("xla_preallocate"), bool):
        out.append(_finding(CLASS_UNPINNED, str(path), "не объявлен xla_preallocate (bool)"))
    autotune = backend.get("xla_autotune_level")
    if isinstance(autotune, bool) or not isinstance(autotune, int):
        out.append(_finding(CLASS_UNPINNED, str(path), "не объявлен xla_autotune_level (целое)"))
    cache = backend.get("xla_compile_cache")
    if not isinstance(cache, (str, bool)) or cache == "":
        out.append(_finding(CLASS_UNPINNED, str(path), "не объявлен xla_compile_cache (путь или bool)"))
    return out


def run(
    runs_dir: Path,
    legacy: Optional[dict[str, Optional[str]]] = None,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return {"status": "pass", "runs": 0, "findings": findings, "note": "каталога прогонов нет"}
    runs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    for run_dir in runs:
        journal = run_dir / "journal.json"
        if not journal.is_file():
            if legacy is not None and run_dir.name in legacy:
                artifact = run_journal_legacy.find_terminal_artifact(
                    run_dir, legacy.get(run_dir.name), repo_root
                )
                if artifact is not None:
                    continue
                findings.append(
                    _finding(
                        CLASS_LEGACY_UNVERIFIED,
                        str(run_dir),
                        "каталог в --legacy, но терминального артефакта результата нет: "
                        "список не может спрятать мёртвый прогон",
                    )
                )
                continue
            findings.append(_finding(CLASS_NO_JOURNAL, str(run_dir), "нет journal.json"))
            continue
        findings.extend(check_journal(journal))
    report: dict[str, Any] = {
        "status": "pass" if not findings else "fail",
        "runs": len(runs),
        "findings": findings,
    }
    if legacy is not None:
        missing = sorted(set(legacy) - {run_dir.name for run_dir in runs})
        for name in missing:
            findings.append(
                _finding(
                    CLASS_LEGACY_UNVERIFIED,
                    str(runs_dir / name),
                    "каталог объявлен в --legacy, но отсутствует в runs-dir: "
                    "заморозка не подтверждена",
                )
            )
        report["status"] = "pass" if not findings else "fail"
        report["legacy_entries"] = len(legacy)
        report["legacy"] = True
    return report


# --- selftest ---------------------------------------------------------------

def _journal(root: Path, backend: dict[str, Any] | None) -> Path:
    run_dir = root / "runs" / "probe"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"run_ref": "probe", "status": "running"}
    if backend is not None:
        payload["backend"] = backend
    (run_dir / "journal.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


_FULL = {
    "xla_mem_fraction": 0.33,
    "xla_preallocate": False,
    "xla_autotune_level": 0,
    "xla_compile_cache": "/home/roman/gb10-shared/jax-compile-cache",
}


def selftest() -> int:
    cases = [
        ("m1: полный набор — PASS", _FULL, None),
        ("m2: нет preallocate", {k: v for k, v in _FULL.items() if k != "xla_preallocate"}, CLASS_UNPINNED),
        ("m3: нет autotune", {k: v for k, v in _FULL.items() if k != "xla_autotune_level"}, CLASS_UNPINNED),
        ("m4: autotune строкой", {**_FULL, "xla_autotune_level": "0"}, CLASS_UNPINNED),
        ("m5: нет блока backend", None, CLASS_UNPINNED),
        ("m6: нет предела памяти", {k: v for k, v in _FULL.items() if k != "xla_mem_fraction"}, CLASS_UNPINNED),
    ]
    holder = Path(tempfile.mkdtemp(prefix="c071-selftest-"))
    killed = total = 0
    try:
        for label, backend, expected in cases:
            total += 1
            shutil.rmtree(holder / "case", ignore_errors=True)
            root = holder / "case"
            root.mkdir()
            _journal(root, backend)
            report = run(root / "runs")
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: сценарий не разобран — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")
        total += 1
        shutil.rmtree(holder / "case", ignore_errors=True)
        (holder / "case" / "runs" / "probe").mkdir(parents=True)
        if CLASS_NO_JOURNAL in {f["class"] for f in run(holder / "case" / "runs")["findings"]}:
            killed += 1
        else:
            print("selftest: каталог без журнала не пойман")

        # W2-1: заморозка (--legacy) — legal / нет артефакта / каталог вне списка
        legacy_cases = [
            (
                "m8: legacy-каталог с терминальным артефактом — PASS",
                {"artifact": ("stage-journal.json", {"status": "executed"})},
                {"probe": None},
                None,
            ),
            (
                "m9: legacy-каталог без терминального артефакта — находка",
                {},
                {"probe": None},
                CLASS_LEGACY_UNVERIFIED,
            ),
            (
                "m10: каталог вне legacy без журнала — находка",
                {},
                {},
                CLASS_NO_JOURNAL,
            ),
        ]
        for label, setup, legacy, expected in legacy_cases:
            total += 1
            shutil.rmtree(holder / "case", ignore_errors=True)
            root = holder / "case"
            run_dir = root / "runs" / "probe"
            run_dir.mkdir(parents=True)
            artifact = setup.get("artifact")
            if artifact is not None:
                name, payload = artifact
                (run_dir / name).write_text(json.dumps(payload), encoding="utf-8")
            report = run(root / "runs", legacy=legacy, repo_root=root)
            classes = {f["class"] for f in report["findings"]}
            ok = (
                (report["status"] == "fail" and expected in classes)
                if expected
                else (report["status"] == "pass")
            )
            if ok:
                killed += 1
            else:
                print(
                    f"selftest: сценарий не разобран — {label} "
                    f"(ждали {expected or 'PASS'}, нашли {sorted(classes)})"
                )
        print(f"{killed}/{total} сценариев покрыто")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-071: журнал объявляет XLA-окружение")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument(
        "--legacy",
        default=None,
        help="файл заморозки: каталоги, завершённые до продюсера journal.json "
        "(формат — tools/run_journal_legacy.py); без флага список не действует",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    legacy = None
    if args.legacy:
        legacy_path = Path(args.legacy)
        if not legacy_path.is_file():
            parser.error(f"--legacy: файла {legacy_path} нет (fail-closed)")
        try:
            legacy = run_journal_legacy.load_legacy(legacy_path, CASE_DIR)
        except (OSError, ValueError) as exc:
            parser.error(f"--legacy: {exc}")

    runs_dir = Path(args.runs_dir) if args.runs_dir else CASE_DIR / "evidence" / "runs"
    report = run(runs_dir, legacy=legacy, repo_root=CASE_DIR)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-071: {report['status'].upper()} — прогонов {report['runs']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
