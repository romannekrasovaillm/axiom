#!/usr/bin/env python3
"""C-066 — прогон обязан оставить след: heartbeat с фазой, а не «упал и ничего» (--selftest).

Почему страж существует
-----------------------
24.11.2026 два прогона S1 на GB10 (``axiom-slice-s1-probe`` и ``probe2``) погибли
вместе с узлом и не оставили **ни одной** метрики: ``metrics.jsonl`` появляется
только с первого завершённого шага (``MetricsWriter`` пишет строку на шаг), а
между стартом и первым шагом лежит JAX-компиляция длиной в десятки минут.
В результате ``journal.json`` фиксирует старт в 12:20 и больше ничего: нельзя
отличить «компилируется двадцать пять минут» от «повесился», «упал узел» от
«упал процесс», и нельзя предъявить доказательство, что шаги вообще начались.

Правило: **пока прогон не завершён, он обязан публиковать heartbeat** —
файл ``heartbeat.json`` (или строки ``heartbeat.jsonl``), обновляемый не реже
``--max-age`` секунд, с полем ``phase`` (``compile`` / ``step`` / …). Финальный
``status`` в ``journal.json`` (``done``/``refused``/``failed``) снимает требование.

Классы находок:
* ``run-without-terminal-status`` — журнал без терминального статуса и без heartbeat;
* ``run-heartbeat-stale`` — heartbeat есть, но старше порога (процесс, вероятно, мёртв);
* ``run-heartbeat-malformed`` — heartbeat без ``phase`` или не читается (fail-closed);
* ``run-no-journal`` — каталог прогона без журнала (нечем даже датировать);
* ``run-legacy-unverified`` — каталог из ``--legacy`` без журнала и без
  терминального артефакта результата (список не прячет мёртвый прогон).

Терминальные статусы журнала: ``done``/``refused``/``failed``/``cancelled``
(претрейн) и ``completed``/``failed``/``not_measured``/``stopped_*``
(продюсер ``tools/run_journal.py``, W2-1).

Порог свежести задаётся ``--max-age`` (по умолчанию 900 с); для аудита
завершённых прогонов используйте ``--allow-stopped`` (тогда stale не находка,
но отсутствие следа остаётся находкой).  ``--legacy FILE`` — заморозка
каталогов, завершённых до появления продюсера журнала (формат —
``tools/run_journal_legacy.py``); без этого флага список не действует.

Запуск::

    python3 tools/check_run_heartbeat.py --runs-dir DIR [--max-age 900] [--json] [--quiet] [--selftest] [--legacy FILE]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_journal_legacy  # noqa: E402 — общий разбор заморозки (W2-1)

CLASS_NO_TERMINAL = "run-without-terminal-status"
CLASS_STALE = "run-heartbeat-stale"
CLASS_MALFORMED = "run-heartbeat-malformed"
CLASS_NO_JOURNAL = "run-no-journal"
CLASS_LEGACY_UNVERIFIED = "run-legacy-unverified"
CLASS_CAP_NOT_ENFORCED = "permit-cap-not-enforced"
CLASS_CAP_UNKNOWN = "run-cap-unknown"

#: «absent» НЕ терминальный: это стартовое значение журнала (прогон начался и не закончил).
#: ``completed``/``not_measured``/``stopped_*`` — словарь продюсера run_journal.py (W2-1).
TERMINAL = ("done", "refused", "failed", "cancelled", "completed", "not_measured")
TERMINAL_PREFIXES = ("stopped_",)
DEFAULT_MAX_AGE = 900


def is_terminal(status: str) -> bool:
    """Терминальный ли статус журнала (префикс ``stopped_*`` — терминален)."""
    value = str(status or "").strip().lower()
    return value in TERMINAL or any(
        value.startswith(prefix) and len(value) > len(prefix)
        for prefix in TERMINAL_PREFIXES
    )


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _heartbeat(path: Path) -> tuple[Optional[dict[str, Any]], Optional[float]]:
    """Последняя запись heartbeat: одиночный json или последняя строка jsonl."""
    if not path.is_file():
        return None, None
    try:
        if path.suffix == ".jsonl":
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                return None, None
            return json.loads(lines[-1]), path.stat().st_mtime
        return json.loads(path.read_text(encoding="utf-8")), path.stat().st_mtime
    except (OSError, json.JSONDecodeError):
        return None, None


def _declared_cap_gib(journal: dict[str, Any]) -> Optional[float]:
    """Объявленный в журнале предел памяти процесса, ГиБ.

    Ищется в ``backend``: ``xla_mem_fraction`` (доля от unified-памяти),
    ``mem_cap_gib`` (прямая величина) или ``xla_flags`` с
    ``--xla_gpu_memory_limit_slop_factor``/``XLA_PYTHON_CLIENT_MEM_FRACTION``.
    ``None`` — предел не объявлен, и это отдельная находка, если permit его требует.
    """
    backend = journal.get("backend") or {}
    if not isinstance(backend, dict):
        return None
    cap = backend.get("mem_cap_gib")
    if isinstance(cap, (int, float)):
        return float(cap)
    fraction = backend.get("xla_mem_fraction")
    if isinstance(fraction, (int, float)):
        return float(fraction) * 121.0  # unified-память GB10, ГиБ
    flags = str(backend.get("xla_flags") or "")
    if "MEM_FRACTION" in flags or "memory_limit" in flags:
        return float("nan")  # объявлено флагами — величину разбирает оператор
    return None


def check_cap(run_dir: Path, journal: dict[str, Any], permit_cap: Optional[float]) -> list[dict[str, Any]]:
    if permit_cap is None:
        return []
    declared = _declared_cap_gib(journal)
    where = str(run_dir / "journal.json")
    if declared is None:
        return [_finding(CLASS_CAP_UNKNOWN, where, f"permit требует mem_cap_gib={permit_cap}, а прогон не объявил предел памяти")]
    if declared != declared:  # nan: объявлено флагами, величину не сверить
        return []
    if declared > permit_cap + 0.01:
        return [_finding(CLASS_CAP_NOT_ENFORCED, where, f"объявлено {declared:.1f} ГиБ > разрешённых {permit_cap} ГиБ")]
    return []


def check_run(
    run_dir: Path,
    now: float,
    max_age: int,
    allow_stopped: bool,
    permit_cap: Optional[float] = None,
    legacy: Optional[dict[str, Optional[str]]] = None,
    repo_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    journal_path = run_dir / "journal.json"
    heartbeat_path = next(
        (p for p in (run_dir / "heartbeat.json", run_dir / "heartbeat.jsonl") if p.is_file()), None
    )
    in_legacy = legacy is not None and run_dir.name in legacy
    if not journal_path.is_file():
        if in_legacy:
            artifact = run_journal_legacy.find_terminal_artifact(
                run_dir, legacy.get(run_dir.name), repo_root
            )
            if artifact is not None:
                return []
            return [
                _finding(
                    CLASS_LEGACY_UNVERIFIED,
                    str(run_dir),
                    "каталог в --legacy, но терминального артефакта результата нет: "
                    "список не может спрятать мёртвый прогон",
                )
            ]
        return [_finding(CLASS_NO_JOURNAL, str(run_dir), "нет journal.json — прогон нечем датировать")]
    journal = _read_json(journal_path)
    if journal is None:
        return [_finding(CLASS_NO_JOURNAL, str(run_dir), "journal.json не читается (fail-closed)")]
    findings = check_cap(run_dir, journal, permit_cap)
    status = str(journal.get("status") or "").strip().lower()
    if is_terminal(status):
        return findings

    payload, mtime = _heartbeat(heartbeat_path) if heartbeat_path else (None, None)
    if heartbeat_path is None or payload is None:
        return findings + [
            _finding(
                CLASS_NO_TERMINAL,
                str(run_dir),
                f"статус {status or 'не объявлен'} (не терминальный) и нет читаемого heartbeat: "
                "чем закончился прогон — неизвестно",
            )
        ]
    if not str(payload.get("phase") or "").strip():
        return findings + [_finding(CLASS_MALFORMED, str(heartbeat_path), "heartbeat без поля phase")]
    age = now - float(mtime or 0)
    if age > max_age and not allow_stopped:
        return findings + [
            _finding(
                CLASS_STALE,
                str(heartbeat_path),
                f"heartbeat не обновлялся {int(age)} с (порог {max_age}): фаза {payload.get('phase')!r}, процесс, вероятно, мёртв",
            )
        ]
    # Здоровый прогон не отменяет находок о условии разрешения: без этой строки
    # свежий heartbeat «съедал» run-cap-unknown и permit-cap-not-enforced
    # (дефект нашёл Builder, 24.11; регресс — test_healthy_run_keeps_cap_findings).
    return findings


def permit_cap_gib(permit: Path | None) -> Optional[float]:
    """mem_cap_gib из разрешения (``scope: ... mem_cap_gib=40``), иначе None."""
    if permit is None or not permit.is_file():
        return None
    import re

    match = re.search(r"mem_cap_gib\s*=\s*(\d+(?:\.\d+)?)", permit.read_text(encoding="utf-8"))
    return float(match.group(1)) if match else None


def run(
    runs_dir: Path,
    now: Optional[float] = None,
    max_age: int = DEFAULT_MAX_AGE,
    allow_stopped: bool = False,
    permit: Path | None = None,
    legacy: Optional[dict[str, Optional[str]]] = None,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    now = time.time() if now is None else now
    findings: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return {"status": "pass", "runs": 0, "findings": findings, "dir": str(runs_dir),
                "note": "каталога прогонов нет"}
    runs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    cap = permit_cap_gib(permit)
    for run_dir in runs:
        findings.extend(
            check_run(
                run_dir,
                now,
                max_age,
                allow_stopped,
                cap,
                legacy=legacy,
                repo_root=repo_root,
            )
        )
    report: dict[str, Any] = {
        "status": "pass" if not findings else "fail",
        "runs": len(runs),
        "findings": findings,
        "dir": str(runs_dir),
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

def _write_run(root: Path, *, status: str | None, heartbeat_age: float | None, phase: str = "compile") -> Path:
    run_dir = root / "runs" / "probe"
    run_dir.mkdir(parents=True, exist_ok=True)
    journal = {"schema": "pretrain-run-journal/v1", "run_ref": "probe", "started_at": "2026-11-24T12:20:22"}
    if status is not None:
        journal["status"] = status
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    if heartbeat_age is not None:
        hb = run_dir / "heartbeat.json"
        hb.write_text(json.dumps({"phase": phase, "step": 0, "ts": "2026-11-24T12:21:00"}), encoding="utf-8")
        stamp = time.time() - heartbeat_age
        import os

        os.utime(hb, (stamp, stamp))
    return run_dir


def selftest() -> int:
    now = time.time()
    cases = [
        ("m1: прогон упал, следа нет", dict(status="absent", heartbeat_age=None), CLASS_NO_TERMINAL),
        ("m2: прогон идёт, heartbeat есть и свежий", dict(status="running", heartbeat_age=30), None),
        ("m3: heartbeat устарел (процесс мёртв)", dict(status="running", heartbeat_age=5000), CLASS_STALE),
        ("m4: терминальный статус снимает требование", dict(status="done", heartbeat_age=None), None),
        ("m4b: completed — терминальный статус продюсера", dict(status="completed", heartbeat_age=None), None),
        ("m4c: stopped_* — терминальный статус стадии", dict(status="stopped_no_delta", heartbeat_age=None), None),
        ("m5: heartbeat без phase", dict(status="running", heartbeat_age=30, phase=""), CLASS_MALFORMED),
    ]
    holder = Path(tempfile.mkdtemp(prefix="c066-selftest-"))
    try:
        killed = total = 0
        for label, kwargs, expected in cases:
            total += 1
            shutil.rmtree(holder / "case", ignore_errors=True)
            root = holder / "case"
            root.mkdir()
            _write_run(root, **{k: v for k, v in kwargs.items()})
            report = run(root / "runs", now=now)
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: сценарий не разобран — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")
        # permit-условия: кэп памяти должен быть объявлен и не превышать разрешённый
        cap_cases = [
            ("m7: permit 40 ГиБ, журнал кэп не объявил", {"platform": "gpu"}, CLASS_CAP_UNKNOWN),
            ("m8: permit 40 ГиБ, журнал объявил 52 ГиБ", {"xla_mem_fraction": 0.43}, CLASS_CAP_NOT_ENFORCED),
            ("m9: permit 40 ГиБ, журнал объявил 30 ГиБ", {"mem_cap_gib": 30}, None),
        ]
        for label, backend, expected in cap_cases:
            total += 1
            shutil.rmtree(holder / "case", ignore_errors=True)
            root = holder / "case"
            run_dir = _write_run(root, status="done", heartbeat_age=None)
            journal = json.loads((run_dir / "journal.json").read_text(encoding="utf-8"))
            journal["backend"] = backend
            (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
            permit = root / "p.allow"
            permit.write_text("scope: co-run S1; mem_cap_gib=40\n", encoding="utf-8")
            report = run(root / "runs", now=now, permit=permit)
            classes = {f["class"] for f in report["findings"]}
            ok = (report["status"] == "fail" and expected in classes) if expected else (report["status"] == "pass")
            if ok:
                killed += 1
            else:
                print(f"selftest: сценарий не разобран — {label} (ждали {expected or 'PASS'}, нашли {sorted(classes)})")

        # мутант: битый journal
        total += 1
        shutil.rmtree(holder / "case", ignore_errors=True)
        root = holder / "case"
        (root / "runs" / "probe").mkdir(parents=True)
        (root / "runs" / "probe" / "journal.json").write_text("{битый", encoding="utf-8")
        report = run(root / "runs", now=now)
        if CLASS_NO_JOURNAL in {f["class"] for f in report["findings"]}:
            killed += 1
        else:
            print("selftest: битый journal не пойман")

        # W2-1: заморозка (--legacy) — legal / нет артефакта / каталог вне списка
        legacy_cases = [
            (
                "m10: legacy-каталог с терминальным артефактом — PASS",
                {"artifact": ("acceptance-ok.json", {"verdict": "PASS"})},
                {"probe": None},
                None,
            ),
            (
                "m11: legacy-каталог без терминального артефакта — находка",
                {},
                {"probe": None},
                CLASS_LEGACY_UNVERIFIED,
            ),
            (
                "m12: каталог вне legacy без журнала — находка",
                {},
                {},
                CLASS_NO_JOURNAL,
            ),
            (
                "m13: legacy-каталог со ссылкой на несуществующий артефакт — находка",
                {},
                {"probe": "evidence/facts/missing.json"},
                CLASS_LEGACY_UNVERIFIED,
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
                (run_dir / name).write_text(
                    json.dumps(payload), encoding="utf-8"
                )
            report = run(
                root / "runs", now=now, legacy=legacy, repo_root=root
            )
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
    parser = argparse.ArgumentParser(description="C-066: след прогона (heartbeat с фазой)")
    parser.add_argument("--runs-dir", default=None, help="каталог каталогов прогонов")
    parser.add_argument("--max-age", type=int, default=DEFAULT_MAX_AGE, help="порог свежести heartbeat, с")
    parser.add_argument("--allow-stopped", action="store_true", help="не считать stale находкой (аудит завершённых)")
    parser.add_argument("--permit", default=None, help="разрешение владельца: сверить mem_cap_gib с объявленным в журнале")
    parser.add_argument(
        "--legacy",
        default=None,
        help="файл заморозки: каталоги, завершённые до продюсера journal.json "
        "(формат — tools/run_journal_legacy.py); без флага список не действует",
    )
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: сценарии")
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
    permit = Path(args.permit) if args.permit else None
    report = run(
        runs_dir,
        max_age=args.max_age,
        allow_stopped=args.allow_stopped,
        permit=permit,
        legacy=legacy,
        repo_root=CASE_DIR,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-066: {report['status'].upper()} — прогонов {report['runs']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
