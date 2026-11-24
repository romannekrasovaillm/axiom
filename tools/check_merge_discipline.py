#!/usr/bin/env python3
"""C-069 — merge в main несёт запись о ревью (--selftest).

Почему страж существует
-----------------------
Договор этого контура: код и решения уезжают в основную ветку только после
независимого PASS. На практике 23–24.11 main дважды уехал **до** приёмки:
сначала ADR-074/075 и пиннинг модели, затем код фасада (`env/pocket_server.py`),
host-health и C-065 в той редакции, которую ревью уже отклонило. Каждый раз
«main = истина» было неверно, а расхождение обнаруживалось вручную.

Правило механическое: **merge-коммит в main, который приносит защищённые пути
(`env/`, `tools/`, `net/`, `CONSTRAINTS.yaml`), обязан нести трейлеры
`Reviewed-by: <кто>` и `Verdict: PASS`** (или `Verdict: CONCERNS` с явным
`Exception:`), иначе — находка `merge-without-review`.

Классы находок:
* ``merge-without-review``     — merge с защищёнными путями без трейлеров;
* ``merge-review-unknown``     — ``Reviewed-by`` не из списка ревьюеров;
* ``merge-verdict-invalid``    — вердикт не PASS/CONCERNS;
* ``git-unavailable``          — историю не прочитать (fail-closed).

Запуск::

    python3 tools/check_merge_discipline.py --repo . --range cf494a79..main
        [--reviewer NAME ...] [--json] [--quiet] [--selftest]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent

CLASS_NO_REVIEW = "merge-without-review"
CLASS_UNKNOWN = "merge-review-unknown"
CLASS_BAD_VERDICT = "merge-verdict-invalid"
CLASS_GIT = "git-unavailable"

PROTECTED_PREFIXES = ("env/", "tools/", "net/", "CONSTRAINTS.yaml")
DEFAULT_REVIEWERS = ("spine-arch reviewer", "Reviewer")
VALID_VERDICTS = ("PASS", "CONCERNS")


def _finding(cls: str, where: str, detail: str) -> dict[str, Any]:
    return {"class": cls, "where": where, "detail": detail}


def _git(repo: Path, *args: str) -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=120, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _trailers(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in body.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        if key in ("reviewed-by", "verdict", "exception"):
            out[key] = value.strip()
    return out


def _touches_protected(repo: Path, sha: str) -> bool:
    # Для merge-коммита ``git show`` даёт combined-дифф (обычно пустой) —
    # поэтому сравниваем с ПЕРВЫМ родителем явно.
    out = _git(repo, "diff", "--name-only", f"{sha}^1", sha)
    if out is None:
        return True  # не смогли прочитать — считаем «касается» (fail-closed)
    return any(
        line.strip().startswith(PROTECTED_PREFIXES) for line in out.splitlines() if line.strip()
    )


def run(repo: Path, rev_range: str, reviewers: tuple[str, ...] = DEFAULT_REVIEWERS) -> dict[str, Any]:
    log = _git(repo, "log", "--format=%H%x1f%P%x1f%B%x1e", rev_range)
    if log is None:
        return {"status": "fail", "merges": 0, "findings": [_finding(CLASS_GIT, rev_range, "git log недоступен")]}
    findings: list[dict[str, Any]] = []
    merges = 0
    for record in [r for r in log.split("\x1e") if r.strip()]:
        sha, parents, body = record.strip().split("\x1f", 2)
        if len(parents.split()) < 2:
            continue  # не merge
        merges += 1
        if not _touches_protected(repo, sha):
            continue
        short = sha[:8]
        trailers = _trailers(body)
        if "reviewed-by" not in trailers or "verdict" not in trailers:
            findings.append(
                _finding(
                    CLASS_NO_REVIEW,
                    short,
                    "merge приносит защищённые пути без трейлеров Reviewed-by/Verdict: PASS",
                )
            )
            continue
        if not any(name.lower() in trailers["reviewed-by"].lower() for name in reviewers):
            findings.append(
                _finding(CLASS_UNKNOWN, short, f"Reviewed-by={trailers['reviewed-by']!r} не из списка")
            )
        verdict = trailers["verdict"].strip().upper()
        if verdict not in VALID_VERDICTS:
            findings.append(_finding(CLASS_BAD_VERDICT, short, f"Verdict={trailers['verdict']!r}"))
        elif verdict == "CONCERNS" and "exception" not in trailers:
            findings.append(
                _finding(CLASS_BAD_VERDICT, short, "Verdict=CONCERNS без поля Exception: <причина>")
            )
    return {
        "status": "pass" if not findings else "fail",
        "merges": merges,
        "findings": findings,
        "range": rev_range,
    }


# --- selftest ---------------------------------------------------------------

def _commit(repo: Path, message: str, *, merge_from: Optional[str] = None) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
         "commit", "-q", "--allow-empty", "-m", message],
        check=True, capture_output=True,
    )
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if merge_from:
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
             "merge", "-q", "--no-ff", merge_from, "-m", message],
            check=True, capture_output=True,
        )
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return sha


def selftest() -> int:
    cases = []
    with tempfile.TemporaryDirectory(prefix="c069-selftest-") as tmp:
        repo = Path(tmp)
        subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
        (repo / "README").write_text("x", encoding="utf-8")
        base = _commit(repo, "base")

        # ветка с кодом и три варианта merge
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "feat"], check=True)
        (repo / "env").mkdir()
        (repo / "env" / "server.py").write_text("print(1)\n", encoding="utf-8")
        feat = _commit(repo, "feat: код")

        subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
             "merge", "-q", "--no-ff", feat, "-m", "merge без ревью"],
            check=True, capture_output=True,
        )
        bad = run(repo, f"{base}..main")
        cases.append(("merge без трейлеров — находка", bad["status"] == "fail" and any(f["class"] == CLASS_NO_REVIEW for f in bad["findings"])))

        subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", base], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
             "merge", "-q", "--no-ff", feat, "-m",
             "merge с ревью\n\nReviewed-by: spine-arch reviewer\nVerdict: PASS"],
            check=True, capture_output=True,
        )
        good = run(repo, f"{base}..main")
        cases.append(("merge с Reviewed-by/Verdict PASS — PASS", good["status"] == "pass"))

        subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", base], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
             "merge", "-q", "--no-ff", feat, "-m",
             "merge\n\nReviewed-by: кто-то\nVerdict: OK"],
            check=True, capture_output=True,
        )
        odd = run(repo, f"{base}..main")
        classes = {f["class"] for f in odd["findings"]}
        cases.append(("чужой ревьюер и неверный вердикт — две находки", {CLASS_UNKNOWN, CLASS_BAD_VERDICT} <= classes))

        nothing = run(repo, "main..main")
        cases.append(("пустой диапазон — PASS", nothing["status"] == "pass"))

    killed = sum(1 for _, ok in cases if ok)
    for name, ok in cases:
        if not ok:
            print(f"selftest: сценарий не разобран — {name}")
    print(f"{killed}/{len(cases)} сценариев покрыто")
    return 0 if killed == len(cases) else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-069: merge в main несёт запись о ревью")
    parser.add_argument("--repo", default=str(CASE_DIR))
    parser.add_argument("--range", dest="rev_range", default="HEAD")
    parser.add_argument("--reviewer", action="append", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    reviewers = tuple(args.reviewer) if args.reviewer else DEFAULT_REVIEWERS
    report = run(Path(args.repo), args.rev_range, reviewers)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['detail']} ({finding['where']})")
        print(f"C-069: {report['status'].upper()} — merge {report['merges']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
