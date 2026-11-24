"""T-C069 — merge в main несёт запись о ревью.

Класс: 23–24.11 main дважды уехал до приёмки (ADR-074/075 и пиннинг, затем код
фасада), а расхождение обнаруживалось вручную. Правило требует трейлеры
Reviewed-by + Verdict: PASS на merge, приносящем защищённые пути.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_merge_discipline as guard  # noqa: E402


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    (repo / "README").write_text("x", encoding="utf-8")
    _commit(repo, "base")
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "feat"], check=True)
    (repo / "tools").mkdir()
    (repo / "tools" / "x.py").write_text("1\n", encoding="utf-8")
    _commit(repo, "feat: код")
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
    return repo


def _commit(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
         "commit", "-q", "--allow-empty", "-m", message],
        check=True, capture_output=True,
    )


def test_merge_without_review_is_a_finding(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
         "merge", "-q", "--no-ff", "feat", "-m", "merge"],
        check=True, capture_output=True,
    )
    report = guard.run(repo, "main")
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_NO_REVIEW}


def test_merge_with_review_passes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
         "merge", "-q", "--no-ff", "feat", "-m",
         "merge\n\nReviewed-by: spine-arch reviewer\nVerdict: PASS"],
        check=True, capture_output=True,
    )
    assert guard.run(repo, "main")["status"] == "pass"


def test_concerns_requires_exception(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@local",
         "merge", "-q", "--no-ff", "feat", "-m",
         "merge\n\nReviewed-by: spine-arch reviewer\nVerdict: CONCERNS"],
        check=True, capture_output=True,
    )
    report = guard.run(repo, "main")
    assert guard.CLASS_BAD_VERDICT in {f["class"] for f in report["findings"]}


def test_selftest_covers_scenarios() -> None:
    assert guard.selftest() == 0
