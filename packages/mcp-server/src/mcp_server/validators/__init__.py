"""Публичные helper-валидаторы: прогон CONSTRAINTS.yaml по репозиторию.

Сервер использует движок из :mod:`mcp_server.validators.engine`; этот модуль
сохраняет прежнюю точку входа ``evaluate_constraints`` для интеграционных
тестов и внешних проверок (fitness gate). Логика правил — та же, что была до
модуляризации: типы each_file_must_contain/must_contain/must_not_contain/
file_exists/max_age.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Iterable

import yaml

from ..contracts import repo_root


class ValidatorFailure(ValueError):
    pass


def _resolve_constraints(constraints_ref: str) -> Path:
    root = repo_root().resolve()
    candidate = Path(constraints_ref)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValidatorFailure(f"путь вне репозитория: {constraints_ref}") from exc
    if not candidate.is_file():
        raise ValidatorFailure(f"файл не найден: {constraints_ref}")
    return candidate


def _expand_braces(pattern: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", pattern)
    if not match:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    expanded: list[str] = []
    for option in match.group(1).split(","):
        expanded.extend(_expand_braces(prefix + option + suffix))
    return expanded


def _matching_files(pattern: str) -> list[Path]:
    root = repo_root()
    files: list[Path] = []
    for expanded in _expand_braces(pattern):
        files.extend(path for path in root.glob(expanded) if path.is_file())
    return sorted(set(files))


def evaluate_constraint(constraint: dict) -> list[dict]:
    """Детерминированный прогон одного правила CONSTRAINTS.yaml."""
    cid = constraint["id"]
    severity = constraint.get("severity", "medium")
    ctype = constraint.get("type")
    findings: list[dict] = []

    def finding(message: str, file: str | None = None) -> None:
        item = {"rule_id": cid, "severity": severity, "message": message[:400]}
        if file:
            item["file"] = file[:256]
        findings.append(item)

    if ctype in {"each_file_must_contain", "must_contain"}:
        pattern = re.compile(constraint["pattern"])
        files = _matching_files(constraint["glob"])
        if not files:
            finding(f"glob {constraint['glob']} не нашёл файлов")
            return findings
        if ctype == "each_file_must_contain":
            for path in files:
                text = path.read_text(encoding="utf-8", errors="replace")
                if not pattern.search(text):
                    finding(
                        f"нет обязательного pattern в {path.relative_to(repo_root())}",
                        str(path.relative_to(repo_root())),
                    )
        else:
            if not any(
                pattern.search(path.read_text(encoding="utf-8", errors="replace"))
                for path in files
            ):
                finding(f"ни один файл {constraint['glob']} не содержит pattern")
    elif ctype == "must_not_contain":
        pattern = re.compile(constraint["pattern"])
        for path in _matching_files(constraint["glob"]):
            text = path.read_text(encoding="utf-8", errors="replace")
            match = pattern.search(text)
            if match:
                finding(
                    f"запрещённый фрагмент {match.group(0)[:80]!r}",
                    str(path.relative_to(repo_root())),
                )
    elif ctype == "file_exists":
        path = repo_root() / constraint["path"]
        if not path.exists():
            finding(f"отсутствует обязательный артефакт {constraint['path']}", constraint["path"])
    elif ctype == "max_age":
        path = repo_root() / constraint["path"]
        if not path.exists():
            finding(f"отсутствует {constraint['path']}", constraint["path"])
        else:
            age_days = (time.time() - path.stat().st_mtime) / 86400.0
            if age_days > float(constraint["max_age_days"]):
                finding(f"{constraint['path']} старше {constraint['max_age_days']} дней")
    else:
        finding(f"неподдерживаемый type={ctype} (unverifiable)")
    return findings


def evaluate_constraints(
    constraints_ref: str = "CONSTRAINTS.yaml",
    rules_subset: Iterable[str] | None = None,
) -> dict:
    """Прогоняет правила CONSTRAINTS.yaml; verdict — fail/concerns/pass."""
    path = _resolve_constraints(constraints_ref)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    constraints = data.get("constraints", [])
    subset = set(rules_subset) if rules_subset else None
    findings: list[dict] = []
    checked = 0
    for constraint in constraints:
        if subset is not None and constraint["id"] not in subset:
            continue
        checked += 1
        findings.extend(evaluate_constraint(constraint))
    severities = {item["severity"] for item in findings}
    if severities & {"critical", "high"}:
        verdict = "fail"
    elif severities & {"medium", "warn"}:
        verdict = "concerns"
    else:
        verdict = "pass"
    return {
        "verdict": verdict,
        "findings": findings,
        "rules_checked": checked,
        "unverifiable": [],
    }
