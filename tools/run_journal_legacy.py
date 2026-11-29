#!/usr/bin/env python3
"""Заморозка журналов: legacy-список и поиск терминального артефакта (W2-1).

Зачем заморозка
---------------
Продюсер ``journal.json`` появился 29.11.2026 (``tools/eval_roles.py`` и
``tools/run_rl_roles.py``).  Прогоны, завершённые раньше, физически не могли
оставить журнал, и «дописать журнал задним числом» запрещено (AD-4/AD-11):
дата и окружение были бы выдуманы.  Поэтому список
``tools/run_journal_legacy.txt`` фиксирует такие каталоги **честно**, а оба
стража (``check_run_heartbeat.py``, ``check_run_env_pin.py``) получают
``--legacy <file>``: для каталога из списка отсутствие ``journal.json``
допустимо **только** при наличии терминального артефакта результата.

Формат файла
------------
По строке на каталог::

    <имя каталога в runs-dir> -> <артефакт>  # дата и пояснение

``-> <артефакт>`` необязателен: без него артефакт ищется в каталоге прогона
рекурсивно (``fixtures/`` — входы, а не результаты — пропускается).  Путь
артефакта разрешается сначала относительно каталога прогона, затем
относительно корня кейса (``evidence/facts/...``).  Строки, начинающиеся с
``#``, и хвостовые комментарии ``#`` игнорируются.

Терминальный артефакт — это **существующий** JSON-объект с результатом:

* ``stage-journal.json`` — со ``status`` или ``schema``;
* ``acceptance-*.json`` — с ``verdict``/``status``/``schema``;
* ``*-report.json`` — любой непустой объект;
* прочие ``*.json`` — объект с одним из ключей результата
  (``status``/``verdict``/``passed``/``clean``/``schema``/``result``/…).

Список не прячет мёртвый прогон: каталог из списка без такого артефакта —
находка ``run-legacy-unverified`` у обоих стражей.  Каталог вне списка без
журнала — по-прежнему ``run-no-journal``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

#: Путь списка по умолчанию (от корня кейса).
LEGACY_FILE = "tools/run_journal_legacy.txt"

#: Ключи, по которым JSON считается результатом, а не входом/конфигом.
RESULT_KEYS = frozenset(
    {
        "status",
        "verdict",
        "passed",
        "clean",
        "ok",
        "schema",
        "result",
        "results",
        "checks",
        "exit_codes",
        "findings",
        "tests",
        "todos",
        "artifacts",
        "commands",
    }
)


def load_legacy(path: str | Path, repo_root: Optional[Path] = None) -> dict[str, Optional[str]]:
    """Прочитать список: ``{имя каталога: артефакт или None}``.

    Формат описан в docstring модуля.  Дубликат имени — ошибка входа: список,
    где один каталог объявлен дважды, неоднозначен.  Пустой список допустим
    (это явное «замороженных нет»), но обычно это признак ошибки пути.
    """
    path = Path(path)
    entries: dict[str, Optional[str]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "->" in line:
            name, artifact = line.split("->", 1)
            name = name.strip()
            artifact = artifact.strip() or None
        else:
            name, artifact = line, None
        if not name:
            raise ValueError(f"{path}:{lineno}: пустое имя каталога")
        if name in entries:
            raise ValueError(f"{path}:{lineno}: каталог {name!r} объявлен дважды")
        entries[name] = artifact
    return entries


def resolve_artifact(
    run_dir: Path, artifact: str, repo_root: Optional[Path] = None
) -> Path:
    """Путь артефакта: сначала от каталога прогона, затем от корня кейса."""
    candidate = Path(str(artifact)).expanduser()
    if candidate.is_absolute():
        return candidate
    local = run_dir / candidate
    if local.exists():
        return local
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    return root / candidate


def is_terminal_artifact(path: Path) -> bool:
    """Существующий JSON-объект с результатом (не вход/конфиг)."""
    if not path.is_file():
        return False
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or not data:
        return False
    name = path.name
    if name == "stage-journal.json":
        return "status" in data or "schema" in data
    if name.startswith("acceptance-"):
        return any(key in data for key in ("verdict", "status", "schema"))
    if name.endswith("-report.json"):
        return True
    return any(key in data for key in RESULT_KEYS)


def _priority(path: Path) -> tuple[int, str]:
    """Порядок предпочтения: журнал стадии → acceptance → report → прочее."""
    if path.name == "stage-journal.json":
        return 0, str(path)
    if path.name.startswith("acceptance-"):
        return 1, str(path)
    if path.name.endswith("-report.json"):
        return 2, str(path)
    return 3, str(path)


def find_terminal_artifact(
    run_dir: Path,
    artifact: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Optional[Path]:
    """Найти терминальный артефакт в каталоге (или по явному пути списка).

    Явный путь из legacy-файла — точное указание: если файла нет или он не
    является результатом, возвращается ``None`` (список не может «сослаться»
    на несуществующее доказательство).  Без явного пути идёт рекурсивный
    поиск по ``*.json`` с пропуском ``fixtures/``.
    """
    run_dir = Path(run_dir)
    if artifact:
        candidate = resolve_artifact(run_dir, artifact, repo_root)
        return candidate if is_terminal_artifact(candidate) else None
    candidates = [
        path
        for path in run_dir.rglob("*.json")
        if "fixtures" not in path.parts and is_terminal_artifact(path)
    ]
    if not candidates:
        return None
    return sorted(candidates, key=_priority)[0]


__all__ = [
    "LEGACY_FILE",
    "RESULT_KEYS",
    "find_terminal_artifact",
    "is_terminal_artifact",
    "load_legacy",
    "resolve_artifact",
]
