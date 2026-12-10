"""Общие помощники тестов MCP-сервера (stdlib, без внешних зависимостей)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "packages" / "mcp-server" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcp_server.config import ServerConfig  # noqa: E402

ARCH_TOOLS = (
    "draft_adr",
    "check_architecture_constraint",
    "classify_change_significance",
    "propose_diagram_fragment",
    "assess_invariant_applicability",
    "score_architecture_quality",
)
ALL_TOOLS = ARCH_TOOLS + ("decide_next_step",)


def make_config(
    *,
    tools: tuple[str, ...] = ALL_TOOLS,
    stub: bool = True,
    artifact: str | None = None,
    simulate_unavailable: bool = False,
    repo_root: Path | None = None,
    specs_dir: Path | None = None,
) -> ServerConfig:
    return ServerConfig(
        repo_root=repo_root or REPO_ROOT,
        tools=tools,
        profile_label="test",
        stub_model=stub,
        model_artifact=artifact,
        simulate_model_unavailable=simulate_unavailable,
        specs_dir=specs_dir or (REPO_ROOT / "specs"),
    )


@contextmanager
def sandbox_root() -> Iterator[Path]:
    """Мини-корень репозитория: разрешённые пути, реестры, пустой docs/adr."""
    with tempfile.TemporaryDirectory(prefix="jev-mcp-test-") as tmp:
        root = Path(tmp)
        shutil.copy2(REPO_ROOT / "CONSTRAINTS.yaml", root / "CONSTRAINTS.yaml")
        shutil.copy2(REPO_ROOT / "ARCHITECTURE-SPINE.md", root / "ARCHITECTURE-SPINE.md")
        (root / "docs" / "adr").mkdir(parents=True)
        (root / "specs").symlink_to(REPO_ROOT / "specs", target_is_directory=True)
        yield root


DRAFT_ADR_ARGS = {
    "adr_dir": "docs/adr",
    "title": "Тестовый черновик архитектурного решения",
    "context_text": "Контекст: нужно проверить контракт инструмента draft_adr на стенде.",
    "decision_text": "Решение: использовать контракт инструмента как источник черновика.",
    "alternatives": ["Писать вручную"],
    "spine_refs": ["AD-12"],
}

CHECK_ARGS = {
    "constraints_ref": "CONSTRAINTS.yaml",
    "decision_description": "Добавлен валидатор, побочных эффектов нет.",
    "diff": "+ валидатор в packages/mcp-server.",
}

CLASSIFY_ARGS = {
    "description": "Изменение конфигурации сервера.",
    "artifacts": ["packages/mcp-server/src/mcp_server/server.py"],
}

DIAGRAM_ARGS = {"description": "Клиент и сервер", "kind": "mermaid"}

ASSESS_ARGS = {
    "invariant_id": "AD-12",
    "change_description": "Инструмент возвращает артефакт только после валидаторов.",
}

SCORE_ARGS = {
    "rubric_id": "arch-quality-v1",
    "content": "Границы заданы, инварианты проверяются, аудит неизменяем.",
}

DECIDE_ARGS = {"query": "проверь тесты", "mode": "shadow"}

TOOL_ARGS = {
    "draft_adr": DRAFT_ADR_ARGS,
    "check_architecture_constraint": CHECK_ARGS,
    "classify_change_significance": CLASSIFY_ARGS,
    "propose_diagram_fragment": DIAGRAM_ARGS,
    "assess_invariant_applicability": ASSESS_ARGS,
    "score_architecture_quality": SCORE_ARGS,
    "decide_next_step": DECIDE_ARGS,
}


def arguments_json(arguments: dict) -> str:
    return json.dumps(arguments, ensure_ascii=False)
