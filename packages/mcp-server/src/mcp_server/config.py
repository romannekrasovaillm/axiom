"""Конфигурация сервера: корень репозитория, allowlist путей, профили (ADR-007/008)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

TOOL_PROFILES: dict[str, tuple[str, ...]] = {
    "arch": (
        "draft_adr",
        "check_architecture_constraint",
        "classify_change_significance",
        "propose_diagram_fragment",
        "assess_invariant_applicability",
        "score_architecture_quality",
    ),
    "advice": ("decide_next_step",),
    "router": ("route_request",),
}

# ADR-008 упоминает объединённый профиль arch-decision: оба семейства в одном сервере.
TOOL_PROFILES["arch-decision"] = TOOL_PROFILES["arch"] + TOOL_PROFILES["advice"] + TOOL_PROFILES["router"]

# Allowlist путей, которые инструменты вправе читать (ADR-007 D4: никакой сети,
# только артефакты репозитория). Проверяется и на входе инструмента, и валидатором
# path_in_allowlist.
DEFAULT_ALLOWLIST: tuple[str, ...] = (
    "docs/adr",
    "specs",
    "configs",
    "policies",
    "ARCHITECTURE-SPINE.md",
    "CONSTRAINTS.yaml",
)

MARKERS = ("ARCHITECTURE-SPINE.md", "specs/mcp/provenance.schema.json")


class ConfigError(RuntimeError):
    """Ошибка конфигурации: сервер не стартует (fail-fast)."""


def find_repo_root(start: Path | None = None) -> Path:
    """Ищет корень репозитория вверх по дереву; env JEV_SLM_ROOT имеет приоритет."""
    env = os.environ.get("JEV_SLM_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if not all((root / m).exists() for m in MARKERS):
            raise ConfigError(f"JEV_SLM_ROOT не похож на корень репозитория: {root}")
        return root
    candidates: list[Path] = []
    if start is not None:
        candidates.append(Path(start))
    candidates.append(Path.cwd())
    candidates.append(Path(__file__).resolve())
    for candidate in candidates:
        current = candidate if candidate.is_dir() else candidate.parent
        for parent in (current, *current.parents):
            if all((parent / m).exists() for m in MARKERS):
                return parent
    raise ConfigError(
        "Корень репозитория не найден (нужны ARCHITECTURE-SPINE.md и specs/mcp/). "
        "Задайте JEV_SLM_ROOT."
    )


def parse_profiles(value: str) -> tuple[str, ...]:
    """'arch', 'advice' или 'arch,advice' -> кортеж имён инструментов."""
    names = [p.strip() for p in value.split(",") if p.strip()]
    if not names:
        raise ConfigError("Пустой профиль: ожидается arch или advice.")
    tools: list[str] = []
    for name in names:
        if name not in TOOL_PROFILES:
            raise ConfigError(f"Неизвестный профиль: {name!r}; допустимо: arch, advice, router, arch-decision.")
        for tool in TOOL_PROFILES[name]:
            if tool not in tools:
                tools.append(tool)
    return tuple(tools)


@dataclass
class ServerConfig:
    repo_root: Path
    tools: tuple[str, ...]
    profile_label: str
    stub_model: bool = False
    model_artifact: str | None = None
    simulate_model_unavailable: bool = False
    transport_mode: str = "embedded"
    allowlist: tuple[str, ...] = DEFAULT_ALLOWLIST
    specs_dir: Path | None = None
    rubrics_dir: Path | None = None
    policy_version: str = "d1-12"

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).expanduser().resolve()
        if self.specs_dir is None:
            self.specs_dir = self.repo_root / "specs"
        else:
            self.specs_dir = Path(self.specs_dir).expanduser().resolve()
        if self.rubrics_dir is None:
            self.rubrics_dir = Path(__file__).resolve().parent / "rubrics"
        else:
            self.rubrics_dir = Path(self.rubrics_dir).expanduser().resolve()
        if self.stub_model:
            self.transport_mode = "stub"

    # --- allowlist -----------------------------------------------------
    def relative_allowed_path(self, raw: str) -> str | None:
        """Возвращает нормализованный относительный путь или None, если путь вне allowlist."""
        if not isinstance(raw, str) or not raw.strip():
            return None
        if "\x00" in raw:
            return None
        candidate = Path(raw)
        if candidate.is_absolute():
            try:
                candidate = candidate.resolve().relative_to(self.repo_root)
            except (ValueError, OSError):
                return None
        normalised = Path(os.path.normpath(str(candidate)))
        if normalised.is_absolute() or any(part == ".." for part in normalised.parts):
            return None
        rel = normalised.as_posix().lstrip("./")
        if not rel or rel == ".":
            return None
        resolved = (self.repo_root / rel).resolve()
        try:
            resolved.relative_to(self.repo_root)
        except ValueError:
            return None
        for entry in self.allowlist:
            if rel == entry or rel.startswith(entry.rstrip("/") + "/"):
                return rel
        return None

    def is_allowed(self, raw: str) -> bool:
        return self.relative_allowed_path(raw) is not None

    def resolve_allowed(self, raw: str) -> Path | None:
        rel = self.relative_allowed_path(raw)
        return None if rel is None else (self.repo_root / rel).resolve()

    # --- fail-fast -----------------------------------------------------
    def validate_startup(self) -> None:
        """Сервер не стартует без артефакта модели и без явной заглушки (AD-4/AD-12)."""
        if not self.tools:
            raise ConfigError("Профиль не содержит инструментов.")
        if self.stub_model and self.model_artifact:
            raise ConfigError("--stub-model и --model-artifact взаимоисключающие.")
        router_only = bool(self.tools) and all(t == "route_request" for t in self.tools)
        if not self.stub_model and not router_only:
            if not self.model_artifact:
                raise ConfigError(
                    "fail-fast: не задан артефакт модели. Укажите --model-artifact <path> "
                    "или явно включите заглушку --stub-model."
                )
            artifact = Path(self.model_artifact).expanduser()
            if not artifact.exists() or not artifact.is_file():
                raise ConfigError(f"fail-fast: артефакт модели не найден: {artifact}")
        missing = [
            name
            for name in self.tools
            if not (self.specs_dir / "mcp" / f"{name}.tool.json").exists()
        ]
        if missing:
            raise ConfigError(f"fail-fast: нет спецификаций инструментов: {', '.join(missing)}")
        for required in ("mcp/provenance.schema.json", "decision-envelope.schema.json"):
            if not (self.specs_dir / required).exists():
                raise ConfigError(f"fail-fast: нет схемы specs/{required}")
