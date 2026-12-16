"""Фабрика бэкендов: stub только явно, иначе артефакт (fail-fast)."""

from __future__ import annotations

from pathlib import Path

from .artifact import ArtifactBackend, ArtifactError
from .router import RouterBackend
from .base import ModelBackend, ModelInfo, ModelOutput, ModelUnavailable
from .stub import StubBackend

__all__ = [
    "ArtifactBackend",
    "ArtifactError",
    "RouterBackend",
    "ModelBackend",
    "ModelInfo",
    "ModelOutput",
    "ModelUnavailable",
    "StubBackend",
    "build_backend",
]


def build_backend(
    *, stub: bool, artifact: str | None, simulate_unavailable: bool = False
) -> ModelBackend:
    if stub:
        return StubBackend(available=not simulate_unavailable)
    if not artifact:
        raise ArtifactError("нет артефакта модели и не включена заглушка")
    backend = ArtifactBackend(Path(artifact))
    if simulate_unavailable:
        backend._simulated_unavailable = True  # noqa: SLF001 - тестовый fail-safe

        def _available() -> bool:
            return False

        backend.available = _available  # type: ignore[method-assign]
    return backend
