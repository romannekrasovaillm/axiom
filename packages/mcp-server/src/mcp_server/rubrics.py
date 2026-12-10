"""Загрузка рубрик оценки из YAML-файлов.

Код не знает конкретных rubric_id: каталог читается целиком, каждая рубрика
валидируется (id, version, неотрицательные веса, сумма 1.0).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

RUBRIC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
CRITERION_ID_RE = RUBRIC_ID_RE
WEIGHT_SUM_TOLERANCE = 1.0e-6
DEFAULT_RUBRICS_DIR = Path(__file__).resolve().parent / "rubrics"


class RubricError(ValueError):
    """Рубрика не загружена: fail-fast, а не молчаливый дефолт."""


@dataclass(frozen=True)
class Rubric:
    rubric_id: str
    version: str
    weights: dict[str, float]
    source: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.rubric_id,
            "version": self.version,
            "weights": dict(self.weights),
        }


def _parse(data: Any, path: Path) -> Rubric:
    if not isinstance(data, dict):
        raise RubricError(f"{path}: ожидается объект с id/version/weights")
    rubric_id = data.get("id")
    if not isinstance(rubric_id, str) or not RUBRIC_ID_RE.match(rubric_id):
        raise RubricError(f"{path}: некорректный id={rubric_id!r}")
    version = str(data.get("version") or "").strip()
    if not version:
        raise RubricError(f"{path}: version обязателен")
    raw_weights = data.get("weights")
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise RubricError(f"{path}: weights должен быть непустым объектом")
    weights: dict[str, float] = {}
    for criterion_id, raw_weight in raw_weights.items():
        if not isinstance(criterion_id, str) or not CRITERION_ID_RE.match(criterion_id):
            raise RubricError(f"{path}: некорректный criterion_id={criterion_id!r}")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise RubricError(f"{path}: вес {criterion_id!r} должен быть числом")
        weight = float(raw_weight)
        if weight <= 0.0:
            raise RubricError(f"{path}: вес {criterion_id!r} должен быть > 0")
        weights[criterion_id] = weight
    total = sum(weights.values())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise RubricError(f"{path}: сумма весов {total!r} != 1.0")
    return Rubric(rubric_id=rubric_id, version=version, weights=weights, source=path)


def load_rubrics(directory: str | Path | None = None) -> dict[str, Rubric]:
    path = Path(directory) if directory is not None else DEFAULT_RUBRICS_DIR
    if not path.is_dir():
        raise RubricError(f"каталог рубрик не найден: {path}")
    rubrics: dict[str, Rubric] = {}
    for source in sorted(path.glob("*.yaml")):
        rubric = _parse(yaml.safe_load(source.read_text(encoding="utf-8")), source)
        if rubric.rubric_id in rubrics:
            raise RubricError(f"дубликат rubric_id={rubric.rubric_id!r}: {source}")
        rubrics[rubric.rubric_id] = rubric
    if not rubrics:
        raise RubricError(f"в {path} нет ни одной рубрики *.yaml")
    return rubrics
