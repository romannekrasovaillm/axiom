"""Бэкенд артефакта модели: манифест обязателен, сеть запрещена (ADR-007 D4).

Сервер стартует только при существующем артефакте (fail-fast). Если контур
инференса (torch/transformers) не установлен, бэкенд честно недоступен:
вызовы уходят в fail-safe, а не в разрешающий дефолт.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from .base import ModelBackend, ModelInfo, ModelOutput, ModelUnavailable

REQUIRED_MANIFEST_FIELDS = (
    "model_id",
    "weights_sha256",
    "checkpoint_date",
    "data_mix_id",
    "tokenizer_sha256",
)


class ArtifactError(RuntimeError):
    pass


class ArtifactBackend(ModelBackend):
    def __init__(self, artifact_path: str | Path):
        self.artifact_path = Path(artifact_path).expanduser().resolve()
        manifest_path = self.artifact_path
        if self.artifact_path.is_dir():
            manifest_path = self.artifact_path / "manifest.json"
        if not manifest_path.exists():
            raise ArtifactError(f"манифест артефакта не найден: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"манифест артефакта не прочитан: {exc}") from exc
        missing = [key for key in REQUIRED_MANIFEST_FIELDS if not manifest.get(key)]
        if missing:
            raise ArtifactError(f"в манифесте нет полей: {', '.join(missing)}")
        self.manifest = manifest
        self.manifest_path = manifest_path
        weights_sha = str(manifest["weights_sha256"])
        if not (len(weights_sha) >= 12 and all(c in "0123456789abcdef" for c in weights_sha.lower())):
            raise ArtifactError("weights_sha256 должен быть hex-строкой (>=12 символов)")
        self.info = ModelInfo(
            model_id=manifest["model_id"],
            version_sha=weights_sha.lower(),
            checkpoint_date=manifest["checkpoint_date"],
            data_mix_id=manifest["data_mix_id"],
            tokenizer_sha256=manifest["tokenizer_sha256"],
            policy_version=manifest.get("policy_version", "d1-12"),
            decoding=manifest.get(
                "decoding", {"mode": "greedy", "temperature": 0.0, "seed": 0}
            ),
            transport_mode="embedded",
        )

    def available(self) -> bool:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    def generate(self, tool: str, inputs: dict[str, Any], context: dict[str, Any]) -> ModelOutput:
        if not self.available():
            raise ModelUnavailable(
                "контур инференса не установлен (torch/transformers); "
                "артефакт есть, но модель не загружена"
            )
        # Реальный адаптер артефакта подключается вместе с весами (вне этого пакета).
        # Пока контур есть, но адаптера нет, ответ честно помечается недоступным.
        raise ModelUnavailable(
            f"адаптер артефакта для {tool} не подключён; вызов не выдаёт артефакт"
        )
