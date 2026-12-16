"""Бэкенд профиля router: модель роутера живёт в configs/router.yaml и HTTP-сервисе.

Профиль `router` (route_request) не использует общий артефактный бэкенд:
путь правил — прямая локальная проверка, путь модели — локальный HTTP-сервис
(ADR-021 D4/D6). Бэкенд нужен только для provenance (model_id/sha256/commit);
`generate` для route_request не вызывается.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .base import ModelBackend, ModelInfo, ModelOutput, ModelUnavailable


class RouterBackend(ModelBackend):
    def __init__(self, repo_root: str | Path):
        root = Path(repo_root).expanduser().resolve()
        cfg_path = Path(os.environ.get("JEV_ROUTER_CONFIG") or (root / "configs" / "router.yaml")).expanduser()
        if not cfg_path.is_absolute():
            cfg_path = root / cfg_path
        try:
            sys_path = root / "packages" / "archspine-router" / "src"
            import sys

            if str(sys_path) not in sys.path:
                sys.path.insert(0, str(sys_path))
            from archspine_router.config import load_config

            cfg = load_config(cfg_path, repo_root=root)
        except Exception as exc:  # noqa: BLE001 - fail-fast: конфиг роутера обязателен
            raise RuntimeError(f"конфиг роутера недоступен: {exc}") from exc
        stem = os.path.splitext(os.path.basename(cfg.model_path))[0] or "archspine-router-model"
        from datetime import datetime, timezone

        checkpoint_date = "1970-01-01"
        try:
            # Валидная дата даже без манифеста (иначе provenance-схема date fail):
            # mtime артефакта → generated_at калибровки → epoch.
            if os.path.isfile(cfg.resolved_model_path):
                checkpoint_date = datetime.fromtimestamp(
                    os.path.getmtime(cfg.resolved_model_path), timezone.utc
                ).strftime("%Y-%m-%d")
            calib = Path(cfg.resolved_calibration_path)
            if calib.is_file():
                data = json.loads(calib.read_text(encoding="utf-8"))
                gen = str(data.get("generated_at") or "")
                if len(gen) >= 10 and gen[4] == "-" and gen[7] == "-":
                    checkpoint_date = gen[:10]
        except Exception:  # noqa: BLE001
            pass
        data_mix_id = cfg.policy_version
        tokenizer_sha = "0" * 64
        try:
            tok_path = os.path.expanduser(cfg.tokenizer_path)
            if os.path.isfile(tok_path):
                import hashlib

                tokenizer_sha = hashlib.sha256(Path(tok_path).read_bytes()).hexdigest()
            manifest_path = cfg.resolved_model_path + ".manifest.json"
            if os.path.isfile(manifest_path):
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                checkpoint_date = str(manifest.get("checkpoint_date") or checkpoint_date)
                data_mix_id = str(manifest.get("data_mix_id") or data_mix_id)
                tokenizer_sha = str(manifest.get("tokenizer_sha256") or tokenizer_sha)
        except Exception:  # noqa: BLE001
            pass
        self.info = ModelInfo(
            model_id="".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in stem.lower()),
            version_sha=cfg.model_sha256.lower(),
            checkpoint_date=checkpoint_date,
            data_mix_id=data_mix_id,
            tokenizer_sha256=tokenizer_sha,
            policy_version=cfg.policy_version,
            decoding={
                "mode": "greedy",
                "temperature": 0.0,
                "seed": 0,
                "max_tokens": int(cfg.max_new_tokens),
            },
            transport_mode="remote" if cfg.transport == "http" else "embedded",
        )
        self._loaded = False

    def available(self) -> bool:
        return True

    def generate(self, tool: str, inputs: dict[str, Any], context: dict[str, Any]) -> ModelOutput:
        raise ModelUnavailable(
            f"route_request использует собственную политику/транспорт (model.transport); "
            f"общий generate для {tool} не вызывается"
        )


__all__ = ["RouterBackend"]
