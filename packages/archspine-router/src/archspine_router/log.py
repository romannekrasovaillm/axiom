"""Журнал маршрутизации jsonl без текста запроса (ADR-021 D8 / T1 log.py).

Каждая запись содержит только метаданные и sha256 текста запроса (наблюдение +
история), без самого текста: ``ts, request_sha256, mode, match_type, source,
status, tool, latency_ms, policy_version, model_sha256``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


def request_sha256(observation: str, history: Any = None) -> str:
    """sha256 запроса (наблюдение + история) — в журнал попадает только он."""
    if history is None:
        payload = observation or ""
    elif isinstance(history, str):
        payload = (observation or "") + "\x1f" + history
    else:
        payload = (observation or "") + "\x1f" + json.dumps(history, ensure_ascii=False, sort_keys=True)
    return sha256_hex(payload)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RouteLogger:
    """Append-only jsonl журнал маршрутизации (без текста запроса)."""

    FIELDS = (
        "ts",
        "request_sha256",
        "mode",
        "match_type",
        "source",
        "status",
        "tool",
        "latency_ms",
        "policy_version",
        "model_sha256",
    )

    def __init__(self, path: str | Path | None):
        self.path = os.fspath(path) if path is not None else None
        self._lock = threading.Lock()

    def build_entry(
        self,
        *,
        observation: str,
        history: Any = None,
        mode: str,
        match_type: str,
        source: str,
        status: str,
        tool: str | None,
        latency_ms: float,
        policy_version: str,
        model_sha256: str | None,
        request_sha: str | None = None,
    ) -> dict[str, Any]:
        return {
            "ts": now_utc(),
            "request_sha256": request_sha or request_sha256(observation, history),
            "mode": mode,
            "match_type": match_type,
            "source": source,
            "status": status,
            "tool": tool,
            "latency_ms": round(max(0.0, float(latency_ms)), 3),
            "policy_version": policy_version,
            "model_sha256": model_sha256,
        }

    def write(self, entry: dict[str, Any]) -> dict[str, Any]:
        # оставляем только разрешённые поля — защита от случайной утечки текста запроса
        safe = {key: entry.get(key) for key in self.FIELDS}
        line = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
        if self.path is not None:
            with self._lock:
                parent = os.path.dirname(self.path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        return safe

    def log(self, **kwargs: Any) -> dict[str, Any]:
        return self.write(self.build_entry(**kwargs))


__all__ = ["RouteLogger", "canonical_json", "now_utc", "request_sha256", "sha256_hex"]
