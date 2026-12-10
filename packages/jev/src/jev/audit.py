"""Append-only журнал решений с hash-цепочкой и state_digest (AD-6).

В журнал не попадают содержимое входа и персональные данные: только хеш
минимизированного состояния (`state_digest`), коды и версии. Формат строки — JSONL;
запись только дописывается, проверить цепочку можно целиком (`verify`).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable

GENESIS_HASH = "0" * 64

AUDIT_FIELDS = (
    "seq",
    "prev_hash",
    "hash",
    "decision_id",
    "decision_type",
    "state_digest",
    "reason_code",
    "decision_path",
    "mode",
    "model_version",
    "policy_version",
    "schema_version",
    "latency_ms",
    "trace_id",
    "timestamp",
)

# Поля, запрещённые к записи в журнал (AD-6/B-4): содержимое, PII, текст модели.
FORBIDDEN_FIELDS = frozenset({"state", "state_text", "reason", "explanation", "content", "text", "model_output"})


class AuditError(RuntimeError):
    pass


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def state_digest(state: Any) -> str:
    return hashlib.sha256(canonical_json(state).encode("utf-8")).hexdigest()


def _record_hash(record: dict) -> str:
    payload = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class AuditLog:
    """JSONL append-only журнал. Один процесс — один writer (lock внутри)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._cache is None:
            records: list[dict] = []
            if self.path.is_file():
                for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise AuditError(f"битая строка аудита {line_no}: {exc}") from exc
            self._cache = records
        return self._cache

    @property
    def last_hash(self) -> str:
        records = self._load()
        return records[-1]["hash"] if records else GENESIS_HASH

    def append(self, fields: dict, *, timestamp: str | None = None) -> dict:
        unknown = set(fields) - (set(AUDIT_FIELDS) - {"seq", "prev_hash", "hash", "timestamp"})
        forbidden = set(fields) & FORBIDDEN_FIELDS
        if forbidden:
            raise AuditError(f"в аудит запрещено писать содержимое/PII: {sorted(forbidden)}")
        if unknown:
            raise AuditError(f"неизвестные поля аудита: {sorted(unknown)}")
        with self._lock:
            records = self._load()
            record = {
                "seq": len(records),
                "prev_hash": records[-1]["hash"] if records else GENESIS_HASH,
                **{k: fields[k] for k in fields},
                "timestamp": timestamp or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            record["hash"] = _record_hash(record)
            line = canonical_json(record) + "\n"
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            records.append(record)
        return record

    def records(self) -> list[dict]:
        return list(self._load())

    def verify(self) -> dict:
        records = self._load()
        prev = GENESIS_HASH
        for i, record in enumerate(records):
            if record.get("seq") != i:
                return {"valid": False, "error": f"seq {record.get('seq')} != {i}", "records": len(records)}
            if record.get("prev_hash") != prev:
                return {"valid": False, "error": f"prev_hash расходится на seq={i}", "records": len(records)}
            expected = _record_hash(record)
            if record.get("hash") != expected:
                return {"valid": False, "error": f"hash расходится на seq={i}", "records": len(records)}
            if set(record) - set(AUDIT_FIELDS):
                return {"valid": False, "error": f"лишние поля на seq={i}", "records": len(records)}
            prev = record["hash"]
        return {"valid": True, "records": len(records), "head": prev}


class IdempotencyStore:
    """Append-only соответствие Idempotency-Key → конверт. Повтор возвращает тот же decision_id."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mapping: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._mapping is None:
            mapping: dict[str, dict] = {}
            if self.path.is_file():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    mapping[item["key"]] = item["envelope"]
            self._mapping = mapping
        return self._mapping

    def get(self, key: str) -> dict | None:
        return self._load().get(key)

    def put(self, key: str, envelope: dict) -> None:
        with self._lock:
            mapping = self._load()
            if key in mapping:
                return
            line = canonical_json({"key": key, "envelope": envelope}) + "\n"
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            mapping[key] = envelope


def audit_record_from_envelope(envelope: dict, state: Any) -> dict:
    """Единственный путь from envelope → audit: whitelisted поля, state только хешем."""
    return {
        "decision_id": envelope["decision_id"],
        "decision_type": envelope["decision_type"],
        "state_digest": state_digest(state),
        "reason_code": envelope["reason_code"],
        "decision_path": envelope["decision_path"],
        "mode": envelope["mode"],
        "model_version": envelope["model_version"],
        "policy_version": envelope["policy_version"],
        "schema_version": envelope["schema_version"],
        "latency_ms": float(envelope["latency_ms"]),
        "trace_id": envelope["trace_id"],
    }


def scan_for_pii(text: str, needles: Iterable[str]) -> list[str]:
    """Тест B-4: вернуть найденные чувствительные значения в журнале."""
    return [needle for needle in needles if needle and needle in text]
