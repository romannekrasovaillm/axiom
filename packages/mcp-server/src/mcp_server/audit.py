"""Неизменяемый аудит с хеш-цепочкой (AD-6).

Каждая запись: seq, prev_hash, payload_sha256, запись-хеш. Хеш считается по
канонизированному JSON (sort_keys, без пробелов, UTF-8) и включает prev_hash.
Подмена/удаление/перестановка записи ломает цепочку.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@dataclass
class AuditEntry:
    seq: int
    prev_hash: str
    payload_sha256: str
    ts: str
    tool_id: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "prev_hash": self.prev_hash,
            "payload_sha256": self.payload_sha256,
            "ts": self.ts,
            "tool_id": self.tool_id,
            "hash": self.entry_hash,
        }


def _entry_hash(seq: int, prev_hash: str, payload_sha256: str, ts: str, tool_id: str) -> str:
    body = {
        "seq": seq,
        "prev_hash": prev_hash,
        "payload_sha256": payload_sha256,
        "ts": ts,
        "tool_id": tool_id,
    }
    return sha256_hex(canonical_json(body))


class AuditLog:
    def __init__(self, start_seq: int = 0):
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()
        self._next_seq = start_seq

    # ------------------------------------------------------------------
    def append(self, tool_id: str, payload: Any) -> AuditEntry:
        payload_hash = sha256_hex(canonical_json(payload))
        with self._lock:
            prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
            seq = self._next_seq
            self._next_seq += 1
            ts = datetime.now(timezone.utc).isoformat()
            entry = AuditEntry(
                seq=seq,
                prev_hash=prev_hash,
                payload_sha256=payload_hash,
                ts=ts,
                tool_id=tool_id,
                entry_hash=_entry_hash(seq, prev_hash, payload_hash, ts, tool_id),
            )
            self._entries.append(entry)
            return entry

    def entries(self) -> list[AuditEntry]:
        with self._lock:
            return list(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # ------------------------------------------------------------------
    def verify(self) -> tuple[bool, str]:
        """Проверяет целостность цепочки; возвращает (ok, reason)."""
        entries = self.entries()
        expected_prev = GENESIS_HASH
        for index, entry in enumerate(entries):
            if entry.seq != entries[0].seq + index:
                return False, f"разрыв seq на позиции {index}: {entry.seq}"
            if entry.prev_hash != expected_prev:
                return False, f"prev_hash не совпадает на seq={entry.seq}"
            recomputed = _entry_hash(
                entry.seq, entry.prev_hash, entry.payload_sha256, entry.ts, entry.tool_id
            )
            if recomputed != entry.entry_hash:
                return False, f"хеш записи не совпадает на seq={entry.seq}"
            expected_prev = entry.entry_hash
        return True, "ok"


def verify_entries(entries: list[AuditEntry]) -> tuple[bool, str]:
    log = AuditLog()
    log._entries = list(entries)  # noqa: SLF001 - намеренная проверка снимка
    return log.verify()
