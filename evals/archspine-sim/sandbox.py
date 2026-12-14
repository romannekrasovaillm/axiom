#!/usr/bin/env python3
"""Песочница прогонов харнесса (правило владельца 2026-12-14).

- Изолированный HOME/XDG для любого вызова `spine` (CLI и MCP serve): харнесс пишет только в /tmp.
- Хэш дерева jev-slm (включая .arch/) до и после каждого прогона; несовпадение → SandboxViolation,
  прогон невалиден, вызывающий обязан остановиться и отчитаться (без самолечения).
- Лог каждого прогона: evals/archspine-sim/sandbox-log.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/home/roman/jev-slm")
LOG = REPO / "evals" / "archspine-sim" / "sandbox-log.jsonl"
ISOLATED_HOME = Path("/tmp/archspine-sim-home")
EXCLUDE_DIRS = {".git"}  # только .git исключается всегда; .arch/ входит в хэш по правилу
# Исключение подписано владельцем 2026-12-14 (PID 2679697 `spine ui` не останавливать и не сигналить):
# .arch/assistants/ пишется фоновым процессом рантайма каждые 120 с. Всё остальное дерево хэшируется полностью.
HASH_EXCLUSIONS = (".arch/assistants/",)
EXCLUSION_SIGNED = {"by": "owner", "date": "2026-12-14", "paths": list(HASH_EXCLUSIONS),
                    "comment": "исключение подписано владельцем; вне списка ничего не должно меняться"}


class SandboxViolation(RuntimeError):
    pass


def snapshot(root: Path = REPO) -> dict[str, str]:
    out: dict[str, str] = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in EXCLUDE_DIRS and not (Path(dp) / d).is_symlink()]
        for fn in fns:
            p = Path(dp) / fn
            rel = str(p.relative_to(root))
            if any(rel.startswith(x) for x in HASH_EXCLUSIONS):
                continue  # подписанное исключение
            if p.is_symlink() or not p.is_file():
                continue
            try:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                out[str(p.relative_to(root))] = h.hexdigest()
            except OSError as e:
                out[str(p.relative_to(root))] = f"ERR:{e.__class__.__name__}"
    return out


def tree_hash(snap: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(snap.items())).encode()).hexdigest()


def diff(a: dict[str, str], b: dict[str, str]) -> dict:
    return {"added": sorted(set(b) - set(a)), "removed": sorted(set(a) - set(b)),
            "changed": sorted(k for k in set(a) & set(b) if a[k] != b[k])}


def isolated_env(home: Path = ISOLATED_HOME) -> dict[str, str]:
    for d in (home, home / ".config", home / ".local" / "share", home / ".cache", home / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN", "_SECRET"))}
    env.update({"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"), "XDG_DATA_HOME": str(home / ".local" / "share"),
                "XDG_CACHE_HOME": str(home / ".cache"), "TMPDIR": str(home / "tmp"),
                "SPINE_HOME": str(home)})
    return env


def background_writers() -> list[dict]:
    """Процессы `spine ui` рантайма агента — известный фоновый писатель .arch/assistants/*."""
    try:
        r = subprocess.run(["ps", "-eo", "pid,ppid,lstart,args"], capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    out = []
    for line in r.stdout.splitlines():
        if "spine ui" in line and "grep" not in line:
            parts = line.split()
            out.append({"pid": parts[0], "ppid": parts[1], "started": " ".join(parts[2:7]), "cmd": " ".join(parts[7:])[:60]})
    return out


def wait_for_quiet_window(max_wait: float = 130.0) -> dict:
    """Если `spine ui` жив: дождаться его тика по .arch/assistants/state.json и вернуть окно (~110 с).
    Если процесс не найден — окно не ограничено."""
    procs = background_writers()
    st = REPO / ".arch" / "assistants" / "state.json"
    if not procs or not st.exists():
        return {"window_secs": None, "tick_age": None, "writers": procs}
    t0 = time.time()
    while True:
        age = time.time() - st.stat().st_mtime
        if age < 20:
            return {"window_secs": 100, "tick_age": round(age, 1), "writers": procs}
        if time.time() - t0 > max_wait:
            return {"window_secs": max(0.0, 120 - age), "tick_age": round(age, 1), "writers": procs}
        time.sleep(2)


def checked_run(label: str, fn, root: Path = REPO, expect_window: float | None = None):
    """before-hash → fn() → after-hash. Любое расхождение — SandboxViolation (лог пишется до исключения)."""
    win = wait_for_quiet_window()
    if expect_window is not None and win["window_secs"] is not None and win["window_secs"] < expect_window:
        raise SandboxViolation(f"[{label}] нет тихого окна для прогона (~{win['window_secs']} с < {expect_window} с); фоновый писатель: {win['writers']}")
    before = snapshot(root)
    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        after = snapshot(root)
        d = diff(before, after)
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": label, "seconds": round(time.perf_counter() - t0, 1),
               "exclusions": list(HASH_EXCLUSIONS), "exclusion_signed_by_owner": EXCLUSION_SIGNED["date"],
               "tree_sha256_before": tree_hash(before)[:16], "tree_sha256_after": tree_hash(after)[:16], "files": len(after),
               "changed": d, "window": win, "valid": not (d["added"] or d["removed"] or d["changed"])}
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not rec["valid"]:
            raise SandboxViolation(f"[{label}] дерево изменилось во время прогона: {d}; прогон НЕВАЛИДЕН — стоп без самолечения")
    return result


def log_note(kind: str, note: str, **extra) -> None:
    """Служебная запись в sandbox-log (не прогон)."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": f"note/{kind}",
                            "note": note, **extra}, ensure_ascii=False) + "\n")


def recheck(newer_than: str | None = None) -> dict:
    """Повторная проверка записей лога по текущей схеме исключений (без новых вызовов харнесса)."""
    out = {"records": 0, "valid_before": 0, "valid_after": 0, "changed_by_exclusion_only": 0, "still_invalid": []}
    rows = [json.loads(l) for l in open(LOG, encoding="utf-8")] if LOG.exists() else []
    for r in rows:
        if r.get("label", "").startswith("note/") or "changed" not in r:
            continue
        if newer_than and r["ts"] < newer_than:
            continue
        ch = r["changed"]
        files = ch.get("added", []) + ch.get("removed", []) + ch.get("changed", [])
        outside = [f for f in files if not any(f.startswith(x) for x in HASH_EXCLUSIONS)]
        out["records"] += 1
        out["valid_before"] += int(r.get("valid", False))
        if not outside:
            out["valid_after"] += 1
            if files:
                out["changed_by_exclusion_only"] += 1
        else:
            out["still_invalid"].append({"label": r["label"], "files": outside[:5]})
    log_note("recheck", "повторная проверка записей лога по схеме исключений " + ", ".join(HASH_EXCLUSIONS), **out)
    return out
