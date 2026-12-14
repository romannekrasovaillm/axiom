#!/usr/bin/env python3
"""Факты локального харнесса (задача 1, шаг «а»): версия, sha256, грамматика, детерминизм.

Только read-only: `--version`, `--help`, MCP `tools/list`, `spine lint/adr` на синтетическом
каталоге. Ничего не пишет вне каталога arтефактов и /tmp.
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "harness"
SANDBOX = Path("/tmp/archspine-sim-harness-facts")

FIXTURE_SPINE_OK = """# ARCHITECTURE-SPINE (синтетика для проверки детерминизма)

## AD-901. Пример
- Binds: CMP-A и CMP-B
- Prevents: расхождение формата
- Rule: `test -f docs/x.md`
- [ADOPTED]
"""

FIXTURE_SPINE_BAD = """# ARCHITECTURE-SPINE (синтетика, с дефектом)

## AD-902. Дубль
- Binds: CMP-A
- Prevents: что-то
- Rule: `true`
- [ADOPTED]

## AD-902. Дубль
- Binds: CMP-A
- Prevents: что-то
- Rule: `true`
- [ADOPTED]
"""

FIXTURE_ADR = """# ADR-901. Синтетическое решение

- Date: 2026-12-14
- Status: Proposed
- Связь: ADR-900

## Context
Синтетика для проверки реестра.
"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def mcp_session(cwd: Path):
    p = subprocess.Popen(
        ["spine", "mcp", "serve"], cwd=str(cwd),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )

    def send(o):
        p.stdin.write(json.dumps(o) + "\n")
        p.stdin.flush()

    def recv(t=15):
        r, _, _ = select.select([p.stdout], [], [], t)
        if not r:
            return None
        line = p.stdout.readline()
        try:
            return json.loads(line)
        except Exception:
            return {"_raw": line[:200]}

    send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "sim-recon", "version": "0"}}})
    init = recv()
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return p, send, recv, init


def close(p):
    try:
        p.stdin.close()
        p.wait(3)
    except Exception:
        p.kill()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    binpath = Path(shutil.which("spine") or "spine").resolve()
    facts: dict = {"collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # 1. Версия и хэш бинаря
    ver = subprocess.run(["spine", "--version"], capture_output=True, text=True, timeout=30)
    facts["spine_version"] = (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else None
    facts["spine_path"] = str(binpath)
    facts["spine_sha256"] = sha256_file(binpath)
    facts["spine_mtime"] = datetime.fromtimestamp(binpath.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")

    # 2. CLI: список подкоманд (факт из --help)
    hlp = subprocess.run(["spine", "--help"], capture_output=True, text=True, timeout=30)
    (OUT / "cli-help.txt").write_text(hlp.stdout + hlp.stderr)
    subs = []
    for line in (hlp.stdout + hlp.stderr).splitlines():
        s = line.strip()
        if s and not s.startswith("-") and not s.startswith("<") and not line.startswith(" " * 4):
            parts = s.split()
            if len(parts) >= 2 and parts[0].islower() and parts[0].replace("-", "").isalnum() and parts[1] not in ("",):
                subs.append(parts[0])
    facts["cli_subcommands_count"] = len(subs)
    (OUT / "cli-subcommands.json").write_text(canonical(subs))

    # 3. MCP tools/list — два раза, детерминизм
    SANDBOX.mkdir(parents=True, exist_ok=True)
    (SANDBOX / "ARCHITECTURE-SPINE.md").write_text(FIXTURE_SPINE_OK, encoding="utf-8")
    (SANDBOX / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (SANDBOX / "docs" / "adr" / "ADR-901-sintetika.md").write_text(FIXTURE_ADR, encoding="utf-8")

    p, send, recv, init = mcp_session(SANDBOX)
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tl1 = recv(20)
    send({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
    tl2 = recv(20)
    tools1 = (tl1 or {}).get("result", {}).get("tools", [])
    tools2 = (tl2 or {}).get("result", {}).get("tools", [])
    facts["mcp_initialize_meta"] = ((init or {}).get("result") or {}).get("_meta")
    facts["mcp_tools_count"] = len(tools1)
    facts["mcp_tools_list_deterministic"] = canonical(tools1) == canonical(tools2)
    facts["mcp_tools_sha256"] = hashlib.sha256(canonical(tools1).encode()).hexdigest()

    # 4. Детерминизм read-only вызовов (два прогона каждого)
    calls = [
        {"name": "spine_lint", "arguments": {"path": "ARCHITECTURE-SPINE.md"}},
        {"name": "adr_registry", "arguments": {"path": "."}},
        {"name": "read_file", "arguments": {"path": "ARCHITECTURE-SPINE.md", "limit": 3}},
    ]
    det = []
    for c in calls:
        outs = []
        codes = []
        for _ in range(2):
            t0 = time.perf_counter()
            send({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": c})
            r = recv(60) or {}
            dt = time.perf_counter() - t0
            res = r.get("result") or {}
            txt = canonical(res.get("content"))
            outs.append(txt)
            codes.append({"isError": bool(res.get("isError")), "ms": round(dt * 1000)})
        det.append({"tool": c["name"], "deterministic": outs[0] == outs[1],
                    "sha256": hashlib.sha256(outs[0].encode()).hexdigest()[:16],
                    "len": len(outs[0]), "runs": codes,
                    "head": outs[0][:140]})
    facts["mcp_calls_determinism"] = det
    close(p)

    # 5. CLI детерминизм: lint на дефектном файле, adr registry (код возврата + вывод)
    (SANDBOX / "SPINE-BAD.md").write_text(FIXTURE_SPINE_BAD, encoding="utf-8")
    cli_det = []
    for cmd in (["spine", "lint", "SPINE-BAD.md"], ["spine", "adr", "--path", "."]):
        outs, codes = [], []
        for _ in range(2):
            r = subprocess.run(cmd, cwd=str(SANDBOX), capture_output=True, text=True, timeout=60)
            outs.append(r.stdout + "\n" + r.stderr)
            codes.append(r.returncode)
        cli_det.append({"cmd": " ".join(cmd[1:]), "returncodes": codes, "deterministic": outs[0] == outs[1],
                        "sha256": hashlib.sha256(outs[0].encode()).hexdigest()[:16],
                        "head": outs[0][:160].replace("\n", " | ")})
    facts["cli_determinism"] = cli_det

    (OUT / "harness-facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1))
    (OUT / "grammar-mcp-0.8.31.json").write_text(json.dumps({
        "spine_version": facts["spine_version"], "spine_sha256": facts["spine_sha256"],
        "collected_at": facts["collected_at"], "tools": tools1}, ensure_ascii=False, indent=1))
    print(json.dumps({k: facts[k] for k in ("spine_version", "spine_sha256", "mcp_tools_count",
                                               "mcp_tools_list_deterministic", "cli_subcommands_count")},
                     ensure_ascii=False, indent=1))
    print(json.dumps(facts["mcp_calls_determinism"], ensure_ascii=False, indent=1)[:1500])
    print(json.dumps(facts["cli_determinism"], ensure_ascii=False, indent=1)[:900])
    return 0


if __name__ == "__main__":
    sys.exit(main())
