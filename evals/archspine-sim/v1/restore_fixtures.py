#!/usr/bin/env python3
"""Восстановление fixtures симулятора в /tmp без MCP-вызовов и без касания замороженного снапшота.

Зачем: fixtures волатильны (/tmp очищается при перезагрузке), а sim.verify_r4 проверяет цитаты
по содержимому файлов fixture-репозитория. Без fixtures КАЖДАЯ находка r4 получает quotes=False,
включая эталонный ответ: eval молча занижает acc (наблюдено 2026-12-18: r4 0/16 у руки A при
эталоне, который тоже не проходил). Скрипт:

  1. детерминированно пересоздаёт fixtures той же gen_fixture, что и build_sim (seed split:idx),
     НЕ перегенерируя tasks/*.jsonl (снапшот заморожен на spine 0.8.31);
  2. пишет sha256 дерева fixtures в fixtures.sha256 (первый запуск) и сверяет с ним (далее);
  3. делает gold-check: верификатор должен принимать эталонный ответ каждого r4-задания
     (train/dev/test), иначе код 3 — стенд сломан, eval запускать нельзя.

  python3 evals/archspine-sim/v1/restore_fixtures.py            # восстановить + проверить
  python3 evals/archspine-sim/v1/restore_fixtures.py --check    # только проверить (без записи)
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sim as B  # noqa: E402
import sim as S  # noqa: E402

SHA_FILE = HERE / "fixtures.sha256"


def tree_sha(root: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            n += 1
            h.update(str(p.relative_to(root)).encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest(), n


def restore() -> tuple[str, int]:
    if B.SANDBOX.exists():
        shutil.rmtree(B.SANDBOX)
    B.SANDBOX.mkdir(parents=True, exist_ok=True)
    for split, n in B.FIX_PER_SPLIT.items():
        for idx in range(n):
            B.gen_fixture(B.SANDBOX, split, idx)
    return tree_sha(B.SANDBOX)


def gold_check() -> list[str]:
    """Эталон каждого r4-задания должен проходить verify_r4 (цитаты есть в fixture)."""
    grammar = {t["name"]: t for t in __import__("json").load(open(HERE / "harness/grammar-mcp-0.8.31.json"))["tools"]}
    bad = []
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "dev_contract12.jsonl"):
        p = HERE / "tasks" / name
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            t = __import__("json").loads(line)
            if t["role"] != "r4_findings":
                continue
            pred = [{"finding_id": "F-0123456789ab", "file": e["file"], "line": e["line"],
                     "quote": e["quote"], "ru_comment": "x", "severity": e["severity"]}
                    for e in t["expect"]]
            v = S.verify(t, __import__("json").dumps(pred, ensure_ascii=False), grammar, None)
            if not v["ok"]:
                bad.append(f"{name}:{t['id']} checks={v.get('checks')}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description="Восстановить fixtures симулятора (/tmp) и проверить")
    ap.add_argument("--check", action="store_true", help="только сверить sha и gold-check, не пересоздавать")
    a = ap.parse_args()
    if a.check:
        if not B.SANDBOX.is_dir():
            print(f"FAIL: {B.SANDBOX} отсутствует — запусти без --check", file=sys.stderr)
            return 2
        sha, n = tree_sha(B.SANDBOX)
    else:
        sha, n = restore()
        print(f"fixtures восстановлены: {n} файлов в {B.SANDBOX}, sha256={sha[:16]}…")
    if SHA_FILE.exists():
        rec = SHA_FILE.read_text(encoding="utf-8").split()[0]
        if rec != sha:
            print(f"FAIL: sha дерева fixtures {sha[:16]}… расходится с записанным {rec[:16]}… "
                  f"(gen_fixture/build_sim изменились?)", file=sys.stderr)
            return 2
        print(f"sha совпал с {SHA_FILE.name}")
    elif not a.check:
        SHA_FILE.write_text(f"{sha}  files={n}  gen_fixture@build_sim.py sha256="
                            f"{hashlib.sha256((HERE / 'build_sim.py').read_bytes()).hexdigest()[:16]}\n",
                            encoding="utf-8")
        print(f"sha записан в {SHA_FILE.name} (первая фиксация)")
    bad = gold_check()
    if bad:
        print(f"FAIL gold-check: эталон не проходит verify_r4 у {len(bad)} r4-заданий (стенд сломан):",
              file=sys.stderr)
        for b in bad[:10]:
            print("  ", b, file=sys.stderr)
        return 3
    print("gold-check OK: эталоны r4 проходят verify_r4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
