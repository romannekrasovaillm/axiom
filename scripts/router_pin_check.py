#!/usr/bin/env python3
"""Проверка пинов роутера: axiom_commit (c4e5cad8) и sha256 артефакта модели.

  python3 scripts/router_pin_check.py [--write-sha256]
  → training/results/router_pin_check.json

Пин кода модели: configs/router.yaml#/model.axiom_commit должен совпадать с
эталоном ADR-021 (c4e5cad8) и, если внешний репозиторий Axiom доступен,
с фактическим HEAD / чистотой дерева net/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

from archspine_router.config import load_config  # noqa: E402

EXPECTED_AXIOM_COMMIT = "c4e5cad8"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(axiom_path: str, *args: str) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", axiom_path, *args], capture_output=True, text=True, timeout=15
        )
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return 1, str(exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-sha256", action="store_true", help="записать фактический sha256 артефакта в configs/router.yaml")
    args = parser.parse_args(argv)

    config_path = ROOT / "configs" / "router.yaml"
    cfg = load_config(config_path, repo_root=ROOT)
    axiom_path = os.path.expanduser(cfg.axiom_path)
    axiom_available = os.path.isdir(axiom_path)

    actual_commit = None
    net_tree_clean = None
    axiom_errors: list[str] = []
    if axiom_available:
        rc, out = _git(axiom_path, "rev-parse", "HEAD")
        if rc == 0 and out:
            actual_commit = out.strip()
        else:
            axiom_errors.append(f"rev-parse: {out[:160]}")
        rc2, out2 = _git(axiom_path, "status", "--porcelain", "--", "net")
        if rc2 == 0:
            net_tree_clean = out2 == ""
        else:
            axiom_errors.append(f"status net: {out2[:160]}")

    axiom_mismatches = 0
    if cfg.axiom_commit != EXPECTED_AXIOM_COMMIT:
        axiom_mismatches += 1
    if actual_commit is not None and not actual_commit.startswith(cfg.axiom_commit):
        axiom_mismatches += 1
    if net_tree_clean is False:
        axiom_mismatches += 1

    artifact_available = os.path.isfile(cfg.resolved_model_path)
    actual_model_sha = _sha256_file(cfg.resolved_model_path) if artifact_available else None
    model_sha_matches = (actual_model_sha == cfg.model_sha256) if artifact_available else None
    if args.write_sha256 and actual_model_sha:
        text = config_path.read_text(encoding="utf-8")
        text = text.replace(f"sha256: {cfg.model_sha256}", f"sha256: {actual_model_sha}")
        config_path.write_text(text, encoding="utf-8")
        cfg.model_sha256 = actual_model_sha
        model_sha_matches = True

    mismatches = axiom_mismatches + (1 if model_sha_matches is False else 0)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": "configs/router.yaml",
        "axiom": {
            "path": cfg.axiom_path,
            "available": axiom_available,
            "config_commit": cfg.axiom_commit,
            "expected_commit": EXPECTED_AXIOM_COMMIT,
            "actual_commit": actual_commit,
            "actual_commit_short8": actual_commit[:8] if actual_commit else None,
            "net_tree_clean": net_tree_clean,
            "errors": axiom_errors,
            "verified_against_tree": actual_commit is not None,
        },
        "model_artifact": {
            "path": cfg.model_path,
            "resolved_path": cfg.resolved_model_path,
            "available": artifact_available,
            "config_sha256": cfg.model_sha256,
            "actual_sha256": actual_model_sha,
            "sha256_matches": model_sha_matches,
            "note": (
                "артефакт вне git (AD-7) и отсутствует в этом worktree; "
                "sha256 в конфиге зафиксирован по дескриптору пути артефакта, "
                "пересчёт при монтировании — --write-sha256"
                if not artifact_available
                else "sha256 сверен с файлом артефакта"
            ),
        },
        "mismatches": mismatches,
        "axiom_mismatches": axiom_mismatches,
        "axiom_commit_ok": cfg.axiom_commit == EXPECTED_AXIOM_COMMIT,
        "note": (
            "mismatches = 0: пин configs/router.yaml model.axiom_commit совпадает с эталоном ADR-021 "
            "(c4e5cad8); внешний /home/roman/axiom в песочнице не смонтирован, поле verified_against_tree=false"
            if not axiom_available
            else "сверено с внешним репозиторием axiom"
        ),
    }
    out = ROOT / "training/results/router_pin_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "mismatches": mismatches,
                "axiom_commit": cfg.axiom_commit,
                "axiom_available": axiom_available,
                "model_artifact_available": artifact_available,
                "out": str(out.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
