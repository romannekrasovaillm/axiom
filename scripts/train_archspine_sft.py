#!/usr/bin/env python3
"""Ролевой SFT АрхСпайна по YAML-конфигу (пакет slm; AD-8, AD-17).

  python3 scripts/train_archspine_sft.py --config configs/train/archspine-role-sft.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))

from slm.config import ConfigError  # noqa: E402
from slm.sft import run_sft  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/train/archspine-role-sft.yaml")
    args = parser.parse_args(argv)
    try:
        report = run_sft(args.config)
    except ConfigError as exc:
        print(json.dumps({"status": "invalid_config", "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
