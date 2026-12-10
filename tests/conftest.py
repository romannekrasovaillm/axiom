"""Интеграционные тесты монорепозитория: пути пакетов из packages/*/src."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
