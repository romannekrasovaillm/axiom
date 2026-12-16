#!/usr/bin/env bash
# Тест-гард контракта финального SFT-рецепта (finding-42): без GPU и без сети.
# Запуск: scripts/run_recipe_guard_tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if python3 -c "import pytest" >/dev/null 2>&1; then
  python3 -m pytest tests/test_final_recipe_contract.py -q
else
  # В песочнице без pytest — прямой прогон test_*-функций.
  python3 tests/test_final_recipe_contract.py
fi
