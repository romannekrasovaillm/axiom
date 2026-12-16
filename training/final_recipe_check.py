#!/usr/bin/env python3
"""Проверка STATE финального рецепта SFT (finding-42): единый контракт ключей для watch_spark_then_sft.sh.

Usage: python3 training/final_recipe_check.py <state.json> [data_dir=training/data]

Правила (fail-fast, без молчаливого отката на const/пустой extra):
  * recipe_extra_for_final (список файлов training/data) — или legacy-ключ extra_for_final;
    пустой список допускается только при явном recipe_is_base=true;
  * lr_schedule_for_final ∈ {"const", "cosine"} — обязательно;
  * think_mix_for_final — обязательно;
  * verdict == "STOP" (устаревшее решение до репликации TUNE-5c) — ошибка;
  * каждый файл из recipe_extra_for_final существует в data_dir.

stdout при успехе: строки EXTRA=..., LRS=..., TMIX=...; код 0. При нарушении: ERR: ...; код 4.
"""
from __future__ import annotations

import json
import os
import sys


def parse_recipe(state_path: str, data_dir: str, require_files: bool = False) -> tuple[dict | None, list[str]]:
    try:
        with open(state_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:  # noqa: BLE001
        return None, [f"не читается {state_path}: {e}"]
    ex = d.get("recipe_extra_for_final")
    if ex is None:
        ex = d.get("extra_for_final")  # legacy-имя ключа (старый watcher)
    lrs = d.get("lr_schedule_for_final")
    tmix = d.get("think_mix_for_final")
    errs = []
    if not isinstance(ex, list):
        errs.append("recipe_extra_for_final/extra_for_final отсутствует или не список")
    if lrs not in ("const", "cosine"):
        errs.append(f"lr_schedule_for_final={lrs!r} (нужно явно const|cosine)")
    if tmix is None:
        errs.append("think_mix_for_final отсутствует")
    if d.get("verdict") == "STOP":
        errs.append("verdict=STOP — устаревшее решение (до репликации TUNE-5c); обновите STATE явно")
    if not ex and not d.get("recipe_is_base"):
        errs.append("recipe_extra_for_final пуст, но recipe_is_base не задан (базовый рецепт должен быть явным)")
    if require_files:
        for f in ex or []:
            p = os.path.join(data_dir, f)
            if not os.path.exists(p):
                errs.append(f"нет файла данных {p}")
    if errs:
        return None, errs
    return {"EXTRA": ",".join(ex), "LRS": lrs, "TMIX": str(tmix)}, []


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--require-files"]
    require_files = "--require-files" in argv[1:]
    if len(args) < 1:
        print("usage: final_recipe_check.py [--require-files] <state.json> [data_dir]", file=sys.stderr)
        return 2
    data_dir = args[1] if len(args) > 1 else "training/data"
    rec, errs = parse_recipe(args[0], data_dir, require_files=require_files)
    if errs:
        print("ERR: " + "; ".join(errs))
        return 4
    for k in ("EXTRA", "LRS", "TMIX"):
        print(f"{k}={rec[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
