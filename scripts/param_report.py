#!/usr/bin/env python3
"""AD-1: фактический бюджет параметров против expected_params (±2 %) для всех конфигов.

Сборка идёт на meta-device: считаются параметры модуля, память не тратится.
Выход: JSON в stdout и, если задан --out, файл отчёта.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from slm.config import estimate_params, load_model_config
from slm.model import build_model, model_param_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default="configs/model/*.yaml", help="glob конфигов модели")
    parser.add_argument("--out", default="evals/param-budget-report.json")
    args = parser.parse_args(argv)

    paths = sorted(Path().glob(args.configs))
    if not paths:
        print(f"не найдено конфигов по шаблону {args.configs}", file=sys.stderr)
        return 2

    rows = []
    failed = False
    for path in paths:
        spec = load_model_config(path)
        with torch.device("meta"):
            model = build_model(spec)
        stats = model_param_stats(spec, model)
        in_band = None
        if spec.model_class == "family":
            in_band = 200_000_000 <= stats.total <= 500_000_000
        ok = stats.delta_pct <= spec.tolerance_pct and in_band is not False
        failed |= not ok
        rows.append(
            {
                "model_id": spec.model_id,
                "class": spec.model_class,
                "expected_params": spec.expected_params,
                "formula_params": stats.formula,
                "actual_params": stats.total,
                "delta_pct": round(stats.delta_pct, 6),
                "tolerance_pct": spec.tolerance_pct,
                "family_band_ok": in_band,
                "status": "ok" if ok else "invalid",
            }
        )

    report = {
        "report": "param-budget",
        "constraint": "AD-1",
        "configs": [str(p) for p in paths],
        "models": rows,
        "status": "ok" if not failed else "invalid",
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
