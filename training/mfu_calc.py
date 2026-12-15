#!/usr/bin/env python3
"""Расчёт пропускной способности и MFU претрейна 199m-48k (j2) на GB10.

Чистый stdlib, без чтения сети/GPU. Формулы — прозрачная реконструкция по
числам ADR-019 (код axiom-r4 `net/train_loop.py`/`tools/pretrain_run.py` в
песочнице jev-slm отсутствует):

  tflops_achieved  ≈ tokens_per_sec × flops_per_token / 1e12
  flops_per_token  ≈ 6 × active_params  (6N-оценка)
  MFU              = tflops_achieved / 98.2 TFLOPS (bf16-пик cuBLAS, ADR-050)

Опорное наблюдение: при 588 ток/с залогировано tflops_achieved 0.146 →
0.2483 GFLOP/токен (≈ 6N на 41.4M активных параметров), что на 3.3% ниже
6N(42.8M)=0.2568 GFLOP/токен из ADR-019:256. См. отчёт
training/results/mfu_hunt.md §3.

Примеры:
  python3 training/mfu_calc.py --tok-s 588
  python3 training/mfu_calc.py --step-seconds 446
  python3 training/mfu_calc.py --table
"""
from __future__ import annotations

import argparse
import json

PEAK_BF16_TFLOPS = 98.2          # bf16-пик cuBLAS GB10, ADR-050 (цит. по ADR-019:256)
TOKENS_PER_STEP = 262_144        # 32 × 8192, PLAN-INTELLIGENCE:31
ACTIVE_PARAMS_42_8 = 42.8e6      # ADR-019:256
ACTIVE_PARAMS_43_39 = 43.39e6    # PLAN-INTELLIGENCE:38 (расчёт по метаданным ckpt)
LOGGED_REF_TFLOPS = 0.146        # замер до переключения (постановка)
LOGGED_REF_TOK_S = 588.0         # замер до переключения (постановка)


def flops_per_token(active_params: float = ACTIVE_PARAMS_42_8, mult: int = 6) -> float:
    """6N-оценка FLOPs на токен (forward+backward)."""
    return mult * active_params


def calibrated_flops_per_token() -> float:
    """Эмпирическая калибровка по паре (588 ток/с, 0.146 TFLOPS)."""
    return LOGGED_REF_TFLOPS * 1e12 / LOGGED_REF_TOK_S


def tok_s_from_step_seconds(step_seconds: float) -> float:
    return TOKENS_PER_STEP / step_seconds


def step_seconds_from_tok_s(tok_s: float) -> float:
    return TOKENS_PER_STEP / tok_s


def tflops_from_tok_s(tok_s: float, fpt: float) -> float:
    return tok_s * fpt / 1e12


def mfu_percent(tflops: float, peak: float = PEAK_BF16_TFLOPS) -> float:
    return tflops / peak * 100.0


def tok_s_at_peak(fpt: float, peak: float = PEAK_BF16_TFLOPS) -> float:
    return peak * 1e12 / fpt


def report(tok_s: float) -> dict:
    """Свод по одному замеру tok/s: три варианта FLOPs/токен."""
    out = {"tok_s": tok_s, "step_seconds": step_seconds_from_tok_s(tok_s)}
    for name, fpt in (
        ("6N_42.8M", flops_per_token(ACTIVE_PARAMS_42_8)),
        ("6N_43.39M", flops_per_token(ACTIVE_PARAMS_43_39)),
        ("logged_cal", calibrated_flops_per_token()),
    ):
        tf = tflops_from_tok_s(tok_s, fpt)
        out[name] = {
            "flops_per_token_gflop": fpt / 1e9,
            "tflops": tf,
            "mfu_percent": mfu_percent(tf),
        }
    return out


def table(rows: list[float]) -> list[dict]:
    res = []
    for sec in rows:
        r = report(tok_s_from_step_seconds(sec))
        r["step_seconds"] = sec
        res.append(r)
    return res


DEFAULT_STEP_SECONDS = [462, 446, 432, 400, 350, 300, 268.4, 250, 230, 212, 200, 160, 158.9, 120, 100]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tok-s", type=float, help="замер tokens_per_sec")
    ap.add_argument("--step-seconds", type=float, help="замер step_seconds")
    ap.add_argument("--table", action="store_true", help="таблица step_seconds → tok/s → MFU")
    ap.add_argument("--json", action="store_true", help="вывод в JSON")
    args = ap.parse_args()

    if args.tok_s is not None:
        res = report(args.tok_s)
    elif args.step_seconds is not None:
        res = report(tok_s_from_step_seconds(args.step_seconds))
    elif args.table:
        res = table(DEFAULT_STEP_SECONDS)
    else:
        ap.error("укажите --tok-s, --step-seconds или --table")

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    if isinstance(res, list):
        print("step_s | tok/s   | TFLOPS(6N 42.8M) | MFU%   | TFLOPS(log-cal) | MFU% log")
        for r in res:
            print(
                f"{r['step_seconds']:7.1f} | {r['tok_s']:7.1f} | "
                f"{r['6N_42.8M']['tflops']:16.4f} | {r['6N_42.8M']['mfu_percent']:6.3f} | "
                f"{r['logged_cal']['tflops']:15.4f} | {r['logged_cal']['mfu_percent']:7.3f}"
            )
        return

    print(f"tokens_per_sec = {res['tok_s']:.1f}, step_seconds = {res['step_seconds']:.1f}")
    for key in ("6N_42.8M", "6N_43.39M", "logged_cal"):
        v = res[key]
        print(
            f"  {key:10s}: {v['flops_per_token_gflop']:.4f} GFLOP/токен → "
            f"{v['tflops']:.4f} TFLOPS → MFU {v['mfu_percent']:.3f}%"
        )
    print(f"  потолок 98.2 TFLOPS достигается при {tok_s_at_peak(flops_per_token()):.0f} ток/с (6N 42.8M)")


if __name__ == "__main__":
    main()
