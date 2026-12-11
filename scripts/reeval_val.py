#!/usr/bin/env python3
"""Переоценка чекпоинтов E1 на всём val-срезе вместо 4 последовательностей.

Зачем: `slm.train` считает val_loss один раз в конце и только на
`val_ids[:4]` — это 2 048 токенов. Разница между точками сетки измеряется в
десятых долях процента, а такой замер не в состоянии её разрешить. Здесь те же
веса прогоняются по всему val-срезу (2 % корпуса), срез делится на сегменты и
считается парная разница «точка − baseline» по сегментам: видно и величину, и
её разброс.

Что НЕ делает: не переписывает вердикт сетки. Отчёт сетки остаётся как есть
(`evals/ablation-e1-v1.json`), а это отдельное свидетельство о разрешающей
способности метрики.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))

from slm.config import load_model_config, load_train_config  # noqa: E402
from slm.model import build_model  # noqa: E402
from slm.train import prepare_data  # noqa: E402


def split_bounds(n_items: int, segments: int) -> list[tuple[int, int]]:
    """Границы сегментов val-среза: contiguous, последний добирает остаток."""
    if segments <= 0 or n_items <= 0:
        return []
    step = max(1, n_items // segments)
    bounds = [(start, min(start + step, n_items)) for start in range(0, n_items, step)]
    return [b for b in bounds if b[1] > b[0]]


def reduce_segments(
    batches: list[tuple[int, int, float, int]], bounds: list[tuple[int, int]]
) -> list[float | None]:
    """Свести (start, end, сумма_loss, токены) батчей к среднему loss по сегментам."""
    totals = [[0.0, 0] for _ in bounds]
    for start, end, loss_sum, count in batches:
        for index, (low, high) in enumerate(bounds):
            overlap = min(end, high) - max(start, low)
            if overlap <= 0:
                continue
            totals[index][0] += loss_sum * overlap / max(1, end - start)
            totals[index][1] += overlap
    return [
        (round(total / count, 6) if count else None) for total, count in totals
    ]


def compare(segment_losses: list[float | None], base_losses: list[float | None]) -> dict:
    """Парная разница по сегментам: та же выборка, две модели."""
    pairs = [(s, b) for s, b in zip(segment_losses, base_losses) if s is not None and b is not None]
    if not pairs:
        return {"segments": 0}
    diffs = [s - b for s, b in pairs]
    n = len(diffs)
    mean = sum(diffs) / n
    std = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5 if n > 1 else 0.0
    se = std / (n ** 0.5) if n > 1 else 0.0
    base_mean = sum(b for _, b in pairs) / n
    return {
        "segments": n,
        "delta_loss": round(mean, 6),
        "delta_pct": round(100.0 * mean / base_mean, 3) if base_mean else None,
        "std_err_pct": round(100.0 * se / base_mean, 3) if base_mean else None,
        # при нулевом разбросе по сегментам (все сегменты сдвинулись одинаково)
        # значимость решает сам знак разницы: это не «нет данных», а полная согласованность
        "significant_2sigma": bool(abs(mean) >= 2 * se) if se > 0 else bool(mean != 0),
        "segments_better": sum(1 for d in diffs if d < 0),
    }


@torch.no_grad()
def eval_checkpoint(ckpt_dir: Path, val_ids: torch.Tensor, batch: int, device: str) -> dict:
    manifest = json.loads((ckpt_dir.parent / "manifest.json").read_text(encoding="utf-8"))
    spec = load_model_config(ckpt_dir / "config.yaml")
    model = build_model(spec)
    state = torch.load(ckpt_dir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    rows: list[tuple[int, int, float, int]] = []
    total_sum, total_count = 0.0, 0
    for start in range(0, val_ids.shape[0], batch):
        chunk = val_ids[start : start + batch].to(device)
        logits = model(chunk)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            chunk[:, 1:].reshape(-1),
            reduction="sum",
        )
        count = int(chunk[:, 1:].numel())
        rows.append((start, min(start + batch, val_ids.shape[0]), float(loss), count))
        total_sum += float(loss)
        total_count += count
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "checkpoint": str(ckpt_dir.relative_to(ROOT)),
        "weights_sha256": manifest.get("weights_sha256"),
        "tokens": total_count,
        "val_loss_full": round(total_sum / total_count, 6) if total_count else None,
        "_rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid-report", default="evals/ablation-e1-v1.json")
    parser.add_argument("--config", default="configs/ablations/e1/cosine-adamw-lr6e-4.yaml")
    parser.add_argument("--baseline", default="cosine-adamw-lr6e-4")
    parser.add_argument("--out", default="evals/e1-val-reeval.json")
    parser.add_argument("--segments", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    report_path = ROOT / args.grid_report
    grid = json.loads(report_path.read_text(encoding="utf-8"))
    train_cfg = load_train_config(ROOT / args.config)
    model_spec = load_model_config(ROOT / train_cfg.model_config_path)
    data = prepare_data(train_cfg, model_spec)
    val_ids = data.val_ids
    bounds = split_bounds(val_ids.shape[0], args.segments)
    print(
        f"val-срез: {val_ids.shape[0]} последовательностей × {val_ids.shape[1]} = "
        f"{val_ids.numel()} токенов, сегментов {len(bounds)}",
        flush=True,
    )

    points: dict[str, dict] = {}
    for row in grid.get("results", []):
        if row.get("status") != "ok":
            continue
        ckpt = ROOT / "artifacts" / "e1" / row["point"] / f"checkpoint-{int(row['steps']):06d}"
        if not ckpt.is_dir():
            print(f"  {row['point']}: нет {ckpt}, пропуск", flush=True)
            continue
        print(f"  {row['point']}: {ckpt.name}", flush=True)
        result = eval_checkpoint(ckpt, val_ids, args.batch, args.device)
        segments = reduce_segments(result.pop("_rows"), bounds)
        result["val_loss_train_report"] = row.get("val_loss")
        result["segment_losses"] = segments
        points[row["point"]] = result

    base = points.get(args.baseline)
    comparisons = {}
    if base:
        for name, point in points.items():
            if name == args.baseline:
                continue
            comparisons[name] = compare(point["segment_losses"], base["segment_losses"])

    out = {
        "report_id": Path(args.out).stem,
        "purpose": "разрешающая способность val_loss: весь val-срез вместо val_ids[:4]",
        "grid_report": args.grid_report,
        "grid_report_sha256": __import__("hashlib").sha256(report_path.read_bytes()).hexdigest(),
        "data_manifest": data.data_manifest_path,
        "corpus_tokens": data.corpus_tokens,
        "val_sequences": int(val_ids.shape[0]),
        "val_tokens_full": int(val_ids.numel()),
        "val_tokens_train_report": 4 * int(val_ids.shape[1]),
        "segments": len(bounds),
        "baseline": args.baseline,
        "points": points,
        "comparisons": comparisons,
        "caveats": [
            "val-срез — хвост того же синтетического корпуса (2 %), распределение то же, что у train",
            "парная разница по сегментам снимает общий сдвиг сложности сегментов, но не разброс между запусками (сидами)",
            "отчёт сетки не переписывается: это отдельное свидетельство о метрике",
        ],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    print("\nточка | val_loss на всём срезе | в train_report | Δ к baseline (2σ)")
    for name, point in points.items():
        comp = comparisons.get(name, {})
        delta = comp.get("delta_pct")
        se = comp.get("std_err_pct")
        mark = ""
        if delta is not None:
            mark = "значимо" if comp.get("significant_2sigma") else "в пределах шума"
            print(
                f"{name}: {point['val_loss_full']} | {point['val_loss_train_report']} | "
                f"{delta}% ± {round(2 * se, 3)}% — {mark}"
            )
        else:
            print(f"{name}: {point['val_loss_full']} | {point['val_loss_train_report']} | baseline")
    print(f"отчёт: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
