#!/usr/bin/env python3
"""Калибровка readout/порогов роутера на отдельном calib-срезе (AD-5, ADR-008, ADR-021 D5).

Читает JSONL-срез (`prompt`, `role`, `expect`, …), гоняет реальную модель через
настроенный транспорт (по умолчанию HTTP-сервис модели из configs/router.yaml),
считает:
  * ECE/Brier/reliability для `noul_probability` (цель — ожидаемый отказ) и
    `confidence` (цель — корректность решения по верификатору);
  * сетку порогов θ (confidence) и θ_noul (noul) с выбором по F1;
  * точность/abstain precision/recall, латентность.
Выход: JSON-артефакт калибровки + markdown-отчёт (без текста запросов).

  python3 scripts/router_calibrate.py --data training/data/router_calib_v11dev.jsonl \
      --out training/results/router_calibration.json --report training/results/router_calibration.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import RouterConfig, load_config  # noqa: E402
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.model import make_model  # noqa: E402
from archspine_router.policy import RouterPolicy  # noqa: E402
from archspine_router.rules import classify_prompt  # noqa: E402


def ece_reliability(probs: list[float], labels: list[int], n_bins: int = 10) -> tuple[float, float, list[dict]]:
    if not probs:
        return 0.0, 0.0, []
    bins = []
    ece = 0.0
    brier = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            bins.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": 0, "mean_p": None, "mean_y": None, "gap": None})
            continue
        mean_p = sum(probs[i] for i in idx) / len(idx)
        mean_y = sum(labels[i] for i in idx) / len(idx)
        gap = abs(mean_p - mean_y)
        ece += len(idx) / n * gap
        bins.append({
            "lo": round(lo, 2), "hi": round(hi, 2), "n": len(idx),
            "mean_p": round(mean_p, 4), "mean_y": round(mean_y, 4), "gap": round(gap, 4),
        })
    for p, y in zip(probs, labels):
        brier += (p - y) ** 2
    return round(ece, 4), round(brier / n, 4), bins


def sweep_threshold(probs: list[float], labels: list[int], *, positive_is_high: bool) -> dict:
    """Выбирает порог по F1; tie-break — ближе к 0.5, затем меньший порог."""
    best = None
    table = []
    for i in range(5, 100, 5):
        t = i / 100.0
        if positive_is_high:
            pred = [1 if p >= t else 0 for p in probs]
        else:
            pred = [1 if p < t else 0 for p in probs]
        tp = sum(1 for a, y in zip(pred, labels) if a == 1 and y == 1)
        fp = sum(1 for a, y in zip(pred, labels) if a == 1 and y == 0)
        fn = sum(1 for a, y in zip(pred, labels) if a == 0 and y == 1)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        row = {"threshold": t, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
               "tp": tp, "fp": fp, "fn": fn}
        table.append(row)
        key = (round(f1, 6), -abs(t - 0.5), -t)
        if best is None or key > best[0]:
            best = (key, row)
    return {"best": best[1] if best else None, "table": table}


def _label_token(marker: str) -> dict:
    return {"marker": marker}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="training/data/router_calib_v11dev.jsonl")
    ap.add_argument("--config", default="configs/router.yaml")
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--out", default="training/results/router_calibration.json")
    ap.add_argument("--report", default="training/results/router_calibration.md")
    ap.add_argument("--endpoint", default=None, help="переопределить model.endpoint (HTTP-сервис)")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args(argv)

    root = Path(a.repo_root).resolve() if a.repo_root else ROOT
    cfg = load_config(a.config, repo_root=root)
    if a.endpoint:
        cfg.endpoint = a.endpoint
    model_cfg = cfg.model_section()
    model = make_model(model_cfg, repo_root=root)
    catalog = load_catalog(repo_root=root)
    policy = RouterPolicy(cfg, catalog=catalog, logger=RouteLogger(None), repo_root=root)

    data_path = Path(a.data) if Path(a.data).is_absolute() else root / a.data
    rows_in = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.max_rows:
        rows_in = rows_in[: a.max_rows]
    grammar = {
        t["name"]: t
        for t in json.loads(
            (root / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text(encoding="utf-8")
        )["tools"]
    }
    sim_dir = str(root / "evals/archspine-sim/v1")
    if sim_dir not in sys.path:
        sys.path.insert(0, sim_dir)
    import sim as S  # noqa: WPS433

    def strip_think(raw: str) -> str:
        text = raw or ""
        if "</think>" in text:
            text = text.split("</think>")[-1].lstrip()
        return text

    out_rows = []
    latencies = []
    for row in rows_in:
        expect = row.get("expect") or (row.get("task") or {}).get("expect") or {}
        expected_abstain = expect.get("name") is None
        task = {
            "role": row.get("role", "r2_call"),
            "expect": expect,
            "fixture": row.get("fixture"),
            "exec": row.get("exec"),
        }
        decision = classify_prompt("r2_call", row["prompt"], catalog=catalog)
        candidates = []
        if isinstance(decision.tool, dict) and decision.tool.get("name"):
            candidates.append(str(decision.tool["name"]))
        candidates.append("null")
        started = time.perf_counter()
        try:
            result = model.generate(
                row["prompt"], candidates=candidates,
                max_new_tokens=cfg.max_new_tokens, timeout_ms=cfg.timeout_ms,
            )
        except Exception as exc:  # noqa: BLE001
            out_rows.append({
                "id": row.get("id"), "subtype": row.get("subtype"), "error": f"{type(exc).__name__}: {exc}"[:200],
            })
            continue
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(latency_ms)
        cleaned = strip_think(result.text)
        verdict = S.verify(task, cleaned, grammar, None)
        error_reason, model_tool, _detail = policy._parse_model_text(result.text)
        abstain_pred = error_reason in ("model_abstain", "empty_output")
        out_rows.append({
            "id": row.get("id"),
            "subtype": row.get("subtype"),
            "expected_abstain": bool(expected_abstain),
            "expected_tool": expect.get("name"),
            "ok": bool(verdict.get("ok")),
            "parse_error": error_reason,
            "abstain_pred": bool(abstain_pred),
            "tool_name": (model_tool or {}).get("name") if model_tool else None,
            "noul_probability": round(float(result.noul_probability), 6),
            "confidence": round(float(result.confidence), 6),
            "margin": round(float(result.margin), 6),
            "probabilities": {k: round(float(v), 6) for k, v in (result.probabilities or {}).items()},
            "logits_source": result.logits_source,
            "latency_ms": round(latency_ms, 3),
            "raw_sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
        })

    ok_rows = [r for r in out_rows if "error" not in r]
    n = len(ok_rows)
    labels_abs = [1 if r["expected_abstain"] else 0 for r in ok_rows]
    labels_ok = [1 if r["ok"] else 0 for r in ok_rows]
    noul = [float(r["noul_probability"]) for r in ok_rows]
    conf = [float(r["confidence"]) for r in ok_rows]
    noul_ece, noul_brier, noul_rel = ece_reliability(noul, labels_abs)
    conf_ece, conf_brier, conf_rel = ece_reliability(conf, labels_ok)
    abst_pred = [1 if r["abstain_pred"] else 0 for r in ok_rows]
    tp = sum(1 for a, y in zip(abst_pred, labels_abs) if a and y)
    fp = sum(1 for a, y in zip(abst_pred, labels_abs) if a and not y)
    fn = sum(1 for a, y in zip(abst_pred, labels_abs) if not a and y)
    abst_precision = tp / (tp + fp) if tp + fp else 0.0
    abst_recall = tp / (tp + fn) if tp + fn else 0.0
    noul_sweep = sweep_threshold(noul, labels_abs, positive_is_high=True)
    conf_sweep = sweep_threshold(conf, labels_ok, positive_is_high=False)
    # noul: высокий noul => отказ; порог выбираем по F1 против expected_abstain
    # confidence: низкая confidence => эскалация; положительный класс — НЕ ok
    esc_labels = [1 - y for y in labels_ok]
    conf_esc_sweep = sweep_threshold(conf, esc_labels, positive_is_high=False)
    lat_sorted = sorted(latencies)
    lat_stats = {
        "n": len(lat_sorted),
        "p50_ms": round(lat_sorted[int(0.5 * (len(lat_sorted) - 1))], 1) if lat_sorted else 0.0,
        "p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 1) if lat_sorted else 0.0,
        "max_ms": round(lat_sorted[-1], 1) if lat_sorted else 0.0,
    }
    model_id = os.path.splitext(os.path.basename(cfg.model_path))[0] or "router-model"
    calibration_id = f"{model_id}-calib-v1-{cfg.model_sha256[:8]}"
    best_noul = noul_sweep["best"] or {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    best_conf = conf_esc_sweep["best"] or {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    artifact = {
        "schema": "router-calibration/v1",
        "calibration_id": calibration_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "loadavg": list(os.getloadavg()),
        "config": str(Path(a.config).resolve()),
        "command": " ".join(sys.argv),
        "data": {
            "path": str(data_path.relative_to(root)) if data_path.is_relative_to(root) else str(data_path),
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "n": n,
            "labels": {"abstain": sum(labels_abs), "call": n - sum(labels_abs)},
        },
        "model": {
            "path": cfg.model_path,
            "sha256": cfg.model_sha256,
            "axiom_commit": cfg.axiom_commit,
            "transport": cfg.transport,
            "endpoint": cfg.endpoint,
            "max_new_tokens": cfg.max_new_tokens,
        },
        "metrics": {
            "accuracy": round(sum(labels_ok) / n, 4) if n else 0.0,
            "abstain_precision": round(abst_precision, 4),
            "abstain_recall": round(abst_recall, 4),
            "noul_ece": noul_ece,
            "noul_brier": noul_brier,
            "confidence_ece": conf_ece,
            "confidence_brier": conf_brier,
            "noul_reliability": noul_rel,
            "confidence_reliability": conf_rel,
            "latency": lat_stats,
        },
        "thresholds": {
            "theta": best_conf["threshold"],
            "theta_noul": best_noul["threshold"],
            "source": "calibrated",
            "selection": {
                "theta": "confidence < theta → эскалация; максимум F1 против (not ok), сетка 0.05..0.95",
                "theta_noul": "noul >= theta_noul → отказ; максимум F1 против expected_abstain, сетка 0.05..0.95",
                "theta_best": best_conf,
                "theta_noul_best": best_noul,
                "theta_sweep": conf_esc_sweep["table"],
                "theta_noul_sweep": noul_sweep["table"],
            },
        },
        "rows": out_rows,
        "notes": [
            "Срез калибровки отдельный: dev-сплит archspine-sim v1/v1.1 после исключения train/carve-out/abstain_ext.",
            "ECE ≤ 0.05 — цель NFR-Q2; фактические значения зафиксированы выше без подгонки.",
        ],
    }
    out_path = Path(a.out) if Path(a.out).is_absolute() else root / a.out
    report_path = Path(a.report) if Path(a.report).is_absolute() else root / a.report
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    rel_lines = [
        "| bin | n | mean_p | mean_y | gap |",
        "|---|---|---|---|---|",
    ]
    for b in noul_rel:
        rel_lines.append(f"| {b['lo']:.1f}–{b['hi']:.1f} | {b['n']} | {b['mean_p']} | {b['mean_y']} | {b['gap']} |")
    conf_rel_lines = ["| bin | n | mean_p | mean_y | gap |", "|---|---|---|---|---|"]
    for b in conf_rel:
        conf_rel_lines.append(f"| {b['lo']:.1f}–{b['hi']:.1f} | {b['n']} | {b['mean_p']} | {b['mean_y']} | {b['gap']} |")
    report = "\n".join([
        "# Калибровка readout/порогов роутера",
        "",
        f"Обновлено: {artifact['generated_at']}",
        f"calibration_id: `{calibration_id}`",
        "",
        f"- Срез: `{artifact['data']['path']}` (n={n}, sha256 `{artifact['data']['sha256'][:16]}…`); метки: {artifact['data']['labels']}.",
        f"- Хост замера: `{artifact['host']}` ({artifact['platform']}, cpu={artifact['cpu_count']}, loadavg={artifact['loadavg']}).",
        f"- Модель: `{cfg.model_path}` sha256 `{cfg.model_sha256[:16]}…`, axiom `{cfg.axiom_commit}`, транспорт `{cfg.transport}` → `{cfg.endpoint}`.",
        f"- Точность модели на срезе: {artifact['metrics']['accuracy']}; abstain precision {abst_precision:.3f}, recall {abst_recall:.3f}.",
        f"- `noul_probability`: ECE **{noul_ece}**, Brier {noul_brier}; `confidence`: ECE **{conf_ece}**, Brier {conf_brier}.",
        f"- Латентность на срезе: p50 {lat_stats['p50_ms']} мс, p95 {lat_stats['p95_ms']} мс, max {lat_stats['max_ms']} мс (n={lat_stats['n']}).",
        "",
        "## Выбранные пороги",
        "",
        f"- θ (confidence): **{best_conf['threshold']}** — F1 {best_conf['f1']}, precision {best_conf['precision']}, recall {best_conf['recall']} (эскалация при confidence < θ).",
        f"- θ_noul: **{best_noul['threshold']}** — F1 {best_noul['f1']}, precision {best_noul['precision']}, recall {best_noul['recall']} (отказ при noul ≥ θ_noul).",
        "",
        "## Reliability `noul_probability` (цель — ожидаемый отказ)",
        "",
        *rel_lines,
        "",
        "## Reliability `confidence` (цель — корректность решения)",
        "",
        *conf_rel_lines,
        "",
        "## Воспроизведение",
        "",
        "```bash",
        "python3 scripts/router_calibrate.py --data %s \\" % (str(data_path.relative_to(root)) if data_path.is_relative_to(root) else str(data_path)),
        "  --out %s --report %s" % (str(out_path.relative_to(root)) if out_path.is_relative_to(root) else str(out_path),
                                     str(report_path.relative_to(root)) if report_path.is_relative_to(root) else str(report_path)),
        "```",
        "",
        "Ограничения: срез калибровки — dev-сплит после исключения пересечений с train/carve-out; "
        "выборка r2_call мала (n=%d); цели ECE ≤ 0.05 из NFR-Q2 проверяются по факту." % n,
        "",
    ])
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "n": n, "accuracy": artifact["metrics"]["accuracy"],
        "noul_ece": noul_ece, "confidence_ece": conf_ece,
        "theta": best_conf["threshold"], "theta_noul": best_noul["threshold"],
        "out": str(out_path), "report": str(report_path),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
