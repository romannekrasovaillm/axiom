#!/usr/bin/env python3
"""Замер латентности роутера: правила (реальный путь) и модель (>= 20 промптов).

  python3 scripts/router_latency.py
  → training/results/router_latency.json

Если реальный pkl/Axiom отсутствует в окружении (AD-7: артефакт вне git),
путь модели измеряется через политику hybrid с детерминированным мок-адаптером
и в отчёте это явно помечено (measured=false + saved_run_estimate_ms из
сохранённого прогона TUNE-5c, если он есть).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import RouterConfig, load_config  # noqa: E402
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.model import RouterModel  # noqa: E402
from archspine_router.policy import RouterPolicy  # noqa: E402

PROMPT_LIMIT = 24


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(0, min(len(sorted_values) - 1, int(round((pct / 100.0) * (len(sorted_values) - 1)))))
    return round(sorted_values[index], 3)


def _summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "p50_ms": _percentile(ordered, 50),
        "p95_ms": _percentile(ordered, 95),
        "mean_ms": round(sum(values) / len(values), 3) if values else 0.0,
        "max_ms": round(max(values), 3) if values else 0.0,
    }


class _MockModel:
    def generate(self, prompt, **kwargs):
        return '{"name": "spine_lint", "arguments": {"path": "ARCHITECTURE-SPINE.md"}}'


def _prompts() -> list[str]:
    rows = [
        json.loads(line)
        for line in (ROOT / "training/data/sft_carveout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for row in rows:
        if row["role"] != "r2_call":
            continue
        prompt = row["prompt"]
        obs = prompt.split("Наблюдение", 1)[1] if "Наблюдение" in prompt else prompt
        obs = obs.lstrip(": ").strip()
        if obs and obs not in out:
            out.append(obs)
        if len(out) >= PROMPT_LIMIT:
            break
    return out


def main() -> int:
    cfg = load_config(ROOT / "configs" / "router.yaml")
    catalog = load_catalog(repo_root=ROOT)
    prompts = _prompts()
    if len(prompts) < 20:
        raise SystemExit(f"нужно >= 20 промптов, получено {len(prompts)}")

    rules_policy = RouterPolicy(cfg, catalog=catalog, logger=RouteLogger(None), repo_root=ROOT)
    rules_times: list[float] = []
    for prompt in prompts:
        t0 = time.perf_counter()
        rules_policy.route(prompt, log=False)
        rules_times.append((time.perf_counter() - t0) * 1000.0)

    # Модель: реальная, если pkl и Axiom доступны; иначе — мок-адаптер (помечено).
    artifact = Path(cfg.resolved_model_path)
    axiom = Path(cfg.axiom_path)
    real_available = artifact.is_file() and axiom.is_dir()
    model_times: list[float] = []
    model_note = ""
    if real_available:
        tmp = tempfile.TemporaryDirectory(prefix="router-latency-gate-")
        gate = Path(tmp.name) / "gate.json"
        gate.write_text('{"passed": 1}', encoding="utf-8")
        hybrid_cfg = RouterConfig(
            path=None, repo_root=ROOT, mode="hybrid",
            model_path=cfg.model_path, model_sha256=cfg.model_sha256,
            axiom_path=cfg.axiom_path, axiom_commit=cfg.axiom_commit,
            timeout_ms=cfg.timeout_ms, max_new_tokens=cfg.max_new_tokens,
            tokenizer_path=cfg.tokenizer_path, prefill=cfg.prefill,
            gate_path=str(gate), log_path=cfg.log_path,
        )
        model_policy = RouterPolicy(
            hybrid_cfg, catalog=catalog, model=RouterModel(cfg.model_section(), repo_root=ROOT),
            logger=RouteLogger(None), repo_root=ROOT,
        )
        method = "hybrid_policy_real_router_model"
        model_note = "реальный pkl + Axiom (CPU)"
        tmp.cleanup()
    else:
        tmp = tempfile.TemporaryDirectory(prefix="router-latency-gate-")
        gate = Path(tmp.name) / "gate.json"
        gate.write_text('{"passed": 1}', encoding="utf-8")
        hybrid_cfg = RouterConfig(
            path=None, repo_root=ROOT, mode="hybrid",
            model_path=cfg.model_path, model_sha256=cfg.model_sha256,
            axiom_path=cfg.axiom_path, axiom_commit=cfg.axiom_commit,
            timeout_ms=cfg.timeout_ms, max_new_tokens=cfg.max_new_tokens,
            gate_path=str(gate), log_path=cfg.log_path,
        )
        model_policy = RouterPolicy(
            hybrid_cfg, catalog=catalog, model=_MockModel(),
            logger=RouteLogger(None), repo_root=ROOT,
        )
        method = "hybrid_policy_mock_model (real pkl/Axiom отсутствуют в worktree, AD-7)"
        model_note = (
            "реальный артефакт вне git и не смонтирован в этом worktree; "
            "измерена латентность маршрута hybrid с мок-адаптером (без инференса)"
        )
        tmp.cleanup()

    # для hybrid-ветки берём промпты, уходящие к модели (inferred/no_match)
    model_prompts = []
    for prompt in prompts:
        res_rules = rules_policy.route(prompt, log=False)
        if res_rules["match_type"] in ("inferred", "no_match"):
            model_prompts.append(prompt)
        if len(model_prompts) >= PROMPT_LIMIT:
            break
    if len(model_prompts) < PROMPT_LIMIT:
        model_prompts = (model_prompts + prompts)[:PROMPT_LIMIT]
    for prompt in model_prompts:
        t0 = time.perf_counter()
        model_policy.route(prompt, log=False)
        model_times.append((time.perf_counter() - t0) * 1000.0)

    rules_stats = _summary(rules_times)
    model_stats = _summary(model_times)

    saved_estimate = None
    saved_run = ROOT / "training/runs/ax199-abstain-s1337-t5c-prefill-thinkeval.json"
    if saved_run.is_file():
        data = json.loads(saved_run.read_text(encoding="utf-8"))
        if data.get("wall_s") and data.get("n"):
            saved_estimate = round(float(data["wall_s"]) * 1000.0 / int(data["n"]), 1)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_prompts": len(prompts),
        "rules": {**rules_stats, "method": "RouterPolicy(mode=rules).route (локальные правила)"},
        "model": {
            **model_stats,
            "measured": bool(real_available),
            "method": method,
            "note": model_note,
            "real_model_available": bool(real_available),
            "saved_run_estimate_ms": saved_estimate,
            "saved_run_source": str(saved_run.relative_to(ROOT)) if saved_estimate is not None else None,
        },
        "rules_p50_ms": rules_stats["p50_ms"],
        "rules_p95_ms": rules_stats["p95_ms"],
        "model_p50_ms": model_stats["p50_ms"],
        "model_p95_ms": model_stats["p95_ms"],
        "budgets": {
            "rules_max_ms": cfg.rules_max_ms,
            "model_p95_max_ms": cfg.model_p95_max_ms,
        },
        "within_budget": {
            "rules_p95": rules_stats["p95_ms"] <= cfg.rules_max_ms,
            "rules_p50": rules_stats["p50_ms"] <= cfg.rules_max_ms,
            "model_p95": model_stats["p95_ms"] <= cfg.model_p95_max_ms if real_available else None,
        },
        "notes": [
            "Бюджет правил <= 50 мс (ADR-021 D6) проверяется по p50/p95 пути правил.",
            "Бюджет модели p95 <= 3 с на CPU проверяется только при наличии реального pkl/Axiom.",
        ],
    }
    out = ROOT / "training/results/router_latency.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "rules_p50_ms": report["rules_p50_ms"],
                "rules_p95_ms": report["rules_p95_ms"],
                "model_p50_ms": report["model_p50_ms"],
                "model_p95_ms": report["model_p95_ms"],
                "model_measured": report["model"]["measured"],
                "n_prompts": report["n_prompts"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
