#!/usr/bin/env python3
"""Реальный замер латентности роутера: правила и модель (без мок-адаптера).

  python3 scripts/router_latency.py
  → training/results/router_latency.json

Правила измеряются in-process (RouterPolicy mode=rules). Модель измеряется через
настроенный в configs/router.yaml транспорт (`model.transport`: http → локальный
сервис `python -m archspine_router.model_server`; inproc → RouterModel в venv Axiom).
Если модель/сервис недоступны, замер честно помечается `measured=false` и
`error`, без подстановки мок-чисел.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import socket
import sys
import time
import urllib.request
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


def _check_http_health(endpoint: str, timeout: float = 5.0) -> tuple[bool, dict | str]:
    base = endpoint.rsplit("/generate", 1)[0]
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as response:
            return True, json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "router.yaml"))
    ap.add_argument("--out", default=str(ROOT / "training/results/router_latency.json"))
    ap.add_argument("--warmup", type=int, default=1, help="прогревочных вызовов модели до замера")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, repo_root=ROOT)
    catalog = load_catalog(repo_root=ROOT)
    prompts = _prompts()
    if len(prompts) < 20:
        raise SystemExit(f"нужно >= 20 промптов, получено {len(prompts)}")

    rules_cfg = copy.copy(cfg)
    rules_cfg.mode = "rules"  # замер пути правил не зависит от прод-флага hybrid
    rules_policy = RouterPolicy(rules_cfg, catalog=catalog, logger=RouteLogger(None), repo_root=ROOT)
    rules_times: list[float] = []
    for prompt in prompts:
        t0 = time.perf_counter()
        rules_policy.route(prompt, log=False)
        rules_times.append((time.perf_counter() - t0) * 1000.0)

    artifact = Path(cfg.resolved_model_path)
    axiom = Path(cfg.axiom_path)
    real_available = artifact.is_file() and axiom.is_dir()
    model_times: list[float] = []
    statuses: dict[str, int] = {}
    timeouts = 0
    unavailable_reasons: list[str] = []
    model_note = ""
    health: dict | str | None = None
    warmup_ms: float | None = None
    error: str | None = None
    model_policy = None
    model_method = f"hybrid_policy_{cfg.transport}_model"
    if real_available:
        if cfg.transport == "http":
            ok, health = _check_http_health(cfg.endpoint)
            if not ok:
                real_available = False
                error = f"модельный сервис недоступен: {health}"
        if real_available:
            hybrid_cfg = RouterConfig(
                path=None, repo_root=ROOT, mode="hybrid",
                model_path=cfg.model_path, model_sha256=cfg.model_sha256,
                axiom_path=cfg.axiom_path, axiom_commit=cfg.axiom_commit,
                timeout_ms=cfg.timeout_ms, max_new_tokens=cfg.max_new_tokens,
                tokenizer_path=cfg.tokenizer_path, prefill=cfg.prefill,
                transport=cfg.transport, endpoint=cfg.endpoint,
                calibration_path=cfg.calibration_path,
                gate_path=cfg.gate_path, log_path=cfg.log_path,
            )
            model_policy = RouterPolicy(
                hybrid_cfg, catalog=catalog,
                model=make_model(cfg.model_section(), repo_root=ROOT),
                logger=RouteLogger(None), repo_root=ROOT,
                gate_passed=True,  # замер пути модели; прод-включение hybrid — только через гейт D7
            )
            model_prompts = []
            for prompt in prompts:
                res_rules = rules_policy.route(prompt, log=False)
                if res_rules["match_type"] in ("inferred", "no_match"):
                    model_prompts.append(prompt)
                if len(model_prompts) >= PROMPT_LIMIT:
                    break
            if len(model_prompts) < PROMPT_LIMIT:
                model_prompts = (model_prompts + prompts)[:PROMPT_LIMIT]
            warm_started = time.perf_counter()
            for _ in range(max(0, args.warmup)):
                try:
                    model_policy.route(model_prompts[0], log=False)
                except Exception as exc:  # noqa: BLE001
                    error = f"warmup: {type(exc).__name__}: {exc}"
                    break
            warmup_ms = round((time.perf_counter() - warm_started) * 1000.0, 3)
            if error is None:
                for prompt in model_prompts:
                    t0 = time.perf_counter()
                    result = model_policy.route(prompt, log=False)
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    status = str(result.get("status"))
                    statuses[status] = statuses.get(status, 0) + 1
                    if status == "unavailable":
                        reason = str(result.get("abstain_reason") or "unavailable")
                        unavailable_reasons.append(reason)
                        if reason == "model_timeout":
                            timeouts += 1
                        # таймаут/недоступность не скрываем: время всё равно фиксируем
                        model_times.append(elapsed)
                    else:
                        model_times.append(elapsed)
        else:
            model_note = "артефакт/axiom отсутствуют (AD-7)"
    else:
        model_note = "артефакт/axiom отсутствуют (AD-7)"

    rules_stats = _summary(rules_times)
    model_stats = _summary(model_times)
    ok_count = sum(v for k, v in statuses.items() if k in ("ok", "abstain"))
    failure_count = statuses.get("unavailable", 0)
    model_measured = bool(model_policy is not None and model_times)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "loadavg": list(os.getloadavg()),
        "config": str(Path(args.config).resolve().relative_to(ROOT)) if Path(args.config).resolve().is_relative_to(ROOT) else args.config,
        "n_prompts": len(prompts),
        "rules": {
            **rules_stats,
            "method": "RouterPolicy(mode=rules).route (in-process, локальные правила)",
        },
        "model": {
            **model_stats,
            "measured": model_measured,
            "method": model_method,
            "transport": cfg.transport,
            "endpoint": cfg.endpoint if cfg.transport == "http" else None,
            "model_path": cfg.model_path,
            "model_sha256": cfg.model_sha256,
            "axiom_commit": cfg.axiom_commit,
            "note": model_note,
            "error": error,
            "health": health,
            "warmup_calls": args.warmup,
            "warmup_ms": warmup_ms,
            "statuses": statuses,
            "success_calls": ok_count,
            "failure_calls": failure_count,
            "timeout_calls": timeouts,
            "unavailable_reasons": sorted(set(unavailable_reasons))[:5],
            "max_new_tokens": cfg.max_new_tokens,
            "timeout_ms_budget": cfg.timeout_ms,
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
            "model_p95": (model_stats["p95_ms"] <= cfg.model_p95_max_ms) if model_measured else None,
        },
        "notes": [
            "Бюджет правил <= 50 мс (ADR-021 D6) проверяется по p50/p95 пути правил.",
            "Бюджет модели p95 <= 3 с проверяется по реальному артефакту и настроенному транспорту; "
            "мок-адаптер не используется.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "rules_p50_ms": report["rules_p50_ms"],
        "rules_p95_ms": report["rules_p95_ms"],
        "model_p50_ms": report["model_p50_ms"],
        "model_p95_ms": report["model_p95_ms"],
        "model_measured": report["model"]["measured"],
        "statuses": statuses,
        "loadavg": report["loadavg"],
        "n_prompts": report["n_prompts"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
