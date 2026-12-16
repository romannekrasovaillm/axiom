"""Инструмент route_request: гибрид-роутер АрхСпайна (ADR-021 / AD-20).

Тонкая MCP-обёртка над пакетом packages/archspine-router: конфиг
configs/router.yaml, закрытый каталог grammar-mcp-0.8.31.json, политика v2.
Инструмент advisory и без побочных эффектов (AD-11).
"""

from __future__ import annotations

import os

import sys
from pathlib import Path
from typing import Any

from .common import ToolContext, ToolResult, make_error, tool

_ROUTER_SRC = Path(__file__).resolve().parents[4] / "archspine-router" / "src"


def _load_router_modules():
    if _ROUTER_SRC.is_dir() and str(_ROUTER_SRC) not in sys.path:
        sys.path.insert(0, str(_ROUTER_SRC))
    from archspine_router.catalog import CatalogError, load_catalog
    from archspine_router.config import ConfigError, load_config
    from archspine_router.log import RouteLogger
    from archspine_router.policy import CatalogVersionError, PolicyGateError, RouterPolicy

    return {
        "CatalogError": CatalogError,
        "ConfigError": ConfigError,
        "CatalogVersionError": CatalogVersionError,
        "PolicyGateError": PolicyGateError,
        "RouterPolicy": RouterPolicy,
        "RouteLogger": RouteLogger,
        "load_catalog": load_catalog,
        "load_config": load_config,
    }


@tool("route_request")
def route_request(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    observation = inputs.get("observation")
    if not isinstance(observation, str) or not observation.strip():
        raise make_error(ctx, "invalid_input", field="observation", schema="string minLength 1")
    try:
        mods = _load_router_modules()
    except Exception as exc:  # noqa: BLE001 - fail-closed (AD-12)
        raise make_error(ctx, "catalog_unavailable", reason=type(exc).__name__) from exc

    repo_root = Path(ctx.config.repo_root).resolve()
    if not (repo_root / "configs" / "router.yaml").is_file():
        # запасной корень — сам репозиторий пакета (например, мини-песочница теста)
        fallback_root = Path(__file__).resolve().parents[5]
        if (fallback_root / "configs" / "router.yaml").is_file():
            repo_root = fallback_root
    config_path = Path(os.environ.get("JEV_ROUTER_CONFIG") or (repo_root / "configs" / "router.yaml")).expanduser()
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    try:
        cfg = mods["load_config"](config_path, repo_root=repo_root)
        catalog = mods["load_catalog"](repo_root=repo_root)
        policy = mods["RouterPolicy"](
            cfg,
            catalog=catalog,
            logger=mods["RouteLogger"](cfg.resolved_log_path),
            repo_root=repo_root,
        )
    except (mods["ConfigError"], mods["PolicyGateError"], mods["CatalogError"]) as exc:
        raise make_error(ctx, "invalid_config", reason=str(exc)[:200]) from exc
    try:
        result = policy.route(
            observation,
            history=inputs.get("history"),
            catalog_version=inputs.get("catalog_version"),
        )
    except mods["CatalogVersionError"] as exc:
        raise make_error(ctx, "invalid_input", field="catalog_version", schema=str(exc)[:160]) from exc
    except ValueError as exc:
        raise make_error(ctx, "invalid_input", field="observation", schema=str(exc)[:160]) from exc

    router_provenance = {
        "mode": result.get("provenance", {}).get("mode", cfg.mode),
        "model_sha256": result.get("provenance", {}).get("model_sha256", cfg.model_sha256),
        "axiom_commit": result.get("provenance", {}).get("axiom_commit", cfg.axiom_commit),
        "policy_version": cfg.policy_version,
    }
    result["readout"] = "logprob"
    # provenance соберёт сервер (provenance.schema.json); исходный блок роутера
    # передаём только как служебные поля deterministic для слияния опций.
    result.pop("provenance", None)
    source = result.get("source")
    model_fields = (
        ["probabilities", "confidence", "margin", "noul_probability"] if source == "model" else []
    )
    return ToolResult(
        payload=result,
        deterministic={
            "router_provenance": router_provenance,
            "source": source,
            "match_type": result.get("match_type"),
            "tool": result.get("tool"),
        },
        deterministic_fields=[
            "status",
            "source",
            "match_type",
            "tool",
            "abstain_reason",
            "thresholds_used",
            "calibration_id",
        ],
        model_fields=model_fields,
    )
