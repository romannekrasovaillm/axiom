"""archspine_router — прод-контур гибрид-роутера АрхСпайна (ADR-021 / AD-20).

Ленивые реэкспорты: импорт пакета не подтягивает путь модели и HTTP-стек.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "Catalog": "catalog",
    "CatalogError": "catalog",
    "ToolCallValidation": "catalog",
    "load_catalog": "catalog",
    "ConfigError": "config",
    "RouterConfig": "config",
    "load_config": "config",
    "parse_config_text": "config",
    "RouteLogger": "log",
    "request_sha256": "log",
    "HttpModelClient": "model",
    "ModelResult": "model",
    "ModelTimeout": "model",
    "ModelUnavailable": "model",
    "RouterModel": "model",
    "make_model": "model",
    "verify_axiom_pin": "model",
    "noul_probability_from_logits": "model",
    "probabilities_from_logits": "model",
    "POLICY_VERSION": "policy",
    "RouterPolicy": "policy",
    "rules_mode_result": "policy",
    "build_policy": "service",
    "MATCH_TYPES": "rules",
    "RuleDecision": "rules",
    "classify_r2": "rules",
    "dns_rule": "rules",
    "r2_rule": "rules",
    "r4_rule": "rules",
    "r9_rule": "rules",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
