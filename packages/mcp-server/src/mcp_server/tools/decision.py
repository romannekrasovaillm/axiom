"""Decision-семейство: правила решают, модель предлагает (AD-3)."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from ..registries import ToolSpec, parse_constraints_yaml
from .common import (
    ToolContext,
    ToolResult,
    calibration_id,
    make_error,
    model_generate,
    require_allowed,
    tool,
)

# ---------------------------------------------------------------------------
# check_architecture_constraint
# ---------------------------------------------------------------------------
_FORBIDDEN_RE = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b")
_SECRET_RE = re.compile(
    r"(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}",
    re.IGNORECASE,
)
RULE_TO_INVARIANTS: dict[str, list[str]] = {"C-21": ["AD-12"], "C-22": ["AD-7"]}


def _load_rules(ctx: ToolContext) -> dict[str, Any]:
    constraints_ref = ctx.inputs["constraints_ref"]
    path = ctx.config.resolve_allowed(constraints_ref)
    if path is None:
        raise make_error(ctx, "path_not_allowed", path=constraints_ref)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise make_error(ctx, "constraints_unreadable", path=constraints_ref) from exc
    rules = parse_constraints_yaml(text)
    if not rules:
        raise make_error(ctx, "constraints_unreadable", path=constraints_ref)
    return rules


def _scan_rule_violations(rule_id: str, rule: Any, text: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if rule.name == "no_stubs_in_artifacts":
        for match in _FORBIDDEN_RE.finditer(text):
            findings.append(
                {
                    "rule_id": rule_id,
                    "severity": "high",
                    "message": f"Запрещённый маркер {match.group(0)} в изменении.",
                }
            )
    elif rule.name == "no_secrets_in_artifacts":
        for match in _SECRET_RE.finditer(text):
            findings.append(
                {
                    "rule_id": rule_id,
                    "severity": "high",
                    "message": "Похоже на секрет в изменении; секреты хранятся вне репозитория.",
                }
            )
    return findings


@tool("check_architecture_constraint")
def check_architecture_constraint(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    rules = _load_rules(ctx)
    spine_ref = inputs.get("spine_ref")
    if spine_ref:
        require_allowed(ctx, "spine_ref", must_exist=False)

    subset = inputs.get("rules_subset")
    if subset:
        # Неизвестные rule_id не отбрасываются молча: валидатор rule_ids_exist
        # вернёт violation и переведёт ответ в status=invalid.
        selected = {rule_id: rules[rule_id] for rule_id in subset if rule_id in rules}
    else:
        selected = rules

    text = "\n".join(
        part for part in (inputs.get("decision_description", ""), inputs.get("diff", "")) if part
    ).strip()
    if not text:
        expected_verdict = "unverifiable"
        findings: list[dict[str, Any]] = []
    else:
        findings = []
        for rule_id, rule in selected.items():
            findings.extend(_scan_rule_violations(rule_id, rule, text))
        severities = {finding["severity"] for finding in findings}
        expected_verdict = "fail" if severities & {"critical", "high"} else (
            "concerns" if severities else "pass"
        )

    affected: list[str] = []
    for finding in findings:
        for invariant in RULE_TO_INVARIANTS.get(finding["rule_id"], []):
            if invariant not in affected:
                affected.append(invariant)

    deterministic = {
        "expected_verdict": expected_verdict,
        "findings": findings,
        "rules_checked": len(selected),
        "affected_invariants": affected,
    }
    model = model_generate(ctx, deterministic)
    payload: dict[str, Any] = {
        "status": "ok",
        "verdict": expected_verdict,
        "findings": findings,
        "affected_invariants": affected,
        "proposed_order": model.fields.get("proposed_order", []),
        "explanation": model.fields.get("explanation", ""),
        "rules_checked": len(selected),
        "model_disagrees_with_deterministic": bool(
            model.fields.get("model_disagrees_with_deterministic", False)
        ),
        "readout": "heads",
        "calibration_id": calibration_id(ctx),
    }
    if expected_verdict == "unverifiable":
        payload["unverifiable"] = ["Нет diff/описания решения: правила не применимы."]
        payload["p_violation"] = {"violation": 0.5}
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["verdict", "findings", "rules_checked", "affected_invariants"],
        model_fields=["explanation", "proposed_order"],
    )


# ---------------------------------------------------------------------------
# classify_change_significance
# ---------------------------------------------------------------------------
TRIGGER_CATALOG_VERSION = "d1-12"
TRIGGER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "security_boundary_crossed": ("auth", "permission", "security", "аутентиф", "секрет"),
    "data_contract_breaking": ("breaking", "несовместим", "миграц", "schema change"),
    "public_api_change": ("api", "endpoint", "контракт"),
    "money_path_change": ("payment", "billing", "платеж"),
    "multi_module": ("packages/", "multi-module", "модул"),
    "new_dependency": ("dependency", "зависимост", "import "),
    "schema_change": ("schema", "схем"),
    "config_change": ("config", "конфиг"),
}
CRITICAL_TRIGGERS = (
    "security_boundary_crossed",
    "data_contract_breaking",
    "public_api_change",
    "money_path_change",
)
STANDARD_TRIGGERS = ("multi_module", "new_dependency", "schema_change", "config_change")


@tool("classify_change_significance")
def classify_change_significance(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    version = inputs.get("triggers_catalog_version")
    if version is not None and version != TRIGGER_CATALOG_VERSION:
        raise make_error(ctx, "catalog_unavailable", version=version)

    text = "\n".join(
        [
            inputs.get("description", ""),
            inputs.get("diff", ""),
            " ".join(inputs.get("artifacts") or []),
        ]
    )
    lowered = text.lower()
    trigger_hits: dict[str, str] = {}
    triggers_effective: dict[str, bool] = {}
    for trigger, keywords in TRIGGER_KEYWORDS.items():
        hit = next((keyword for keyword in keywords if keyword in lowered), None)
        if trigger == "multi_module" and len(inputs.get("artifacts") or []) >= 3:
            hit = hit or "artifacts"
        triggers_effective[trigger] = bool(hit) or (
            trigger == "multi_module" and len(inputs.get("artifacts") or []) >= 3
        )
        if hit:
            trigger_hits[trigger] = hit

    if any(triggers_effective.get(name) for name in CRITICAL_TRIGGERS):
        expected_route = "critical"
    elif any(triggers_effective.get(name) for name in STANDARD_TRIGGERS):
        expected_route = "standard"
    else:
        expected_route = "fast"

    distribution = {name: 0.0 for name in ("fast", "standard", "critical")}
    distribution[expected_route] = 0.8
    for name in distribution:
        if name != expected_route:
            distribution[name] = 0.1

    deterministic = {
        "trigger_catalog": set(TRIGGER_KEYWORDS),
        "triggers_effective": triggers_effective,
        "trigger_hits": trigger_hits,
        "expected_route": expected_route,
    }
    model = model_generate(ctx, deterministic)
    payload: dict[str, Any] = {
        "status": "ok",
        "route": expected_route,
        "triggers_effective": triggers_effective,
        "trigger_evidence": model.fields.get("trigger_evidence", []),
        "invalid_triggers": [],
        "route_reason": (
            "critical trigger" if expected_route == "critical"
            else "standard trigger" if expected_route == "standard"
            else "no trigger"
        ),
        "explanation": model.fields.get("explanation", ""),
        "thresholds_used": {
            "catalog_version": TRIGGER_CATALOG_VERSION,
            "table": "critical>standard>fast",
            "critical_triggers": list(CRITICAL_TRIGGERS),
            "standard_triggers": list(STANDARD_TRIGGERS),
        },
        "label_distribution": distribution,
        "noul_probability": 0.1,
        "abstain": False,
        "escalate": expected_route == "critical",
        "readout": "heads",
        "calibration_id": calibration_id(ctx),
    }
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["route", "triggers_effective", "route_reason", "label_distribution"],
        model_fields=["trigger_evidence", "explanation"],
    )


# ---------------------------------------------------------------------------
# assess_invariant_applicability
# ---------------------------------------------------------------------------
@tool("assess_invariant_applicability")
def assess_invariant_applicability(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    invariant_id = inputs["invariant_id"]
    invariant = ctx.registries.invariants.get(invariant_id)
    if invariant is None:
        raise make_error(ctx, "invariant_not_found", id=invariant_id)

    thresholds_ref = inputs.get("thresholds_ref")
    if thresholds_ref:
        require_allowed(ctx, "thresholds_ref", must_exist=False)
        path = ctx.config.resolve_allowed(thresholds_ref)
        try:
            if path is None:
                raise OSError("путь вне allowlist")
            thresholds = json.loads(Path(path).read_text(encoding="utf-8"))
            theta = float(thresholds["theta"])
            theta_noul = float(thresholds["theta_noul"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise make_error(ctx, "thresholds_unavailable", path=thresholds_ref) from exc
        threshold_source = "calibrated"
    else:
        theta, theta_noul = 0.5, 0.5
        threshold_source = "pending_calibration"

    deterministic = {
        "invariant_id": invariant_id,
        "invariant_text": f"{invariant.title}\n{invariant.text}",
        "theta": theta,
        "theta_noul": theta_noul,
    }
    model = model_generate(ctx, deterministic)
    probability = float(model.fields.get("probability", 0.0))
    noul = float(model.fields.get("noul_probability", 0.0))
    if noul >= theta_noul:
        decision = None
    else:
        decision = "applicable" if probability >= theta else "not_applicable"
    confidence = round(abs(probability - theta), 4)
    margin = confidence
    payload: dict[str, Any] = {
        "status": "ok",
        "decision": decision,
        "probability": probability,
        "noul_probability": noul,
        "abstain": decision is None,
        "confidence": confidence,
        "margin": margin,
        "threshold_used": {"theta": theta, "theta_noul": theta_noul, "source": threshold_source},
        "evidence_refs": model.fields.get("evidence_refs", []),
        "explanation": model.fields.get("explanation", ""),
        "readout": "heads",
        "calibration_id": calibration_id(ctx),
        "escalate": decision is None or margin < 0.1,
    }
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["decision", "threshold_used", "abstain", "confidence", "margin"],
        model_fields=["probability", "noul_probability", "evidence_refs", "explanation"],
    )


# ---------------------------------------------------------------------------
# score_architecture_quality
# ---------------------------------------------------------------------------
RUBRICS: dict[str, dict[str, Any]] = {
    "arch-quality-v1": {
        "version": "1.0",
        "weights": {
            "boundaries": 0.25,
            "coupling": 0.20,
            "invariants": 0.25,
            "operability": 0.15,
            "evidence": 0.15,
        },
    }
}
MAX_CONTENT_BYTES = 40000


@tool("score_architecture_quality")
def score_architecture_quality(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    rubric_id = inputs["rubric_id"]
    rubric = RUBRICS.get(rubric_id)
    if rubric is None:
        raise make_error(ctx, "rubric_not_found", rubric_id=rubric_id)

    content = inputs.get("content")
    if content is None:
        artifact_ref = inputs.get("artifact_ref")
        if not artifact_ref:
            raise make_error(ctx, "content_too_large", reason="нет content/artifact_ref")
        require_allowed(ctx, "artifact_ref", must_exist=False)
        path = ctx.config.resolve_allowed(artifact_ref)
        try:
            if path is None:
                raise OSError("путь вне allowlist")
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise make_error(ctx, "content_too_large", reason=str(exc)) from exc
        if len(raw) > MAX_CONTENT_BYTES:
            raise make_error(ctx, "content_too_large", size=len(raw))
        content = raw.decode("utf-8", errors="replace")

    weights = dict(rubric["weights"])
    subset = inputs.get("criteria_subset")
    if subset:
        weights = {key: value for key, value in weights.items() if key in subset}

    deterministic = {"rubric": {**rubric, "weights": weights}, "rubric_id": rubric_id}
    model = model_generate(ctx, deterministic)
    criteria = [
        criterion
        for criterion in model.fields.get("criteria", [])
        if criterion.get("criterion_id") in weights
    ]
    weighted = sum(
        weights[criterion["criterion_id"]] * float(criterion["score"]) for criterion in criteria
    )
    weight_sum = sum(weights[criterion["criterion_id"]] for criterion in criteria)
    total = round(weighted / weight_sum, 4) if weight_sum else 0.0
    abstained = [
        criterion["criterion_id"] for criterion in criteria if criterion.get("abstain") is True
    ]
    payload: dict[str, Any] = {
        "status": "ok",
        "criteria": criteria,
        "total": total,
        "rubric_id": rubric_id,
        "rubric_version": rubric["version"],
        "weights_used": weights,
        "abstained_criteria": abstained,
        "explanation": model.fields.get("explanation", ""),
        "readout": "heads",
        "calibration_id": calibration_id(ctx),
        "escalate": len(abstained) * 2 > len(criteria),
    }
    return ToolResult(
        payload=payload,
        deterministic=deterministic,
        deterministic_fields=["total", "weights_used", "rubric_id", "rubric_version"],
        model_fields=["criteria", "explanation"],
    )


# ---------------------------------------------------------------------------
# decide_next_step (профиль advice)
# ---------------------------------------------------------------------------
ABSTAIN_MARGIN = 0.05


@tool("decide_next_step")
def decide_next_step(ctx: ToolContext) -> ToolResult:
    inputs = ctx.inputs
    query = (inputs.get("query") or "").strip()
    if not query:
        raise make_error(ctx, "empty_query")
    mode = inputs.get("mode", "shadow")
    model = model_generate(ctx, {"query": query, "mode": mode})
    probabilities = {
        name: float(value) for name, value in (model.fields.get("probabilities") or {}).items()
    }
    if not probabilities:
        raise make_error(ctx, "model_unavailable", reason="модель не вернула вероятности")
    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_probability = ordered[0]
    second_probability = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = round(top_probability - second_probability, 4)
    abstain = margin < ABSTAIN_MARGIN
    advice_text = model.fields.get("advice_text", "")
    payload: dict[str, Any] = {
        "status": "ok",
        "decision_id": str(uuid.uuid4()),
        "decision": None if abstain else top_name,
        "abstain": abstain,
        "probabilities": probabilities,
        "confidence": round(top_probability, 4),
        "margin": margin,
        "noul_probability": float(model.fields.get("noul_probability", 0.0)),
        "reason_code": "LOW_MARGIN" if abstain else "ARGMAX_FROM_PROBABILITIES",
        "advice_text": "Сигналов недостаточно для совета." if abstain else advice_text,
        "model_version": ctx.backend.info.version_ref,
        "policy_version": ctx.config.policy_version,
        "schema_version": "1.0",
        "mode": mode,
        "latency_ms": 0.0,
        "audit_seq": 0,
        "readout": "heads",
        "calibration_id": calibration_id(ctx),
    }
    return ToolResult(
        payload=payload,
        deterministic={"query": query, "mode": mode},
        deterministic_fields=[
            "decision",
            "abstain",
            "confidence",
            "margin",
            "reason_code",
            "decision_id",
            "audit_seq",
        ],
        model_fields=["probabilities", "noul_probability", "advice_text"],
    )
