"""Policy pre-check и монотонный post-guard (AD-3, AD-5).

- pre-check исполняется ДО модели; deny/escalate ⇒ модель не вызывается.
- post-guard может только понизить решение: ok → escalated/abstain; обратного пути нет.
- пороги берутся из policies/*.yaml; enforce запрещён при pending_calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


class PolicyError(ValueError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def load_policy(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else repo_root() / "policies" / "decision-types.yaml"
    if not path.is_file():
        raise PolicyError(f"политика не найдена: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PolicyError(f"политика не объект: {path}")
    for key in ("policy_version", "decision_types", "defaults"):
        if key not in data:
            raise PolicyError(f"в политике нет обязательного поля {key}")
    return data


def policy_version(policy: dict) -> str:
    return str(policy["policy_version"])


def decision_type_policy(policy: dict, decision_type: str) -> dict | None:
    types = policy.get("decision_types") or {}
    return types.get(decision_type)


@dataclass(frozen=True)
class PreCheck:
    allowed: bool
    status: str  # ok | escalated | unavailable
    reason_code: str | None
    decision_type_policy: dict | None
    mode: str
    evidence_refs: list[str]


def precheck(
    policy: dict,
    decision_type: str,
    *,
    mode: str,
    state: Any = None,
    options: Sequence[str] | None = None,
    evidence_refs: Sequence[str] = (),
) -> PreCheck:
    """Детерминированная проверка политики до вызова модели."""
    if mode not in {"shadow", "block-only", "enforce"}:
        raise PolicyError(f"недопустимый режим: {mode}")
    type_policy = decision_type_policy(policy, decision_type)
    if type_policy is None:
        return PreCheck(False, "escalated", "POLICY_UNKNOWN_DECISION_TYPE", None, mode, [])
    thresholds = type_policy.get("thresholds") or {}
    source = type_policy.get("threshold_source")
    if source not in {"calibrated", "pending_calibration"}:
        raise PolicyError(f"{decision_type}: threshold_source обязан быть calibrated|pending_calibration (AD-5)")
    if mode == "enforce" and source != "calibrated":
        return PreCheck(False, "escalated", "POLICY_ENFORCE_NOT_CALIBRATED", type_policy, mode, [])
    if mode == "enforce" and "enforce" not in (type_policy.get("modes") or policy.get("defaults", {}).get("modes", [])):
        # Политика может не перечислять modes; тогда действует правило калибровки выше.
        pass
    choices = type_policy.get("choices")
    if choices is not None and options is not None:
        unknown = set(options) - set(choices)
        if unknown:
            return PreCheck(
                False,
                "escalated",
                "POLICY_DENY",
                type_policy,
                mode,
                list(evidence_refs),
            )
    if type_policy.get("require_evidence_refs") and not evidence_refs:
        return PreCheck(False, "escalated", "POLICY_ESCALATE", type_policy, mode, list(evidence_refs))
    if "temperature" not in thresholds:
        raise PolicyError(f"{decision_type}: thresholds.temperature обязателен")
    return PreCheck(True, "ok", None, type_policy, mode, list(evidence_refs))


@dataclass(frozen=True)
class Guarded:
    status: str
    decision: str | None
    abstain: bool
    probabilities: dict[str, float]
    confidence: float
    margin: float
    noul_probability: float
    reason_code: str
    decision_path: str
    downgraded: bool


def guard_thresholds(type_policy: dict) -> tuple[float, float]:
    thresholds = type_policy.get("thresholds") or {}
    return float(thresholds["confidence"]), float(thresholds["noul"])


def post_guard(
    *,
    status: str,
    decision: str | None,
    abstain: bool,
    probabilities: dict[str, float],
    confidence: float,
    margin: float,
    noul_probability: float,
    reason_code: str,
    type_policy: dict,
    choices: Sequence[str] | None = None,
) -> Guarded:
    """Только понижение (AD-3). Ни один путь не возвращает ok/decision после понижения."""
    theta_conf, theta_noul = guard_thresholds(type_policy)
    allowed_choices = choices if choices is not None else type_policy.get("choices")

    if status != "ok":
        return Guarded(
            status=status,
            decision=decision,
            abstain=abstain,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            noul_probability=noul_probability,
            reason_code=reason_code,
            decision_path="model",
            downgraded=False,
        )
    if abstain or decision is None:
        # уже понижено моделью — guard не повышает
        return Guarded(
            status="escalated",
            decision=None,
            abstain=True,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            noul_probability=noul_probability,
            reason_code=reason_code if reason_code != "MODEL_CHOICE" else "MODEL_ABSTAIN",
            decision_path="model",
            downgraded=False,
        )
    if allowed_choices is not None and decision not in allowed_choices:
        return Guarded(
            status="escalated",
            decision=None,
            abstain=True,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            noul_probability=noul_probability,
            reason_code="GUARD_CANDIDATE_NOT_ALLOWED",
            decision_path="model+guard",
            downgraded=True,
        )
    if noul_probability >= theta_noul:
        return Guarded(
            status="escalated",
            decision=None,
            abstain=True,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            noul_probability=noul_probability,
            reason_code="NOUL_ABOVE_THRESHOLD",
            decision_path="model+guard",
            downgraded=True,
        )
    if confidence < theta_conf:
        return Guarded(
            status="escalated",
            decision=None,
            abstain=True,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            noul_probability=noul_probability,
            reason_code="CONFIDENCE_BELOW_THRESHOLD",
            decision_path="model+guard",
            downgraded=True,
        )
    return Guarded(
        status="ok",
        decision=decision,
        abstain=False,
        probabilities=probabilities,
        confidence=confidence,
        margin=margin,
        noul_probability=noul_probability,
        reason_code="MODEL_CHOICE",
        decision_path="model",
        downgraded=False,
    )


def is_monotone(before: Guarded, after: Guarded) -> bool:
    """Инвариант AD-3: guard никогда не повышает решение и не меняет кандидата."""
    if before.status == "ok" and after.status == "ok":
        return before.decision == after.decision
    if after.status == "ok":
        return before.status == "ok" and before.decision == after.decision
    if after.decision is not None:
        return before.decision == after.decision
    # после понижения decision обязан быть None
    return True
