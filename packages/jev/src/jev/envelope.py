"""Конверт решения (AD-2, AD-4, AD-6): единственная форма ответа наружу.

Каждый конверт валидируется specs/decision-envelope.schema.json. Fail-safe:
недоступность/битый ответ дают status=unavailable и decision=null; разрешающего
дефолта нет. reason собирается детерминированным шаблоном по reason_code.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any, Sequence

import jsonschema

SCHEMA_VERSION = "1.0"
MODEL_ID_PATTERN = "model_id@sha256[:12]"

REASON_CODES = frozenset(
    {
        "MODEL_CHOICE",
        "MODEL_ABSTAIN",
        "NOUL_ABOVE_THRESHOLD",
        "CONFIDENCE_BELOW_THRESHOLD",
        "MARGIN_BELOW_THRESHOLD",
        "POLICY_DENY",
        "POLICY_ESCALATE",
        "POLICY_UNKNOWN_DECISION_TYPE",
        "POLICY_ENFORCE_NOT_CALIBRATED",
        "MODEL_UNAVAILABLE",
        "INVALID_MODEL_RESPONSE",
        "GUARD_CANDIDATE_NOT_ALLOWED",
        "GUARD_SCHEMA_INVALID",
    }
)

REASON_TEMPLATES = {
    "MODEL_CHOICE": "Выбор модели прошёл проверки политики.",
    "MODEL_ABSTAIN": "Модель предложила воздержаться.",
    "NOUL_ABOVE_THRESHOLD": "Вероятность «ни один из вариантов» выше порога; решение эскалировано.",
    "CONFIDENCE_BELOW_THRESHOLD": "Уверенность ниже порога; решение эскалировано.",
    "MARGIN_BELOW_THRESHOLD": "Отрыв лидера ниже порога; решение эскалировано.",
    "POLICY_DENY": "Политика запрещает автоматическое решение; требуется человек.",
    "POLICY_ESCALATE": "Политика требует эскалации.",
    "POLICY_UNKNOWN_DECISION_TYPE": "Тип решения отсутствует в политике.",
    "POLICY_ENFORCE_NOT_CALIBRATED": "Режим enforce запрещён до калибровки порогов.",
    "MODEL_UNAVAILABLE": "Модель недоступна; решение не принято.",
    "INVALID_MODEL_RESPONSE": "Ответ модели не прошёл проверку; решение не принято.",
    "GUARD_CANDIDATE_NOT_ALLOWED": "Guard понизил решение: кандидат вне разрешённого набора.",
    "GUARD_SCHEMA_INVALID": "Guard понизил решение: нарушена схема ответа.",
}


class EnvelopeError(ValueError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def load_envelope_schema() -> dict:
    path = repo_root() / "specs" / "decision-envelope.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reason_text(reason_code: str) -> str:
    if reason_code not in REASON_TEMPLATES:
        raise EnvelopeError(f"неизвестный reason_code: {reason_code}")
    return REASON_TEMPLATES[reason_code]


def new_decision_id(idempotency_key: str | None = None) -> str:
    if idempotency_key:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"jev-slm:{idempotency_key}"))
    return str(uuid.uuid4())


def make_model_version(model_id: str, weights_sha256: str) -> str:
    digest = weights_sha256[:12].lower()
    if len(digest) != 12 or any(ch not in "0123456789abcdef" for ch in digest):
        raise EnvelopeError("weights_sha256 обязан быть hex-строкой")
    return f"{model_id}@{digest}"


def _clean_probabilities(probabilities: dict[str, float], choices: Sequence[str] | None) -> dict[str, float]:
    if not probabilities:
        return {}
    cleaned = {str(k): float(v) for k, v in probabilities.items()}
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in cleaned.values()):
        raise EnvelopeError("probabilities вне [0,1] или нечисловые")
    total = sum(cleaned.values())
    if abs(total - 1.0) > 1e-6:
        raise EnvelopeError(f"сумма probabilities={total} != 1 (±1e-6)")
    if choices is not None:
        unknown = set(cleaned) - set(choices)
        if unknown:
            raise EnvelopeError(f"probabilities содержат кандидатов вне набора: {sorted(unknown)}")
    return cleaned


def build_envelope(
    *,
    decision_id: str,
    decision_type: str,
    status: str,
    decision: str | None,
    abstain: bool,
    probabilities: dict[str, float],
    confidence: float,
    margin: float,
    noul_probability: float,
    reason_code: str,
    evidence_refs: Sequence[str],
    policy_version: str,
    model_version: str,
    decision_path: str,
    mode: str,
    latency_ms: float,
    trace_id: str,
    audit_seq: int,
    audit_prev_hash: str | None = None,
    schema_version: str = SCHEMA_VERSION,
    choices: Sequence[str] | None = None,
) -> dict:
    if reason_code not in REASON_CODES:
        raise EnvelopeError(f"reason_code вне закрытого перечня: {reason_code}")
    if status not in {"ok", "escalated", "unavailable"}:
        raise EnvelopeError(f"недопустимый status: {status}")
    if abstain and status == "ok":
        raise EnvelopeError("abstain=true несовместим со status=ok (конверт требует decision при ok)")
    if status == "ok":
        if decision is None:
            raise EnvelopeError("status=ok требует decision")
        if abstain:
            raise EnvelopeError("status=ok требует abstain=false")
    else:
        if decision is not None:
            raise EnvelopeError(f"status={status} требует decision=null")
    if not 0.0 <= float(confidence) <= 1.0:
        raise EnvelopeError("confidence вне [0,1]")
    if not 0.0 <= float(margin) <= 1.0:
        raise EnvelopeError("margin вне [0,1]")
    if not 0.0 <= float(noul_probability) <= 1.0:
        raise EnvelopeError("noul_probability вне [0,1]")
    probs = _clean_probabilities(probabilities, choices)
    if status == "ok" and not probs:
        raise EnvelopeError("status=ok требует непустые probabilities")

    envelope: dict[str, Any] = {
        "decision_id": decision_id,
        "decision_type": decision_type,
        "status": status,
        "decision": decision,
        "abstain": bool(abstain),
        "probabilities": probs,
        "confidence": float(confidence),
        "margin": float(margin),
        "noul_probability": float(noul_probability),
        "reason_code": reason_code,
        "evidence_refs": [str(x) for x in evidence_refs],
        "policy_version": policy_version,
        "model_version": model_version,
        "schema_version": schema_version,
        "decision_path": decision_path,
        "mode": mode,
        "latency_ms": float(max(0.0, latency_ms)),
        "trace_id": trace_id,
        "audit_seq": int(audit_seq),
    }
    if audit_prev_hash is not None:
        envelope["audit_prev_hash"] = audit_prev_hash
    validate_envelope(envelope)
    return envelope


def validate_envelope(envelope: dict, schema: dict | None = None) -> None:
    if schema is None:
        schema = load_envelope_schema()
    try:
        jsonschema.validate(envelope, schema)
    except jsonschema.ValidationError as exc:
        raise EnvelopeError(f"конверт невалиден: {exc.message}") from exc


def unavailable_envelope(
    *,
    decision_id: str,
    decision_type: str,
    reason_code: str,
    policy_version: str,
    model_version: str,
    mode: str,
    latency_ms: float,
    trace_id: str,
    audit_seq: int,
    evidence_refs: Sequence[str] = (),
    decision_path: str = "model",
    audit_prev_hash: str | None = None,
    noul_probability: float = 1.0,
) -> dict:
    """Fail-safe (AD-4): отказ не превращается в разрешение."""
    if reason_code not in {"MODEL_UNAVAILABLE", "INVALID_MODEL_RESPONSE"}:
        raise EnvelopeError("unavailable допустим только с fail-safe reason_code")
    return build_envelope(
        decision_id=decision_id,
        decision_type=decision_type,
        status="unavailable",
        decision=None,
        abstain=True,
        probabilities={},
        confidence=0.0,
        margin=0.0,
        noul_probability=noul_probability,
        reason_code=reason_code,
        evidence_refs=evidence_refs,
        policy_version=policy_version,
        model_version=model_version,
        decision_path=decision_path,
        mode=mode,
        latency_ms=latency_ms,
        trace_id=trace_id,
        audit_seq=audit_seq,
        audit_prev_hash=audit_prev_hash,
    )


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
