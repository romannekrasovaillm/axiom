"""AD-3/AD-4/AD-6: pre-check до модели, монотонный guard, fail-safe, аудит, идемпотентность."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from jev.audit import AuditLog, IdempotencyStore, scan_for_pii, state_digest
from jev.envelope import validate_envelope
from jev.guard import Guarded, is_monotone, load_policy, post_guard, precheck
from jev.scoring import Option, ScoreResult
from jev.service import DecisionService, InvalidModelResponse, ModelUnavailable

ROOT = Path(__file__).resolve().parents[3]
POLICY = load_policy(ROOT / "policies" / "decision-types.yaml")
OPTIONS = [Option("fast", "A", "Быстрый"), Option("manual", "B", "Ручной"), Option("reject", "C", "Отказ")]
STATE = {"kind": "invoice", "amount": "1250.00", "counterparty": "ACME", "flags": []}
QUESTION = "Куда маршрутизировать документ?"


class FakeBackend:
    model_id = "dec-test"
    weights_sha256 = "a" * 64

    def __init__(self, probabilities=(0.9, 0.06, 0.04), noul=0.05, fail=False, delay=0.0, bad_sum=False):
        self.probabilities = list(probabilities)
        self.noul_value = noul
        self.fail = fail
        self.delay = delay
        self.bad_sum = bad_sum
        self.calls = 0

    def score(self, state, question, options, temperature):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model down")
        probs = torch.tensor(self.probabilities, dtype=torch.float32)
        if self.bad_sum:
            probs = probs * 0.9
        return ScoreResult(
            option_ids=[o.id for o in options],
            scores=torch.log(probs.clamp_min(1e-12)),
            probabilities=probs,
            answer_positions=[[1]] * len(options),
            answer_token_ids=[[1]] * len(options),
            prompts=[""] * len(options),
            temperature=temperature,
        )

    def noul(self, state, question, result, catalog_match, temperature):
        return self.noul_value


def make_service(tmp_path, backend=None, name="audit.jsonl"):
    backend = backend or FakeBackend()
    audit = AuditLog(tmp_path / name)
    idem = IdempotencyStore(tmp_path / "idempotency.jsonl")
    return DecisionService(policy=POLICY, backend=backend, audit_log=audit, idempotency_store=idem), audit, backend


def decide(service, **kwargs):
    defaults = dict(
        decision_type="docs.route",
        state=STATE,
        question=QUESTION,
        options=OPTIONS,
        mode="shadow",
        trace_id="trace-0001",
    )
    defaults.update(kwargs)
    return service.decide(**defaults)


def test_model_called_after_policy_and_envelope_valid(tmp_path):
    service, audit, backend = make_service(tmp_path)
    envelope = decide(service)
    assert backend.calls == 1
    assert envelope["status"] == "ok"
    assert envelope["decision"] == "fast"
    assert envelope["decision_path"] == "model"
    validate_envelope(envelope)
    assert audit.verify()["valid"]


def test_policy_deny_prevents_model_call(tmp_path):
    service, audit, backend = make_service(tmp_path)
    envelope = decide(service, mode="enforce")  # pending_calibration ⇒ enforce запрещён
    assert backend.calls == 0
    assert envelope["status"] == "escalated"
    assert envelope["decision"] is None
    assert envelope["decision_path"] == "policy_only"
    assert envelope["reason_code"] == "POLICY_ENFORCE_NOT_CALIBRATED"
    validate_envelope(envelope)


def test_unknown_decision_type_is_escalated_without_model(tmp_path):
    service, _, backend = make_service(tmp_path)
    envelope = decide(service, decision_type="unknown.type")
    assert backend.calls == 0
    assert envelope["status"] == "escalated"
    assert envelope["reason_code"] == "POLICY_UNKNOWN_DECISION_TYPE"


def test_fail_safe_unavailable_has_no_permissive_outcome(tmp_path):
    service, audit, _ = make_service(tmp_path, FakeBackend(fail=True))
    envelope = decide(service)
    assert envelope["status"] == "unavailable"
    assert envelope["decision"] is None
    assert envelope["abstain"] is True
    assert envelope["reason_code"] == "MODEL_UNAVAILABLE"
    validate_envelope(envelope)
    assert audit.verify()["valid"]


def test_invalid_model_response_is_unavailable(tmp_path):
    service, _, _ = make_service(tmp_path, FakeBackend(bad_sum=True))
    envelope = decide(service)
    assert envelope["status"] == "unavailable"
    assert envelope["reason_code"] == "INVALID_MODEL_RESPONSE"
    assert envelope["decision"] is None


def test_timeout_is_unavailable(tmp_path):
    service, _, _ = make_service(tmp_path, FakeBackend(delay=0.3))
    envelope = decide(service, timeout_ms=20)
    assert envelope["status"] == "unavailable"
    assert envelope["decision"] is None


def test_guard_escalates_when_confidence_below_threshold(tmp_path):
    service, _, _ = make_service(tmp_path, FakeBackend(probabilities=(0.4, 0.35, 0.25), noul=0.05))
    envelope = decide(service)
    assert envelope["status"] == "escalated"
    assert envelope["abstain"] is True
    assert envelope["decision"] is None
    assert envelope["decision_path"] == "model+guard"
    assert envelope["reason_code"] == "CONFIDENCE_BELOW_THRESHOLD"


def test_guard_escalates_on_noul_threshold(tmp_path):
    service, _, _ = make_service(tmp_path, FakeBackend(noul=0.9))
    envelope = decide(service)
    assert envelope["status"] == "escalated"
    assert envelope["reason_code"] == "NOUL_ABOVE_THRESHOLD"


def test_guard_is_monotone_property():
    type_policy = POLICY["decision_types"]["docs.route"]
    choices = type_policy["choices"]
    import random

    rng = random.Random(0)
    for _ in range(500):
        confidence = rng.random()
        noul = rng.random()
        decision = rng.choice(choices + [None])
        abstain = rng.random() < 0.2 or decision is None
        before = Guarded(
            status="ok" if not abstain else "escalated",
            decision=None if abstain else decision,
            abstain=abstain,
            probabilities={},
            confidence=confidence,
            margin=0.1,
            noul_probability=noul,
            reason_code="MODEL_CHOICE",
            decision_path="model",
            downgraded=False,
        )
        after = post_guard(
            status=before.status,
            decision=before.decision,
            abstain=before.abstain,
            probabilities={},
            confidence=confidence,
            margin=0.1,
            noul_probability=noul,
            reason_code="MODEL_CHOICE",
            type_policy=type_policy,
            choices=choices,
        )
        assert is_monotone(before, after)
        if after.status == "ok":
            assert before.status == "ok" and before.decision == after.decision
        if after.decision is not None:
            assert before.decision == after.decision


def test_policy_precheck_evidence_required():
    check = precheck(POLICY, "intake.classify", mode="shadow", state=STATE, options=["payment", "statement"], evidence_refs=[])
    assert not check.allowed
    assert check.reason_code == "POLICY_ESCALATE"


def test_idempotency_key_returns_same_decision_and_single_audit(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    service, audit, backend = make_service(tmp_path)
    first = decide(service, idempotency_key="key-12345678")
    for _ in range(100):
        repeat = decide(service, idempotency_key="key-12345678")
        assert repeat["decision_id"] == first["decision_id"]
    assert backend.calls == 1
    assert len(audit.records()) == 1
    assert audit.verify()["valid"]


def test_audit_is_append_only_and_has_hash_chain(tmp_path):
    service, audit, _ = make_service(tmp_path)
    for i in range(5):
        decide(service, trace_id=f"trace-{i:04d}")
    result = audit.verify()
    assert result["valid"]
    assert result["records"] == 5
    records = audit.records()
    assert records[0]["prev_hash"] == "0" * 64
    for prev, current in zip(records, records[1:], strict=False):
        assert current["prev_hash"] == prev["hash"]
    assert {"seq", "prev_hash", "hash", "state_digest"} <= set(records[0])


def test_audit_does_not_contain_pii_or_content(tmp_path):
    sensitive = {
        "kind": "invoice",
        "counterparty": "Иванов Иван",
        "email": "ivan@example.com",
        "secret": "api_key=supersecret123456",
    }
    service, audit, _ = make_service(tmp_path)
    decide(service, state=sensitive)
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert not scan_for_pii(text, ["Иванов", "ivan@example.com", "supersecret123456"])
    assert state_digest(sensitive) in text


def test_audit_rejects_content_fields(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    with pytest.raises(Exception):
        audit.append({"decision_id": "x", "decision_type": "docs.route", "state": STATE})


def test_envelope_rejects_permissive_unavailable():
    from jev.envelope import EnvelopeError, unavailable_envelope

    with pytest.raises(EnvelopeError):
        unavailable_envelope(
            decision_id="00000000-0000-0000-0000-000000000000",
            decision_type="docs.route",
            reason_code="MODEL_CHOICE",
            policy_version="p-1",
            model_version="dec-test@" + "a" * 12,
            mode="shadow",
            latency_ms=1.0,
            trace_id="trace-1234",
            audit_seq=0,
        )
