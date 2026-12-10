"""Конвейер решения: policy pre-check → model → guard → конверт → аудит (AD-3, AD-4, AD-6).

Порядок неизменяем (decision-model.md §4). Модель вызывается только после разрешения
политики; любой отказ модели/таймаут/битый ответ — status=unavailable, без разрешающего
дефолта. Ответ на каждое решение пишется в append-only журнал до выдачи клиенту.
"""
from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import torch

from .audit import AuditLog, IdempotencyStore, audit_record_from_envelope
from .envelope import (
    EnvelopeError,
    build_envelope,
    make_model_version,
    new_decision_id,
    unavailable_envelope,
    validate_envelope,
)
from .guard import Guarded, post_guard, precheck
from .scoring import Option, ScoreResult, margin, score_options, top1


class ModelUnavailable(RuntimeError):
    """Модель недоступна — fail-safe путь (AD-4)."""


class InvalidModelResponse(ModelUnavailable):
    """Ответ модели не прошёл валидацию — тоже fail-safe, но другой reason_code."""


class Backend(Protocol):
    model_id: str
    weights_sha256: str

    def score(
        self, state: Any, question: str, options: Sequence[Option], temperature: float
    ) -> ScoreResult: ...

    def noul(
        self,
        state: Any,
        question: str,
        result: ScoreResult | None,
        catalog_match: float,
        temperature: float,
    ) -> float: ...


def _evidence_refs(state: Any) -> list[str]:
    """Только имена полей, без значений (AD-6: содержимое входа не уходит)."""
    if isinstance(state, dict):
        return [f"state.{k}" for k in sorted(state)]
    return []


def _trace_id(trace_id: str | None) -> str:
    value = trace_id or uuid.uuid4().hex
    if len(value) < 8:
        raise ValueError("trace_id обязан быть не короче 8 символов")
    return value


@dataclass
class DecisionOutcome:
    envelope: dict
    reason_text: str
    guard: Guarded | None


class DecisionService:
    def __init__(
        self,
        *,
        policy: dict,
        backend: Backend,
        audit_log: AuditLog,
        idempotency_store: IdempotencyStore | None = None,
    ) -> None:
        self.policy = policy
        self.backend = backend
        self.audit_log = audit_log
        self.idempotency_store = idempotency_store
        self.policy_version = str(policy["policy_version"])
        self.model_version = make_model_version(backend.model_id, backend.weights_sha256)

    def _audit(self, envelope: dict, state: Any) -> dict:
        record = audit_record_from_envelope(envelope, state)
        appended = self.audit_log.append(record)
        if appended["seq"] != envelope["audit_seq"]:
            raise RuntimeError(
                f"audit_seq конверта {envelope['audit_seq']} != seq журнала {appended['seq']}"
            )
        return appended

    def _finish(self, envelope: dict, state: Any, idempotency_key: str | None) -> dict:
        validate_envelope(envelope)
        self._audit(envelope, state)
        if idempotency_key and self.idempotency_store is not None:
            self.idempotency_store.put(idempotency_key, envelope)
        return envelope

    def decide(
        self,
        *,
        decision_type: str,
        state: Any,
        question: str,
        options: Sequence[Any],
        mode: str | None = None,
        idempotency_key: str | None = None,
        trace_id: str | None = None,
        timeout_ms: float | None = None,
    ) -> dict:
        if idempotency_key and self.idempotency_store is not None:
            cached = self.idempotency_store.get(idempotency_key)
            if cached is not None:
                return cached

        opts = [Option.coerce(o) for o in options]
        if len(opts) < 2:
            raise ValueError("нужно минимум 2 кандидата")
        effective_mode = mode or str(self.policy.get("defaults", {}).get("mode", "shadow"))
        trace = _trace_id(trace_id)
        started = time.perf_counter()

        check = precheck(
            self.policy,
            decision_type,
            mode=effective_mode,
            state=state,
            options=[o.id for o in opts],
            evidence_refs=_evidence_refs(state),
        )
        decision_id = new_decision_id(idempotency_key)
        next_seq = len(self.audit_log.records())
        prev_hash = self.audit_log.last_hash

        if not check.allowed:
            latency = (time.perf_counter() - started) * 1000.0
            envelope = build_envelope(
                decision_id=decision_id,
                decision_type=decision_type,
                status="escalated",
                decision=None,
                abstain=True,
                probabilities={},
                confidence=0.0,
                margin=0.0,
                noul_probability=1.0,
                reason_code=check.reason_code,
                evidence_refs=check.evidence_refs,
                policy_version=self.policy_version,
                model_version=self.model_version,
                decision_path="policy_only",
                mode=effective_mode,
                latency_ms=latency,
                trace_id=trace,
                audit_seq=next_seq,
                audit_prev_hash=prev_hash,
            )
            return self._finish(envelope, state, idempotency_key)

        type_policy = check.decision_type_policy or {}
        temperature = float(type_policy["thresholds"]["temperature"])
        choices = type_policy.get("choices")
        catalog_match = 1.0
        if choices is not None:
            catalog_match = 1.0 if set(o.id for o in opts) <= set(choices) else 0.0

        try:
            result = self._call_with_timeout(
                lambda: self.backend.score(state, question, opts, temperature), timeout_ms
            )
            self._validate_result(result, opts)
            noul = self._call_with_timeout(
                lambda: self.backend.noul(state, question, result, catalog_match, temperature),
                timeout_ms,
            )
            if not (0.0 <= noul <= 1.0):
                raise InvalidModelResponse("noul_probability вне [0,1]")
        except Exception as exc:  # fail-safe: любой отказ не превращается в разрешение (AD-4)
            latency = (time.perf_counter() - started) * 1000.0
            reason = "INVALID_MODEL_RESPONSE" if isinstance(exc, InvalidModelResponse) else "MODEL_UNAVAILABLE"
            envelope = unavailable_envelope(
                decision_id=decision_id,
                decision_type=decision_type,
                reason_code=reason,
                policy_version=self.policy_version,
                model_version=self.model_version,
                mode=effective_mode,
                latency_ms=latency,
                trace_id=trace,
                audit_seq=next_seq,
                evidence_refs=check.evidence_refs,
                audit_prev_hash=prev_hash,
            )
            return self._finish(envelope, state, idempotency_key)

        index, confidence = top1(result.probabilities)
        decision = result.option_ids[index]
        guard = post_guard(
            status="ok",
            decision=decision,
            abstain=False,
            probabilities=result.to_probabilities_dict(),
            confidence=confidence,
            margin=margin(result.probabilities),
            noul_probability=noul,
            reason_code="MODEL_CHOICE",
            type_policy=type_policy,
            choices=choices,
        )
        latency = (time.perf_counter() - started) * 1000.0
        envelope = build_envelope(
            decision_id=decision_id,
            decision_type=decision_type,
            status=guard.status,
            decision=guard.decision,
            abstain=guard.abstain,
            probabilities=guard.probabilities,
            confidence=guard.confidence,
            margin=guard.margin,
            noul_probability=guard.noul_probability,
            reason_code=guard.reason_code,
            evidence_refs=check.evidence_refs,
            policy_version=self.policy_version,
            model_version=self.model_version,
            decision_path=guard.decision_path,
            mode=effective_mode,
            latency_ms=latency,
            trace_id=trace,
            audit_seq=next_seq,
            audit_prev_hash=prev_hash,
            choices=choices,
        )
        return self._finish(envelope, state, idempotency_key)

    @staticmethod
    def _call_with_timeout(fn, timeout_ms: float | None):
        if timeout_ms is None:
            return fn()
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(fn)
        try:
            return future.result(timeout=timeout_ms / 1000.0)
        except FutureTimeout as exc:
            raise ModelUnavailable("таймаут модели") from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _validate_result(result: ScoreResult, opts: Sequence[Option]) -> None:
        if [o.id for o in opts] != list(result.option_ids):
            raise InvalidModelResponse("порядок/набор кандидатов в ответе модели не совпал")
        probs = result.probabilities
        if probs.numel() != len(opts) or not torch.isfinite(probs).all():
            raise InvalidModelResponse("probabilities невалидны")
        if float(probs.min()) < -1e-9 or float(probs.max()) > 1.0 + 1e-9:
            raise InvalidModelResponse("probabilities вне [0,1]")
        total = float(probs.sum())
        if abs(total - 1.0) > 1e-6:
            raise InvalidModelResponse(f"сумма probabilities={total} != 1")


class EmbeddedBackend:
    """Модель из локального артефакта (embedded, без сети; AD-11/AD-17)."""

    def __init__(
        self,
        *,
        model,
        tokenizer,
        model_id: str,
        weights_sha256: str,
        noul_head=None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.weights_sha256 = weights_sha256
        self.device = device
        self._noul_head = None
        self.noul_head = noul_head

    @property
    def noul_head(self):
        return self._noul_head

    @noul_head.setter
    def noul_head(self, head) -> None:
        if head is not None:
            head.to(self.device)
            head.eval()
        self._noul_head = head

    @classmethod
    def from_artifact(cls, artifacts_root: str | Path, model_id: str) -> "EmbeddedBackend":
        from slm.config import load_model_config, sha256_file
        from slm.model import build_model
        from slm.registry import resolve_current
        from slm.tokenizer import load_tokenizer

        from .heads import NOUL_EXTRA_DIM, NoulHead

        try:
            version_dir = resolve_current(artifacts_root, model_id)
        except Exception as exc:  # нет артефакта — fail-safe, а не дефолт
            raise ModelUnavailable(f"артефакт {model_id} отсутствует: {exc}") from exc
        manifest_path = version_dir.parent.parent / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = version_dir / "manifest.json"
        config_path = version_dir / "config.yaml"
        tokenizer_path = version_dir / "tokenizer" / "tokenizer.json"
        weights_path = version_dir / "weights.pt"
        for path in (config_path, tokenizer_path, weights_path):
            if not path.is_file():
                raise ModelUnavailable(f"в артефакте нет {path}")
        spec = load_model_config(config_path)
        tokenizer = load_tokenizer(tokenizer_path)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = build_model(spec)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        head = NoulHead(spec.d_model, NOUL_EXTRA_DIM)
        head_path = version_dir / "noul_head.pt"
        if head_path.is_file():
            head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True))
        else:
            # без обученной головы noul консервативен: смещение в сторону abstain
            torch.nn.init.constant_(head.proj.bias, 0.0)
        head.to(device).eval()
        weights_sha = sha256_file(weights_path)
        return cls(
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            weights_sha256=weights_sha,
            noul_head=head,
            device=device,
        )

    def score(
        self, state: Any, question: str, options: Sequence[Option], temperature: float
    ) -> ScoreResult:
        from .scoring import score_options

        if self.noul_head is None:
            raise ModelUnavailable("noul-голова не загружена")
        return score_options(
            state,
            question,
            options,
            model=self.model,
            tokenizer=self.tokenizer,
            temperature=temperature,
            device=self.device,
        )

    def noul(
        self,
        state: Any,
        question: str,
        result: ScoreResult | None,
        catalog_match: float,
        temperature: float,
    ) -> float:
        from .heads import noul_probability

        if self.noul_head is None:
            raise ModelUnavailable("noul-голова не загружена")
        return noul_probability(
            model=self.model,
            tokenizer=self.tokenizer,
            state=state,
            question=question,
            head=self.noul_head,
            result=result,
            catalog_match=catalog_match,
            temperature=temperature,
            device=self.device,
        )
