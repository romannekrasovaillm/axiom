"""Детерминированная заглушка модели — только за флагом --stub-model.

Заглушка не притворяется моделью: transport_mode=stub попадает в provenance,
а сервер без артефакта и без этого флага не стартует (fail-fast).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .base import ModelBackend, ModelInfo, ModelOutput, ModelUnavailable

STUB_SHA = "0" * 12
STUB_TOKENIZER = "0" * 64

ADVICE_CATALOG = (
    "inspect",
    "orient",
    "arch_evidence",
    "implement",
    "verify",
    "document",
    "delegate",
    "ask",
    "respond",
    "decompose",
    "continue",
    "finish",
)

ADVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "inspect": ("посмотри", "изучи", "inspect", "read", "найди", "find"),
    "orient": ("сориентируй", "orient", "план", "plan", "разберись"),
    "arch_evidence": ("adb", "adr", "спайн", "spine", "архитектур", "architecture"),
    "implement": ("реализуй", "implement", "напиши", "добавь", "add", "создай"),
    "verify": ("проверь", "verify", "тест", "test", "прогон", "run tests"),
    "document": ("документируй", "document", "readme", "опиши"),
    "delegate": ("делегируй", "delegate", "subagent", "поручи"),
    "ask": ("спроси", "ask", "уточни", "clarify"),
    "decompose": ("декомпозируй", "decompose", "разбей", "план задач"),
    "continue": ("продолжай", "continue", "дальше"),
    "finish": ("заверши", "finish", "готово", "done", "итог"),
    "respond": ("ответь", "respond", "объясни", "explain"),
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zа-я0-9_]{4,}", (text or "").lower())}


class StubBackend(ModelBackend):
    def __init__(self, available: bool = True):
        self._available = available
        self.info = ModelInfo(
            model_id="jev-stub",
            version_sha=STUB_SHA,
            checkpoint_date="2026-01-01",
            data_mix_id="stub-d1-12",
            tokenizer_sha256=STUB_TOKENIZER,
            policy_version="d1-12",
            decoding={"mode": "greedy", "temperature": 0.0, "seed": 0, "max_tokens": 512},
            transport_mode="stub",
        )

    def available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    def generate(self, tool: str, inputs: dict[str, Any], context: dict[str, Any]) -> ModelOutput:
        if not self._available:
            raise ModelUnavailable("модель не загружена")
        handler = getattr(self, f"_gen_{tool}", None)
        if handler is None:
            raise ModelUnavailable(f"у заглушки нет генератора для {tool}")
        return ModelOutput(fields=handler(inputs, context), prompt_template_version="1.0")

    # --- generative ----------------------------------------------------
    def _gen_draft_adr(self, inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        title = inputs.get("title", "")
        context_text = inputs.get("context_text", "")
        decision_text = inputs.get("decision_text") or (
            "Выбран вариант, зафиксированный в контексте; альтернативы отклонены по причинам ниже."
        )
        alternatives = list(inputs.get("alternatives") or [])
        alt_lines = ["- **Status quo** — отклонён: не снимает описанную силу."]
        for alt in alternatives:
            alt_lines.append(f"- {alt} — отклонён: недостаточная выгода при текущих ограничениях.")
        refs = ", ".join(inputs.get("spine_refs") or []) or "ARCHITECTURE-SPINE.md"
        content = "\n".join(
            [
                f"# {context.get('adr_number', 'ADR-000')}: {title}",
                "",
                "## Context",
                context_text,
                "",
                "## Decision",
                decision_text,
                "",
                "## Alternatives Considered",
                *alt_lines,
                "",
                "## Consequences",
                "- Положительные: решение снимает зафиксированную силу.",
                "- Отрицательные: см. секцию Negative.",
                "",
                "## Negative",
                "- Появляется дополнительная операционная нагрузка на сопровождение.",
                "",
                "## Reversibility",
                "Решение обратимо: откат к предыдущему состоянию не требует миграции данных.",
                "",
                "## Допущения",
                "- Ограничения из контекста остаются в силе.",
                "",
                "## References",
                f"- {refs}",
                "",
            ]
        )
        return {"content_markdown": content}

    def _gen_propose_diagram_fragment(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        description = (inputs.get("description") or "").replace("\n", " ").strip()
        label = description[:60].replace('"', "'") or "Компонент"
        kind = inputs["kind"]
        if kind == "mermaid":
            fragment = (
                "flowchart TD\n"
                f'  N1["{label}"]\n'
                '  N2["Сервис"]\n'
                "  N1 --> N2\n"
            )
        else:
            fragment = json.dumps(
                {
                    "nodes": [{"id": "n1", "label": label}, {"id": "n2", "label": "Сервис"}],
                    "edges": [{"from": "n1", "to": "n2"}],
                },
                ensure_ascii=False,
                indent=2,
            )
        return {"fragment": fragment}

    # --- decision ------------------------------------------------------
    def _gen_check_architecture_constraint(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        findings = context.get("findings", [])
        rules_checked = context.get("rules_checked", 0)
        rationale = (inputs.get("decision_description") or inputs.get("diff") or "")[:160]
        return {
            "explanation": (
                f"Проверено правил: {rules_checked}; замечаний: {len(findings)}. "
                f"Rationale: {rationale} "
                "Вердикт выведен из замечаний правилами, не моделью."
            )[:600],
            "proposed_order": [f"{f['rule_id']}: {f['message']}" for f in findings][:20],
            "affected_invariants": context.get("affected_invariants", []),
            "model_disagrees_with_deterministic": False,
        }

    def _gen_classify_change_significance(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        description = inputs.get("description", "")
        diff = inputs.get("diff", "")
        text = f"{description}\n{diff}"
        evidence = []
        for trigger, keyword in context.get("trigger_hits", {}).items():
            idx = text.lower().find(keyword.lower())
            quote = text[idx: idx + min(len(keyword), 60)] if idx >= 0 else keyword
            evidence.append({"trigger": trigger, "quote": quote, "confidence": 0.9})
        return {
            "trigger_evidence": evidence[:15],
            "explanation": (
                f"Активных триггеров: {len(context.get('triggers_effective', {}))}. "
                "Маршрут вычислен по таблице порогов."
            ),
        }

    def _gen_assess_invariant_applicability(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        text = " ".join(
            [inputs.get("change_description", ""), inputs.get("diff", ""), " ".join(inputs.get("artifacts") or [])]
        )
        invariant_text = context.get("invariant_text", "")
        overlap = len(_tokens(text) & _tokens(invariant_text))
        probability = round(min(0.95, 0.35 + 0.1 * overlap), 4)
        return {
            "probability": probability,
            "noul_probability": 0.1,
            "evidence_refs": [f"overlap_tokens={overlap}", f"invariant={context.get('invariant_id', '')}"],
            "explanation": f"Пересечение с текстом инварианта: {overlap} значимых токенов.",
        }

    def _gen_score_architecture_quality(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        content = inputs.get("content") or ""
        rubric = context.get("rubric", {})
        criteria = []
        for index, (criterion_id, _weight) in enumerate(rubric.get("weights", {}).items()):
            base = 3 + ((len(content) + index) % 3) - 1
            score = max(1, min(5, base))
            criteria.append(
                {
                    "criterion_id": criterion_id,
                    "score": float(score),
                    "distribution": {str(i): 0.05 for i in range(1, 6)},
                    "confidence": 0.7,
                    "noul_probability": 0.1,
                    "abstain": False,
                    "note": "Оценка заглушки по длине артефакта.",
                }
            )
        return {"criteria": criteria, "explanation": "Оценки предложены заглушкой; итог считает код."}

    def _gen_decide_next_step(
        self, inputs: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        query = inputs.get("query", "").lower()
        scores = {name: 0.02 for name in ADVICE_CATALOG}
        for name, keywords in ADVICE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query:
                    scores[name] += 0.5
        total = sum(scores.values())
        probabilities = {name: round(value / total, 4) for name, value in scores.items()}
        ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
        top, second = ordered[0], ordered[1]
        margin = round(top[1] - second[1], 4)
        abstain = margin < 0.05
        return {
            "probabilities": probabilities,
            "confidence": top[1],
            "margin": margin,
            "noul_probability": 0.1,
            "abstain": abstain,
            "decision": None if abstain else top[0],
            "reason_code": "LOW_MARGIN" if abstain else "KEYWORD_ARGMAX",
            "advice_text": (
                "Сигналов недостаточно для совета."
                if abstain
                else f"Следующий шаг: {top[0]}."
            ),
        }
