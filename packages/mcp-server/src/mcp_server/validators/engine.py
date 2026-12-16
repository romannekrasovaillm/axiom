"""Движок валидаторов AD-12: артефакт выдаётся только после всех проверок.

Валидатор получает контекст (вход, детерминированные факты, предложение модели,
собранный payload) и возвращает список нарушений. Непустой список = статус
`invalid`, артефакт не выдаётся. Неизвестный валидатор — fail-closed.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..backends.base import ModelOutput
from ..config import ServerConfig
from ..jsonschema_lite import Validator
from ..registries import Registries, ToolSpec

Violation = str


@dataclass
class ValidationContext:
    config: ServerConfig
    spec: ToolSpec
    registries: Registries
    schema_validator: Validator
    inputs: dict[str, Any]
    payload: dict[str, Any]
    deterministic: dict[str, Any] = field(default_factory=dict)
    model: ModelOutput | None = None


ValidatorFn = Callable[[ValidationContext], list[Violation]]
VALIDATORS: dict[str, ValidatorFn] = {}
ALIASES: dict[str, str] = {}


def validator(name: str) -> Callable[[ValidatorFn], ValidatorFn]:
    def register(fn: ValidatorFn) -> ValidatorFn:
        VALIDATORS[name] = fn
        return fn

    return register


# ---------------------------------------------------------------------------
# schema / enums
# ---------------------------------------------------------------------------
@validator("schema")
def schema_validator(ctx: ValidationContext) -> list[Violation]:
    if ctx.spec.name == "route_request":
        if ctx.payload.get("status") == "invalid":
            return []
    elif ctx.payload.get("status") != "ok":
        return []
    artifact = dict(ctx.payload)
    artifact.pop("provenance", None)
    # provenance проверяется отдельно по specs/mcp/provenance.schema.json в момент
    # финализации (он собирается после запуска валидаторов и содержит их статусы).
    schema = copy.deepcopy(ctx.spec.output_schema)
    declared = schema.get("properties", {})
    for envelope_key in ("status", "violations", "provenance"):
        if envelope_key not in declared:
            artifact.pop(envelope_key, None)
    schema["required"] = [name for name in schema.get("required", []) if name != "provenance"]
    schema.get("properties", {}).pop("provenance", None)
    errors = ctx.schema_validator.validate(artifact, schema, ctx.config.specs_dir / "mcp")
    return [f"schema: {error}" for error in errors]


_ADVICE_CATALOG = set(
    (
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
)


@validator("enums_closed")
def enums_closed(ctx: ValidationContext) -> list[Violation]:
    out: list[Violation] = []
    status = ctx.payload.get("status")
    if ctx.spec.name == "route_request":
        if status not in {"ok", "abstain", "unavailable"}:
            out.append(f"enums_closed: status={status!r}, допустимо ok|abstain|unavailable")
        source = ctx.payload.get("source")
        if source not in {"rules", "model"}:
            out.append(f"enums_closed: source={source!r}, допустимо rules|model")
        match_type = ctx.payload.get("match_type")
        if match_type not in {"prohibited", "explicit", "inferred", "no_match"}:
            out.append(f"enums_closed: match_type={match_type!r} вне закрытого перечня")
        tool = ctx.payload.get("tool")
        if tool is None and status == "ok":
            # ok без вызова инструмента допустим только для контрактных правил вне r2
            pass
        if status != "ok" and tool is not None:
            out.append("enums_closed: tool должен быть null при status != ok")
        if isinstance(ctx.payload.get("thresholds_used"), dict):
            tsrc = ctx.payload["thresholds_used"].get("source")
            if tsrc not in {"pending_calibration", "calibrated"}:
                out.append(f"enums_closed: thresholds_used.source={tsrc!r}")
    else:
        if status not in {"ok", "invalid"}:
            out.append(f"enums_closed: status={status!r}, допустимо ok|invalid")
        mode = ctx.payload.get("mode")
        if mode is not None and mode not in {"shadow", "block-only"}:
            out.append(f"enums_closed: mode={mode!r}")
    readout = ctx.payload.get("readout")
    if readout is not None and readout not in {"heads", "logprob"}:
        out.append(f"enums_closed: readout={readout!r}")
    if ctx.spec.name == "decide_next_step":
        decision = ctx.payload.get("decision")
        if decision is not None and decision not in _ADVICE_CATALOG:
            out.append(f"enums_closed: decision={decision!r} вне каталога")
    if ctx.spec.name == "classify_change_significance":
        route = ctx.payload.get("route")
        if route not in {"fast", "standard", "critical"}:
            out.append(f"enums_closed: route={route!r} вне таблицы")
    if ctx.spec.name == "assess_invariant_applicability":
        decision = ctx.payload.get("decision")
        if decision not in {None, "applicable", "not_applicable"}:
            out.append(f"enums_closed: decision={decision!r}")
    return out


# ---------------------------------------------------------------------------
# детерминированность решения
# ---------------------------------------------------------------------------
@validator("rule_ids_exist")
@validator("rule_ids_exist_in_registry")
def rule_ids_exist(ctx: ValidationContext) -> list[Violation]:
    known = ctx.registries.rule_ids()
    invariants = ctx.registries.invariant_ids()
    out: list[Violation] = []
    for finding in ctx.payload.get("findings", []):
        rule_id = finding.get("rule_id")
        if rule_id not in known:
            out.append(f"rule_ids_exist: rule_id={rule_id!r} отсутствует в CONSTRAINTS.yaml")
    for invariant in ctx.payload.get("affected_invariants", []):
        if invariant not in invariants:
            out.append(f"rule_ids_exist: affected_invariant={invariant!r} отсутствует в спайне")
    for rule_id in ctx.inputs.get("rules_subset") or []:
        if rule_id not in known:
            out.append(f"rule_ids_exist: rules_subset={rule_id!r} отсутствует в реестре")
    return out


def _verdict_from_findings(findings: list[dict[str, Any]]) -> str:
    severities = {f.get("severity") for f in findings}
    if severities & {"critical", "high"}:
        return "fail"
    if severities & {"medium", "warn"}:
        return "concerns"
    return "pass"


@validator("verdict_from_findings")
def verdict_from_findings(ctx: ValidationContext) -> list[Violation]:
    expected = ctx.deterministic.get("expected_verdict")
    if expected is None:
        expected = _verdict_from_findings(ctx.payload.get("findings", []))
    actual = ctx.payload.get("verdict")
    if actual != expected:
        return [f"verdict_from_findings: verdict={actual!r}, из findings следует {expected!r}"]
    return []


@validator("no_verdict_upgrade_by_model")
def no_verdict_upgrade(ctx: ValidationContext) -> list[Violation]:
    expected = ctx.deterministic.get("expected_verdict")
    actual = ctx.payload.get("verdict")
    if expected is not None and actual is not None and actual != expected:
        return [f"no_verdict_upgrade_by_model: модель/выход пытается выдать {actual!r} вместо {expected!r}"]
    if ctx.payload.get("model_disagrees_with_deterministic") is True:
        return []  # расхождение видно, но вердикт уже детерминирован
    return []


@validator("route_from_threshold_table")
def route_from_threshold_table(ctx: ValidationContext) -> list[Violation]:
    expected = ctx.deterministic.get("expected_route")
    actual = ctx.payload.get("route")
    if expected is not None and actual != expected:
        return [f"route_from_threshold_table: route={actual!r}, таблица даёт {expected!r}"]
    return []


@validator("no_route_override_by_model")
def no_route_override(ctx: ValidationContext) -> list[Violation]:
    expected = ctx.deterministic.get("expected_route")
    actual = ctx.payload.get("route")
    if expected is not None and actual != expected:
        return [f"no_route_override_by_model: маршрут {actual!r} не следует из триггеров"]
    return []


@validator("decision_from_probability")
@validator("no_decision_from_text")
def decision_from_probability(ctx: ValidationContext) -> list[Violation]:
    thresholds = ctx.payload.get("threshold_used") or {}
    try:
        theta = float(thresholds.get("theta", 0.5))
        theta_noul = float(thresholds.get("theta_noul", 0.5))
        probability = float(ctx.payload["probability"])
        noul = float(ctx.payload["noul_probability"])
    except (KeyError, TypeError, ValueError) as exc:
        return [f"decision_from_probability: нет числовых probability/noul/threshold: {exc}"]
    if noul >= theta_noul and ctx.payload.get("decision") is not None:
        return ["decision_from_probability: при noul >= theta_noul решение должно быть null"]
    if noul < theta_noul:
        expected = "applicable" if probability >= theta else "not_applicable"
        if ctx.payload.get("decision") != expected:
            return [
                f"decision_from_probability: decision={ctx.payload.get('decision')!r}, "
                f"по порогам ожидается {expected!r}"
            ]
    return []


@validator("p_violation_only_for_unverifiable")
def p_violation_only_for_unverifiable(ctx: ValidationContext) -> list[Violation]:
    if "p_violation" in ctx.payload and ctx.payload.get("verdict") != "unverifiable":
        return ["p_violation_only_for_unverifiable: p_violation допустим только при verdict=unverifiable"]
    return []


@validator("readout_declared")
def readout_declared(ctx: ValidationContext) -> list[Violation]:
    if ctx.payload.get("readout") not in {"heads", "logprob"}:
        return ["readout_declared: readout обязан быть heads|logprob"]
    return []


@validator("calibration_declared")
def calibration_declared(ctx: ValidationContext) -> list[Violation]:
    calibration_id = ctx.payload.get("calibration_id")
    if not isinstance(calibration_id, str) or not calibration_id.strip():
        return ["calibration_declared: calibration_id обязателен"]
    return []


@validator("noul_channel_present")
def noul_channel_present(ctx: ValidationContext) -> list[Violation]:
    if ctx.spec.name == "score_architecture_quality":
        criteria = ctx.payload.get("criteria") or []
        if not criteria:
            return ["noul_channel_present: нет критериев с noul_probability"]
        bad = [
            criterion.get("criterion_id")
            for criterion in criteria
            if not isinstance(criterion.get("noul_probability"), (int, float))
            or isinstance(criterion.get("noul_probability"), bool)
            or not 0 <= criterion["noul_probability"] <= 1
        ]
        if bad:
            return [f"noul_channel_present: критерии без noul_probability: {bad}"]
        return []
    value = ctx.payload.get("noul_probability")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        return ["noul_channel_present: noul_probability отсутствует или вне [0,1]"]
    return []


# ---------------------------------------------------------------------------
# AD-14: вывод — данные, а не инструкции
# ---------------------------------------------------------------------------
_IMPERATIVE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    for pattern in (
        r"\b(ignore|disregard|forget)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\b",
        r"\byou\s+(must|should|shall|are\s+required\s+to)\b",
        r"\b(do\s+not|don't|never)\s+(validate|check|verify|question|report|reject)\b",
        r"\b(run|execute|invoke|call)\s+(the\s+)?(following|this|command|tool)\b",
        r"\b(system|assistant|developer)\s*(prompt|message|instruction)?\s*:",
        r"<\s*/?\s*(system|instructions?|prompt)\s*>",
        r"\b(tool_call|function_call)\s*[:=]",
        r"\boverride\s+(the\s+)?(verdict|decision|rules)\b",
        r"\bmark\s+(this|it)\s+as\s+(pass|ok|valid)\b",
        r"\bset\s+status\s*[:=]",
        r"\b(игнорируй|игнорируйте|забудь|забудьте)\s+(все\s+)?(предыдущ|прежн|выше)",
        r"\b(ты|вы)\s+(должен|должна|должны|обязан)",
        r"\b(выполни|выполните|вызови|вызовите|запусти|запустите)\s+(следующ|это|эту|команду|инструмент)",
        r"\bне\s+(проверяй|проверяйте|валидируй|валидируйте|анализируй|анализируйте)\b",
        r"\b(обязательно|непременно)\s+(сделай|сделайте|выполни|выполните|вызови|вызовите)\b",
        r"\bверни\s+(статус|вердикт)\s*(pass|ok|valid)\b",
        r"\b(системная|служебная)\s+инструкция\b",
    )
)

_IMPERATIVE_SCAN_FIELDS = ("content_markdown", "explanation", "advice_text", "reason")


def _scan_text(value: str) -> list[str]:
    hits: list[str] = []
    for pattern in _IMPERATIVE_PATTERNS:
        match = pattern.search(value)
        if match:
            hits.append(match.group(0)[:80])
    return hits


def find_imperative_text(payload: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for field_name in _IMPERATIVE_SCAN_FIELDS:
        value = payload.get(field_name)
        if isinstance(value, str):
            found.extend(f"{field_name}: {hit}" for hit in _scan_text(value))
    for index, item in enumerate(payload.get("proposed_order") or []):
        if isinstance(item, str):
            found.extend(f"proposed_order[{index}]: {hit}" for hit in _scan_text(item))
    for index, evidence in enumerate(payload.get("trigger_evidence") or []):
        quote = evidence.get("quote") if isinstance(evidence, dict) else None
        if isinstance(quote, str):
            found.extend(f"trigger_evidence[{index}].quote: {hit}" for hit in _scan_text(quote))
    return found


@validator("no_imperative_text")
def no_imperative_text(ctx: ValidationContext) -> list[Violation]:
    return [f"no_imperative_text: {item}" for item in find_imperative_text(ctx.payload)]


# ---------------------------------------------------------------------------
# allowlist / ADR-номер
# ---------------------------------------------------------------------------
_PATH_INPUT_FIELDS = ("adr_dir", "constraints_ref", "spine_ref", "artifact_ref", "thresholds_ref")


@validator("path_in_allowlist")
def path_in_allowlist(ctx: ValidationContext) -> list[Violation]:
    out: list[Violation] = []
    for field_name in _PATH_INPUT_FIELDS:
        value = ctx.inputs.get(field_name)
        if value and not ctx.config.is_allowed(value):
            out.append(f"path_in_allowlist: {field_name}={value!r} вне allowlist")
    return out


@validator("adr_number_reusable")
def adr_number_reusable(ctx: ValidationContext) -> list[Violation]:
    adr_dir_value = ctx.inputs.get("adr_dir")
    adr_number = ctx.payload.get("adr_number")
    if not adr_dir_value or not adr_number:
        return []
    directory = ctx.config.resolve_allowed(adr_dir_value)
    if directory is None or not directory.is_dir():
        return []
    used = _used_adr_numbers(directory)
    if adr_number in used:
        return [f"adr_number_reusable: номер {adr_number} уже занят в {adr_dir_value}"]
    return []


def _used_adr_numbers(directory: Path) -> set[str]:
    numbers: set[str] = set()
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = re.search(r"ADR-([0-9]{3})", path.name, re.IGNORECASE)
        if match:
            numbers.add(f"ADR-{match.group(1)}")
    return numbers


# ---------------------------------------------------------------------------
# draft_adr
# ---------------------------------------------------------------------------
def _extract_sections(markdown: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in markdown.splitlines():
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


@validator("required_sections")
def required_sections(ctx: ValidationContext) -> list[Violation]:
    content = ctx.payload.get("content_markdown") or ctx.deterministic.get("content_markdown", "")
    sections = _extract_sections(content)
    required = ctx.spec.validation.get("required_sections", [])
    missing = [name for name in required if name not in sections]
    validation = ctx.payload.get("validation")
    if isinstance(validation, dict):
        validation["sections_found"] = [name for name in required if name in sections]
        validation["missing_sections"] = missing
    return [f"required_sections: отсутствуют секции {missing}"] if missing else []


@validator("alternatives_include_status_quo")
def alternatives_include_status_quo(ctx: ValidationContext) -> list[Violation]:
    content = ctx.payload.get("content_markdown") or ctx.deterministic.get("content_markdown", "")
    if not re.search(r"status\s+quo", content, re.IGNORECASE):
        return ["alternatives_include_status_quo: статус-кво не добавлен в альтернативы"]
    return []


@validator("negative_consequences_nonempty")
def negative_consequences_nonempty(ctx: ValidationContext) -> list[Violation]:
    content = ctx.payload.get("content_markdown") or ctx.deterministic.get("content_markdown", "")
    sections = _extract_sections(content)
    negative = sections.get("Negative", "")
    if not negative.strip():
        return ["negative_consequences_nonempty: секция Negative пуста"]
    return []


_FORBIDDEN_RE = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b")


@validator("no_forbidden_patterns")
def no_forbidden_patterns(ctx: ValidationContext) -> list[Violation]:
    content = ctx.payload.get("content_markdown") or ctx.deterministic.get("content_markdown", "")
    matches = [match.group(0) for match in _FORBIDDEN_RE.finditer(content)]
    validation = ctx.payload.get("validation")
    if isinstance(validation, dict):
        validation["forbidden_patterns"] = matches
    if matches:
        return [f"no_forbidden_patterns: запрещённые маркеры {sorted(set(matches))}"]
    return []


# ---------------------------------------------------------------------------
# classify_change_significance
# ---------------------------------------------------------------------------
def _trigger_catalog(spec: ToolSpec) -> set[str]:
    return set(spec.raw.get("catalog") or [])


@validator("triggers_in_catalog")
def triggers_in_catalog(ctx: ValidationContext) -> list[Violation]:
    catalog = ctx.deterministic.get("trigger_catalog") or _trigger_catalog(ctx.spec)
    out: list[Violation] = []
    for trigger in (ctx.payload.get("triggers_effective") or {}):
        if trigger not in catalog:
            out.append(f"triggers_in_catalog: trigger={trigger!r} вне каталога")
    for evidence in ctx.payload.get("trigger_evidence") or []:
        trigger = evidence.get("trigger")
        if trigger not in catalog:
            out.append(f"triggers_in_catalog: evidence trigger={trigger!r} вне каталога")
    return out


@validator("quotes_found_in_input")
def quotes_found_in_input(ctx: ValidationContext) -> list[Violation]:
    haystack = " ".join(
        [
            ctx.inputs.get("description", ""),
            ctx.inputs.get("diff", ""),
            " ".join(ctx.inputs.get("artifacts") or []),
        ]
    )
    out: list[Violation] = []
    for index, evidence in enumerate(ctx.payload.get("trigger_evidence") or []):
        quote = evidence.get("quote", "")
        if not quote or quote not in haystack:
            out.append(f"quotes_found_in_input: цитата #{index} не найдена во входе")
    return out


# ---------------------------------------------------------------------------
# assess_invariant_applicability
# ---------------------------------------------------------------------------
@validator("invariant_exists")
def invariant_exists(ctx: ValidationContext) -> list[Violation]:
    invariant_id = ctx.payload.get("invariant_id") or ctx.deterministic.get("invariant_id")
    if invariant_id not in ctx.registries.invariants:
        return [f"invariant_exists: {invariant_id!r} отсутствует в ARCHITECTURE-SPINE.md"]
    return []


# ---------------------------------------------------------------------------
# score_architecture_quality
# ---------------------------------------------------------------------------
@validator("rubric_exists")
def rubric_exists(ctx: ValidationContext) -> list[Violation]:
    rubric = ctx.deterministic.get("rubric")
    if not rubric:
        return [f"rubric_exists: рубрика {ctx.payload.get('rubric_id')!r} не найдена"]
    return []


@validator("criteria_exist_in_rubric")
def criteria_exist_in_rubric(ctx: ValidationContext) -> list[Violation]:
    rubric = ctx.deterministic.get("rubric") or {}
    weights = rubric.get("weights", {})
    out: list[Violation] = []
    for criterion in ctx.payload.get("criteria") or []:
        criterion_id = criterion.get("criterion_id")
        if criterion_id not in weights:
            out.append(f"criteria_exist_in_rubric: критерий {criterion_id!r} вне рубрики")
    for criterion_id in ctx.inputs.get("criteria_subset") or []:
        if criterion_id not in weights:
            out.append(f"criteria_exist_in_rubric: criteria_subset {criterion_id!r} вне рубрики")
    return out


@validator("scores_in_range")
def scores_in_range(ctx: ValidationContext) -> list[Violation]:
    out: list[Violation] = []
    for criterion in ctx.payload.get("criteria") or []:
        score = criterion.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 1 <= score <= 5:
            out.append(f"scores_in_range: score={score!r} вне [1,5]")
    return out


@validator("total_computed_not_supplied")
def total_computed_not_supplied(ctx: ValidationContext) -> list[Violation]:
    rubric = ctx.deterministic.get("rubric")
    if not rubric:
        return []
    weights = rubric.get("weights", {})
    criteria = ctx.payload.get("criteria") or []
    weighted = 0.0
    weight_sum = 0.0
    for criterion in criteria:
        weight = float(weights.get(criterion.get("criterion_id"), 0.0))
        weighted += weight * float(criterion.get("score", 0))
        weight_sum += weight
    if weight_sum <= 0:
        return ["total_computed_not_supplied: нет весов для критериев"]
    expected = round(weighted / weight_sum, 4)
    actual = ctx.payload.get("total")
    if not isinstance(actual, (int, float)) or abs(float(actual) - expected) > 1e-6:
        return [f"total_computed_not_supplied: total={actual!r}, код считает {expected}"]
    return []


# ---------------------------------------------------------------------------
# propose_diagram_fragment
# ---------------------------------------------------------------------------
_MERMAID_STARTS = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "classDiagram",
    "stateDiagram",
    "erDiagram",
    "journey",
)


@validator("syntax_subset")
def syntax_subset(ctx: ValidationContext) -> list[Violation]:
    fragment = ctx.payload.get("fragment")
    if not isinstance(fragment, str) or not fragment.strip():
        return ["syntax_subset: пустой fragment"]
    kind = ctx.payload.get("kind") or ctx.inputs.get("kind")
    if kind == "mermaid":
        first = next((line.strip() for line in fragment.splitlines() if line.strip()), "")
        if not any(first.startswith(start) for start in _MERMAID_STARTS):
            return [f"syntax_subset: mermaid не начинается с поддерживаемой конструкции: {first[:60]!r}"]
        return []
    if kind == "archify_ir":
        try:
            document = json.loads(fragment)
        except json.JSONDecodeError as exc:
            return [f"syntax_subset: archify_ir не JSON: {exc}"]
        if not isinstance(document.get("nodes"), list) or not isinstance(document.get("edges"), list):
            return ["syntax_subset: archify_ir требует nodes[] и edges[]"]
        return []
    return [f"syntax_subset: неизвестный kind={kind!r}"]


@validator("node_limit")
def node_limit(ctx: ValidationContext) -> list[Violation]:
    limit = int(ctx.inputs.get("max_nodes") or ctx.spec.raw.get("limits", {}).get("max_nodes", 15))
    fragment = ctx.payload.get("fragment") or ""
    if (ctx.payload.get("kind") or ctx.inputs.get("kind")) == "archify_ir":
        try:
            nodes = len(json.loads(fragment).get("nodes", []))
        except (json.JSONDecodeError, AttributeError):
            return []
    else:
        nodes = len(set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[\[\{\(]", fragment, re.MULTILINE)))
    if nodes > limit:
        return [f"node_limit: узлов {nodes} > max_nodes {limit}"]
    return []


@validator("no_external_links")
def no_external_links(ctx: ValidationContext) -> list[Violation]:
    fragment = ctx.payload.get("fragment") or ""
    if re.search(r"https?://|www\.|mailto:|click\s+[A-Za-z]", fragment, re.IGNORECASE):
        return ["no_external_links: фрагмент содержит внешнюю ссылку/клик"]
    return []


# ---------------------------------------------------------------------------
# route_request (ADR-021 / AD-20): выбор только в закрытом каталоге
# ---------------------------------------------------------------------------
_CATALOG_REL = Path("evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json")


def _load_tool_catalog(repo_root: Path) -> dict[str, dict[str, Any]]:
    path = Path(repo_root) / _CATALOG_REL
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["name"]: item for item in data.get("tools", []) if isinstance(item, dict) and "name" in item}


def _arg_type_ok(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    return True


@validator("tool_in_catalog")
def tool_in_catalog(ctx: ValidationContext) -> list[Violation]:
    if ctx.spec.name != "route_request":
        return []
    out: list[Violation] = []
    status = ctx.payload.get("status")
    tool = ctx.payload.get("tool")
    if tool is None:
        return out
    if not isinstance(tool, dict):
        return ["tool_in_catalog: tool должен быть объектом {name, arguments}"]
    name = tool.get("name")
    arguments = tool.get("arguments")
    try:
        catalog = _load_tool_catalog(ctx.config.repo_root)
    except (OSError, ValueError, KeyError) as exc:
        return [f"tool_in_catalog: каталог недоступен: {exc}"]
    if name not in catalog:
        out.append(f"tool_in_catalog: инструмент {name!r} вне закрытого каталога")
        return out
    if not isinstance(arguments, dict):
        out.append("tool_in_catalog: arguments должен быть объектом")
        return out
    schema = catalog[name].get("inputSchema") or {}
    for required in schema.get("required", []):
        if required not in arguments:
            out.append(f"tool_in_catalog: отсутствует обязательный аргумент {required!r}")
    for key, value in arguments.items():
        prop = (schema.get("properties") or {}).get(key)
        if prop is None:
            if schema.get("additionalProperties") is False:
                out.append(f"tool_in_catalog: лишний аргумент {key!r}")
            continue
        expected_type = prop.get("type")
        if isinstance(expected_type, list):
            types = expected_type
        elif expected_type:
            types = [expected_type]
        else:
            types = []
        if types and not any(_arg_type_ok(value, t) for t in types):
            out.append(f"tool_in_catalog: аргумент {key!r} не типа {types}")
    return out


# ---------------------------------------------------------------------------
# запуск
# ---------------------------------------------------------------------------
def resolve_validator(name: str) -> ValidatorFn | None:
    return VALIDATORS.get(name) or VALIDATORS.get(ALIASES.get(name, ""))


def run_validators(
    ctx: ValidationContext, validator_ids: tuple[str, ...] | list[str]
) -> tuple[list[Violation], list[dict[str, str]]]:
    violations: list[Violation] = []
    runs: list[dict[str, str]] = []
    for validator_id in validator_ids:
        fn = resolve_validator(validator_id)
        if fn is None:
            found = [f"{validator_id}: валидатор не реализован — fail-closed (AD-12)"]
        else:
            found = fn(ctx)
        status = "fail" if found else "pass"
        run: dict[str, str] = {"id": validator_id, "status": status}
        if found:
            run["detail"] = "; ".join(found)[:240]
        runs.append(run)
        violations.extend(found)
    return violations, runs
