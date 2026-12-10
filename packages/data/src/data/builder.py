"""Детерминированный билдер decision-датасета (specs/decision-example.schema.json).

Правила:
- редакция секретов и персональных данных ДО записи шардов;
- дедупликация по нормализованному хешу state+question;
- метка choice обязана токенизироваться ровно в один id в канонической форме (AD-16);
- soft_target нормируется к 1.0 ±1e-6, ключи — только option.id;
- noul-пример не имеет метки;
- сплиты режутся по family_id: одна семья не пересекает сплиты (ADR-009 D7);
- отчёт rejected_examples с причинами.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import jsonschema

SCHEMA_VERSION = "1.0"
REDACTION_VERSION = "redact-v1"
SPLITS = ("train", "calib", "test")


class BuildError(ValueError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def load_example_schema() -> dict:
    return json.loads((repo_root() / "specs" / "decision-example.schema.json").read_text(encoding="utf-8"))


_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*[^\s,;]+"), r"\1=[REDACTED]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    (re.compile(r"\+?\d[\d ()-]{9,}\d"), "[PHONE]"),
    (re.compile(r"\b[0-9a-fA-F]{32,}\b"), "[SECRET]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._-]{10,}\b"), "Bearer [REDACTED]"),
]


def redact_text(text: str) -> str:
    value = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    return value


def normalize_for_hash(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", value).strip()


def example_hash(state_text: str, question_text: str) -> str:
    payload = f"{normalize_for_hash(state_text)}||{normalize_for_hash(question_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def family_split(family_ids: Iterable[str], fractions: dict[str, float]) -> dict[str, str]:
    """Детерминированное распределение семей по сплитам с непересечением."""
    if set(fractions) != set(SPLITS):
        raise BuildError(f"нужны доли ровно для {SPLITS}")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise BuildError(f"сумма долей сплитов = {total} != 1")
    families = sorted(set(family_ids))
    if len(families) < len(SPLITS):
        raise BuildError("для трёх сплитов нужно минимум 3 семьи")
    # Детерминированный псевдослучайный порядок по хешу family_id.
    ordered = sorted(families, key=lambda f: hashlib.sha256(f.encode()).hexdigest())
    n = len(ordered)
    n_train = max(1, int(n * fractions["train"]))
    n_calib = max(1, int(n * fractions["calib"]))
    n_test = max(1, n - n_train - n_calib)
    if n_train + n_calib + n_test > n:
        n_test = max(0, n - n_train - n_calib)
        if n_test == 0:
            n_train = max(1, n_train - 1)
            n_test = 1
    assignment: dict[str, str] = {}
    for fam in ordered[:n_train]:
        assignment[fam] = "train"
    for fam in ordered[n_train : n_train + n_calib]:
        assignment[fam] = "calib"
    for fam in ordered[n_train + n_calib :]:
        assignment[fam] = "test"
    return assignment


@dataclass
class Rejected:
    example_id: str
    reason: str
    detail: str = ""


@dataclass
class BuildResult:
    examples: list[dict]
    split_of_family: dict[str, str]
    rejected: list[Rejected]
    shards: list[dict]
    manifest: dict

    @property
    def rejected_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.rejected:
            counts[item.reason] = counts.get(item.reason, 0) + 1
        return counts

    @property
    def counts_by_split(self) -> dict[str, int]:
        counts = {split: 0 for split in SPLITS}
        for example in self.examples:
            counts[example["split"]] += 1
        return counts


def _normalize_label_map(label_map: dict, canonical_form: str) -> dict:
    tokens = label_map.get("tokens")
    if not isinstance(tokens, dict) or not tokens:
        raise BuildError("label_map.tokens обязателен и непуст")
    form = label_map.get("canonical_form", canonical_form)
    if form != canonical_form:
        raise BuildError("label_map.canonical_form расходится с canonical_form билдера")
    if form not in {"bare", "leading_space", "bracketed"}:
        raise BuildError(f"недопустимая canonical_form: {form}")
    return {
        "version": str(label_map.get("version", "v1")),
        "tokens": {str(k): str(v) for k, v in tokens.items()},
        "canonical_form": form,
    }


def _tokenizer_single_token(tokenizer, text: str, form: str) -> bool:
    from slm.tokenizer import canonical_label

    ids = tokenizer.encode(canonical_label(text, form)).ids
    return len(ids) == 1


def _validate_against_schema(example: dict, schema: dict) -> None:
    jsonschema.validate(example, schema)


def _normalize_example(
    raw: dict,
    *,
    tokenizer,
    label_map: dict,
    canonical_form: str,
    schema: dict,
    source: str,
) -> tuple[dict, list[Rejected]]:
    rejected: list[Rejected] = []
    example_id = str(raw.get("example_id", ""))
    if not example_id:
        raise BuildError("example_id обязателен")
    example = redact_obj(raw)
    example["schema_version"] = str(example.get("schema_version", SCHEMA_VERSION))
    example.setdefault("split", "train")
    example["family_id"] = redact_text(str(example["family_id"]))
    question = example["question"]
    answer = example["answer"]
    options = question["options"]
    option_ids = [opt["id"] for opt in options]
    if len(set(option_ids)) != len(option_ids):
        rejected.append(Rejected(example_id, "duplicate_option_id"))
        return {}, rejected
    if not isinstance(answer, dict) or "type" not in answer:
        rejected.append(Rejected(example_id, "missing_answer_type"))
        return {}, rejected

    if answer["type"] == "choice":
        label_id = answer.get("label_id")
        if label_id is None or label_id not in option_ids:
            rejected.append(Rejected(example_id, "label_not_in_options"))
            return {}, rejected
        if label_id not in label_map["tokens"]:
            rejected.append(Rejected(example_id, "label_not_in_label_map", detail=label_id))
            return {}, rejected
        label_text = label_map["tokens"][label_id]
        try:
            single = _tokenizer_single_token(tokenizer, label_text, canonical_form)
        except Exception as exc:  # токенизатор не загружен — это не мягкое предупреждение
            raise BuildError(f"токенизатор недоступен: {exc}") from exc
        if not single:
            rejected.append(Rejected(example_id, "label_not_single_token", detail=label_text))
            return {}, rejected
        answer["noul"] = False
        soft = answer.get("soft_target")
        if soft is not None:
            if not isinstance(soft, dict) or not soft:
                rejected.append(Rejected(example_id, "soft_target_not_object"))
                return {}, rejected
            unknown = set(soft) - set(option_ids)
            if unknown:
                rejected.append(Rejected(example_id, "soft_target_unknown_option", detail=",".join(sorted(unknown))))
                return {}, rejected
            values = {k: float(v) for k, v in soft.items()}
            if any(v < 0 for v in values.values()):
                rejected.append(Rejected(example_id, "soft_target_negative"))
                return {}, rejected
            total = sum(values.values())
            if total <= 0:
                rejected.append(Rejected(example_id, "soft_target_zero_sum"))
                return {}, rejected
            answer["soft_target"] = {k: v / total for k, v in sorted(values.items())}
            if abs(sum(answer["soft_target"].values()) - 1.0) > 1e-6:
                rejected.append(Rejected(example_id, "soft_target_not_normalized"))
                return {}, rejected
    elif answer["type"] == "noul":
        if answer.get("label_id") is not None:
            rejected.append(Rejected(example_id, "noul_has_label"))
            return {}, rejected
        answer["label_id"] = None
        answer["noul"] = True
        answer.pop("soft_target", None)
    elif answer["type"] == "score":
        score = answer.get("score")
        if not isinstance(score, (int, float)) or not 0 <= float(score) <= 100:
            rejected.append(Rejected(example_id, "score_out_of_range"))
            return {}, rejected
        answer["noul"] = False
    else:
        rejected.append(Rejected(example_id, "unknown_answer_type", detail=str(answer["type"])))
        return {}, rejected

    example["label_map"] = label_map
    provenance = example.setdefault("provenance", {"source": source})
    provenance["source"] = source
    try:
        _validate_against_schema(example, schema)
    except jsonschema.ValidationError as exc:
        rejected.append(Rejected(example_id, "schema_invalid", detail=exc.message[:200]))
        return {}, rejected
    return example, rejected


@dataclass
class BuildConfig:
    out_dir: str | Path
    label_map: dict
    canonical_form: str = "bare"
    splits: dict[str, float] = field(default_factory=lambda: {"train": 0.70, "calib": 0.15, "test": 0.15})
    source: str = "synthetic"
    manifest_id: str = "dec-skeleton-v1"
    version: int = 1
    created: str = "2026-12-10"
    shard_prefix: str = "shard"


def build_decision_dataset(
    raw_examples: Iterable[dict],
    *,
    tokenizer,
    config: BuildConfig,
) -> BuildResult:
    schema = load_example_schema()
    label_map = _normalize_label_map(config.label_map, config.canonical_form)
    accepted: list[dict] = []
    rejected: list[Rejected] = []
    seen_hashes: dict[str, str] = {}
    families: set[str] = set()
    for raw in raw_examples:
        try:
            example, problems = _normalize_example(
                raw,
                tokenizer=tokenizer,
                label_map=label_map,
                canonical_form=config.canonical_form,
                schema=schema,
                source=config.source,
            )
        except BuildError as exc:
            rejected.append(Rejected(str(raw.get("example_id", "?")), "builder_error", detail=str(exc)[:200]))
            continue
        rejected.extend(problems)
        if problems:
            continue
        digest = example_hash(example["state"]["text"], example["question"]["text"])
        if digest in seen_hashes:
            rejected.append(
                Rejected(example["example_id"], "duplicate", detail=f"duplicate_of:{seen_hashes[digest]}")
            )
            continue
        seen_hashes[digest] = example["example_id"]
        families.add(example["family_id"])
        accepted.append(example)

    if not accepted:
        raise BuildError("после валидации не осталось ни одного примера")
    assignment = family_split(families, config.splits)
    for example in accepted:
        example["split"] = assignment[example["family_id"]]

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict] = []
    for split in SPLITS:
        rows = [e for e in accepted if e["split"] == split]
        path = out_dir / f"{config.shard_prefix}-{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        shards.append(
            {
                "split": split,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "records": len(rows),
                "families": sorted({e["family_id"] for e in rows}),
            }
        )

    manifest = {
        "manifest_id": config.manifest_id,
        "version": config.version,
        "created": config.created,
        "example_schema": "specs/decision-example.schema.json",
        "source": config.source,
        "label_map": label_map,
        "redaction": {"version": REDACTION_VERSION, "secrets": True, "personal_data": True},
        "dedup": {"method": "normalized_sha256", "family_overlap": 0},
        "splits": {
            "fractions": config.splits,
            "counts": {split: sum(1 for e in accepted if e["split"] == split) for split in SPLITS},
            "families": {split: sorted(f for f, s in assignment.items() if s == split) for split in SPLITS},
        },
        "shards": shards,
        "rejected_examples": len(rejected),
        "rejected_by_reason": {},
    }
    counts: dict[str, int] = {}
    for item in rejected:
        counts[item.reason] = counts.get(item.reason, 0) + 1
    manifest["rejected_by_reason"] = counts
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "rejected-report.json").write_text(
        json.dumps(
            {
                "rejected_examples": len(rejected),
                "by_reason": counts,
                "items": [r.__dict__ for r in rejected],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return BuildResult(
        examples=accepted,
        split_of_family=assignment,
        rejected=rejected,
        shards=shards,
        manifest=manifest,
    )
