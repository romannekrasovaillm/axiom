"""Проверка черновика контракта роли R5 (``axiom/role-sft-v2-r5``) — линия W4-2 волны 4.

Что проверяется (всё — stdlib, без внешних зависимостей, без сети, GPU и модели):

* черновик схемы ``docs/specs/role-sft-v2-r5.schema.json`` объявляет ровно те поля
  записи, что перечислены в миссии §2 (``role``, ``input``, ``output``, ``meta.*``);
* пример записи ``tools/tests/fixtures/r5_role_sft_v2_r5.example.json`` валиден
  **собственной проверкой** — мини-валидатором подмножества JSON Schema 2020-12,
  реализованным здесь; множество ключей схемы сверяется с множеством ключей, которые
  валидатор понимает (иначе неизвестный ключ был бы молча проигнорирован);
* мутанты примера (≥20) отвергаются — каждый по своему пути;
* пример удовлетворяет семантике спеки H16: ID в порядке первого появления, пары
  (ID, значение) в одной строке, нормализованные значения, бюджет длины, отсутствие
  выдуманных ID и фактов, детерминизм (sha256 файла запиннен);
* спека H16 повторяет пороги миссии §3 и блок API оракула дословно, содержит §1–§7,
  называет источник / оракул / сплит / остановки и помечает бюджет длины как
  предложение владельцу;
* черновик ADR содержит обязательные секции (Context / Decision / Alternatives
  Considered / Negative / Reversibility), статус Proposed и лежит вне ``docs/adr/``;
* гигиена артефактов: нет слов-заглушек (C-007) и абсолютных домашних путей.

Если установлен ``jsonschema`` — дополнительный контроль тем же набором примеров
(сверка мини-валидатора с эталонной реализацией). Если существует
``tools/r5_oracle.py`` (линия W4-1) — сверка примера с оракулом; пока модуля нет,
тест пропускается с причиной, а не падает: линия W4-2 зависит от W4-1 только через
текст миссии.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent

SCHEMA_PATH = REPO_ROOT / "docs/specs/role-sft-v2-r5.schema.json"
SPEC_PATH = REPO_ROOT / "docs/specs/HANDOFF-H16-R5-ROLE-DATA.ru.md"
ADR_DRAFT_PATH = REPO_ROOT / "docs/reviews/ADR-DRAFT-R5-role-sft-v2.ru.md"
REPORT_PATH = REPO_ROOT / "docs/reviews/W4-R5-SPEC.ru.md"
EXAMPLE_PATH = TOOLS_DIR / "tests/fixtures/r5_role_sft_v2_r5.example.json"
MISSION_PATH = REPO_ROOT / ".arch/swarm/MISSION-2026-12-01-r5.md"
ORACLE_PATH = TOOLS_DIR / "r5_oracle.py"

#: sha256 файла-примера: пример меняется только вместе с этим пином.
EXAMPLE_SHA256 = "dde249488f9d92d1279bcbe6c2c40cef011f5ae02c95d7008da8abc2c727172f"

ROLE_CONTRACT = "axiom/role-sft-v2-r5"
ORACLE_NAME = "id_fact_coverage"
ORACLE_SCHEMA = "axiom/r5-oracle/v1"
INPUT_MAX_CHARS = 12000  # ≤3K токенов по конвенции len/4
OUTPUT_MAX_CHARS = 1200  # верхняя граница length_budget

#: Пороги миссии §3 — каноническая копия; спека обязана содержать их дословно.
VERBATIM_THRESHOLDS = (
    "Приёмка роли: `id_coverage ≥ 0.90`, `facts_coverage ≥ 0.80`, `invented_ids = 0`, "
    "`invented_facts = 0`, `n ≥ 100` (EVAL-HYGIENE §4.1), победа над базой **> 2 SE** "
    "(Wilson 95 %) — или честная строка «неразличимо/хуже» (`win_over_baseline: not_won`). "
    "Подмена «измерили базу против базы» запрещена.",
    "База «без модели» — детерминированный экстрактор: все ID источника + числа при них, "
    "обрезка по бюджету. Сильна по покрытию, поэтому модель обязана доказать победу, а не "
    "пройти абсолютный порог.",
    "Детерминизм замера: два прогона подряд → одинаковый sha256 jsonl и одинаковые числа.",
    "Каждая цифра в отчёте — с командой и кодом возврата. Нет команды — нет числа.",
)

ORACLE_API_NAMES = (
    "key_ids",
    "facts",
    "coverage",
    "facts_coverage",
    "invented",
    "length_budget",
    "verdict",
    "selftest",
)

# ---------------------------------------------------------------------------
# Мини-валидатор подмножества JSON Schema 2020-12 (только то, что нужно черновику).
# ---------------------------------------------------------------------------

_SUPPORTED_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "$ref",
        "title",
        "description",
        "type",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "pattern",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "uniqueItems",
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
    }
)
_SIMPLE_TYPES = {"string": str, "object": dict, "array": list, "boolean": bool, "null": type(None)}


def _type_ok(value: Any, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    cls = _SIMPLE_TYPES.get(name)
    return cls is not None and isinstance(value, cls)


def _resolve_ref(ref: str, root: dict) -> dict:
    if not ref.startswith("#/$defs/"):
        raise ValueError(f"mini-validator understands only '#/$defs/…' refs, got {ref!r}")
    target: Any = root
    for part in ref[2:].split("/"):
        target = target[part]
    return target


def validate(schema: dict, instance: Any, root: dict | None = None, path: str = "$") -> list[str]:
    """Вернуть список ошибок (пустой — запись валидна)."""
    if root is None:
        root = schema
    errors: list[str] = []
    if "$ref" in schema:
        errors.extend(validate(_resolve_ref(schema["$ref"], root), instance, root, path))
        schema = {key: value for key, value in schema.items() if key != "$ref"}
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(instance, name) for name in names):
            errors.append(f"{path}: expected type {'|'.join(names)}, got {type(instance).__name__}")
            return errors
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum {schema['enum']!r}")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: {instance!r} != const {schema['const']!r}")
    if isinstance(instance, str):
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: {instance!r} does not match {schema['pattern']!r}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength={schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: longer than maxLength={schema['maxLength']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance!r} < minimum={schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance!r} > maximum={schema['maximum']}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing required {key!r}")
        properties = schema.get("properties", {})
        for key, value in instance.items():
            if key in properties:
                errors.extend(validate(properties[key], value, root, f"{path}.{key}"))
            elif schema.get("additionalProperties", True) is False:
                errors.append(f"{path}: additional property {key!r} is not allowed")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: fewer than minItems={schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: more than maxItems={schema['maxItems']}")
        if schema.get("uniqueItems"):
            seen: list[str] = []
            for item in instance:
                key = json.dumps(item, sort_keys=True, ensure_ascii=False)
                if key in seen:
                    errors.append(f"{path}: items are not unique ({key})")
                    break
                seen.append(key)
        if "items" in schema:
            for index, item in enumerate(instance):
                errors.extend(validate(schema["items"], item, root, f"{path}[{index}]"))
    for sub in schema.get("allOf", []):
        errors.extend(validate(sub, instance, root, path))
    if "anyOf" in schema and not any(not validate(sub, instance, root, path) for sub in schema["anyOf"]):
        errors.append(f"{path}: no variant of anyOf matched")
    if "oneOf" in schema:
        matched = sum(1 for sub in schema["oneOf"] if not validate(sub, instance, root, path))
        if matched != 1:
            errors.append(f"{path}: oneOf matched {matched} variants, expected exactly 1")
    if "not" in schema and not validate(schema["not"], instance, root, path):
        errors.append(f"{path}: must not match the 'not' schema")
    if "if" in schema:
        branch = "then" if not validate(schema["if"], instance, root, path) else "else"
        if branch in schema:
            errors.extend(validate(schema[branch], instance, root, path))
    return errors


def _walk_keywords(node: Any):
    """Все ключи схемы; внутри ``properties``/``$defs`` имена — не ключевые слова."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            if key in ("properties", "$defs") and isinstance(value, dict):
                for sub in value.values():
                    yield from _walk_keywords(sub)
            else:
                yield from _walk_keywords(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_keywords(item)


# ---------------------------------------------------------------------------
# Семантика спеки H16 §5 (зеркало для примера; оракул — отдельный модуль W4-1).
# ---------------------------------------------------------------------------

ID_RE = re.compile(r"(?<!\w)(ADR|NFR|CMP|CL|C|AD|S)-[0-9]{1,4}(?!\w)")
NUM_RE = re.compile(r"[−-]?[0-9]+(?:[.,][0-9]+)?\s?%?")


def _normalize(value: str) -> str:
    return value.replace(" ", "").replace(",", ".").replace("−", "-")


def _key_ids(text: str) -> list[str]:
    out: list[str] = []
    for match in ID_RE.finditer(text):
        if match.group(0) not in out:
            out.append(match.group(0))
    return out


def _facts(text: str) -> list[dict]:
    """Пары (ID, значение) одной строки; цифры самого ID значением не являются.

    Сопоставление — предложение спеки H16 §5.1 п.3: ID ↔ первое число после него и до
    следующего ID в строке; ID без числа — не факт.
    """
    out: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        matches = list(ID_RE.finditer(line))
        for index, match in enumerate(matches):
            tail = line[match.end():]
            window = tail if index + 1 >= len(matches) else tail[: matches[index + 1].start() - match.end()]
            number = NUM_RE.search(window)
            if number:
                out.append({"id": match.group(0), "value": _normalize(number.group(0)), "line": lineno})
    return out


def _length_budget(source: str) -> int:
    return max(400, min(1200, round(0.3 * len(source))))


def _set_path(record: dict, path: tuple[str | int, ...], value: Any) -> None:
    target: Any = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def _del_path(record: dict, path: tuple[str | int, ...]) -> None:
    target: Any = record
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]


#: Строка, которую гигиена артефактов запрещает как абсолютный домашний путь.
#: Собрана из частей, чтобы сам тест её не содержал.
_HOME_PREFIX = "/" + "home/"


@pytest.fixture(scope="module")
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def _mutants(example: dict) -> list[tuple[str, Callable[[dict], None], str]]:
    """(имя, мутация, ожидаемый фрагмент пути ошибки)."""
    ids = example["meta"]["expected"]["source_ids"]
    return [
        ("role-not-r5", lambda r: _set_path(r, ("role",), "R9"), "$.role"),
        ("v1-contract", lambda r: _set_path(r, ("meta", "role_contract"), "axiom/role-sft-v1"), "$.meta.role_contract"),
        ("oracle-keyword-baseline", lambda r: _set_path(r, ("meta", "oracle"), "keyword_baseline"), "$.meta.oracle"),
        ("oracle-schema-unpinned", lambda r: _set_path(r, ("meta", "oracle_schema"), "axiom/r5-oracle/v2"), "$.meta.oracle_schema"),
        ("expected-missing", lambda r: _del_path(r, ("meta", "expected")), "$.meta: missing required 'expected'"),
        ("facts-missing", lambda r: _del_path(r, ("meta", "expected", "facts")), "$.meta.expected: missing required 'facts'"),
        ("split-test", lambda r: _set_path(r, ("meta", "split"), "test"), "$.meta.split"),
        ("meta-extra-field", lambda r: _set_path(r, ("meta", "extra"), 1), "$.meta: additional property 'extra'"),
        ("top-extra-field", lambda r: _set_path(r, ("extra",), 1), "$: additional property 'extra'"),
        ("fact-extra-field", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "extra"), 1), "$.meta.expected.facts[0]: additional property 'extra'"),
        ("source-absolute-path", lambda r: _set_path(r, ("meta", "source"), _HOME_PREFIX + "user/repo/evidence/facts/S-036.jsonl:12"), "$.meta.source"),
        ("source-without-line", lambda r: _set_path(r, ("meta", "source"), "evidence/facts/S-036.jsonl"), "$.meta.source"),
        ("input-too-long", lambda r: _set_path(r, ("input",), "x" * (INPUT_MAX_CHARS + 1)), "$.input"),
        ("input-empty", lambda r: _set_path(r, ("input",), ""), "$.input"),
        ("output-empty", lambda r: _set_path(r, ("output",), ""), "$.output"),
        ("output-over-budget-cap", lambda r: _set_path(r, ("output",), "x" * (OUTPUT_MAX_CHARS + 1)), "$.output"),
        ("id-five-digits", lambda r: r["meta"]["expected"]["source_ids"].append("C-12345"), "$.meta.expected.source_ids[9]"),
        ("id-wrong-prefix", lambda r: r["meta"]["expected"]["source_ids"].append("X-001"), "$.meta.expected.source_ids[9]"),
        ("id-lowercase", lambda r: r["meta"]["expected"]["source_ids"].append("c-001"), "$.meta.expected.source_ids[9]"),
        ("id-duplicate", lambda r: r["meta"]["expected"]["source_ids"].append(ids[0]), "$.meta.expected.source_ids"),
        ("fact-value-comma", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "value"), "24,5"), "$.meta.expected.facts[0].value"),
        ("fact-value-unicode-minus", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "value"), "−24"), "$.meta.expected.facts[0].value"),
        ("fact-value-space-separator", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "value"), "1 024"), "$.meta.expected.facts[0].value"),
        ("fact-value-not-number", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "value"), "ноль"), "$.meta.expected.facts[0].value"),
        ("fact-line-zero", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "line"), 0), "$.meta.expected.facts[0].line"),
        ("fact-line-bool", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "line"), True), "$.meta.expected.facts[0].line"),
        ("fact-id-malformed", lambda r: _set_path(r, ("meta", "expected", "facts", 0, "id"), "C-12345"), "$.meta.expected.facts[0].id"),
        ("record-id-wrong-family", lambda r: _set_path(r, ("id",), "r9-0123456789ab"), "$.id"),
        ("record-id-short", lambda r: _set_path(r, ("id",), "r5-0123"), "$.id"),
    ]


# ---------------------------------------------------------------------------
# Схема-черновик
# ---------------------------------------------------------------------------


def test_schema_draft_declares_the_mission_record_fields(schema: dict) -> None:
    assert schema["$id"] == ROLE_CONTRACT
    assert schema["type"] == "object"
    assert schema["required"] == ["id", "role", "input", "output", "meta"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["role"] == {"const": "R5"}
    assert re.fullmatch(schema["properties"]["id"]["pattern"], "r5-51f71130ff9b")
    assert schema["properties"]["input"]["maxLength"] == INPUT_MAX_CHARS
    assert schema["properties"]["output"]["maxLength"] == OUTPUT_MAX_CHARS
    meta = schema["properties"]["meta"]
    assert meta["additionalProperties"] is False
    assert set(meta["required"]) >= {"source", "oracle", "role_contract", "split", "expected"}
    assert meta["properties"]["oracle"] == {"const": ORACLE_NAME}
    assert meta["properties"]["role_contract"] == {"const": ROLE_CONTRACT}
    assert meta["properties"]["oracle_schema"]["const"] == ORACLE_SCHEMA
    assert meta["properties"]["split"]["enum"] == ["train", "golden"]
    assert "(?!/)" in meta["properties"]["source"]["pattern"], "абсолютные пути запрещены"
    expected = schema["$defs"]["r5_expected"]
    assert expected["additionalProperties"] is False
    assert expected["required"] == ["source_ids", "facts"]
    assert schema["$defs"]["r5_id"]["pattern"] == "^(ADR|NFR|CMP|CL|C|AD|S)-[0-9]{1,4}$"
    assert schema["$defs"]["r5_fact"]["required"] == ["id", "value", "line"]
    assert schema["$defs"]["r5_fact"]["properties"]["line"] == {"type": "integer", "minimum": 1}
    assert "Proposed" in schema["description"] or "черновик" in schema["description"].lower()


def test_mini_validator_understands_every_keyword_of_the_schema(schema: dict) -> None:
    unknown = set(_walk_keywords(schema)) - _SUPPORTED_KEYWORDS
    assert not unknown, f"mini-validator would silently ignore: {sorted(unknown)}"


def test_mini_validator_rejects_unresolvable_refs() -> None:
    with pytest.raises(ValueError, match="only '#/\\$defs/"):
        validate({"$ref": "https://example.com/schema.json"}, {}, {"$defs": {}})


# ---------------------------------------------------------------------------
# Пример записи
# ---------------------------------------------------------------------------


def test_example_record_is_valid_and_pinned(schema: dict, example: dict) -> None:
    assert hashlib.sha256(EXAMPLE_PATH.read_bytes()).hexdigest() == EXAMPLE_SHA256
    errors = validate(schema, example)
    assert errors == [], errors


def test_example_record_is_deterministic(example: dict) -> None:
    again = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    canonical = json.dumps(example, sort_keys=True, ensure_ascii=False)
    assert canonical == json.dumps(again, sort_keys=True, ensure_ascii=False)
    assert example["meta"]["expected"]["source_ids"] == _key_ids(example["input"])


def test_example_record_satisfies_spec_semantics(example: dict) -> None:
    source, summary = example["input"], example["output"]
    expected = example["meta"]["expected"]
    # Предусловие зеркала: в примере не больше одного ID и одного числа на строку.
    for line in source.splitlines():
        assert len(ID_RE.findall(line)) <= 1
        assert len(NUM_RE.findall(ID_RE.sub("", line))) <= 1
    assert expected["source_ids"] == _key_ids(source), "ID в порядке первого появления"
    assert expected["facts"] == _facts(source), "пары (ID, значение) одной строки"
    for fact in expected["facts"]:
        line = source.splitlines()[fact["line"] - 1]
        number = NUM_RE.search(ID_RE.sub("", line))
        assert fact["id"] in line and number is not None
        assert _normalize(number.group(0)) == fact["value"]
    covered = set(_key_ids(summary)) & set(expected["source_ids"])
    assert len(covered) / len(expected["source_ids"]) >= 0.90
    assert not (set(_key_ids(summary)) - set(expected["source_ids"])), "выдуманных ID нет"
    source_facts = {(f["id"], f["value"]) for f in expected["facts"]}
    assert not ({(f["id"], f["value"]) for f in _facts(summary)} - source_facts), "выдуманных фактов нет"
    assert len(source) // 4 <= 3000 and len(source) <= INPUT_MAX_CHARS
    assert 0 < len(summary) <= _length_budget(source), (len(summary), _length_budget(source))
    assert example["id"] == "r5-" + hashlib.sha256(
        (ROLE_CONTRACT + "\n" + example["meta"]["source"] + "\n" + source).encode("utf-8")
    ).hexdigest()[:12]


def test_id_regex_semantics_of_the_spec() -> None:
    assert _key_ids("C-1 и C-001 — разные") == ["C-1", "C-001"], "без нормализации разрядности"
    assert _key_ids("C-12345") == [], "пять цифр — не ID"
    assert _key_ids("xC-007 C-007a 1C-007") == [], "вплотную к букве/цифре — не ID"
    assert _key_ids("(AD-7). ADR-080,CL-12") == ["AD-7", "ADR-080", "CL-12"], "скобки и знаки препинания — границы"
    assert _facts("AD-7: GPU запрещён") == [], "цифры самого ID — не значение"
    assert _facts("NFR-3: покрытие ≥ 90 %.") == [{"id": "NFR-3", "value": "90%", "line": 1}]
    assert _facts("C-013: −24,5 %") == [{"id": "C-013", "value": "-24.5%", "line": 1}]
    assert _length_budget("x" * 100) == 400 and _length_budget("x" * 10000) == 1200
    assert _length_budget("x" * 2000) == 600


@pytest.mark.parametrize(
    ("name", "mutate", "expected_path"),
    _mutants(json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))),
    ids=[m[0] for m in _mutants(json.loads(EXAMPLE_PATH.read_text(encoding="utf-8")))],
)
def test_schema_mutants_are_rejected(schema: dict, example: dict, name: str, mutate, expected_path: str) -> None:
    record = copy.deepcopy(example)
    mutate(record)
    errors = validate(schema, record)
    assert errors, f"mutant {name!r} was accepted"
    assert any(expected_path in error for error in errors), (name, errors)


def test_mutant_matrix_is_large_enough(example: dict) -> None:
    assert len(_mutants(example)) >= 20


# ---------------------------------------------------------------------------
# Спека H16 и черновик ADR
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _python_block(text: str) -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, "нет python-блока"
    return [" ".join(line.split()) for line in blocks[0].splitlines() if line.strip()]


def test_spec_repeats_mission_thresholds_verbatim() -> None:
    spec = _read(SPEC_PATH)
    for line in VERBATIM_THRESHOLDS:
        assert line in spec, line[:60]
        if MISSION_PATH.exists():
            assert line in _read(MISSION_PATH), f"миссия изменила порог — спека устарела: {line[:60]}"


def test_spec_repeats_oracle_api_block_verbatim() -> None:
    spec = _read(SPEC_PATH)
    block = _python_block(spec)
    assert block[0] == f'SCHEMA = "{ORACLE_SCHEMA}"'
    for name in ORACLE_API_NAMES:
        assert any(line.startswith(f"def {name}(") for line in block), name
    if MISSION_PATH.exists():
        assert block == _python_block(_read(MISSION_PATH)), "блок API расходится с миссией §1"


def test_spec_follows_h15_structure_and_names_mandatory_items() -> None:
    spec = _read(SPEC_PATH)
    for number, title in ((1, "Предмет"), (2, "Что считается улучшением"), (3, "Источники"), (4, "Границы записи"),
                          (5, "Контракт и критерии приёмки"), (6, "Запреты"), (7, "Откат")):
        assert re.search(rf"^## {number}\. {re.escape(title)}", spec, flags=re.M), (number, title)
    for word in ("оракул", "split", "Остановки", "not_applicable", "win_over_baseline", "not_measured"):
        assert word in spec, word
    assert spec.count("дословно") >= 2


def test_spec_marks_length_budget_as_proposal_to_owner() -> None:
    spec = _read(SPEC_PATH)
    paragraph = next(
        (p for p in spec.split("\n\n") if "max(400, min(1200, round(0.3 * len(source))))" in p and "Бюджет длины" in p),
        None,
    )
    assert paragraph is not None, "абзац о бюджете длины не найден"
    assert "предложение владельцу" in paragraph and "не принятое число" in paragraph


def test_adr_draft_has_required_sections_and_is_proposed() -> None:
    adr = _read(ADR_DRAFT_PATH)
    for heading in ("## Context", "## Decision", "## Alternatives Considered", "### Positive", "### Negative",
                    "## Reversibility", "## Допущения", "## References"):
        assert heading in adr, heading
    status_line = next(line for line in adr.splitlines() if line.startswith("- Status:"))
    assert "Proposed" in status_line and "Accepted" not in status_line
    assert "Подпись владельца не подразумевается" in status_line
    assert "Reversible" in adr.split("## Reversibility")[1]
    alternatives_rows = [line for line in adr.split("## Alternatives Considered")[1].split("## Consequences")[0].splitlines()
                         if line.startswith("| **")]
    assert len(alternatives_rows) >= 4
    negative_items = [line for line in adr.split("### Negative")[1].split("## Reversibility")[0].splitlines()
                      if line.startswith("- **")]
    assert len(negative_items) >= 3
    assert not (REPO_ROOT / "docs/adr" / ADR_DRAFT_PATH.name).exists(), "черновик не должен лежать в docs/adr"


def test_artifacts_hygiene_no_placeholders_no_home_paths() -> None:
    placeholder = re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b")
    for path in (SCHEMA_PATH, SPEC_PATH, ADR_DRAFT_PATH, EXAMPLE_PATH, Path(__file__).resolve(), REPORT_PATH):
        if not path.exists():
            assert path == REPORT_PATH, path
            continue
        text = path.read_text(encoding="utf-8")
        assert _HOME_PREFIX not in text, f"абсолютный домашний путь в {path.name}"
        if path.suffix == ".md":
            assert not placeholder.search(text), f"слово-заглушка (C-007) в {path.name}"


# ---------------------------------------------------------------------------
# Дополнительные контроли (пропускаются, когда инструмента нет)
# ---------------------------------------------------------------------------


def test_jsonschema_cross_check(schema: dict, example: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema", reason="jsonschema не установлен — достаточно собственной проверки")
    urn_schema = dict(schema)
    urn_schema["$id"] = "urn:axiom:role-sft-v2-r5"  # относительный $id заставляет старый jsonschema лезть в сеть
    validator = jsonschema.Draft202012Validator(urn_schema)
    assert not list(validator.iter_errors(example))
    for name, mutate, _expected_path in _mutants(example):
        record = copy.deepcopy(example)
        mutate(record)
        assert list(validator.iter_errors(record)), f"jsonschema accepted mutant {name!r}"


def _load_oracle():
    if not ORACLE_PATH.exists():
        pytest.skip(f"tools/r5_oracle.py отсутствует (линия W4-1): {ORACLE_PATH.name}")
    spec = importlib.util.spec_from_file_location("r5_oracle", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_agrees_with_oracle_when_present(example: dict) -> None:
    oracle = _load_oracle()
    source, summary = example["input"], example["output"]
    assert oracle.SCHEMA == ORACLE_SCHEMA == example["meta"]["oracle_schema"]
    assert list(oracle.key_ids(source)) == example["meta"]["expected"]["source_ids"]
    oracle_facts = [(f["id"], _normalize(str(f["value"])), f["line"]) for f in oracle.facts(source)]
    assert oracle_facts == [(f["id"], f["value"], f["line"]) for f in example["meta"]["expected"]["facts"]]
    verdict = oracle.verdict(summary, source)
    assert verdict["passed"] is True, verdict
    assert verdict["length"] <= verdict["budget"] == oracle.length_budget(source)
    invented = oracle.verdict(summary + "\nC-999: выдуманный ID.", source)
    assert invented["passed"] is False and invented["invented_ids"] == ["C-999"]
