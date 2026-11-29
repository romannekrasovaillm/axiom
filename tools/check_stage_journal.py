#!/usr/bin/env python3
"""Проверка журнала стадии ролевого пайпа (`stage_set v2`).

Предмет — поля журнала стадии, а не прогон: инструмент читает JSON и не
запускает моделей. Контракт полей `sft_roles` — `docs/specs/SFT-ROLES-STAGE.delta.md`
§3 (ADR-078 п. 2–3); контракт полей `rl_roles` — `axiom-rl-roles-journal/2`
(ADR-085 п. 9) плюс находка finding-40 (нулевые GPU-часы при ненулевом
wall-clock и вход `inputs.train` без sha256 недопустимы).

CLI:

    python3 tools/check_stage_journal.py --stage sft_roles <journal>
    python3 tools/check_stage_journal.py --stage rl_roles <journal>
    python3 tools/check_stage_journal.py --selftest

Вердикт — `PASS` (код 0) или `FAIL` (код 1); каждая находка называет поле:
`finding: <field>: <сообщение>`. `--json` печатает тот же вердикт машинно.

Проверяемое для `sft_roles` (спека §3, все поля обязательны):

* `run_ref`, `stage: sft_roles`, `stage_set_version: v2`, `status`;
* `variant` ∈ V0–V4 (форма обучения — параметр варианта, ADR-078 п. 3);
* `roles` — непустой список имён ролей;
* `dataset_card` — объект с `sha256`, `train`, `golden_excluded`, `licenses`
  (карточка обязательна, golden — исключённый сплит, а не данные);
* `tokens_seen`, `loss_first`, `loss_last`, `seed`, `qat_weights`;
* `checkpoint` — объект с `path` и `tree_hash` (пути только относительные);
* `gpu_hours`, `budget_hours`, `wall_clock_s`.

Семантика §4: `loss_first > loss_last` у исполненной стадии; `gpu_hours ≤
budget_hours`; абсолютные пути запрещены (ADR-014 п. 8). Блок `budget`
(если есть) обязан ссылаться на существующую смету (`estimate_present:
true`), иначе — находка AD-8/C-041.

Проверяемое для `rl_roles` (`axiom-rl-roles-journal/2`, ADR-085 п. 9):

* `schema: axiom-rl-roles-journal/2`, `stage: rl_roles` (имя ADR-078 для
  стадии — `rl_base_scheme`; журнал ролевого RL обязан назвать свою стадию),
  `stage_set_version: v2`, `status`, `role`/`roles`, `seed`, `steps`;
* `pre_rl_gate` (ADR-084 §2; `passed` — bool), `golden_before`/`golden_after`
  (немаскированный эвал), `stop_rule`;
* `budget` — `gpu_hours_limit`, `gpu_hours_used`, `within_limit`,
  `wall_clock_s`; при `wall_clock_s > 0` факт `gpu_hours_used` обязан быть
  больше нуля (finding-40: 0,0 при 5066 с — не измерено);
* `tokenizer.hash`, `sft_checkpoint.tree_hash`, `policy_checkpoint.tree_hash`
  (или `checkpoint.tree_hash`);
* `inputs.train` и `inputs.golden` — объекты с `sha256` (finding-40: путь
  строкой без sha не пинит вход).

Не проверяется и не подменяется: качество роли (это `tools/eval_roles.py`,
`not_measured` без `--samples`), факт исполнения стадии на GPU и наличие
чекпойнта на диске — журнал проверяется как декларация полей, а не как
доказательство метрик.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

CASE_DIR = Path(__file__).resolve().parent.parent

STAGES = ("sft_roles", "rl_roles")
SFT_ROLES_STAGE = "sft_roles"
RL_ROLES_STAGE = "rl_roles"
STAGE_SET_VERSION = "v2"
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
RL_JOURNAL_SCHEMA = "axiom-rl-roles-journal/2"

# Пути в журнале — только относительные от корня репозитория (спека §3).
ABSOLUTE_PATH_RE = re.compile(r"^/")
HASH_RE = re.compile(r"^[0-9a-fA-F]{32,64}$")


class JournalCheckError(ValueError):
    """Журнал не читается или аргументы недопустимы."""


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not _is_bool(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not _is_bool(value)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


class Findings:
    """Список находок с именами полей; порядок — порядок проверки (стабилен)."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []

    def add(self, field: str, message: str) -> None:
        self.items.append({"field": field, "message": message})

    def warn(self, field: str, message: str) -> None:
        self.warnings.append({"field": field, "message": message})


def _walk_paths(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Все строковые значения JSON рекурсивно: (путь поля, значение)."""
    found: list[tuple[str, str]] = []
    if isinstance(obj, str):
        if ABSOLUTE_PATH_RE.match(obj):
            found.append((prefix or "<root>", obj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            found.extend(_walk_paths(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            found.extend(_walk_paths(value, f"{prefix}[{index}]"))
    return found


def _check_absolute_paths(journal: Any, findings: Findings) -> None:
    for field, value in _walk_paths(journal):
        findings.add(
            field,
            f"абсолютный путь запрещён (спека §3, ADR-014 п. 8): {value!r}",
        )


def _check_sft_roles(journal: dict[str, Any], findings: Findings) -> None:
    """Поля `sft_roles` по `docs/specs/SFT-ROLES-STAGE.delta.md` §3."""
    if not _nonempty_str(journal.get("run_ref")):
        findings.add("run_ref", "поле отсутствует или пусто (имя прогона стадии)")

    stage = journal.get("stage")
    if not _nonempty_str(stage):
        findings.add("stage", f"поле отсутствует (ожидается {SFT_ROLES_STAGE!r})")
    elif stage != SFT_ROLES_STAGE:
        findings.add(
            "stage",
            f"{stage!r} — журнал назван не по стадии (ожидается {SFT_ROLES_STAGE!r})",
        )

    version = journal.get("stage_set_version")
    if not _nonempty_str(version):
        findings.add(
            "stage_set_version",
            f"поле отсутствует (ожидается {STAGE_SET_VERSION!r}, ADR-078)",
        )
    elif version != STAGE_SET_VERSION:
        findings.add(
            "stage_set_version",
            f"{version!r} — ожидается {STAGE_SET_VERSION!r} (stage_set v2, ADR-078)",
        )

    status = journal.get("status")
    if not _nonempty_str(status):
        findings.add("status", "поле отсутствует или пусто")
    elif status != "executed":
        findings.warn("status", f"{status!r} — стадия не исполнена, приёмка невозможна")

    variant = journal.get("variant")
    if not _nonempty_str(variant):
        findings.add(
            "variant",
            f"поле отсутствует (ожидается V0–V4, ADR-078 п. 3: {', '.join(VARIANTS)})",
        )
    elif variant not in VARIANTS:
        findings.add("variant", f"{variant!r} вне V0–V4 (ADR-077/ADR-078 п. 3)")

    roles = journal.get("roles")
    if not isinstance(roles, list) or not roles:
        findings.add("roles", "поле отсутствует или не является непустым списком")
    elif not all(_nonempty_str(role) for role in roles):
        findings.add("roles", "список ролей содержит пустые/нестроковые элементы")

    card = journal.get("dataset_card")
    if not isinstance(card, dict):
        findings.add(
            "dataset_card",
            "поле отсутствует или не является объектом (карточка обязательна, спека §2)",
        )
    else:
        sha = card.get("sha256")
        if not _nonempty_str(sha):
            findings.add("dataset_card.sha256", "поле отсутствует или пусто")
        elif not HASH_RE.match(sha):
            findings.warn(
                "dataset_card.sha256",
                f"{sha!r} не в формате хеша (32–64 hex) — пин содержимого не доказан",
            )
        for key in ("train", "golden_excluded"):
            value = card.get(key)
            if not _is_int(value) or value < 0:
                findings.add(
                    f"dataset_card.{key}",
                    "поле отсутствует или не является неотрицательным целым "
                    "(число записей сплита)",
                )
        licenses = card.get("licenses")
        if not isinstance(licenses, list) or not licenses:
            findings.add(
                "dataset_card.licenses",
                "поле отсутствует или не является непустым списком (лицензии блоков)",
            )
        elif not all(_nonempty_str(item) for item in licenses):
            findings.add(
                "dataset_card.licenses", "список лицензий содержит пустые/нестроковые элементы"
            )

    tokens_seen = journal.get("tokens_seen")
    if not _is_number(tokens_seen) or tokens_seen <= 0:
        findings.add(
            "tokens_seen", "поле отсутствует или не является положительным числом"
        )

    loss_first = journal.get("loss_first")
    loss_last = journal.get("loss_last")
    if not _is_number(loss_first):
        findings.add("loss_first", "поле отсутствует или не является числом")
    if not _is_number(loss_last):
        findings.add("loss_last", "поле отсутствует или не является числом")
    if _is_number(loss_first) and _is_number(loss_last) and status == "executed":
        if not loss_first > loss_last:
            findings.add(
                "loss_first/loss_last",
                f"лосс не упал ({loss_first} ≤ {loss_last}) — спека §4 п. 5",
            )

    seed = journal.get("seed")
    if not _is_int(seed):
        findings.add("seed", "поле отсутствует или не является целым (пин сида)")

    qat_weights = journal.get("qat_weights")
    if not _nonempty_str(qat_weights):
        findings.add(
            "qat_weights", "поле отсутствует или пусто (отсутствие = 'off', ADR-005 п. 7)"
        )
    elif qat_weights not in ("on", "off"):
        findings.warn("qat_weights", f"{qat_weights!r} вне 'on'/'off'")

    checkpoint = journal.get("checkpoint")
    if not isinstance(checkpoint, dict):
        findings.add(
            "checkpoint", "поле отсутствует или не является объектом {path, tree_hash}"
        )
    else:
        if not _nonempty_str(checkpoint.get("path")):
            findings.add("checkpoint.path", "поле отсутствует или пусто")
        if not _nonempty_str(checkpoint.get("tree_hash")):
            findings.add(
                "checkpoint.tree_hash", "поле отсутствует или пусто (пин чекпойнта значением)"
            )

    gpu_hours = journal.get("gpu_hours")
    if not _is_number(gpu_hours) or gpu_hours < 0:
        findings.add("gpu_hours", "поле отсутствует или не является неотрицательным числом")

    budget_hours = journal.get("budget_hours")
    if not _is_number(budget_hours) or budget_hours <= 0:
        findings.add(
            "budget_hours", "поле отсутствует или не является положительным числом"
        )

    wall_clock_s = journal.get("wall_clock_s")
    if not _is_number(wall_clock_s) or wall_clock_s < 0:
        findings.add(
            "wall_clock_s", "поле отсутствует или не является неотрицательным числом"
        )

    if _is_number(gpu_hours) and _is_number(budget_hours) and gpu_hours > budget_hours:
        findings.add(
            "gpu_hours",
            f"{gpu_hours} > budget_hours {budget_hours} — смета превышена (спека §4 п. 6)",
        )

    # AD-8/C-041: блок сметы, если он есть, не должен ссылаться на несуществующий файл.
    budget = journal.get("budget")
    if isinstance(budget, dict) and budget.get("estimate_present") is False:
        findings.add(
            "budget.estimate_present",
            "смета не найдена — журнал ссылается на отсутствующий файл (AD-8/C-041)",
        )

    if journal.get("scale") == "smoke":
        findings.warn(
            "scale",
            "смоук-масштаб не закрывает стадию в полном объёме (спека §4–5)",
        )
    backend = journal.get("backend")
    if isinstance(backend, dict) and backend.get("determinism_pinned") is False:
        findings.warn(
            "backend.determinism_pinned",
            "детерминизм не запинен (AD-11: вердикт не зависит от окружения)",
        )


def _check_rl_roles(journal: dict[str, Any], findings: Findings) -> None:
    """Поля `rl_roles` по `axiom-rl-roles-journal/2` (ADR-085 п. 9) и finding-40."""
    schema = journal.get("schema")
    if not _nonempty_str(schema):
        findings.add("schema", f"поле отсутствует (ожидается {RL_JOURNAL_SCHEMA!r})")
    elif schema != RL_JOURNAL_SCHEMA:
        findings.add(
            "schema",
            f"{schema!r} — ожидается {RL_JOURNAL_SCHEMA!r} (ADR-085 п. 9)",
        )

    stage = journal.get("stage")
    if not _nonempty_str(stage):
        findings.add(
            "stage",
            "поле отсутствует (журнал ролевого RL обязан назвать стадию; "
            "в манифесте A4 имя ADR-078 — 'rl_base_scheme', рабочее — 'rl_roles')",
        )
    elif stage not in (RL_ROLES_STAGE, "rl_base_scheme"):
        findings.add(
            "stage",
            f"{stage!r} — ожидается {RL_ROLES_STAGE!r} (или 'rl_base_scheme' по ADR-078)",
        )

    version = journal.get("stage_set_version")
    if not _nonempty_str(version):
        findings.add(
            "stage_set_version",
            f"поле отсутствует (ожидается {STAGE_SET_VERSION!r}, ADR-078)",
        )
    elif version != STAGE_SET_VERSION:
        findings.add(
            "stage_set_version",
            f"{version!r} — ожидается {STAGE_SET_VERSION!r} (stage_set v2, ADR-078)",
        )

    status = journal.get("status")
    if not _nonempty_str(status):
        findings.add("status", "поле отсутствует или пусто")
    elif status != "executed":
        findings.warn("status", f"{status!r} — стадия не исполнена, приёмка невозможна")

    role = journal.get("role")
    roles = journal.get("roles")
    if not _nonempty_str(role) and not (
        isinstance(roles, list) and roles and all(_nonempty_str(item) for item in roles)
    ):
        findings.add("role", "ни role, ни непустой roles не заданы")

    seed = journal.get("seed")
    if not _is_int(seed):
        findings.add("seed", "поле отсутствует или не является целым (пин сида)")

    steps = journal.get("steps")
    if not _is_int(steps) or steps <= 0:
        findings.add("steps", "поле отсутствует или не является положительным целым")

    gate = journal.get("pre_rl_gate")
    if not isinstance(gate, dict):
        findings.add(
            "pre_rl_gate",
            "поле отсутствует или не является объектом (гейт входа ADR-084 §2)",
        )
    elif not isinstance(gate.get("passed"), bool):
        findings.add("pre_rl_gate.passed", "поле отсутствует или не является bool")

    golden_before = journal.get("golden_before")
    golden_after = journal.get("golden_after")
    golden = journal.get("golden")
    if not (isinstance(golden_before, dict) and isinstance(golden_after, dict)):
        if isinstance(golden, dict) and isinstance(golden.get("before"), dict) and isinstance(
            golden.get("after"), dict
        ):
            golden_before, golden_after = golden["before"], golden["after"]
        else:
            findings.add(
                "golden_before/golden_after",
                "нет пары журналов golden до/после (немаскированный эвал, ADR-085 п. 9)",
            )

    budget = journal.get("budget")
    if not isinstance(budget, dict):
        findings.add(
            "budget", "поле отсутствует или не является объектом (AD-8/C-041)"
        )
    else:
        limit = budget.get("gpu_hours_limit")
        used = budget.get("gpu_hours_used")
        wall = budget.get("wall_clock_s")
        if not _is_number(limit) or limit <= 0:
            findings.add(
                "budget.gpu_hours_limit", "поле отсутствует или не является положительным числом"
            )
        if not _is_number(used) or used < 0:
            findings.add(
                "budget.gpu_hours_used", "поле отсутствует или не является неотрицательным числом"
            )
        if not isinstance(budget.get("within_limit"), bool):
            findings.add("budget.within_limit", "поле отсутствует или не является bool")
        if not _is_number(wall) or wall < 0:
            findings.add(
                "budget.wall_clock_s", "поле отсутствует или не является неотрицательным числом"
            )
        if _is_number(used) and _is_number(wall) and wall > 0 and used == 0:
            findings.add(
                "budget.gpu_hours_used",
                f"0.0 GPU-ч при wall_clock_s={wall} — факт не измерен (finding-40)",
            )
        if _is_number(used) and _is_number(limit) and used > limit:
            findings.add(
                "budget.within_limit",
                f"gpu_hours_used {used} > gpu_hours_limit {limit} — смета превышена",
            )
        if (
            _is_number(used)
            and _is_number(limit)
            and isinstance(budget.get("within_limit"), bool)
            and budget["within_limit"] != (used <= limit)
        ):
            findings.add(
                "budget.within_limit",
                f"within_limit={budget['within_limit']} не согласован с used={used} ≤ limit={limit}",
            )

    tokenizer = journal.get("tokenizer")
    if not isinstance(tokenizer, dict):
        findings.add("tokenizer", "поле отсутствует или не является объектом")
    elif not _nonempty_str(tokenizer.get("hash")):
        findings.add("tokenizer.hash", "поле отсутствует или пусто (пин токенизатора)")

    sft_checkpoint = journal.get("sft_checkpoint")
    if not isinstance(sft_checkpoint, dict):
        findings.add("sft_checkpoint", "поле отсутствует или не является объектом")
    elif not _nonempty_str(sft_checkpoint.get("tree_hash")):
        findings.add(
            "sft_checkpoint.tree_hash", "поле отсутствует или пусто (пин базового SFT)"
        )

    stop_rule = journal.get("stop_rule")
    if not isinstance(stop_rule, dict):
        findings.add("stop_rule", "поле отсутствует или не является объектом (ADR-085 §10)")

    policy = journal.get("policy_checkpoint")
    if not isinstance(policy, dict):
        policy = journal.get("checkpoint")
    if not isinstance(policy, dict):
        findings.add(
            "policy_checkpoint",
            "нет policy_checkpoint/checkpoint (пин чекпойнта роли значением)",
        )
    elif not _nonempty_str(policy.get("tree_hash")):
        findings.add(
            "policy_checkpoint.tree_hash", "поле отсутствует или пусто (пин чекпойнта)"
        )

    inputs = journal.get("inputs")
    if not isinstance(inputs, dict):
        findings.add("inputs", "поле отсутствует или не является объектом (пины входов)")
    else:
        for key in ("train", "golden"):
            value = inputs.get(key)
            if value is None and key == "golden":
                continue
            if not isinstance(value, dict):
                findings.add(
                    f"inputs.{key}",
                    "вход задан без объекта с sha256 — пин содержимого отсутствует "
                    "(finding-40)",
                )
            elif not _nonempty_str(value.get("sha256")):
                findings.add(
                    f"inputs.{key}.sha256",
                    "поле отсутствует или пусто — вход не запинен (finding-40)",
                )


def check_journal(journal: Any, stage: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Проверяет журнал против контракта стадии.

    Возвращает `(findings, warnings)`; пустой `findings` = PASS. Тип журнала
    проверяется вызывающим (здесь — только поля).
    """
    if stage not in STAGES:
        raise JournalCheckError(
            f"неизвестная стадия '{stage}' (допустимы: {', '.join(STAGES)})"
        )
    findings = Findings()
    if not isinstance(journal, dict):
        findings.add("<root>", "журнал не является JSON-объектом")
        return findings.items, findings.warnings
    if stage == SFT_ROLES_STAGE:
        _check_sft_roles(journal, findings)
    else:
        _check_rl_roles(journal, findings)
    _check_absolute_paths(journal, findings)
    return findings.items, findings.warnings


def load_journal(path: Path) -> Any:
    """Читает журнал; ошибка чтения/JSON — JournalCheckError."""
    if not path.is_file():
        raise JournalCheckError(f"журнал не найден: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise JournalCheckError(f"журнал не является валидным JSON: {path}: {exc}") from None
    except OSError as exc:
        raise JournalCheckError(f"не удалось прочитать журнал: {path}: {exc}") from None


def format_text(stage: str, path: Path, findings: list[dict[str, str]],
                warnings: list[dict[str, str]]) -> str:
    lines = [
        f"stage={stage} journal={path}",
        f"verdict: {'FAIL' if findings else 'PASS'}",
    ]
    for item in findings:
        lines.append(f"finding: {item['field']}: {item['message']}")
    for item in warnings:
        lines.append(f"warning: {item['field']}: {item['message']}")
    lines.append(
        f"итог: {'FAIL' if findings else 'PASS'} "
        f"(находок: {len(findings)}, предупреждений: {len(warnings)})"
    )
    return "\n".join(lines)


def run_check(stage: str, path: Path, as_json: bool) -> int:
    try:
        journal = load_journal(path)
    except JournalCheckError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2
    findings, warnings = check_journal(journal, stage)
    if as_json:
        print(
            json.dumps(
                {
                    "stage": stage,
                    "journal": str(path),
                    "verdict": "FAIL" if findings else "PASS",
                    "findings": findings,
                    "warnings": warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(format_text(stage, path, findings, warnings))
    return 1 if findings else 0


# --- Самотест -----------------------------------------------------------------


def _valid_sft_roles_journal() -> dict[str, Any]:
    return {
        "run_ref": "sft-roles-r2-v2-selftest",
        "stage": "sft_roles",
        "stage_set_version": "v2",
        "status": "executed",
        "variant": "V2",
        "roles": ["r2"],
        "dataset_card": {
            "sha256": "a" * 64,
            "train": 1202,
            "golden_excluded": 150,
            "licenses": ["private-corpus"],
        },
        "tokens_seen": 8000000,
        "loss_first": 1.5,
        "loss_last": 0.9,
        "seed": 1337,
        "qat_weights": "off",
        "checkpoint": {"path": "checkpoints/sft-roles-r2", "tree_hash": "b" * 64},
        "gpu_hours": 5.5,
        "budget_hours": 24,
        "wall_clock_s": 19800,
    }


def _valid_rl_roles_journal() -> dict[str, Any]:
    return {
        "schema": RL_JOURNAL_SCHEMA,
        "stage": "rl_roles",
        "stage_set_version": "v2",
        "status": "executed",
        "role": "r9",
        "seed": 1337,
        "steps": 20,
        "pre_rl_gate": {"passed": True},
        "golden_before": {"step": 0, "n": 50},
        "golden_after": {"step": 20, "n": 50},
        "budget": {
            "gpu_hours_limit": 10.0,
            "gpu_hours_used": 1.4,
            "within_limit": True,
            "wall_clock_s": 5066.8,
        },
        "tokenizer": {"hash": "c" * 64},
        "sft_checkpoint": {"path": "checkpoints/sft_step_4000", "tree_hash": "d" * 64},
        "policy_checkpoint": {"path": "checkpoints/rl-step-20", "tree_hash": "e" * 64},
        "stop_rule": {"decision": "stop"},
        "inputs": {
            "train": {"path": "data/train.jsonl", "sha256": "f" * 64},
            "golden": {"path": "data/golden.jsonl", "sha256": "0" * 64},
        },
    }


def _selftest_case(label: str, ok: bool) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def run_selftest() -> int:
    """Самотест: фикстуры PASS/FAIL и текущие журналы v2e/rl3 (ожидается FAIL)."""
    results: list[bool] = []

    findings, warnings = check_journal(_valid_sft_roles_journal(), SFT_ROLES_STAGE)
    results.append(_selftest_case(
        "sft_roles: полная фикстура -> PASS", findings == [] and warnings == []
    ))

    broken = _valid_sft_roles_journal()
    for key in ("stage_set_version", "variant", "roles", "gpu_hours", "budget_hours"):
        broken.pop(key, None)
    broken["stage"] = "sft"
    findings, _ = check_journal(broken, SFT_ROLES_STAGE)
    named = {item["field"] for item in findings}
    expected = {"stage", "stage_set_version", "variant", "roles", "gpu_hours", "budget_hours"}
    results.append(_selftest_case(
        "sft_roles: отсутствие полей -> FAIL с именами полей",
        expected <= named,
    ))

    findings, _ = check_journal(_valid_rl_roles_journal(), RL_ROLES_STAGE)
    results.append(_selftest_case(
        "rl_roles: полная фикстура -> PASS", findings == []
    ))

    broken_rl = _valid_rl_roles_journal()
    broken_rl["budget"]["gpu_hours_used"] = 0.0
    broken_rl["inputs"]["train"] = "data/train.jsonl"
    findings, _ = check_journal(broken_rl, RL_ROLES_STAGE)
    named = {item["field"] for item in findings}
    results.append(_selftest_case(
        "rl_roles: нулевые GPU-часы и вход без sha -> FAIL (finding-40)",
        {"budget.gpu_hours_used", "inputs.train"} <= named,
    ))

    # Чужая версия набора: v1 не знает стадию sft_roles.
    foreign = _valid_sft_roles_journal()
    foreign["stage_set_version"] = "v1"
    findings, _ = check_journal(foreign, SFT_ROLES_STAGE)
    results.append(_selftest_case(
        "sft_roles: stage_set_version v1 -> FAIL",
        any(item["field"] == "stage_set_version" for item in findings),
    ))

    # Текущие журналы — факт: они обязаны FAIL с полями из finding-40.
    real_cases = (
        (
            SFT_ROLES_STAGE,
            CASE_DIR / "evidence" / "runs" / "axiom-sft-r9-v2e" / "stage-journal.json",
            {"stage", "stage_set_version", "variant", "roles", "gpu_hours", "budget_hours"},
        ),
        (
            RL_ROLES_STAGE,
            CASE_DIR / "evidence" / "runs" / "rl3-onpolicy-r9-v2d-full" / "stage-journal.json",
            {"budget.gpu_hours_used", "inputs.train"},
        ),
    )
    for stage, path, expected in real_cases:
        if not path.is_file():
            print(f"[SKIP] {stage}: текущий журнал отсутствует: {path}")
            continue
        try:
            journal = load_journal(path)
        except JournalCheckError as exc:
            results.append(_selftest_case(f"{stage}: журнал читается", False))
            print(f"  ошибка: {exc}")
            continue
        findings, _ = check_journal(journal, stage)
        named = {item["field"] for item in findings}
        results.append(_selftest_case(
            f"{stage}: текущий журнал -> FAIL с полями finding-40",
            bool(findings) and expected <= named,
        ))

    ok = sum(1 for passed in results if passed)
    print(f"selftest: {ok}/{len(results)} сценариев")
    return 0 if ok == len(results) else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка полей журнала стадии ролевого пайпа stage_set v2 "
            "(sft_roles — спека §3; rl_roles — axiom-rl-roles-journal/2)."
        )
    )
    parser.add_argument("--stage", choices=STAGES, help="проверяемая стадия")
    parser.add_argument("journal", nargs="?", help="путь к stage-journal.json")
    parser.add_argument("--json", action="store_true", help="машинный вердикт")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="самотест на фикстурах и текущих журналах v2e/rl3",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    if not args.stage:
        print("ошибка: не задан --stage (sft_roles|rl_roles)", file=sys.stderr)
        return 2
    if not args.journal:
        print("ошибка: не задан путь к журналу", file=sys.stderr)
        return 2
    return run_check(args.stage, Path(args.journal), args.json)


if __name__ == "__main__":
    sys.exit(main())
