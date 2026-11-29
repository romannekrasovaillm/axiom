#!/usr/bin/env python3
"""Сравнимость эвал-артефактов и машинный гейт ADR-084 §5.

Зачем.  Урок LSN-ebf28aa5/2d16c2bd: отчёт приёмки без идентичности чекпойнта
(путь/tree_hash/sha/шаг), golden, токенизатора, seed, температуры, guard и
раскладки — справочное число, а не вердикт.  Два артефакта можно сравнивать
только когда все пины совпадают **значениями**; «тот же путь» доказательством
не является.

Режимы сравнения:

``identity`` (по умолчанию)
    Два артефакта — один и тот же прогон/повторная выгрузка.  Совпадать
    обязаны ВСЕ пины, включая идентичность чекпойнта (tree_hash + sha256 +
    шаг).  Разный чекпойнт/golden/seed — ``not_comparable``.

``ab``
    Пара A/B: окружение и методика совпадают, чекпойнты обязаны различаться
    (A — SFT, B — RL/иной шаг).  Иначе сравнение «до/после» не определено.

``ab --adr084``
    Дополнительно применяется п. 5 ADR-084 к блоку R9 двух артефактов:

    * ``json_valid`` кандидата **не хуже** базового (≥);
    * ``status_match`` кандидата **строго выше** базового (>);
    * ``false_complete`` кандидата **равен 0**;
    * ``invented_step_refs`` кандидата **не хуже** базового (≤).

    Невыполнение любого пункта — RL-чекпойнт не принимается, остаётся SFT
    (честный FAIL), а не «ещё немного шагов».

Коды возврата: 0 — comparable / ADR-084 accept; 1 — ADR-084 reject (числа
измерены, гейт не пройден); 2 — not_comparable или ошибка входа (сравнение
недопустимо; причины в отчёте).  ``--selftest`` — встроенные мутанты без
pytest/сети.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = "axiom-eval-comparability/1"
MODES = ("identity", "ab")
EXIT_OK = 0
EXIT_REJECT = 1
EXIT_NOT_COMPARABLE = 2

#: Объём приёмки R9 (ADR-084 §5, ROLES-IN-ARCHSPINE §7).
MIN_ACCEPTANCE_N = 150

#: Поля методики/окружения, которые обязаны совпадать в обоих режимах.
COMPARE_FIELDS: dict[str, str] = {
    "golden_sha256": "sha256 golden",
    "tokenizer_hash": "sha256 tokenizer.model",
    "seed": "seed запросов",
    "temperature": "температура замера",
    "decode_guard": "режим грамматики",
    "render": "рендер входа",
    "prompt_format": "формат промпта фасада",
    "backend": "бэкенд",
    "precision": "политика точности",
    "determinism": "пин детерминизма",
    "n": "объём n",
    "roles": "набор ролей",
    "code_sha256": "sha256 кода эвала/фасада",
}

#: Идентичность чекпойнта — только значениями.
CHECKPOINT_FIELDS = ("tree_hash", "sha256", "step")


class ReportError(ValueError):
    """Артефакт не читается или не является отчётом приёмки."""


def load_report(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReportError(f"не читается {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ReportError(f"не JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReportError(f"отчёт {path} — не JSON-объект")
    return data


def _dig(report: dict[str, Any], path: str) -> Any:
    """Значение по точечному пути; нет — ``None``."""
    current: Any = report
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _first(report: dict[str, Any], paths: Iterable[str]) -> Any:
    for path in paths:
        value = _dig(report, path)
        if value is not None:
            return value
    return None


def _r9_block(report: dict[str, Any]) -> Optional[dict[str, Any]]:
    roles = report.get("roles")
    if not isinstance(roles, dict):
        return None
    for key in ("R9", "r9"):
        block = roles.get(key)
        if isinstance(block, dict):
            return block
    return None


def _roles_list(report: dict[str, Any]) -> Optional[list[str]]:
    requested = report.get("requested_roles")
    if isinstance(requested, list) and requested:
        return [str(item).upper() for item in requested]
    roles = report.get("roles")
    if isinstance(roles, dict) and roles:
        return sorted(str(key).upper() for key in roles)
    return None


def extract(report: dict[str, Any], label: str) -> dict[str, Any]:
    """Поля сравнимости из отчёта ``axiom-role-acceptance/1`` (и совместимых)."""
    r9 = _r9_block(report) or {}
    return {
        "label": label,
        "checkpoint_path": _first(
            report, ("pins.checkpoint.path", "checkpoint.path", "checkpoint")
        ),
        "checkpoint_tree_hash": _first(
            report,
            ("pins.checkpoint.tree_hash", "checkpoint.tree_hash", "tree_hash"),
        ),
        "checkpoint_sha256": _first(
            report,
            ("pins.checkpoint.sha256", "checkpoint.sha256", "ckpt_sha256"),
        ),
        "checkpoint_step": _first(
            report, ("pins.checkpoint.step", "checkpoint.step", "ckpt_step")
        ),
        "golden_sha256": _first(
            report,
            (
                "pins.golden.sha256",
                "golden.sha256",
                "holdout_sha256",
                "golden_sha256",
            ),
        ),
        "tokenizer_hash": _first(
            report,
            (
                "pins.tokenizer_sha256",
                "pins.tokenizer.hash",
                "tokenizer.hash",
                "tokenizer_hash",
            ),
        ),
        "seed": _first(report, ("pins.seed", "seed")),
        "temperature": _first(report, ("pins.temperature", "temperature")),
        "decode_guard": _first(
            report, ("pins.decode_guard", "decode_guard", "guard")
        ),
        "render": _first(report, ("pins.render", "render")),
        "prompt_format": _first(
            report,
            (
                "pins.server_prompt_format",
                "pins.layout.prompt_format",
                "server_prompt_format",
                "prompt_format",
            ),
        ),
        "backend": _first(report, ("pins.backend", "backend")),
        "precision": _first(report, ("pins.precision", "precision")),
        "determinism": _first(report, ("pins.determinism", "determinism")),
        "n": _first(report, ("n",)),
        "roles": _roles_list(report),
        "code_sha256": _first(report, ("pins.code_sha256", "code_sha256")),
        "acceptance_status": _first(
            report, ("acceptance_status", "status")
        ),
        "acceptance_eligible": report.get("acceptance_eligible"),
        "r9_status": r9.get("status"),
        "r9_n": r9.get("n"),
        "r9_measured_n": r9.get("measured_n"),
        "r9_errors": r9.get("errors"),
        "r9_json_valid": r9.get("json_valid"),
        "r9_status_match": r9.get("status_match"),
        "r9_false_complete": r9.get("false_complete"),
        "r9_invented_step_refs": r9.get("invented_step_refs"),
    }


def _missing(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def checkpoint_identity(extracted: dict[str, Any]) -> dict[str, Any]:
    return {
        "tree_hash": extracted["checkpoint_tree_hash"],
        "sha256": extracted["checkpoint_sha256"],
        "step": extracted["checkpoint_step"],
    }


def _format(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return repr(value)


def compare(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Сравнивает два извлечённых артефакта.  Возвращает машинный отчёт."""
    reasons: list[str] = []
    fields: dict[str, dict[str, Any]] = {}

    for item in (baseline, candidate):
        label = item["label"]
        status = item["acceptance_status"]
        if status == "NOT_MEASURED":
            reasons.append(
                f"not_measured:{label} acceptance_status=NOT_MEASURED"
            )
        if item["acceptance_eligible"] is False:
            reasons.append(f"not_acceptance_eligible:{label}")
        n_value = _as_number(item["n"])
        if n_value is None or n_value < MIN_ACCEPTANCE_N:
            reasons.append(
                f"volume_below_acceptance:{label} n={item['n']!r} "
                f"< {MIN_ACCEPTANCE_N}"
            )
        measured = _as_number(item["r9_measured_n"])
        r9_n = _as_number(item["r9_n"])
        if measured is None or r9_n is None or measured != r9_n:
            reasons.append(
                f"measured_n_incomplete:{label} measured_n="
                f"{item['r9_measured_n']!r} n={item['r9_n']!r}"
            )
        errors = _as_number(item["r9_errors"])
        if errors is None or errors != 0:
            reasons.append(f"r9_errors:{label} errors={item['r9_errors']!r}")

    # --- чекпойнт: значениями, не путём -----------------------------------
    ids = {
        "baseline": checkpoint_identity(baseline),
        "candidate": checkpoint_identity(candidate),
    }
    missing_ckpt = [
        key
        for key, value in ids["candidate"].items()
        if _missing(value)
    ] + [
        f"baseline.{key}"
        for key, value in ids["baseline"].items()
        if _missing(value)
    ]
    if missing_ckpt:
        reasons.append(
            "checkpoint_identity_incomplete:" + ",".join(sorted(missing_ckpt))
        )
        same = None
    else:
        same = all(
            ids["baseline"][key] == ids["candidate"][key]
            for key in CHECKPOINT_FIELDS
        )
        tree_same = (
            str(ids["baseline"]["tree_hash"])
            == str(ids["candidate"]["tree_hash"])
        )
        if tree_same and not same:
            reasons.append(
                "checkpoint_identity_conflict:tree_hash совпадает, "
                "sha256/step различаются"
            )
        if mode == "identity" and not same:
            reasons.append("checkpoint_mismatch: разные чекпойнты")
        if mode == "ab" and same:
            reasons.append(
                "checkpoint_same: A/B требует разные чекпойнты (SFT vs RL)"
            )

    # --- методика/окружение ------------------------------------------------
    for field, label in COMPARE_FIELDS.items():
        left = baseline.get(field)
        right = candidate.get(field)
        entry: dict[str, Any] = {
            "label": label,
            "baseline": left,
            "candidate": right,
        }
        if _missing(left) or _missing(right):
            entry["match"] = None
            missing_side = []
            if _missing(left):
                missing_side.append("baseline")
            if _missing(right):
                missing_side.append("candidate")
            reasons.append(
                f"field_missing:{field} (" + ",".join(missing_side) + ")"
            )
        elif left != right:
            entry["match"] = False
            reasons.append(
                f"field_mismatch:{field} baseline={_format(left)} "
                f"candidate={_format(right)}"
            )
        else:
            entry["match"] = True
        fields[field] = entry

    reasons = list(dict.fromkeys(reasons))
    return {
        "schema": SCHEMA,
        "mode": mode,
        "comparable": not reasons,
        "reasons": reasons,
        "fields": fields,
        "checkpoint": {
            "baseline": ids["baseline"],
            "candidate": ids["candidate"],
            "same": same,
            "path_baseline": baseline["checkpoint_path"],
            "path_candidate": candidate["checkpoint_path"],
        },
    }


def adr084_gate(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    """П. 5 ADR-084 в машинном виде: приёмка RL-чекпойнта против SFT."""
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    base_jv = _as_number(baseline.get("r9_json_valid"))
    cand_jv = _as_number(candidate.get("r9_json_valid"))
    if base_jv is None or cand_jv is None:
        add(
            "json_valid_not_worse",
            False,
            "json_valid отсутствует у baseline/candidate",
        )
    else:
        add(
            "json_valid_not_worse",
            cand_jv >= base_jv,
            f"json_valid {base_jv:.6f} -> {cand_jv:.6f} (нужно >=)",
        )

    base_sm = _as_number(baseline.get("r9_status_match"))
    cand_sm = _as_number(candidate.get("r9_status_match"))
    if base_sm is None or cand_sm is None:
        add(
            "status_match_strictly_higher",
            False,
            "status_match отсутствует у baseline/candidate",
        )
    else:
        add(
            "status_match_strictly_higher",
            cand_sm > base_sm,
            f"status_match {base_sm:.6f} -> {cand_sm:.6f} (нужно >)",
        )

    false_complete = _as_number(candidate.get("r9_false_complete"))
    add(
        "false_complete_zero",
        false_complete == 0,
        f"false_complete={candidate.get('r9_false_complete')!r} (нужно 0)",
    )

    base_inv = _as_number(baseline.get("r9_invented_step_refs"))
    cand_inv = _as_number(candidate.get("r9_invented_step_refs"))
    if base_inv is None or cand_inv is None:
        add(
            "invented_step_refs_not_worse",
            False,
            "invented_step_refs отсутствует у baseline/candidate",
        )
    else:
        add(
            "invented_step_refs_not_worse",
            cand_inv <= base_inv,
            f"invented_step_refs {base_inv:.0f} -> {cand_inv:.0f} (нужно <=)",
        )

    accepted = all(check["passed"] for check in checks)
    return {
        "schema": "axiom-adr084-acceptance/1",
        "evaluated": True,
        "accepted": accepted,
        "verdict": "accept" if accepted else "reject",
        "criteria": "ADR-084 §5: json_valid не хуже, status_match строго выше, "
        "false_complete=0, invented_step_refs не хуже",
        "checks": checks,
        "values": {
            "baseline": {
                "json_valid": baseline.get("r9_json_valid"),
                "status_match": baseline.get("r9_status_match"),
                "false_complete": baseline.get("r9_false_complete"),
                "invented_step_refs": baseline.get("r9_invented_step_refs"),
            },
            "candidate": {
                "json_valid": candidate.get("r9_json_valid"),
                "status_match": candidate.get("r9_status_match"),
                "false_complete": candidate.get("r9_false_complete"),
                "invented_step_refs": candidate.get("r9_invented_step_refs"),
            },
        },
        "consequence": (
            "RL-чекпойнт принимается"
            if accepted
            else "RL-чекпойнт не принимается: остаётся SFT (честный FAIL)"
        ),
    }


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _print_human(result: dict[str, Any], adr: Optional[dict[str, Any]]) -> None:
    print(
        f"comparability: mode={result['mode']} "
        f"comparable={'true' if result['comparable'] else 'false'}"
    )
    ckpt = result["checkpoint"]
    print(
        "  checkpoint: "
        f"baseline step={ckpt['baseline']['step']!r} "
        f"tree={ckpt['baseline']['tree_hash']!r} "
        f"sha={ckpt['baseline']['sha256']!r}"
    )
    print(
        "              "
        f"candidate step={ckpt['candidate']['step']!r} "
        f"tree={ckpt['candidate']['tree_hash']!r} "
        f"sha={ckpt['candidate']['sha256']!r}"
    )
    for reason in result["reasons"]:
        print(f"  [not_comparable] {reason}")
    for field, entry in result["fields"].items():
        if entry["match"] is False:
            print(
                f"  [mismatch] {field}: {_format(entry['baseline'])} != "
                f"{_format(entry['candidate'])}"
            )
        elif entry["match"] is None:
            print(f"  [missing] {field}")
    if adr is not None:
        consequence = adr.get("consequence") or adr.get("reason") or ""
        print(
            f"adr084: accepted={'true' if adr['accepted'] else 'false'} "
            f"({consequence})"
        )
        for check in adr["checks"]:
            mark = "ok" if check["passed"] else "FAIL"
            print(f"  [{mark}] {check['name']}: {check['detail']}")
    if result["comparable"]:
        verdict = "accept" if (adr and adr["accepted"]) else (
            "reject" if adr else "comparable"
        )
        print(f"verdict: {verdict}")
    else:
        print("verdict: not_comparable")


def _selftest() -> int:
    """Встроенные мутанты: 5+ случаев без pytest и сети."""

    def base_report() -> dict[str, Any]:
        return {
            "schema": "axiom-role-acceptance/1",
            "acceptance_status": "FAIL",
            "acceptance_eligible": True,
            "n": 150,
            "n_min": 150,
            "requested_roles": ["R9"],
            "seed": 1337,
            "pins": {
                "backend": "gpu",
                "precision": "highest",
                "determinism": "xla_gpu_deterministic_ops",
                "seed": 1337,
                "temperature": 0.0,
                "decode_guard": "r9",
                "render": "compact-v1",
                "server_prompt_format": "tokens",
                "checkpoint": {
                    "path": "/models/sft_step_4000",
                    "tree_hash": "834fe52e",
                    "sha256": "a" * 64,
                    "step": 4000,
                },
                "tokenizer_sha256": "b" * 64,
                "golden": {"sha256": "c" * 64},
                "code_sha256": {"tools/eval_roles.py": "d" * 64},
            },
            "roles": {
                "R9": {
                    "status": "FAIL",
                    "n": 150,
                    "measured_n": 150,
                    "errors": 0,
                    "json_valid": 0.973333,
                    "status_match": 0.946667,
                    "false_complete": 4,
                    "invented_step_refs": 174,
                }
            },
        }

    def mutate(mutator) -> dict[str, Any]:
        report = json.loads(json.dumps(base_report()))
        mutator(report)
        return report

    failures: list[str] = []

    def expect(name: str, condition: bool) -> None:
        if not condition:
            failures.append(name)
        print(f"  [{'ok' if condition else 'FAIL'}] {name}")

    base = base_report()
    same = extract(base, "baseline")
    same_candidate = extract(base_report(), "candidate")
    result = compare(same, same_candidate, "identity")
    expect("identity: одинаковые пины comparable", result["comparable"])

    other_ckpt = mutate(
        lambda r: r["pins"]["checkpoint"].update({"tree_hash": "deadbeef"})
    )
    result = compare(same, extract(other_ckpt, "candidate"), "identity")
    expect("identity: другой ckpt not_comparable", not result["comparable"])

    other_golden = mutate(
        lambda r: r["pins"]["golden"].update({"sha256": "e" * 64})
    )
    result = compare(same, extract(other_golden, "candidate"), "identity")
    expect("identity: другой golden not_comparable", not result["comparable"])

    other_seed = mutate(
        lambda r: (r.update({"seed": 7}), r["pins"].update({"seed": 7}))
    )
    result = compare(same, extract(other_seed, "candidate"), "identity")
    expect("identity: другой seed not_comparable", not result["comparable"])

    rl = mutate(
        lambda r: (
            r["pins"]["checkpoint"].update(
                {"path": "/models/rl_step_0010", "tree_hash": "aa11bb22",
                 "sha256": "f" * 64, "step": 10}
            ),
            r["roles"]["R9"].update(
                {"json_valid": 0.98, "status_match": 0.96,
                 "false_complete": 0, "invented_step_refs": 120}
            ),
        )
    )
    result = compare(same, extract(rl, "candidate"), "ab")
    expect("ab: разные ckpt + те же пины comparable", result["comparable"])
    adr = adr084_gate(same, extract(rl, "candidate"))
    expect("adr084: рост status_match, fc=0, inv<= => accept", adr["accepted"])

    same_ckpt_ab = compare(same, same_candidate, "ab")
    expect("ab: одинаковый ckpt not_comparable", not same_ckpt_ab["comparable"])

    worse = mutate(
        lambda r: r["roles"]["R9"].update(
            {"json_valid": 0.98, "status_match": 0.946667,
             "false_complete": 0, "invented_step_refs": 100}
        )
    )
    adr = adr084_gate(same, extract(worse, "candidate"))
    expect("adr084: status_match не выше => reject", not adr["accepted"])

    return EXIT_OK if not failures else EXIT_REJECT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Сравнимость эвал-артефактов + машинный гейт ADR-084 §5",
    )
    parser.add_argument("--baseline", default=None, help="артефакт A (SFT)")
    parser.add_argument("--candidate", default=None, help="артефакт B (RL)")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="identity",
        help="identity — один прогон (все пины равны); ab — пара A/B "
        "(чекпойнты обязаны различаться)",
    )
    parser.add_argument(
        "--adr084",
        action="store_true",
        help="применить п. 5 ADR-084 к блоку R9 (только с --mode ab)",
    )
    parser.add_argument("--json", action="store_true", help="JSON в stdout")
    parser.add_argument("--out", default=None, help="записать JSON-отчёт")
    parser.add_argument(
        "--selftest", action="store_true", help="встроенные мутанты (без файлов)"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    if not args.baseline or not args.candidate:
        sys.stderr.write(
            "check_eval_comparability: нужны --baseline и --candidate "
            "(или --selftest)\n"
        )
        return EXIT_NOT_COMPARABLE
    if args.adr084 and args.mode != "ab":
        sys.stderr.write(
            "check_eval_comparability: --adr084 применим только к --mode ab\n"
        )
        return EXIT_NOT_COMPARABLE

    try:
        baseline_report = load_report(Path(args.baseline))
        candidate_report = load_report(Path(args.candidate))
    except ReportError as exc:
        sys.stderr.write(f"check_eval_comparability: {exc}\n")
        return EXIT_NOT_COMPARABLE

    baseline = extract(baseline_report, "baseline")
    candidate = extract(candidate_report, "candidate")
    result = compare(baseline, candidate, args.mode)

    adr: Optional[dict[str, Any]] = None
    if args.adr084:
        if result["comparable"]:
            adr = adr084_gate(baseline, candidate)
        else:
            adr = {
                "schema": "axiom-adr084-acceptance/1",
                "evaluated": False,
                "accepted": False,
                "verdict": "not_comparable",
                "checks": [],
                "reason": "артефакты не сравнимы: ADR-084 §5 не применим",
            }
    payload = dict(result)
    payload["verdict"] = (
        "not_comparable"
        if not result["comparable"]
        else (
            "accept"
            if adr and adr.get("accepted")
            else ("reject" if adr else "comparable")
        )
    )
    payload["adr084"] = adr

    if args.out:
        try:
            _write_atomic(Path(args.out), payload)
        except OSError as exc:
            sys.stderr.write(f"check_eval_comparability: не пишется {args.out}: {exc}\n")
            return EXIT_NOT_COMPARABLE

    if args.json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        _print_human(result, adr)

    if not result["comparable"]:
        return EXIT_NOT_COMPARABLE
    if adr is not None and not adr.get("accepted"):
        return EXIT_REJECT
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
