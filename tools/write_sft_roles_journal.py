#!/usr/bin/env python3
"""Журнал стадии ``sft_roles`` из нативного журнала SFT-раннера (stage_set v2).

Зачем.  ``tools/run_sft_smoke.py`` пишет журнал ``sft-stage-journal/v1`` с
``stage: "sft"`` и ищет смету по зашитому шаблону ``sft-smoke-<дата>.json``:
сам он имя стадии ``sft_roles`` не знает (W2-10: на журнале v2e проверщик
``tools/check_stage_journal.py`` даёт FAIL ×10 — честно, но каждый новый прогон
повторял бы дефект).  Роль-стадия обязана оставить журнал по
``docs/specs/SFT-ROLES-STAGE.delta.md`` §3 (ADR-078 п. 2–3).

Инструмент ничего не выдумывает: каждое поле результата — копия значения из
трёх источников, а их согласованность проверяется до записи (fail-closed):

* **нативный журнал** стадии (``--native``): статус, токены, лоссы, сид, QAT,
  чекпойнт (``tree_hash``), GPU-часы, wall-clock, пины рецепта (шаги, ``seq_len``,
  оптимизатор, конфиг, токенизатор, база);
* **манифест оракульного набора** (``--manifest``, ``tools/build_r9_oracle_sft.py``):
  ``sha256`` и число записей train — обязаны совпасть с тем, что реально читал
  раннер (``dataset_card``), иначе стадия училась не на том наборе; число
  исключённых golden — только из измеренной проверки (``golden ∩ train``);
* **смета** (``evidence/budget/<budget-ref>.json``): ``budget_hours``; файла нет —
  отказ (а не ``estimate_present: false`` в журнале).

Нативный журнал не переписывается — он факт.  Результат — новый файл
(по умолчанию ``sft_roles-journal.json`` рядом с ним), проверяемый тем же
контрактным проверщиком ``check_stage_journal.check_journal`` в процессе;
абсолютные пути в результате запрещены (ADR-014 п. 8) — при обнаружении отказ
с перечнем полей, а не тихая правка.

CLI::

    python3 tools/write_sft_roles_journal.py \\
        --native evidence/runs/axiom-sft-r9-v3-oracle/stage-journal.json \\
        --manifest ~/gb10-shared/datasets/roles/roles-r9-oracle-s1337/r9/manifest.json \\
        --run-ref axiom-sft-r9-v3-oracle --variant V2 --role r9 \\
        [--out evidence/runs/axiom-sft-r9-v3-oracle/sft_roles-journal.json] [--json]

Коды возврата: ``0`` — журнал записан и проходит контракт; ``1`` — записан, но
контракт не пройден (находки напечатаны по именам полей); ``2`` — вывод
невозможен (источник неполон или противоречив), файл не записан.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import build_r9_oracle_sft as oracle_sft  # noqa: E402  (портативные пути)
import check_stage_journal  # noqa: E402  (контракт полей sft_roles — единый источник)

#: Схема производного журнала и ожидаемая схема нативного (sft-stage-journal/v1).
JOURNAL_SCHEMA = "axiom-sft-roles-journal/1"
NATIVE_SCHEMA = "sft-stage-journal/v1"
STAGE = check_stage_journal.SFT_ROLES_STAGE
STAGE_SET_VERSION = check_stage_journal.STAGE_SET_VERSION
VARIANTS = tuple(check_stage_journal.VARIANTS)
BUDGET_DIR = Path("evidence") / "budget"


class DeriveError(RuntimeError):
    """Журнал вывести нельзя: источник неполон или противоречив."""


# ---------------------------------------------------------------------------
# Чтение источников
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path, what: str) -> Any:
    if not path.is_file():
        raise DeriveError(f"{what} не найден: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DeriveError(f"{what} не читается: {path}: {exc}") from exc


def _pick(container: Any, path: Sequence[str], what: str) -> Any:
    """Значение по цепочке ключей; отсутствие — отказ с именем поля."""
    node = container
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise DeriveError(f"{what}: нет поля {'.'.join(path)!r}")
        node = node[key]
    return node


def _number(value: Any, what: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DeriveError(f"{what}: не число ({value!r})")
    if positive and value <= 0:
        raise DeriveError(f"{what}: должно быть > 0 ({value!r})")
    return value


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeriveError(f"{what}: пусто или не строка")
    return value


def display_path(path: Path, repo_root: Path) -> str:
    """Путь для артефакта: относительно корня репозитория либо ``~/…``/``$HOME/…``."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except (OSError, ValueError):
        return oracle_sft.portable_path(path)


# ---------------------------------------------------------------------------
# Вывод журнала
# ---------------------------------------------------------------------------


def derive(
    native_path: Path,
    manifest_path: Path,
    *,
    run_ref: str,
    variant: str,
    roles: Sequence[str],
    budget_ref: str,
    repo_root: Path,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise DeriveError(f"--variant {variant!r} вне {VARIANTS} (ADR-078 п. 3)")
    if not run_ref.strip():
        raise DeriveError("--run-ref пуст")
    roles = [str(role).strip().lower() for role in roles if str(role).strip()]
    if not roles:
        raise DeriveError("нужна хотя бы одна --role")

    native = _load_json(native_path, "нативный журнал")
    manifest = _load_json(manifest_path, "манифест набора")
    if not isinstance(native, dict) or native.get("schema") != NATIVE_SCHEMA:
        raise DeriveError(
            f"нативный журнал: schema={native.get('schema') if isinstance(native, dict) else None!r}, "
            f"ожидается {NATIVE_SCHEMA!r}"
        )
    if not isinstance(manifest, dict) or manifest.get("schema") != oracle_sft.MANIFEST_SCHEMA:
        raise DeriveError(
            "манифест набора: schema="
            f"{manifest.get('schema') if isinstance(manifest, dict) else None!r}, "
            f"ожидается {oracle_sft.MANIFEST_SCHEMA!r}"
        )

    # --- согласованность «стадия читала именно этот набор» -------------------
    train_sha = _text(_pick(manifest, ("outputs", "train", "sha256"), "манифест"), "манифест: outputs.train.sha256")
    native_sha = _text(_pick(native, ("dataset_card", "sha256"), "нативный журнал"), "нативный журнал: dataset_card.sha256")
    if train_sha != native_sha:
        raise DeriveError(
            "стадия обучалась не на оракульном наборе: dataset_card.sha256="
            f"{native_sha[:12]}…, манифест outputs.train.sha256={train_sha[:12]}…"
        )
    train_n = int(_pick(manifest, ("n",), "манифест"))
    native_lines = int(_pick(native, ("dataset_card", "lines"), "нативный журнал"))
    declared_records = int(_pick(manifest, ("outputs", "train", "records"), "манифест"))
    if not train_n == native_lines == declared_records:
        raise DeriveError(
            f"число записей train расходится: манифест n={train_n}, "
            f"outputs.train.records={declared_records}, dataset_card.lines={native_lines}"
        )
    golden_check = _pick(manifest, ("golden_check",), "манифест")
    if not isinstance(golden_check, dict) or golden_check.get("status") != "ok":
        raise DeriveError(
            "golden ∩ train не измерен (manifest.golden_check.status="
            f"{golden_check.get('status') if isinstance(golden_check, dict) else None!r}): "
            "sft_roles требует golden_excluded из измеренной проверки (AD-12)"
        )
    golden_excluded = int(_pick(golden_check, ("golden_excluded",), "манифест"))
    if golden_excluded < 0:
        raise DeriveError("manifest.golden_check.golden_excluded < 0")
    licenses = _pick(manifest, ("license",), "манифест")
    if not isinstance(licenses, list) or not licenses or not all(
        isinstance(item, str) and item.strip() for item in licenses
    ):
        raise DeriveError("манифест: license — не непустой список строк")

    # --- смета (AD-8/C-041): файл обязан существовать ------------------------
    estimate_path = repo_root / BUDGET_DIR / f"{budget_ref}.json"
    estimate = _load_json(estimate_path, f"смета {budget_ref!r}")
    if not isinstance(estimate, dict):
        raise DeriveError(f"смета {budget_ref!r} — не JSON-объект")
    estimate_ref = str(estimate.get("run_ref", ""))
    if estimate_ref != budget_ref:
        raise DeriveError(
            f"смета {budget_ref!r}: run_ref={estimate_ref!r} (гейт C-041 требует равенства)"
        )
    budget_hours = _number(
        estimate.get("gpu_hours_estimate"), "смета: gpu_hours_estimate", positive=True
    )

    # --- поля нативного журнала ----------------------------------------------
    status = _text(native.get("status"), "нативный журнал: status")
    tokens_seen = _number(native.get("tokens_seen"), "нативный журнал: tokens_seen", positive=True)
    loss_first = _number(native.get("loss_first"), "нативный журнал: loss_first")
    loss_last = _number(native.get("loss_last"), "нативный журнал: loss_last")
    seed = native.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DeriveError("нативный журнал: seed не целое")
    qat_weights = _text(native.get("qat_weights"), "нативный журнал: qat_weights")
    if qat_weights not in ("on", "off"):
        raise DeriveError(f"нативный журнал: qat_weights={qat_weights!r} вне on/off")
    checkpoint = _pick(native, ("checkpoint",), "нативный журнал")
    if not isinstance(checkpoint, dict):
        raise DeriveError("нативный журнал: checkpoint не объект")
    tree_hash = _text(checkpoint.get("tree_hash"), "нативный журнал: checkpoint.tree_hash")
    checkpoint_path = _text(
        checkpoint.get("canonical") or checkpoint.get("path"),
        "нативный журнал: checkpoint.canonical",
    )
    if checkpoint.get("roundtrip_ok") is not True:
        raise DeriveError(
            "нативный журнал: checkpoint.roundtrip_ok не True (спека §4 п. 4: "
            "Orbax round-trip, tree_hash совпадает после перезагрузки)"
        )
    gpu_hours = _number(native.get("gpu_hours_actual"), "нативный журнал: gpu_hours_actual")
    wall_clock_s = _number(native.get("wall_clock_s"), "нативный журнал: wall_clock_s")
    pool = _pick(native, ("pool",), "нативный журнал")
    optimizer = _pick(native, ("optimizer",), "нативный журнал")
    model_config = _pick(native, ("model_config",), "нативный журнал")
    tokenizer = _pick(native, ("tokenizer",), "нативный журнал")
    backend = native.get("backend")
    periodic = _pick(native, ("periodic_checkpoints",), "нативный журнал")
    for block, name in ((pool, "pool"), (optimizer, "optimizer"), (model_config, "model_config"), (tokenizer, "tokenizer"), (periodic, "periodic_checkpoints")):
        if not isinstance(block, dict):
            raise DeriveError(f"нативный журнал: {name} не объект")

    journal: dict[str, Any] = {
        "schema": JOURNAL_SCHEMA,
        "run_ref": run_ref,
        "stage": STAGE,
        "stage_set_version": STAGE_SET_VERSION,
        "status": status,
        "variant": variant,
        "roles": list(roles),
        "dataset_card": {
            "name": "r9-oracle-minimal-contract",
            "sha256": train_sha,
            "train": train_n,
            "golden_excluded": golden_excluded,
            "licenses": list(licenses),
            "render": _pick(manifest, ("render", "id"), "манифест"),
            "target": _pick(manifest, ("oracle", "contract"), "манифест"),
            "oracle": _pick(manifest, ("oracle", "name"), "манифест"),
            "recipe_ref": _pick(manifest, ("recipe_ref",), "манифест"),
        },
        "tokens_seen": tokens_seen,
        "loss_first": loss_first,
        "loss_last": loss_last,
        "seed": seed,
        "qat_weights": qat_weights,
        "checkpoint": {"path": checkpoint_path, "tree_hash": tree_hash, "format": "orbax"},
        "gpu_hours": gpu_hours,
        "budget_hours": budget_hours,
        "wall_clock_s": wall_clock_s,
        "budget": {
            "run_ref": budget_ref,
            "estimate_path": f"{BUDGET_DIR.as_posix()}/{budget_ref}.json",
            "estimate_present": True,
            "gpu_hours_estimate": budget_hours,
            "gpu_hours_actual": gpu_hours,
            "within_limit": bool(gpu_hours <= budget_hours),
            "limit_usd": estimate.get("limit_usd"),
            "usd_estimate": estimate.get("usd_estimate"),
        },
        "steps": native.get("steps"),
        "seq_len": pool.get("seq_len"),
        "optimizer": optimizer,
        "model_config": {
            "config_source": model_config.get("config_source"),
            "config_sha256": model_config.get("config_sha256"),
            "preset": model_config.get("preset"),
            "vocab_size": model_config.get("vocab_size"),
            "hidden": model_config.get("hidden"),
            "num_layers": model_config.get("num_layers"),
            "dtype": model_config.get("dtype"),
        },
        "tokenizer": {"hash": tokenizer.get("hash"), "format": tokenizer.get("format")},
        "base_checkpoint": native.get("base_checkpoint"),
        "base_tree_hash": native.get("base_tree_hash"),
        "periodic_checkpoints": {
            "save_every": periodic.get("save_every"),
            "keep_last": periodic.get("keep_last"),
            "canonical": periodic.get("canonical"),
        },
        "pool": {
            key: pool.get(key)
            for key in (
                "docs", "sequences", "tokens", "tokens_per_step", "masked_tokens",
                "mask_ratio", "epochs_over_pool", "shuffle_seed",
            )
        },
        "timing": native.get("timing"),
        "backend": backend,
        # Раннер пишет scale="smoke" всегда (hard-coded); факт масштаба — steps/pool.
        "scale": native.get("scale"),
        "scale_note": (
            "scale перенесён из нативного журнала как есть: tools/run_sft_smoke.py "
            "пишет \"smoke\" независимо от --steps; фактический масштаб — поля "
            "steps и pool (один проход по набору)"
        ),
        "provenance": {
            "native_journal": {
                "path": display_path(native_path, repo_root),
                "sha256": _sha256(native_path),
                "schema": native.get("schema"),
            },
            "source_manifest": {
                "path": display_path(manifest_path, repo_root),
                "sha256": _sha256(manifest_path),
                "schema": manifest.get("schema"),
            },
            "native_run_ref": native.get("run_ref"),
            "native_budget_run_ref": (native.get("budget") or {}).get("run_ref")
            if isinstance(native.get("budget"), dict)
            else None,
        },
    }

    absolute = check_stage_journal._walk_paths(journal)
    if absolute:
        raise DeriveError(
            "абсолютные пути в источниках (ADR-014 п. 8): "
            + "; ".join(f"{field}={value!r}" for field, value in absolute[:10])
        )
    return journal


def check(journal: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return check_stage_journal.check_journal(journal, STAGE)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Журнал стадии sft_roles (stage_set v2) из нативного журнала SFT: "
            "копии полей, проверка согласованности, без выдумывания"
        )
    )
    parser.add_argument("--native", required=True, help="stage-journal.json стадии SFT")
    parser.add_argument("--manifest", required=True, help="manifest.json оракульного набора")
    parser.add_argument("--run-ref", required=True, help="имя прогона стадии")
    parser.add_argument(
        "--variant", default="V2", choices=VARIANTS,
        help="форма обучения по ADR-078 п. 3 (по умолчанию V2 — по роли)",
    )
    parser.add_argument(
        "--role", action="append", default=None,
        help="имя роли (можно несколько раз; по умолчанию r9)",
    )
    parser.add_argument(
        "--budget-ref", default=None,
        help="run_ref сметы в evidence/budget (по умолчанию = --run-ref)",
    )
    parser.add_argument("--out", default=None, help="файл результата (по умолчанию sft_roles-journal.json рядом с --native)")
    parser.add_argument("--repo", default=None, help="корень репозитория (по умолчанию — каталог кейса)")
    parser.add_argument("--json", action="store_true", help="печать журнала и вердикта в stdout")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(args.repo).expanduser() if args.repo else CASE_DIR
    native_path = Path(args.native).expanduser()
    manifest_path = Path(args.manifest).expanduser()
    out_path = (
        Path(args.out).expanduser()
        if args.out
        else native_path.parent / "sft_roles-journal.json"
    )
    try:
        journal = derive(
            native_path,
            manifest_path,
            run_ref=args.run_ref,
            variant=args.variant,
            roles=args.role or ["r9"],
            budget_ref=args.budget_ref or args.run_ref,
            repo_root=repo_root,
        )
    except DeriveError as exc:
        print(f"write_sft_roles_journal: {exc}", file=sys.stderr)
        return 2
    findings, warnings = check(journal)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oracle_sft.write_bytes_atomic(out_path, oracle_sft.dump_json(journal))
    if args.json:
        print(
            json.dumps(
                {
                    "out": str(out_path),
                    "verdict": "FAIL" if findings else "PASS",
                    "findings": findings,
                    "warnings": warnings,
                    "journal": journal,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for item in findings:
            print(f"finding: {item['field']}: {item['message']}", file=sys.stderr)
        for item in warnings:
            print(f"warning: {item['field']}: {item['message']}", file=sys.stderr)
        print(
            f"write_sft_roles_journal: {'FAIL' if findings else 'PASS'} "
            f"(находок: {len(findings)}, предупреждений: {len(warnings)}) -> {out_path}",
            file=sys.stderr,
        )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
