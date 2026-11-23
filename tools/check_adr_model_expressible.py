#!/usr/bin/env python3
"""C-061 — ADR модели обязан быть представим конфигом (fail-closed, --selftest).

Почему страж существует
-----------------------
Решение «модель такая-то» живёт в ADR прозой (таблица §1: слоёв, KDA/MLA,
экспертов, total/active). Запустить его можно только конфигом
``net/config-*.json``, который принимает схема (``net/config.validate_config``)
и чьи числа воспроизводит расчёт (``net.model.param_count``). Пока эти две
стороны не связаны механически, они расходятся молча: ADR-071 объявлял
10 слоёв как 8 KDA + 2 MLA и ``moe_num_shared = 0`` — схема такое отвергает
(``tail % 4 == 0``; ``moe_num_shared >= 1``), а числа 195,9M/44,3M не
воспроизводятся ни одной легальной композицией. Оба факта формально «зелёные»:
проверять было нечего, конфига не существовало.

Что сверяет страж (по декларативной карте ``tools/adr_model_map.yaml``)
----------------------------------------------------------------------
Для каждой записи карты:

* ``adr_glob`` разрешается РОВНО в один файл (иначе ``adr-unverifiable``);
* каждое объявленное число находится в тексте ADR по паттерну карты
  (не нашлось — ``adr-unverifiable``: переписанная формулировка не снимает
  контроль, а ломает страж громко);
* конфиг существует, читается, и поле конфига равно числу ADR
  (``config-unverifiable`` / ``model-config-mismatch``);
* конфиг ПРОХОДИТ схему ``load_config`` — композиция выразима
  (иначе ``model-unexpressible`` с текстом ассерта: это и есть «ADR объявил
  модель, которой нет в схеме»);
* пиннинг ``actual_param_count`` / ``active_params_per_token`` в пределах
  допуска от чисел ADR (``model-budget-drift``);
* парный тест пиннинга существует (``model-unpinned``: число без стража —
  проза, а не число).

Договор вердикта — fail-closed: ``0`` PASS (все записи карты разрешены и
согласованы), ``1`` FAIL (любая находка, включая непроверяемое соответствие).
Третьего кода нет: «сверять не с чем» — тоже находка.

``--selftest`` строит синтетический кейс и портит его мутантами; каждый обязан
быть убит (найден), итог печатается как ``killed/total`` — эту строку читает
``tools/properties/mutate.py`` (migration: wrapped) и мета-правило M4.

Запуск::

    python3 tools/check_adr_model_expressible.py [--case DIR] [--map PATH]
                                                  [--json] [--quiet] [--selftest]

Скрипт stdlib-only: схема ``net/config.py`` численных зависимостей не имеет, и
страж обязан работать в песочнице гейта без jax.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parent
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import miniyaml  # noqa: E402  (путь добавляется выше)

DEFAULT_MAP = TOOLS_DIR / "adr_model_map.yaml"

CLASS_MAP = "map-unverifiable"
CLASS_ADR = "adr-unverifiable"
CLASS_CONFIG = "config-unverifiable"
CLASS_UNEXPRESSIBLE = "model-unexpressible"
CLASS_MISMATCH = "model-config-mismatch"
CLASS_DRIFT = "model-budget-drift"
CLASS_UNPINNED = "model-unpinned"

#: Допуск по умолчанию для объявленных счётчиков параметров (доля от числа ADR).
DEFAULT_TOLERANCE = 0.01

#: Поля, которые обязаны быть запиннены в конфиге рядом с прочими числами.
PIN_FIELDS = ("actual_param_count", "active_params_per_token")


def _finding(cls: str, entry: str, detail: str, where: str = "") -> dict[str, Any]:
    """Одна находка стража: класс, запись карты, текст, носитель."""
    return {"class": cls, "entry": entry, "detail": detail, "where": where}


def load_map(path: Path | str) -> tuple[Optional[dict], list[dict[str, Any]]]:
    """Читает карту. Ошибка чтения — находка, а не «пустой список записей»."""
    p = Path(path)
    try:
        spec = miniyaml.load(p.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, [_finding(CLASS_MAP, "-", f"{p}: не читается: {exc}", str(p))]
    except Exception as exc:  # noqa: BLE001 — любая порча карты обязана быть находкой
        return None, [_finding(CLASS_MAP, "-", f"{p}: не разбирается: {exc}", str(p))]
    if not isinstance(spec, dict):
        return None, [_finding(CLASS_MAP, "-", f"{p}: ожидался объект", str(p))]
    entries = spec.get("entries")
    if not isinstance(entries, list) or not entries:
        return None, [_finding(CLASS_MAP, "-", f"{p}: нет непустого списка entries", str(p))]
    for entry in entries:
        if not isinstance(entry, dict):
            return None, [_finding(CLASS_MAP, "-", f"{p}: запись не объект: {entry!r}", str(p))]
        for key in ("id", "adr_glob", "config", "fields"):
            if key not in entry:
                return None, [
                    _finding(CLASS_MAP, "-", f"{p}: запись без обязательного поля {key}", str(p))
                ]
    return spec, []


def resolve_adr(case_dir: Path, pattern: str) -> list[Path]:
    """Glob ADR относительно кейса. Ровно один файл — иначе запись не проверяема."""
    return sorted(p for p in case_dir.glob(pattern) if p.is_file())


def _combine(match: re.Match[str], group: int, combine: str) -> Any:
    """Число из групп паттерна. ``decimal_mega``: ``195,9M`` → 195 900 000."""
    if combine in ("", "int"):
        return int(match.group(group))
    if combine == "decimal_mega":
        whole = int(match.group(group))
        tenth = int(match.group(group + 1))
        return (whole * 10 + tenth) * 100_000
    if combine == "space_thousands":
        # «48 000» — разряды разделены пробелом (типографская запись ADR).
        thousands = int(match.group(group))
        units = int(match.group(group + 1))
        return thousands * 1000 + units
    raise ValueError(f"неизвестный combine: {combine}")


def extract_declared(text: str, field: dict[str, Any]) -> tuple[Optional[Any], Optional[str]]:
    """Число ADR по паттерну карты. Паттерн не нашёлся — причина, а не догадка."""
    pattern = str(field.get("adr_pattern") or "")
    if not pattern:
        return None, "adr_pattern не задан"
    match = re.search(pattern, text)
    if match is None:
        return None, f"паттерн карты не найден в тексте ADR: {pattern!r}"
    group = int(field.get("group") or 1)
    combine = str(field.get("combine") or "int")
    try:
        return _combine(match, group, combine), None
    except (IndexError, ValueError) as exc:
        return None, f"группа {group} паттерна не извлекается: {exc}"


def _model_fields() -> set[str]:
    """Имена полей схемы (без импорта jax: ``net.config`` — stdlib)."""
    import dataclasses

    from net.config import ModelConfig

    return {fld.name for fld in dataclasses.fields(ModelConfig)}


def check_entry(case_dir: Path, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Одна запись карты: ADR ↔ конфиг ↔ схема ↔ пиннинг."""
    eid = str(entry.get("id"))
    out: list[dict[str, Any]] = []

    adr_files = resolve_adr(case_dir, str(entry.get("adr_glob")))
    if len(adr_files) != 1:
        out.append(
            _finding(
                CLASS_ADR,
                eid,
                f"glob {entry.get('adr_glob')!r} разрешается в {len(adr_files)} файлов, "
                "нужен ровно один",
                str(entry.get("adr_glob")),
            )
        )
        return out
    adr_path = adr_files[0]
    text = adr_path.read_text(encoding="utf-8")

    declared: dict[str, Any] = {}
    for field in entry.get("fields") or []:
        if not isinstance(field, dict) or "config_field" not in field:
            out.append(_finding(CLASS_MAP, eid, f"поле карты без config_field: {field!r}", str(adr_path)))
            continue
        name = str(field["config_field"])
        value, reason = extract_declared(text, field)
        if reason:
            out.append(_finding(CLASS_ADR, eid, f"{name}: {reason}", str(adr_path)))
            continue
        declared[name] = value

    config_path = case_dir / str(entry.get("config"))
    if not config_path.is_file():
        out.append(
            _finding(
                CLASS_CONFIG,
                eid,
                f"конфига {entry.get('config')} нет: ADR объявляет модель, которой нечем запустить",
                str(config_path),
            )
        )
        return out
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        out.append(_finding(CLASS_CONFIG, eid, f"конфиг не читается: {exc}", str(config_path)))
        return out
    if not isinstance(raw, dict):
        out.append(_finding(CLASS_CONFIG, eid, "конфиг не объект JSON", str(config_path)))
        return out

    # Выразимость: схема — единственный авторитет на композицию слоёв и MoE.
    try:
        # ``load_config`` схему НЕ валидирует (validate_config вызывают раннеры
        # и тесты), поэтому выразимость проверяется здесь явно: иначе конфиг с
        # нелегальной композицией прошёл бы страж молча.
        from net.config import load_config, validate_config

        cfg = load_config(config_path)
        validate_config(cfg)
    except Exception as exc:  # noqa: BLE001 — любой отказ схемы = «модель невыразима»
        out.append(
            _finding(
                CLASS_UNEXPRESSIBLE,
                eid,
                f"{type(exc).__name__}: {exc}",
                str(config_path),
            )
        )
        cfg = None

    model_fields = _model_fields() if cfg is not None else set()
    for name, adr_value in declared.items():
        if name in model_fields:
            actual = getattr(cfg, name)
        elif name in raw:
            actual = raw[name]
        else:
            out.append(
                _finding(
                    CLASS_CONFIG,
                    eid,
                    f"нет ни поля схемы, ни ключа конфига {name!r}",
                    str(config_path),
                )
            )
            continue
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            out.append(
                _finding(CLASS_CONFIG, eid, f"{name} в конфиге не число: {actual!r}", str(config_path))
            )
            continue
        if name in PIN_FIELDS:
            tol = float(entry.get("tolerance") or DEFAULT_TOLERANCE)
            drift = abs(float(adr_value) - float(actual)) / float(adr_value) if adr_value else None
            if drift is None or drift > tol:
                out.append(
                    _finding(
                        CLASS_DRIFT,
                        eid,
                        f"{name}: ADR объявляет {adr_value}, конфиг пиннит {actual} "
                        f"(дрейф {0.0 if drift is None else drift:.4f} > {tol})",
                        str(config_path),
                    )
                )
            continue
        if int(actual) != int(adr_value):
            out.append(
                _finding(
                    CLASS_MISMATCH,
                    eid,
                    f"{name}: ADR объявляет {adr_value}, конфиг {actual}",
                    str(config_path),
                )
            )

    pin_test = entry.get("pin_test")
    if pin_test:
        if not (case_dir / str(pin_test)).is_file():
            out.append(
                _finding(
                    CLASS_UNPINNED,
                    eid,
                    f"парного теста пиннинга {pin_test} нет: число в конфиге никем не пересчитывается",
                    str(case_dir / str(pin_test)),
                )
            )
    else:
        out.append(_finding(CLASS_MAP, eid, "в карте нет pin_test", str(DEFAULT_MAP)))
    return out


def run(case_dir: Path, map_path: Path) -> dict[str, Any]:
    """Прогон стража по карте: PASS только если находок нет вовсе."""
    spec, findings = load_map(map_path)
    entries: list[dict[str, Any]] = []
    if spec is not None:
        entries = [e for e in spec["entries"] if isinstance(e, dict)]
        for entry in entries:
            findings.extend(check_entry(case_dir, entry))
    return {
        "status": "pass" if not findings else "fail",
        "entries": len(entries),
        "findings": findings,
        "map": str(map_path),
        "case": str(case_dir),
    }

# --- selftest: синтетический кейс + мутанты -----------------------------------

_FIXTURE_ADR = """# ADR-071 (fixture) — модель AXIOM-arch

## Decision

| параметр | значение |
|---|---|
| `num_layers` | **12** (9 KDA + 3 MLA, 4:1) |
| `moe_num_routed` / `moe_top_k` / `moe_num_shared` | **64 / 1 / 1** |
| **total / active** | **195,9M / 44,3M** |
"""

_FIXTURE_CONFIG: dict[str, Any] = {
    "num_layers": 12,
    "hidden": 768,
    "num_heads": 6,
    "head_dim": 128,
    "num_kda_layers": 9,
    "num_mla_layers": 3,
    "dense_standard_layers": 0,
    "mlp_intermediate": 2304,
    "moe_num_routed": 64,
    "moe_top_k": 1,
    "moe_num_shared": 1,
    "moe_latent_dim": 192,
    "moe_expert_intermediate": 288,
    "moe_shared_intermediate": 288,
    "vocab_size": 48000,
    "kda_dk": 128,
    "kda_dv": 128,
    "mla_head_dim": 128,
    "actual_param_count": 195_900_000,
    "active_params_per_token": 44_300_000,
}

_FIXTURE_MAP = """version: 1
entries:
  - id: "ADR-071-fixture"
    adr_glob: "docs/adr/ADR-071-*.md"
    config: "net/config-arch195m.json"
    pin_test: "tools/tests/test_config_arch195m.py"
    tolerance: 0.01
    fields:
      - {config_field: "num_layers", adr_pattern: "`num_layers` \\\\| \\\\*\\\\*(\\\\d+)\\\\*\\\\*", group: 1}
      - {config_field: "num_mla_layers", adr_pattern: "[0-9]+ KDA \\\\+ (\\\\d+) MLA", group: 1}
      - {config_field: "num_kda_layers", adr_pattern: "(\\\\d+) KDA \\\\+ [0-9]+ MLA", group: 1}
      - {config_field: "moe_num_routed", adr_pattern: "\\\\*\\\\*(\\\\d+) / \\\\d+ / \\\\d+\\\\*\\\\*", group: 1}
      - {config_field: "moe_num_shared", adr_pattern: "\\\\*\\\\*\\\\d+ / \\\\d+ / (\\\\d+)\\\\*\\\\*", group: 1}
      - {config_field: "actual_param_count", adr_pattern: "\\\\*\\\\*(\\\\d+),(\\\\d)M / \\\\d+,\\\\dM\\\\*\\\\*", group: 1, combine: "decimal_mega"}
      - {config_field: "active_params_per_token", adr_pattern: "\\\\*\\\\*\\\\d+,\\\\dM / (\\\\d+),(\\\\d)M\\\\*\\\\*", group: 1, combine: "decimal_mega"}
"""


def _write_fixture(root: Path) -> Path:
    """Собирает синтетический кейс: ADR, конфиг, парный тест, карта."""
    (root / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (root / "net").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "tests").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "adr" / "ADR-071-fixture.md").write_text(_FIXTURE_ADR, encoding="utf-8")
    (root / "net" / "config-arch195m.json").write_text(
        json.dumps(_FIXTURE_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / "tools" / "tests" / "test_config_arch195m.py").write_text(
        '"""Парный тест пиннинга (fixture)."""\n', encoding="utf-8"
    )
    map_path = root / "tools" / "adr_model_map.yaml"
    map_path.write_text(_FIXTURE_MAP, encoding="utf-8")
    return map_path


def _classes(report: dict[str, Any]) -> set[str]:
    return {str(f["class"]) for f in report["findings"]}


def _mutate_config(root: Path, **changes: Any) -> None:
    path = root / "net" / "config-arch195m.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _mutate_adr(root: Path, old: str, new: str) -> None:
    path = root / "docs" / "adr" / "ADR-071-fixture.md"
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise SystemExit(f"selftest: фрагмент ADR не найден: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def selftest() -> int:
    """Проверка проверки: чистый кейс PASS, каждый мутант убит. Печать ``killed/total``."""
    mutants = [
        (
            "m1: shared=0 (значение ADR-071 вне схемы)",
            lambda root: _mutate_config(root, moe_num_shared=0),
            CLASS_UNEXPRESSIBLE,
        ),
        (
            "m2: 10 слоёв как 8 KDA + 2 MLA (tail не кратен 4)",
            lambda root: _mutate_config(
                root, num_layers=10, num_kda_layers=8, num_mla_layers=2
            ),
            CLASS_UNEXPRESSIBLE,
        ),
        (
            "m3: active_params_per_token +2% (дрейф бюджета)",
            lambda root: _mutate_config(root, active_params_per_token=45_186_000),
            CLASS_DRIFT,
        ),
        (
            "m4: конфига нет (ADR без носителя)",
            lambda root: (root / "net" / "config-arch195m.json").unlink(),
            CLASS_CONFIG,
        ),
        (
            "m5: число в ADR 195,9M -> 215,9M (дрейф стороны ADR)",
            lambda root: _mutate_adr(root, "**195,9M / 44,3M**", "**215,9M / 44,3M**"),
            CLASS_DRIFT,
        ),
        (
            "m6: парного теста пиннинга нет",
            lambda root: (root / "tools" / "tests" / "test_config_arch195m.py").unlink(),
            CLASS_UNPINNED,
        ),
        (
            "m7: конфиг 16 слоёв против ADR 12 (рассинхрон сторон)",
            lambda root: _mutate_config(root, num_layers=16, num_kda_layers=12, num_mla_layers=4),
            CLASS_MISMATCH,
        ),
        (
            "m8: формулировка числа в ADR переписана (паттерн не находится)",
            lambda root: _mutate_adr(root, "| `num_layers` | **12**", "| layers | 12"),
            CLASS_ADR,
        ),
    ]

    holder = Path(tempfile.mkdtemp(prefix="c061-selftest-"))
    root = holder / "case"
    pristine = holder / "pristine"
    try:
        root.mkdir(parents=True)
        map_path = _write_fixture(root)
        shutil.copytree(root, pristine)

        base = run(root, map_path)
        if base["status"] != "pass":
            print(f"selftest: чистый кейс обязан быть PASS, получено {base['findings']}")
            return 1

        killed = 0
        total = 0
        for label, mutate, expected in mutants:
            total += 1
            shutil.rmtree(root)
            shutil.copytree(pristine, root)
            map_path = root / "tools" / "adr_model_map.yaml"
            mutate(root)
            report = run(root, map_path)
            if report["status"] == "fail" and expected in _classes(report):
                killed += 1
            else:
                print(f"selftest: мутант выжил — {label} (ждали {expected}, нашли {sorted(_classes(report))})")
        print(f"{killed}/{total} мутантов убито")
        return 0 if killed == total else 1
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C-061: ADR модели ↔ конфиг ↔ схема")
    parser.add_argument("--case", default=str(CASE_DIR), help="корень кейса")
    parser.add_argument("--map", default=None, help="карта ADR→конфиг (по умолчанию tools/adr_model_map.yaml)")
    parser.add_argument("--json", action="store_true", help="вердикт в JSON")
    parser.add_argument("--quiet", action="store_true", help="только вердикт и находки")
    parser.add_argument("--selftest", action="store_true", help="проверка проверки: мутанты")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    case_dir = Path(args.case).resolve()
    map_path = Path(args.map).resolve() if args.map else (case_dir / "tools" / "adr_model_map.yaml")
    if not map_path.is_file():
        map_path = DEFAULT_MAP
    report = run(case_dir, map_path)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or report["status"] == "fail":
        for finding in report["findings"]:
            print(f"[{finding['class']}] {finding['entry']}: {finding['detail']} ({finding['where']})")
        print(f"C-061: {report['status'].upper()} — записей карты {report['entries']}, находок {len(report['findings'])}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
