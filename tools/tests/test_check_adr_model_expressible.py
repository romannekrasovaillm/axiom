"""T-C061 — страж «ADR модели представим конфигом» (tools/check_adr_model_expressible.py).

Что фиксируют тесты:

* чистый кейс проходит (PASS) — страж не краснеет на согласованном носителе;
* каждый мутант ``--selftest`` убит: невыразимая композиция (``shared=0``,
  tail не кратен 4), дрейф объявленного счётчика, отсутствие конфига,
  отсутствие парного теста пиннинга, порча числа в ADR, рассинхрон сторон,
  переписанная формулировка (паттерн карты не находится);
* порча самой карты — находка ``map-unverifiable``, а не «пустой список
  записей» (fail-closed: сверять не с чем — тоже находка);
* паттерны реальной карты извлекают числа реального ADR: переписанная строка
  таблицы обязана ломать страж, а не молча его выключать.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (TOOLS_DIR, CASE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_adr_model_expressible as guard  # noqa: E402

MAP = TOOLS_DIR / "adr_model_map.yaml"
ADR_GLOB = (CASE_DIR / "docs" / "adr").glob("ADR-*.md")


def _fixture(tmp_path: Path) -> Path:
    root = tmp_path / "case"
    root.mkdir()
    return guard._write_fixture(root)


def test_clean_fixture_passes(tmp_path: Path) -> None:
    map_path = _fixture(tmp_path)
    report = guard.run(map_path.parents[1], map_path)
    assert report["status"] == "pass", report["findings"]
    assert report["entries"] == 1


def test_selftest_kills_every_mutant() -> None:
    # Не «печатает 8/8», а именно вердикт: любой выживший мутант — красный тест.
    assert guard.selftest() == 0


def test_missing_map_is_a_finding(tmp_path: Path) -> None:
    report = guard.run(tmp_path, tmp_path / "нет-такой-карты.yaml")
    assert report["status"] == "fail"
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MAP}


def test_map_without_entries_is_a_finding(tmp_path: Path) -> None:
    map_path = tmp_path / "adr_model_map.yaml"
    map_path.write_text("version: 1\nentries: []\n", encoding="utf-8")
    report = guard.run(tmp_path, map_path)
    assert report["status"] == "fail"
    assert {f["class"] for f in report["findings"]} == {guard.CLASS_MAP}


def test_entry_without_config_is_a_finding(tmp_path: Path) -> None:
    map_path = _fixture(tmp_path)
    root = map_path.parents[1]
    (root / "net" / "config-arch195m.json").unlink()
    report = guard.run(root, map_path)
    assert report["status"] == "fail"
    assert guard.CLASS_CONFIG in {f["class"] for f in report["findings"]}


def test_unexpressible_composition_is_named(tmp_path: Path) -> None:
    """Конфиг, верный ADR-071, схема отвергает — страж обязан это назвать."""
    map_path = _fixture(tmp_path)
    root = map_path.parents[1]
    path = root / "net" / "config-arch195m.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update({"moe_num_shared": 0})
    path.write_text(json.dumps(data), encoding="utf-8")
    report = guard.run(root, map_path)
    assert guard.CLASS_UNEXPRESSIBLE in {f["class"] for f in report["findings"]}
    detail = next(f["detail"] for f in report["findings"] if f["class"] == guard.CLASS_UNEXPRESSIBLE)
    assert "moe_num_shared" in detail or "AssertionError" in detail


def _real_entries() -> list[tuple[dict, Path]]:
    """Записи карты и их единственный ADR-файл; карта ведёт на действующее решение."""
    spec, findings = guard.load_map(MAP)
    assert findings == [], findings
    out: list[tuple[dict, Path]] = []
    for entry in spec["entries"]:
        matches = sorted((CASE_DIR / "docs" / "adr").glob(str(entry["adr_glob"]).split("/")[-1]))
        assert len(matches) == 1, (entry["id"], [m.name for m in matches])
        out.append((entry, matches[0]))
    return out


@pytest.mark.skipif(not list(ADR_GLOB), reason="ADR отсутствуют в кейсе")
def test_real_map_patterns_resolve_real_adr() -> None:
    """Паттерны карты обязаны находить числа в тексте действующего решения (fail-closed)."""
    for entry, adr_path in _real_entries():
        text = adr_path.read_text(encoding="utf-8")
        for field in entry["fields"]:
            value, reason = guard.extract_declared(text, field)
            assert reason is None, f"{adr_path.name} {field['config_field']}: {reason}"
            assert isinstance(value, int) and value >= 0, (field["config_field"], value)


@pytest.mark.skipif(not list(ADR_GLOB), reason="ADR отсутствуют в кейсе")
def test_real_map_entry_names_missing_carrier() -> None:
    """Носитель отсутствует/расходится → находка по записи карты (не PASS и не падение)."""
    report = guard.run(CASE_DIR, MAP)
    if report["status"] == "pass":
        pytest.skip("носитель уже появился и согласован — находки ожидаемы только без него")
    for entry, _ in _real_entries():
        entry_findings = [f for f in report["findings"] if f["entry"] == entry["id"]]
        assert entry_findings, report["findings"]
        assert {f["class"] for f in entry_findings} & {
            guard.CLASS_CONFIG,
            guard.CLASS_UNEXPRESSIBLE,
            guard.CLASS_DRIFT,
            guard.CLASS_MISMATCH,
            guard.CLASS_UNPINNED,
        }
