"""Пиннинг конфига среза ``net/config-arch195m.json`` (ADR-074 §1).

Конфиг среза — не только геометрия, но и объявленные числа: ``actual_param_count``
и ``active_params_per_token``. Пока они живут только в JSON, «199 464 819» — проза:
следующая правка ``hidden``/экспертов не заметит, что счётчик устарел. Тест
пересчитывает их живой формой (``net.model.param_count`` / ``active_param_count``)
и сверяет с пиннингом — по образцу ``test_config_arch124m.py``.

Дополнительно проверяется связь с решением: композиция слоёв и ширина совпадают
с таблицей ADR-074 §1, а ``tokenizer_hash`` — с артефактом BPE v4 48K
(``tokenizer-manifest.json``), а не с базовым словарём v2 160K: срез обучается
на новом токенизаторе, и подмена пина на базовый обязана краснеть.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _p in (str(TOOLS_DIR), str(CASE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARCH = CASE_DIR / "net" / "config-arch195m.json"
TOK_MANIFEST = CASE_DIR / ".scratch" / "pipeline-v6" / "tok48k" / "variantB" / "tokenizer-manifest.json"
ADR_GLOB = "ADR-074-*.md"

#: Конфиг среза рождается вместе с решением: в ветке без него тест честно скипается.
pytestmark = pytest.mark.skipif(not ARCH.is_file(), reason="net/config-arch195m.json ещё не в этой ветке")


def _arch() -> dict:
    return json.loads(ARCH.read_text(encoding="utf-8"))


def test_slice_config_loads_and_validates() -> None:
    from net.config import load_config, validate_config

    validate_config(load_config(ARCH))


def test_composition_is_six_kda_two_mla() -> None:
    pytest.importorskip("jax")
    from net.config import load_config
    from net.model import layer_kinds

    data = _arch()
    cfg = load_config(ARCH)
    kinds = layer_kinds(cfg)
    assert data["layer_composition"] == {"kda": 6, "mla": 2, "dense-standard": 0, "ratio": "3:1"}
    assert (kinds.count("kda"), kinds.count("mla")) == (6, 2)
    assert (cfg.num_kda_layers, cfg.num_mla_layers) == (6, 2)
    assert cfg.num_layers == 8
    # инвариант схемы: хвост KDA/MLA — целые блоки [K,K,K,M]
    assert (cfg.num_layers - cfg.dense_standard_layers) % 4 == 0


def test_width_and_vocab_match_the_decision() -> None:
    data = _arch()
    assert (data["hidden"], data["num_heads"], data["head_dim"]) == (768, 6, 128)
    assert data["vocab_size"] == 48000
    assert data["moe_num_routed"] == 64 and data["moe_top_k"] == 1
    assert data["moe_num_shared"] >= 1  # инвариант схемы (moe_num_shared >= 1)


def test_tokenizer_pin_is_the_48k_artifact() -> None:
    manifest = json.loads(TOK_MANIFEST.read_text(encoding="utf-8"))
    artifact_sha = str(manifest["artifact"]["sha256"])
    assert manifest["layout"]["vocab_size"] == 48000
    pinned = str(_arch()["tokenizer_hash"])
    assert artifact_sha.startswith(pinned), (artifact_sha[:24], pinned)


def test_declared_param_count_matches_live_shapes() -> None:
    pytest.importorskip("jax")
    from net.config import load_config
    from net.model import active_param_count, param_count

    cfg = load_config(ARCH)
    declared = _arch()
    assert declared["actual_param_count"] == param_count(cfg)
    assert declared["active_params_per_token"] == active_param_count(cfg)
    assert declared["active_params_per_token"] < declared["actual_param_count"]
    ratio = declared["actual_param_count"] / declared["active_params_per_token"]
    assert 4.0 <= ratio <= 5.5, ratio


def test_counters_are_close_to_the_adr_table() -> None:
    """ADR-074 §1 объявляет 199,46M / 42,79M; конфиг не вправе разойтись молча."""
    declared = _arch()
    assert declared["actual_param_count"] == 199_464_819
    assert declared["active_params_per_token"] == 42_789_356
    adr = sorted((CASE_DIR / "docs" / "adr").glob(ADR_GLOB))
    assert adr, "ADR-074 отсутствует"
    text = adr[0].read_text(encoding="utf-8")
    assert "199 464 819" in text and "42 789 356" in text, "таблица ADR-074 §1 не совпадает с пиннингом"
