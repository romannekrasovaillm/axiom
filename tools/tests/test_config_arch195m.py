"""Контрактный тест ``net/config-arch195m.json`` — геометрия 3-дневного среза.

Источник истины — ``docs/specs/HANDOFF-H1-DATA.ru.md`` §3 и
``changes/3day-slice/DELTA.md`` §1.1: конфиг среза обязан

* проходить реальную схему (``net.config.load_config`` + ``validate_config``);
* объявлять состав 8 = 6 KDA + 2 MLA (два целых блока ``[K,K,K,M]``) и
  ``mla_layer_modes`` длиной 2;
* объявлять MoE 64 routed / 1 shared / top-1, dense 1 + latent-MoE 7;
* нести ``vocab_size = 48 000`` и пин токенизатора 48K;
* сходиться по параметрам: ``net.model.param_count`` = 199 464 819,
  ``net.model.active_param_count`` = 42 789 356 (счёт по живым формам, не по
  декларации).

Без JAX тесты, которым нужен ``net.model``, пропускаются с причиной: счёт
параметров снимается с ``jax.eval_shape``, поэтому на GB10 их гоняют
интерпретатором с JAX (``~/venv-axiom-0112/bin/python``).

Пин токенизатора проверяется только при явно заданном артефакте:

* ``pytest -p tools.tests.test_config_arch195m --tokenizer-artifact PATH``
  (модуль регистрирует ``--tokenizer-artifact`` как плагин), или
* переменная окружения ``AXIOM_TOKENIZER_ARTIFACT=PATH``, или
* прямым запуском ``python tools/tests/test_config_arch195m.py
  --tokenizer-artifact PATH``.

Без артефакта проверка скипается — контракт H1 §3.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

CONFIG = CASE_DIR / "net" / "config-arch195m.json"

#: Задекларированные счётчики среза (DELTA §1.1, H1 §3).
DECLARED_TOTAL = 199_464_819
DECLARED_ACTIVE = 42_789_356

#: Ожидаемый состав слоёв: 8 = 6 KDA + 2 MLA (два блока [K,K,K,M]).
EXPECTED_LAYERS = {"kda": 6, "mla": 2, "dense-standard": 0}


def pytest_addoption(parser) -> None:  # pragma: no cover - нужен pytest-плагину
    """Необязательный ``--tokenizer-artifact`` (H1 §3).

    Хук действует, когда модуль загружен как плагин
    (``pytest -p tools.tests.test_config_arch195m``) или запущен напрямую
    (``__main__`` ниже).  В обычной коллекции артефакт берётся из переменной
    ``AXIOM_TOKENIZER_ARTIFACT`` — без аргумента проверка скипается.
    """
    parser.addoption(
        "--tokenizer-artifact",
        action="store",
        default=None,
        help="путь к файлу токенизатора для проверки пина sha256",
    )


def _config_json() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _tokenizer_artifact(request) -> str | None:
    value = None
    if request is not None:
        try:
            value = request.config.getoption("--tokenizer-artifact")
        except (ValueError, AttributeError):  # опция не зарегистрирована
            value = None
    return value or os.environ.get("AXIOM_TOKENIZER_ARTIFACT")


def _require_jax():
    """``importorskip`` с причиной; совместим с pytest без keyword ``reason``."""
    reason = (
        "jax недоступен: счёт параметров снимается с jax.eval_shape — "
        "запускайте на GB10 (~/venv-axiom-0112/bin/python)"
    )
    try:
        return pytest.importorskip("jax", reason=reason)
    except TypeError:  # старый pytest без reason
        return pytest.importorskip("jax")


def test_config_loads_and_validates() -> None:
    from net.config import load_config, validate_config

    cfg = load_config(CONFIG)
    validate_config(cfg)
    assert cfg.vocab_size == 48_000


def test_layer_composition_is_eight_layers_six_kda_two_mla() -> None:
    from net.config import load_config

    data = _config_json()
    cfg = load_config(CONFIG)
    assert data["num_layers"] == 8
    assert data["num_kda_layers"] == 6
    assert data["num_mla_layers"] == 2
    assert data["num_kda_layers"] + data["num_mla_layers"] == data["num_layers"]
    assert (cfg.num_layers, cfg.num_kda_layers, cfg.num_mla_layers) == (8, 6, 2)
    assert data["layer_composition"] == {**EXPECTED_LAYERS, "ratio": "3:1"}
    assert cfg.num_layers % 4 == 0  # два целых блока [K,K,K,M]


def test_layer_kinds_match_the_declared_pattern() -> None:
    _require_jax()
    from net.config import load_config
    from net.model import layer_kinds

    cfg = load_config(CONFIG)
    kinds = layer_kinds(cfg)
    assert len(kinds) == 8
    assert kinds.count("kda") == 6
    assert kinds.count("mla") == 2
    assert kinds == ("kda", "kda", "kda", "mla") * 2


def test_moe_composition_is_64_routed_1_shared_top1() -> None:
    from net.config import load_config

    data = _config_json()
    cfg = load_config(CONFIG)
    assert (cfg.moe_num_routed, cfg.moe_num_shared, cfg.moe_top_k) == (64, 1, 1)
    assert cfg.moe_dense_layers == 1
    assert data["moe_composition"] == {
        "dense": 1,
        "latent_moe": 7,
        "routed": 64,
        "shared": 1,
        "top_k": 1,
        "latent_dim": 256,
    }
    assert data["moe_composition"]["dense"] + data["moe_composition"]["latent_moe"] == 8


def test_mla_layer_modes_declares_two_entries() -> None:
    from net.config import load_config

    data = _config_json()
    cfg = load_config(CONFIG)
    assert len(cfg.mla_layer_modes) == 2
    assert len(data["mla_layer_modes"]) == 2
    assert tuple(data["mla_layer_modes"]) == cfg.mla_layer_modes
    assert set(cfg.mla_layer_modes) <= {"full", "reindex", "reuse"}


def test_declared_param_counts_match_live_shapes() -> None:
    _require_jax()
    from net.config import load_config
    from net.model import active_param_count, param_count

    cfg = load_config(CONFIG)
    data = _config_json()
    total = param_count(cfg)
    active = active_param_count(cfg)
    assert total == DECLARED_TOTAL, total
    assert active == DECLARED_ACTIVE, active
    assert data["actual_param_count"] == total
    assert data["active_params_per_token"] == active
    assert active < total


def test_tokenizer_pin_is_a_sha256_prefix_of_the_artifact(request=None) -> None:
    artifact = _tokenizer_artifact(request)
    if not artifact:
        pytest.skip(
            "--tokenizer-artifact не задан: проверка пина токенизатора по H1 §3 скипается"
        )
    path = Path(artifact).expanduser()
    assert path.is_file(), f"артефакт токенизатора не найден: {path}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pin = _config_json()["tokenizer_hash"]
    assert isinstance(pin, str) and pin, "tokenizer_hash пуст"
    assert digest.startswith(pin), (
        f"пин {pin!r} не является префиксом sha256 артефакта {digest!r}"
    )


if __name__ == "__main__":  # pragma: no cover - ручной запуск с артефактом
    import pytest as _pytest

    argv: list[str] = []
    artifact: str | None = None
    raw = sys.argv[1:]
    index = 0
    while index < len(raw):
        token = raw[index]
        if token == "--tokenizer-artifact" and index + 1 < len(raw):
            artifact = raw[index + 1]
            index += 2
            continue
        if token.startswith("--tokenizer-artifact="):
            artifact = token.split("=", 1)[1]
            index += 1
            continue
        argv.append(token)
        index += 1
    if artifact is not None:
        os.environ["AXIOM_TOKENIZER_ARTIFACT"] = artifact
    raise SystemExit(_pytest.main([__file__, "-q", *argv]))
