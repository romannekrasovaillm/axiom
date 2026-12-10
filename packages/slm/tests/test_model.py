"""AD-1: бюджет параметров, tie/bias, форма forward, причинность, GQA."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from slm.config import ConfigError, estimate_params, load_model_config
from slm.model import build_model, model_param_stats

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = sorted((ROOT / "configs" / "model").glob("*.yaml"))


def _tiny_spec():
    spec = load_model_config(ROOT / "configs" / "model" / "skeleton-32m.yaml")
    return dataclasses.replace(
        spec,
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=2,
        head_dim=32,
        n_kv_heads=1,
        ffn_hidden=128,
        max_seq_len=32,
        expected_params=1,
        tolerance_pct=100.0,
    )


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_param_budget_within_two_percent(path):
    spec = load_model_config(path)
    with torch.device("meta"):
        model = build_model(spec)
    stats = model_param_stats(spec, model)
    assert stats.delta_pct <= spec.tolerance_pct
    if spec.model_class == "family":
        assert 200_000_000 <= stats.total <= 500_000_000
    # Бюджетная формула из конфига обязана совпадать с expected_params.
    assert stats.formula == spec.expected_params


def test_model_shape_and_arch_flags():
    spec = _tiny_spec()
    model = build_model(spec)
    assert model.embed_tokens.weight is model.lm_head.weight, "tied embeddings"
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert module.bias is None, "bias обязан быть false"
    logits = model(torch.zeros(2, 16, dtype=torch.long))
    assert logits.shape == (2, 16, spec.vocab_size)


def test_causality_future_tokens_do_not_change_past():
    torch.manual_seed(0)
    spec = _tiny_spec()
    model = build_model(spec).eval()
    ids = torch.randint(1, spec.vocab_size, (1, 12))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % spec.vocab_size
    with torch.no_grad():
        a = model(ids)
        b = model(changed)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_gqa_ratio():
    spec = _tiny_spec()
    assert spec.n_rep == 2
    model = build_model(spec)
    attn = model.layers[0].attn
    assert attn.k_proj.out_features == spec.n_kv_heads * spec.head_dim
    assert attn.q_proj.out_features == spec.n_heads * spec.head_dim


def test_config_rejects_bias_true(tmp_path):
    text = (ROOT / "configs" / "model" / "skeleton-32m.yaml").read_text(encoding="utf-8")
    bad = text.replace("bias: false", "bias: true")
    path = tmp_path / "bad.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_model_config(path)
