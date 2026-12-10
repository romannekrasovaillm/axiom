"""E1: выключенные тумблеры = baseline, включение каждого меняет поведение."""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from slm.config import (
    ConfigError,
    OptimizerConfig,
    load_model_config,
    load_train_config,
)
from slm.model import (
    build_model,
    causal_lm_loss,
    load_soft_target_examples,
    option_soft_target_kl_loss,
    soft_target_from_example,
)
from slm.train import _lr_at, build_optimizer

ROOT = Path(__file__).resolve().parents[3]


def _tiny_spec(qk_norm: bool = False):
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
        qk_norm=qk_norm,
        expected_params=1,
        tolerance_pct=100.0,
    )


def _optimizer(name: str = "adamw", *, schedule: str = "cosine") -> OptimizerConfig:
    return OptimizerConfig(
        name=name,
        lr=1.0e-2,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        grad_clip=1.0,
        schedule=schedule,
        warmup_ratio=0.1,
        eps=1.0e-8,
        decay_ratio=0.2,
    )


def _fill_grads(model: torch.nn.Module, seed: int = 3) -> None:
    gen = torch.Generator().manual_seed(seed)
    for parameter in model.parameters():
        parameter.grad = torch.randn(parameter.shape, generator=gen)


# ---------------------------------------------------------------------------
# off == baseline
# ---------------------------------------------------------------------------


def test_off_loss_is_baseline_bitwise():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 32)
    ids = torch.randint(0, 32, (2, 6))
    baseline = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        ids[:, 1:].reshape(-1),
    )
    actual = causal_lm_loss(logits, ids, z_loss=0.0, label_smoothing=0.0)
    assert torch.equal(actual, baseline)


def test_off_adamw_is_baseline_bitwise():
    model = build_model(_tiny_spec()).train()
    reference = copy.deepcopy(model)
    _fill_grads(model)
    _fill_grads(reference)
    baseline = torch.optim.AdamW(
        reference.parameters(),
        lr=1.0e-2,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        eps=1.0e-8,
    )
    actual = build_optimizer(model, _optimizer())
    baseline.step()
    actual.step()
    for (name, expected), got in zip(reference.state_dict().items(), model.state_dict().values()):
        assert torch.equal(got, expected), f"adamw off изменил {name}"


def test_off_model_has_no_extra_qk_parameters():
    model = build_model(_tiny_spec(qk_norm=False))
    names = set(model.state_dict())
    assert not any(name.endswith("q_norm.weight") or name.endswith("k_norm.weight") for name in names)
    logits = model(torch.zeros(1, 8, dtype=torch.long))
    assert logits.shape == (1, 8, model.spec.vocab_size)


# ---------------------------------------------------------------------------
# каждый тумблер включённый меняет поведение
# ---------------------------------------------------------------------------


def test_qk_norm_changes_forward_and_adds_parameters():
    baseline = build_model(_tiny_spec(qk_norm=False)).eval()
    normed = build_model(_tiny_spec(qk_norm=True)).eval()
    missing = normed.load_state_dict(baseline.state_dict(), strict=False)
    assert set(missing.missing_keys) == {
        f"layers.{i}.attn.{kind}_norm.weight" for i in range(2) for kind in ("q", "k")
    }
    ids = torch.randint(0, baseline.spec.vocab_size, (1, 12))
    with torch.no_grad():
        base_logits = baseline(ids)
        normed_logits = normed(ids)
    assert base_logits.shape == normed_logits.shape
    assert not torch.allclose(base_logits, normed_logits)
    extra = sum(p.numel() for p in normed.parameters()) - sum(p.numel() for p in baseline.parameters())
    assert extra == 2 * 2 * baseline.spec.head_dim


def test_z_loss_changes_loss():
    torch.manual_seed(1)
    logits = torch.randn(1, 5, 32)
    ids = torch.randint(0, 32, (1, 5))
    off = causal_lm_loss(logits, ids, z_loss=0.0)
    on = causal_lm_loss(logits, ids, z_loss=0.1)
    assert not torch.equal(on, off)
    assert float(on) > float(off)


def test_label_smoothing_changes_loss():
    torch.manual_seed(2)
    logits = torch.randn(1, 5, 32)
    ids = torch.randint(0, 32, (1, 5))
    off = causal_lm_loss(logits, ids, label_smoothing=0.0)
    on = causal_lm_loss(logits, ids, label_smoothing=0.1)
    assert not torch.equal(on, off)


def test_wsd_schedule_differs_from_cosine_and_decays_to_ten_percent():
    total = 100
    wsd = [_lr_at(step, total, 1.0, 0.1, "wsd", 0.2) for step in range(total)]
    cosine = [_lr_at(step, total, 1.0, 0.1, "cosine", 0.2) for step in range(total)]
    assert wsd != cosine
    # warmup → stable до 80-го шага → экспоненциальный decay до 0.1*peak.
    assert max(wsd[:12]) <= 1.0
    assert wsd[50] == pytest.approx(1.0)
    assert wsd[-1] == pytest.approx(0.1)
    assert all(0.1 <= value <= 1.0 for value in wsd[10:])


def test_muon_changes_weights_versus_adamw():
    adamw_model = build_model(_tiny_spec()).train()
    muon_model = copy.deepcopy(adamw_model)
    _fill_grads(adamw_model)
    _fill_grads(muon_model)
    build_optimizer(adamw_model, _optimizer("adamw")).step()
    build_optimizer(muon_model, _optimizer("muon")).step()
    changed = [
        name
        for name, tensor in muon_model.state_dict().items()
        if name.startswith("layers.") and not torch.equal(tensor, adamw_model.state_dict()[name])
    ]
    assert changed, "Muon не изменил ни одной матрицы attention/ffn"
    # embed/head остаются на AdamW: сравниваем с AdamW-моделью.
    assert torch.equal(
        muon_model.embed_tokens.weight, adamw_model.embed_tokens.weight
    )


class _LabelTokenizer:
    """Однотокенный токенизатор для проверки label_map-пути."""

    def __init__(self) -> None:
        self.mapping = {"A": 10, "B": 11, "C": 12}

    def encode(self, text: str):
        return SimpleNamespace(ids=[self.mapping[text]])


def _soft_example() -> dict:
    return {
        "question": {
            "type": "choice",
            "text": "Куда маршрутизировать?",
            "options": [
                {"id": "fast", "label": "A"},
                {"id": "manual", "label": "B"},
                {"id": "reject", "label": "C"},
            ],
        },
        "answer": {
            "type": "choice",
            "label_id": "fast",
            "soft_target": {"fast": 0.7, "manual": 0.2, "reject": 0.1},
        },
        "label_map": {
            "version": "labels-v1",
            "tokens": {"fast": "A", "manual": "B", "reject": "C"},
            "canonical_form": "bare",
        },
    }


def test_soft_targets_change_gradient():
    tokenizer = _LabelTokenizer()
    target = soft_target_from_example(_soft_example(), tokenizer)
    assert target.label_token_ids == (10, 11, 12)
    assert target.probs == pytest.approx((0.7, 0.2, 0.1))
    logits = torch.randn(1, 1, 32, requires_grad=True)
    kl = option_soft_target_kl_loss(logits, target, temperature=1.0)
    kl.backward()
    assert float(kl.detach()) > 0.0
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0
    # hard-label CE по тем же логитам даёт другой градиент — soft targets
    # действительно меняют цель обучения, а не только отчёт.
    hard = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 32), torch.tensor([10]), reduction="none"
    )
    assert not torch.allclose(logits.grad[0, 0], torch.autograd.grad(hard.sum(), logits)[0][0, 0])


def test_soft_target_loader_accepts_manifest_shards(tmp_path):
    import yaml

    shard = tmp_path / "examples.jsonl"
    shard.write_text(json.dumps(_soft_example(), ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump({"shards": [{"path": shard.name}]}, sort_keys=False),
        encoding="utf-8",
    )
    examples = load_soft_target_examples(manifest)
    assert len(examples) == 1
    assert examples[0]["answer"]["type"] == "choice"


# ---------------------------------------------------------------------------
# конфиг: отсутствие поля — ConfigError (AD-8)
# ---------------------------------------------------------------------------


def test_train_config_requires_new_toggle_fields(tmp_path):
    cfg = load_train_config(ROOT / "configs" / "train" / "skeleton-pretrain.yaml")
    raw = copy.deepcopy(cfg.raw)
    del raw["optimizer"]["eps"]
    raw.pop("loss")
    import yaml

    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_train_config(path)


def test_soft_targets_require_path_and_reject_label_smoothing(tmp_path):
    import yaml

    cfg = load_train_config(ROOT / "configs" / "train" / "skeleton-pretrain.yaml")
    raw = copy.deepcopy(cfg.raw)
    raw["loss"]["soft_targets"] = {"enabled": True, "temperature": 1.0, "path": None}
    path = tmp_path / "no-path.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_train_config(path)

    raw["loss"]["soft_targets"] = {"enabled": True, "temperature": 1.0, "path": "x.jsonl"}
    raw["loss"]["label_smoothing"] = 0.1
    path = tmp_path / "forbidden-combo.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_train_config(path)
