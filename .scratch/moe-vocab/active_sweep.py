#!/usr/bin/env python3
"""Сметчик вариантов снижения активных параметров L3 (чистый Python, JAX не нужен).

Считает total/active по формулам слоёв через `.scratch/moe-vocab/param_sweep.py`
(тот воспроизводит пины net/config.json с точностью Δ=0) и умеет пересобирать
композицию слоёв (число KDA/MLA/MoE-слоёв) — этого param_sweep.sweep не делает,
он крутит только MoE-ручки при фиксированных 24 слоях.

Запуск:  python3 .scratch/moe-vocab/active_sweep.py
Вывод:   таблица «вариант → total / active / отношение / байт на токен декода».
Память декода = total × 2 Б (bf16) — чтение всех весов на каждый токен; KV-кэш
не входит (при 20 слоях он меньше весов на порядок).

Не замер скорости. Замер — A/B по G1–G5 в ADR-065.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE.parent.parent / "net" / "config.json"

_spec = importlib.util.spec_from_file_location("ps", HERE / "param_sweep.py")
ps = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(ps)  # type: ignore[union-attr]


def build_over(**kw):
    """Дерево листьев для конфига с переопределениями; возвращает суммы по компонентам."""
    base = json.loads(CFG.read_text(encoding="utf-8"))
    base.update(kw)
    leaves, cfg = ps.build(base=base)
    per: dict[str, list[int]] = {}
    for leaf in leaves:
        slot = per.setdefault(leaf.comp, [0, 0])
        slot[0] += leaf.size
        slot[1] += leaf.active
    return per, cfg


def compose(per, n_kda: int, n_mla: int, n_moe: int, note: str) -> dict:
    """Пересобрать модель из per-layer величин (слои attention и MoE — раздельно)."""
    kda, kda_a = per["attention.kda"][0] / 18, per["attention.kda"][1] / 18
    mla, mla_a = per["attention.mla"][0] / 6, per["attention.mla"][1] / 6
    nm = lambda k: per[k][0] / 23          # noqa: E731 - per-layer, 23 MoE-слоя в пине
    nma = lambda k: per[k][1] / 23         # noqa: E731
    norm, norma = per["norms"][0] / 24, per["norms"][1] / 24
    total = (
        per["embedding"][0]
        + n_kda * kda + n_mla * mla + (n_kda + n_mla) * norm
        + per["mlp.dense"][0]
        + n_moe * (nm("moe.routed") + nm("moe.shared") + nm("moe.latent") + nm("moe.router"))
        + per["attnres"][0] + per["mtp"][0] + per["vit"][0]
    )
    active = (
        n_kda * kda_a + n_mla * mla_a + (n_kda + n_mla) * norma
        + per["mlp.dense"][1]
        + n_moe * (nma("moe.routed") + nma("moe.shared") + nma("moe.latent") + nma("moe.router"))
        + per["attnres"][1]
    )
    return {
        "note": note,
        "total": int(total),
        "active": int(active),
        "ratio": round(total / active, 2),
        "decode_gb": round(total * 2 / 1e9, 2),
    }


VARIANTS = [
    ("V0 текущий пин", {}, 18, 6, 23),
    ("V1 MoE-ручки: shared=0, top-1, latent 384, ei 256",
     dict(moe_num_shared=0, moe_top_k=1, moe_latent_dim=384,
          moe_expert_intermediate=256, moe_shared_intermediate=256), 18, 6, 23),
    ("V4 только модель: hidden 1024, 20 слоёв, MoE как есть",
     dict(hidden=1024, num_heads=8, mlp_intermediate=3072), 16, 4, 20),
    ("V2 рекомендация: V1 + hidden 1024, 20 слоёв",
     dict(moe_num_shared=0, moe_top_k=1, moe_latent_dim=384, moe_expert_intermediate=256,
          moe_shared_intermediate=256, hidden=1024, num_heads=8, mlp_intermediate=3072), 16, 4, 20),
    ("V2 + vocab 64K (если ADR-064 подписан)",
     dict(moe_num_shared=0, moe_top_k=1, moe_latent_dim=384, moe_expert_intermediate=256,
          moe_shared_intermediate=256, hidden=1024, num_heads=8, mlp_intermediate=3072,
          vocab_size=64000), 16, 4, 20),
    ("V3 агрессивный: hidden 768, 18 слоёв, latent 256, ei 192",
     dict(moe_num_shared=0, moe_top_k=1, moe_latent_dim=256, moe_expert_intermediate=192,
          moe_shared_intermediate=192, hidden=768, num_heads=6, mlp_intermediate=2304), 14, 4, 18),
]


def main() -> int:
    rows = []
    for note, kw, n_kda, n_mla, n_moe in VARIANTS:
        per, _ = build_over(**kw)
        rows.append(compose(per, n_kda, n_mla, n_moe, note))
    base = rows[0]
    print(f"{'вариант':58s} {'total':>9s} {'active':>8s} {'vs пин':>7s} {'T/A':>5s} {'декод ГБ/ток':>12s}")
    for r in rows:
        rel = base["active"] / r["active"]
        print(f"{r['note']:58s} {r['total']/1e9:>8.3f}B {r['active']/1e6:>7.0f}M "
              f"{('−%.1fx' % rel) if rel > 1 else '1.0x':>7s} {r['ratio']:>5.2f} {r['decode_gb']:>12.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
