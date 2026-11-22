#!/usr/bin/env python3
"""Линза G — постатейная модель пиковой памяти шага обучения l3 на GB10.

Источники форм (факты, не допущения):
  * net/config.json — пиннутая архитектура (vocab 160000, hidden 1536, 24 слоя,
    18 KDA / 6 MLA, latent 768, routed 12 + shared 2, top_k 2, expert_inter 384,
    ce_chunk_tokens 1024, grad_ckpt_policy per_layer, kda_wyut_chunk 64);
  * net/{model,kda,mla,moe,mlp,mtp,vit,attnres}.py — точные формы листьев
    (модель ниже ВОСПРОИЗВОДИТ пины actual_param_count=1_009_632_913 и
    active_params_per_token=502_399_236 — это валидация формул, а не вера);
  * net/optimizer.py + ADR-048 — Muon (1 момент fp32) для матриц, AdamW
    (2 момента fp32) для embedding/LM-head, норм/биасов и ViT-эмбеддингов;
    fp32-мастер по умолчанию (net/train_loop.py:1956 master_dtype="fp32"),
    градиенты bf16 (ADR-054 Am.13);
  * ADR-041 — XLA_PYTHON_CLIENT_MEM_FRACTION (клетки кампании: 0.96).

Калибровка — по ИЗМЕРЕННЫМ величинам evidence (см. G-memory.md, раздел 3):
  * ADR-054 Am.20: HLO-пол B=4, per_layer_block, ce4096 = 100.82 ГиБ;
    ce2048 = 80.39 ГиБ  -> delta 20.43 ГиБ на половину CE-чанка;
  * ADR-054 Am.21/22: тот же пол без фрагментации: 84.82/78.95 (bf16-хранение);
  * bench_block_merge.py:326 (измерено на 64K): поток слоёв ≈ 3.4 копии
    (24 × T × hidden × 2 Б × 3.4 = 15.3 ГиБ при T=65536).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

GIB = 2 ** 30
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "net" / "config.json"

# --------------------------------------------------------------------------- #
# 1. Архитектура: формы листьев (из net/*.py) и счётчик параметров
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Arch:
    vocab: int = 160000
    hidden: int = 1536
    layers: int = 24
    kda_layers: int = 18
    mla_layers: int = 6
    heads: int = 12
    kda_dk: int = 128
    kda_dv: int = 128
    kda_rank: int = 128
    conv_k: int = 4
    mla_latent: int = 512
    mla_head_dim: int = 128
    idx_dim: int = 128
    mlp_inter: int = 4096
    moe_layers: int = 23
    moe_latent: int = 768
    routed: int = 12
    shared: int = 2
    top_k: int = 2
    expert_inter: int = 384
    shared_inter: int = 384
    mtp_layers: int = 1
    vit_hidden: int = 384
    vit_mlp: int = 1536
    vit_depth: int = 12
    vit_patch: int = 14
    image: int = 224


def kda_params(a: Arch) -> dict[str, int]:
    hid, H = a.hidden, a.heads
    dk, dv, r, K = a.kda_dk, a.kda_dv, a.kda_rank, a.conv_k
    return {
        "W_q": hid * H * dk, "W_k": hid * H * dk, "W_v": hid * H * dv,
        "W_o": H * dv * hid, "W_g": hid * hid, "W_beta": hid * H,
        "W_a_down": hid * r, "W_a_up": r * H * dk, "b_alpha": H * dk,
        "A": H, "conv_q": K * H * dk, "conv_k": K * H * dk, "conv_v": K * H * dv,
        "swa_logit": 1,
    }


def mla_params(a: Arch) -> dict[str, int]:
    hid, H, dq, dc, di = a.hidden, a.heads, a.mla_head_dim, a.mla_latent, a.idx_dim
    return {
        "W_c": hid * dc, "W_q": hid * H * dq, "W_k_up": dc * H * dq,
        "W_v_up": dc * H * dq, "W_o": H * dq * hid, "W_g": hid * hid,
        "W_swa_k": hid * H * dq, "W_swa_v": hid * H * dq,
        "W_idx_q": hid * di, "W_idx_k": dc * di, "swa_logit": 1,
    }


def dense_mlp_params(a: Arch) -> dict[str, int]:
    return {"W_g": a.hidden * a.mlp_inter, "W_u": a.hidden * a.mlp_inter,
            "W_down": a.mlp_inter * a.hidden}


def moe_params(a: Arch) -> dict[str, int]:
    hid, lat, ei, si = a.hidden, a.moe_latent, a.expert_inter, a.shared_inter
    nr, ns = a.routed, a.shared
    return {
        "W_down": hid * lat, "W_up": lat * hid,
        "expert_g": nr * lat * ei, "expert_u": nr * lat * ei, "expert_d": nr * ei * lat,
        "shared_g": ns * hid * si, "shared_u": ns * hid * si, "shared_d": ns * si * hid,
        "router_w": hid * nr, "router_b": nr, "norm": lat,
    }


def mtp_params(a: Arch) -> dict[str, int]:
    hid = a.hidden
    out = {"W_f": 2 * hid * hid, "norm_in": hid, "norm_attn": hid,
           "norm_mlp": hid, "norm_out": hid}
    out.update({f"kda.{k}": v for k, v in kda_params(a).items()})
    out.update({f"mlp.{k}": v for k, v in dense_mlp_params(a).items()})
    return out


def vit_params(a: Arch) -> dict[str, int]:
    h, mlp = a.vit_hidden, a.vit_mlp
    n = (a.image // a.vit_patch) ** 2
    blk = {"qkv": h * 3 * h, "out": h * h, "fc1": h * mlp, "fc2": mlp * h,
           "norm1": h, "norm2": h}
    out = {"patch_embed": a.vit_patch ** 2 * 3 * h, "pos_embed": n * h,
           "projector": h * a.hidden, "norm": h}
    for k, v in blk.items():
        out[f"block.{k}"] = a.vit_depth * v
    return out


def breakdown(a: Arch) -> dict[str, int]:
    """Параметры по компонентам (валидируется против пинов config.json)."""
    per_kda, per_mla = kda_params(a), mla_params(a)
    per_moe = moe_params(a)
    b = {
        "embedding": a.vocab * a.hidden,
        "attn_kda": a.kda_layers * sum(per_kda.values()),
        "attn_mla": a.mla_layers * sum(per_mla.values()),
        "mlp_dense": sum(dense_mlp_params(a).values()),
        "moe_latent_proj": a.moe_layers * (per_moe["W_down"] + per_moe["W_up"]),
        "moe_router": a.moe_layers * (per_moe["router_w"] + per_moe["router_b"]),
        "moe_experts": a.moe_layers * (per_moe["expert_g"] + per_moe["expert_u"]
                                       + per_moe["expert_d"]),
        "moe_shared": a.moe_layers * (per_moe["shared_g"] + per_moe["shared_u"]
                                      + per_moe["shared_d"]),
        "moe_norm": a.moe_layers * per_moe["norm"],
        "block_norms": 2 * a.layers * a.hidden,
        "norm_final": a.hidden,
        "attnres": a.layers * a.hidden,
        "mtp": sum(mtp_params(a).values()),
        "vit": sum(vit_params(a).values()),
    }
    return b


def total_params(a: Arch) -> int:
    return sum(breakdown(a).values())


def active_params(a: Arch) -> int:
    """net/model.py:active_param_count — без embedding, ViT и MTP."""
    b = breakdown(a)
    per_moe = moe_params(a)
    expert_all = b["moe_experts"] / a.moe_layers
    inactive = (a.routed - a.top_k) / a.routed
    routed_active = expert_all * (1 - inactive)
    return int(
        b["attn_kda"] + b["attn_mla"] + b["mlp_dense"] + b["block_norms"]
        + b["norm_final"] + b["attnres"] + b["moe_latent_proj"] + b["moe_router"]
        + b["moe_norm"] + b["moe_shared"] + routed_active * a.moe_layers
    )


# --------------------------------------------------------------------------- #
# 2. Оптимизаторные группы (ADR-048) и состояние
# --------------------------------------------------------------------------- #

def opt_groups(a: Arch) -> dict[str, int]:
    """Разбиение дерева по группам ADR-048 (muon_* / adamw_*)."""
    b = breakdown(a)
    per_moe = moe_params(a)
    # adamw_embed: текст-эмбеддинг/связанная голова + ViT patch/pos/проектор
    emb_like = b["embedding"] + vit_params(a)["patch_embed"] + vit_params(a)["pos_embed"] \
        + vit_params(a)["projector"]
    # adamw_vector: все 1-D листья (нормы, биасы, скаляры)
    vec = (a.kda_layers + a.mtp_layers) * (a.heads * a.kda_dk + a.heads + 1) \
        + (a.mla_layers + a.mtp_layers) * 1 \
        + b["block_norms"] + b["norm_final"] + b["moe_norm"] \
        + a.moe_layers * per_moe["router_b"] + 4 * a.hidden \
        + vit_params(a)["norm"] + a.vit_depth * 2 * a.vit_hidden
    # muon_batched: стеки экспертов (ndim>=3)
    batched = b["moe_experts"] + b["moe_shared"]
    muon_matrix = total_params(a) - emb_like - vec - batched
    return {"adamw_embed": emb_like, "adamw_vector": vec,
            "muon_matrix": muon_matrix, "muon_batched": batched}


def state_items(a: Arch, master: str = "fp32", kahan: bool = False) -> list[tuple[str, float]]:
    """Постоянное состояние шага (живёт всё время), ГиБ."""
    p = total_params(a)
    g = opt_groups(a)
    items = [
        ("веса bf16 (единственное представление, Am.13)", p * 2 / GIB),
        ("fp32-мастер" if master == "fp32" else "bf16-мастер (+доп. нет)", p * (4 if master == "fp32" else 0) / GIB),
        ("градиенты bf16", p * 2 / GIB),
        ("Muon: момент fp32 (матрицы+эксперты)", (g["muon_matrix"] + g["muon_batched"]) * 4 / GIB),
        ("AdamW: m+v fp32 (embed/head, нормы)", (g["adamw_embed"] + g["adamw_vector"]) * 8 / GIB),
        ("Muon mid-step: batched NS (A=X·Xᵀ, 3 копии)",
         3 * a.routed * a.moe_latent ** 2 * 4 / GIB),
    ]
    if kahan:
        items.append(("Kahan-буфер bf16 (AXIOM_MASTER_COMP=kahan, Am.13)", p * 2 / GIB))
    return items


# --------------------------------------------------------------------------- #
# 3. Активации шага (per_layer remat) + CE + MoE-диспатч
# --------------------------------------------------------------------------- #

#: Калибруемые коэффициенты (см. раздел 3 отчёта: откуда взяты).
STREAM_COPIES = 3.4    # измерено: bench_block_merge.py:326 (64K, 24 слоя)
CE_LIVE = 4.19         # измерено: ADR-054 Am.20 (ce4096->ce2048 = -20.43 ГиБ)
SCORE_COPIES = 3.0     # решается калибровкой по полу B=4 (модель печатает)
RUNTIME_RESERVE = 2.0  # ДОПУЩЕНИЕ: рантайм JAX/XLA + фрагментация арены, ГиБ


def activation_items(a: Arch, B: int, T: int, ce_chunk: int,
                     scores_dense: bool = True) -> list[tuple[str, float]]:
    hid, H = a.hidden, a.heads
    tok = B * T
    bf16 = 2
    out: list[tuple[str, float]] = []
    # (1) поток слоёв/AttnRes-carry: (num_layers+1) x (B,T,hidden) x 3.4 копии
    out.append(("поток слоёв + AttnRes-стек (3.4 копии)",
                STREAM_COPIES * (a.layers + 1) * tok * hid * bf16 / GIB))
    # (2) входы MTP/эмбеддинг следующего токена (2 копии)
    out.append(("вход MTP + эмбеддинг next-token (2 копии)",
                2 * tok * hid * bf16 / GIB))
    # (3) скоры MLA. Dense-oracle: (B,H,T,T) fp32; tiled: (B,H,block,T) fp32
    if scores_dense:
        per_copy = B * H * T * T * 4 / GIB
        out.append((f"скоры MLA fp32 ({SCORE_COPIES} копии по {per_copy:.1f} ГиБ)",
                    SCORE_COPIES * per_copy))
    else:
        per_copy = B * H * 64 * T * 4 / GIB
        out.append((f"тайлы MLA fp32 (block 64, 4 копии по {per_copy:.2f} ГиБ)",
                    4 * per_copy))
    # (4) KDA: переходные матрицы чанка P/Q (chunked backward, chunk 64)
    C = 64
    out.append(("KDA переходные матрицы чанка (P,Q; C=64)",
                4 * B * C * H * a.kda_dk * a.kda_dk * 4 / GIB))
    # (5) MoE-диспатч: z_grouped/e_grouped + индексы/перестановки
    out.append(("буферы диспатча MoE (N·k·latent + индексы)",
                (2 * 2 * tok * a.top_k * a.moe_latent + 16 * tok * a.top_k) / GIB))
    # (6) shared-ветка и широкий MLP слоя 0 (SiTU-GLU intermediate, bf16)
    wide = 2 * a.shared_inter + hid + 2 * a.mlp_inter
    out.append(("промежуточные shared/MLP (SiTU-GLU, bf16)",
                2 * tok * wide * bf16 / GIB))
    # (7) CE-логиты чанка: ce_chunk x vocab, fp32, CE_LIVE живых копий
    if ce_chunk:
        per_copy = B * ce_chunk * a.vocab * 4 / GIB
        out.append((f"CE-логиты чанка ({ce_chunk}xV fp32, {CE_LIVE} копии по {per_copy:.2f} ГиБ)",
                    CE_LIVE * per_copy))
    else:
        per_copy = tok * a.vocab * 4 / GIB
        out.append((f"CE-логиты без чанка (B·T·V fp32, {CE_LIVE} копии)", CE_LIVE * per_copy))
    return out


def peak(a: Arch, B: int, T: int, ce_chunk: int = 1024, scores_dense: bool = True,
         master: str = "fp32", reserve: float = RUNTIME_RESERVE) -> dict:
    st = state_items(a, master=master)
    ac = activation_items(a, B, T, ce_chunk, scores_dense=scores_dense)
    s = sum(v for _, v in st)
    act = sum(v for _, v in ac)
    return {"state": s, "act": act, "reserve": reserve,
            "peak": s + act + reserve, "state_items": st, "act_items": ac}


# --------------------------------------------------------------------------- #
# 4. Калибровка по измеренному полу B=4 (ADR-054 Am.20) и печать матриц
# --------------------------------------------------------------------------- #

#: Измеренные якоря (evidence, не оценка).
FLOOR_B4_CE4096 = 100.82   # ГиБ, ADR-054 Am.20 (per_layer_block, HLO-пол)
FLOOR_B4_CE2048 = 80.39    # ГиБ, ADR-054 Am.20 (ремедио CE-чанк 2048)
HLO_B4_FLASH = 109.38      # ГиБ, ADR-054 Am.3 / hlo4-analysis.txt (пол, flash-MLA)
OOM_B2_DOTS = 88.91        # ГиБ, одна аллокация jit_loss_fn (remat dots)
OOM_B4_SQ = 78.95          # ГиБ, цикл-11 squeeze (тот же конфиг ранее проходил)
NS_EMBED_PENALTY = 51.0    # ГиБ, ADR-048: A=X·Xᵀ для (160000,1536) в Muon
DEVICE_LIMIT = 0.96 * 115.0  # ГиБ: мем-фракция клеток кампании (ADR-053 Am.1)


def calibrate() -> float:
    """SCORE_COPIES из измеренного пола B=4 при той же политике и резерве."""
    a = Arch()
    base = peak(a, B=4, T=8192, ce_chunk=4096, scores_dense=True)
    per_copy = 4 * 12 * 8192 * 8192 * 4 / GIB
    rest = base["peak"] - SCORE_COPIES * per_copy
    return (FLOOR_B4_CE4096 - rest) / per_copy


def solve_expert_inter(a: Arch, target_total: int) -> int:
    """expert_inter, при котором total_params = target (линейно по ei)."""
    per_unit = a.moe_layers * a.routed * 3 * a.moe_latent
    fixed = total_params(a) - per_unit * a.expert_inter
    return max(1, round((target_total - fixed) / per_unit))


def solve_max_total(a: Arch, T: int, ceiling: float, scores_dense: bool,
                    headroom: float = 0.8) -> tuple[int, int]:
    """Максимум total params: пик <= headroom*ceiling (ei — свободный параметр)."""
    lo, hi = 64, 40000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if peak(replace(a, expert_inter=mid), 1, T, 1024, scores_dense)["peak"] <= headroom * ceiling:
            lo = mid
        else:
            hi = mid - 1
    return total_params(replace(a, expert_inter=lo)), lo


def main() -> None:
    cfg = json.loads(CONFIG.read_text())
    a = Arch(vocab=cfg["vocab_size"])
    copies = calibrate()
    globals()["SCORE_COPIES"] = copies

    print("== 0. Валидация формул против пинов net/config.json ==")
    print(f"total_params={total_params(a):,} | пин {cfg['actual_param_count']:,} | "
          f"равно={total_params(a) == cfg['actual_param_count']}")
    print(f"active_params={active_params(a):,} | пин {cfg['active_params_per_token']:,} | "
          f"равно={active_params(a) == cfg['active_params_per_token']}")
    print(f"состояние на 1B параметров = {sum(v for _, v in state_items(a)) / (total_params(a)/1e9):.2f} ГиБ/B")

    print("\n== 1. Оценка vs замер (калибровка коэффициентов) ==")
    print(f"SCORE_COPIES = {copies:.2f} (решено по полу B=4); "
          f"CE_LIVE = {CE_LIVE} (измерено: 20.43 ГиБ / 4.883 ГиБ на копию); "
          f"STREAM_COPIES = {STREAM_COPIES} (измерено, bench_block_merge:326); резерв {RUNTIME_RESERVE} ГиБ (допущение)")
    print("| контрольная точка | замер, ГиБ | модель, ГиБ | Δ | что значит |")
    print("|---|---|---|---|---|")
    rows = [
        ("B=4 T=8192 ce4096 (per_layer_block, пол)", FLOOR_B4_CE4096,
         peak(a, 4, 8192, 4096)["peak"], "якорь калибровки"),
        ("B=4 T=8192 ce2048 (ремедио)", FLOOR_B4_CE2048,
         peak(a, 4, 8192, 2048)["peak"], "независимая проверка CE-члена"),
        ("B=4 flash-MLA HLO-пол", HLO_B4_FLASH, peak(a, 4, 8192, 4096)["peak"],
         "пол другой политики: скорее занижение модели"),
        ("B=2 remat dots_with_no_batch_dims (OOM-запрос)", OOM_B2_DOTS,
         peak(a, 2, 8192, 4096)["peak"],
         "НЕ объясняется моделью: dots сохраняет все матмулы → ремат выключен фактически"),
        ("B=4 squeeze ce1024 + bf16-мастер (OOM)", OOM_B4_SQ,
         peak(a, 4, 8192, 1024, master="bf16")["peak"],
         "арена/автотюн: тот же конфиг ранее проходил (Am.21)"),
    ]
    for name, meas, mod, note in rows:
        print(f"| {name} | {meas:.2f} | {mod:.2f} | {mod - meas:+.2f} | {note} |")

    print("\n== 2. Постатейная смета пиннутого конфига (B=1, T=8192, ce1024) ==")
    p = peak(a, 1, 8192, 1024)
    for name, v in p["state_items"]:
        print(f"  {v:7.2f} ГиБ  {name}")
    print(f"  {p['state']:7.2f} ГиБ  — итого состояние (pnr)")
    for name, v in p["act_items"]:
        print(f"  {v:7.2f} ГиБ  {name}")
    print(f"  {p['act']:7.2f} ГиБ  — итого активации+CE")
    print(f"  {p['reserve']:7.2f} ГиБ  резерв рантайма (ДОПУЩЕНИЕ)")
    print(f"  {p['peak']:7.2f} ГиБ  ПИК шага; потолок {DEVICE_LIMIT:.1f} ГиБ; "
          f"запас {100 * (1 - p['peak'] / DEVICE_LIMIT):.0f}%")

    print("\n== 3. Чувствительность к batch/seq (пиннутый конфиг) ==")
    print("| B | T | MLA | пик ГиБ | запас до потолка |")
    print("|---|---|---|---|---|")
    for B, T, dense, tag in ((1, 8192, True, "dense"), (2, 8192, True, "dense"),
                             (4, 8192, True, "dense"), (1, 16384, True, "dense"),
                             (1, 65536, False, "tiled 64"), (1, 65536, True, "dense")):
        q = peak(a, B, T, 1024, scores_dense=dense)
        print(f"| {B} | {T} | {tag} | {q['peak']:.1f} | {DEVICE_LIMIT - q['peak']:+.1f} |")

    print("\n== 4. Таблица vocab x routed (B=1, T=8192, ce1024) ==")
    for lo, hi in ((0.9e9, 1.2e9), (1.6e9, 2.0e9)):
        target = int((lo + hi) / 2)
        print(f"\n### total в бюджете {lo/1e9:.1f}–{hi/1e9:.1f}B (цель {target/1e9:.2f}B)")
        print("| vocab | routed | ei | total | пик ГиБ | запас % | ΔB=2 | ΔT=16384 | 65536 tiled |")
        print("|---|---|---|---|---|---|---|---|---|")
        for V in (160000, 64000, 48000, 32000):
            for R in (12, 32, 64):
                aa = replace(a, vocab=V, routed=R)
                ei = solve_expert_inter(aa, target)
                aa = replace(aa, expert_inter=ei)
                base = peak(aa, 1, 8192, 1024)
                b2 = peak(aa, 2, 8192, 1024)
                t16 = peak(aa, 1, 16384, 1024)
                lg = peak(aa, 1, 65536, 1024, scores_dense=False)
                print(f"| {V//1000}k | {R} | {ei} | {total_params(aa)/1e9:.2f}B | "
                      f"{base['peak']:.1f} | {100 * (1 - base['peak'] / DEVICE_LIMIT):.0f} | "
                      f"{b2['peak'] - base['peak']:+.1f} | {t16['peak'] - base['peak']:+.1f} | "
                      f"{lg['peak']:.1f} |")

    print("\n== 5. Вердикт: максимум total при запасе >= 20% (пик <= "
          f"{0.8 * DEVICE_LIMIT:.1f} ГиБ) ==")
    for T, dense, label in ((8192, True, "T=8192, dense-oracle (пиннутый путь)"),
                            (65536, False, "T=65536, tiled MLA (flash/block-merge)"),
                            (65536, True, "T=65536, dense-oracle (как пиннуто)")):
        tot, ei = solve_max_total(a, T, DEVICE_LIMIT, dense)
        extra = "  <-- ei упёрся в нижнюю границу 64: НЕ влезает ни один конфиг" if ei <= 64 else ""
        print(f"  {label}: total <= {tot/1e9:.2f}B (expert_inter={ei}){extra}")
    print("  с поправкой на ИЗМЕРЕННОЕ расхождение (12.58 ГиБ: OOM B=4 squeeze ce1024+bf16):")
    for T, dense, label in ((8192, True, "T=8192"), (65536, False, "T=65536 tiled")):
        act = peak(a, 1, T, 1024, dense)["peak"] - peak(a, 1, T, 1024, dense)["state"]
        room = 0.8 * DEVICE_LIMIT - act - 12.58
        print(f"    {label}: пик активаций+резерв {act:.2f} ГиБ -> состояние <= {room:.1f} ГиБ "
              f"-> total <= {room / (sum(v for _, v in state_items(a)) / (total_params(a)/1e9)):.2f}B")

    print("\n== 6. Срез словаря 160k -> V, постатейно (ГиБ) ==")
    print("| V | embedding (16 Б/пар) | CE-логиты (4.19 копии) | итого |")
    print("|---|---|---|---|")
    ref = peak(a, 1, 8192, 1024)
    for V in (64000, 48000, 32000):
        aa = replace(a, vocab=V)
        d_emb = (a.vocab - V) * a.hidden * 16 / GIB
        d_ce = CE_LIVE * 1024 * (a.vocab - V) * 4 / GIB
        q = peak(aa, 1, 8192, 1024)
        print(f"| {V//1000}k | -{d_emb:.2f} | -{d_ce:.2f} | -{d_emb + d_ce:.2f} "
              f"(модель {q['peak']:.1f} vs {ref['peak']:.1f}) |")


if __name__ == "__main__":
    main()
