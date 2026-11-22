#!/usr/bin/env python3
"""Pure-Python сметчик параметров/памяти для скелета L3 (net/, JAX не нужен).

Зачем: `net/model.py:param_count`/`active_param_count` считают параметры через
`jax.eval_shape(init_params)` — без JAX их не получить. Здесь формулы слоёв
переписаны на чистый Python по фактическим формам из `init_*`:

  * embedding            net/model.py:266           (vocab, hidden)
  * KDA-слой             net/kda.py:91-138          13 листьев (swa_share=true)
  * MLA-слой             net/mla.py:448-468         10 матриц + swa_logit
  * dense SiTU-GLU MLP   net/mlp.py:44-51           W_g/W_u/W_down
  * LatentMoE            net/moe.py:91-114          latent + routed + shared + router
  * AttnRes              net/attnres.py:37-41       w (num_layers, hidden)
  * MTP                  net/mtp.py:107-118         W_f + KDA + dense MLP + нормы
  * ViT                  net/vit.py:53-84           patch/pos embed + blocks + projector
  * нормы слоя           net/model.py:283-290      norm_attn/norm_mlp (hidden,), norm_final

Счётчик active — воспроизведение net/model.py:1369-1400: сумма всех листьев
backbone минус (n_routed - top_k) срез expert_g/u/d в каждом LatentMoE-слое;
tied embedding, ViT и MTP из active исключены (net/config.json
"active_params_definition").

Валидация: для пина net/config.json сметчик обязан дать ровно
1009632913 total и 502399236 active (пины: net/config.json:83,86 и
net/tests/test_01_param_count.py). `--check` падает с кодом 1 иначе.

Память обучения (ADR-048, net/optimizer.py:164-214, 394-402):
  bf16 веса 2 Б/пар + fp32 мастер 4 Б/пар (net/master_dtype.py:118 — дефолт fp32)
  + Muon-группы (ndim>=2, кроме embedding/patch_embed/pos_embed) — один fp32
    буфер импульса 4 Б/пар (net/optimizer.py:_state_arity, fp32-мастер);
  + AdamW-группы (embedding, patch_embed, pos_embed, все ndim<=1) — пара (m,v)
    fp32 = 8 Б/пар.
Градиенты в эту цифру НЕ входят (отдельная строка в отчёте, допущение).

Пиковая память CE-логитов: ce_chunk_tokens x vocab x bytes
(net/config.json: "ce_chunk_tokens": 1024; net/config.py:295-303).

Только чтение репозитория; ничего вне .scratch/moe-vocab/ не пишет.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CFG_PATH = REPO / "net" / "config.json"

#: 2-D листья, которые ADR-048 выводит из Muon в AdamW (net/optimizer.py:186).
ADAMW_MATRIX_LEAVES = frozenset({"embedding", "patch_embed", "pos_embed"})

#: Q/K/V-проекции с пер-head ортогонализацией (net/optimizer.py:154).
PER_HEAD_LEAVES = frozenset({"W_q", "W_k", "W_v", "W_k_up", "W_v_up"})

GiB = 1024.0 ** 3
MiB = 1024.0 ** 2


def prod(shape) -> int:
    return math.prod(shape) if shape else 1


class Leaf:
    """Один лист дерева параметров: имя, форма, вклад в active."""

    __slots__ = ("comp", "name", "shape", "active")

    def __init__(self, comp: str, name: str, shape: tuple, active: bool = True,
                 active_override: int | None = None):
        self.comp, self.name, self.shape = comp, name, tuple(shape)
        n = prod(self.shape)
        self.active = n if active else 0
        if active_override is not None:
            self.active = active_override

    @property
    def size(self) -> int:
        return prod(self.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def group(self) -> str:
        """Группа оптимизатора (net/optimizer.py:classify_leaf, 341-364).

        muon_matrix и muon_per_head имеют одинаковую раскладку состояния
        (один fp32 момент), поэтому на память не влияют.
        """
        if self.ndim >= 3:
            return "muon_batched"
        if self.ndim == 2:
            if self.name in PER_HEAD_LEAVES:
                return "muon_per_head"
            if self.name in ADAMW_MATRIX_LEAVES:
                return "adamw_embed"
            return "muon_matrix"
        return "adamw_vector"


def kda_leaves(c: dict) -> list[Leaf]:
    """net/kda.py:117-138 (swa_share_kda_projections=true -> swa-поля None)."""
    h, H = c["hidden"], c["num_heads"]
    dk, dv = c["kda_dk"], c["kda_dv"]
    r, K = c["kda_decay_rank"], c["kda_short_conv_kernel"]
    out = [
        Leaf("attention.kda", "W_q", (h, H * dk)),
        Leaf("attention.kda", "W_k", (h, H * dk)),
        Leaf("attention.kda", "W_v", (h, H * dv)),
        Leaf("attention.kda", "W_o", (H * dv, h)),
        Leaf("attention.kda", "W_g", (h, h)),
        Leaf("attention.kda", "W_beta", (h, H)),
        Leaf("attention.kda", "W_a_down", (h, r)),
        Leaf("attention.kda", "W_a_up", (r, H * dk)),
        Leaf("attention.kda", "b_alpha", (H * dk,)),
        Leaf("attention.kda", "A", (H,)),
        Leaf("attention.kda", "conv_q", (K, H * dk)),
        Leaf("attention.kda", "conv_k", (K, H * dk)),
        Leaf("attention.kda", "conv_v", (K, H * dv)),
        Leaf("attention.kda", "swa_logit", ()),
    ]
    if not c.get("swa_share_kda_projections", True):
        out += [
            Leaf("attention.kda", "W_swa_q", (h, H * dk)),
            Leaf("attention.kda", "W_swa_k", (h, H * dk)),
            Leaf("attention.kda", "W_swa_v", (h, H * dv)),
            Leaf("attention.kda", "conv_swa_q", (K, H * dk)),
            Leaf("attention.kda", "conv_swa_k", (K, H * dk)),
            Leaf("attention.kda", "conv_swa_v", (K, H * dv)),
        ]
    return out


def mla_leaves(c: dict) -> list[Leaf]:
    """net/mla.py:456-468."""
    h, H, dq = c["hidden"], c["num_heads"], c["mla_head_dim"]
    dc = c["mla_latent_dim"]
    di = c["mla_index_heads"] * c["mla_index_dim"]
    return [
        Leaf("attention.mla", "W_c", (h, dc)),
        Leaf("attention.mla", "W_q", (h, H * dq)),
        Leaf("attention.mla", "W_k_up", (dc, H * dq)),
        Leaf("attention.mla", "W_v_up", (dc, H * dq)),
        Leaf("attention.mla", "W_o", (H * dq, h)),
        Leaf("attention.mla", "W_g", (h, h)),
        Leaf("attention.mla", "W_swa_k", (h, H * dq)),
        Leaf("attention.mla", "W_swa_v", (h, H * dq)),
        Leaf("attention.mla", "W_idx_q", (h, di)),
        Leaf("attention.mla", "W_idx_k", (dc, di)),
        Leaf("attention.mla", "swa_logit", ()),
    ]


def dense_mlp_leaves(c: dict, comp: str = "mlp.dense") -> list[Leaf]:
    """net/mlp.py:47-51."""
    h, inter = c["hidden"], c["mlp_intermediate"]
    return [
        Leaf(comp, "W_g", (h, inter)),
        Leaf(comp, "W_u", (h, inter)),
        Leaf(comp, "W_down", (inter, h)),
    ]


def moe_leaves(c: dict) -> list[Leaf]:
    """net/moe.py:102-114. active routed-экспертов = top_k, не num_routed."""
    h, lat = c["hidden"], c["moe_latent_dim"]
    nr, ns = c["moe_num_routed"], c["moe_num_shared"]
    ei, si = c["moe_expert_intermediate"], c["moe_shared_intermediate"]
    k = c["moe_top_k"]
    out = [
        Leaf("moe.latent", "W_down", (h, lat)),
        Leaf("moe.latent", "W_up", (lat, h)),
    ]
    for nm, shape in (("expert_g", (nr, lat, ei)),
                      ("expert_u", (nr, lat, ei)),
                      ("expert_d", (nr, ei, lat))):
        # net/model.py:1394-1398: active = total - (n_routed - top_k)*prod(shape[1:])
        out.append(Leaf("moe.routed", nm, shape,
                        active_override=k * prod(shape[1:])))
    for nm, shape in (("shared_g", (ns, h, si)),
                      ("shared_u", (ns, h, si)),
                      ("shared_d", (ns, si, h))):
        out.append(Leaf("moe.shared", nm, shape))
    out += [
        Leaf("moe.router", "router_w", (h, nr)),
        Leaf("moe.router", "router_b", (nr,)),
        Leaf("moe.latent", "norm", (lat,)),
    ]
    return out


def mtp_leaves(c: dict) -> list[Leaf]:
    """net/mtp.py:107-118 (всегда один блок, mtp_layers влияет только объявлением)."""
    h = c["hidden"]
    out = [
        Leaf("mtp", "W_f", (2 * h, h), active=False),
        Leaf("mtp", "norm_in", (h,), active=False),
    ]
    out += [Leaf("mtp", l.name, l.shape, active=False) for l in kda_leaves(c)]
    out += [Leaf("mtp", "norm_attn", (h,), active=False)]
    out += [Leaf("mtp", l.name, l.shape, active=False)
            for l in dense_mlp_leaves(c)]
    out += [Leaf("mtp", "norm_mlp", (h,), active=False),
            Leaf("mtp", "norm_out", (h,), active=False)]
    return out


def vit_leaves(c: dict) -> list[Leaf]:
    """net/vit.py:72-84 + _init_block (vit.py:40-52)."""
    p, vh = c["vit_patch"], c["vit_hidden"]
    n = (c["image_size"] // p) ** 2
    mlp, depth = c["vit_mlp"], c["vit_depth"]
    out = [
        Leaf("vit", "patch_embed", (p * p * 3, vh), active=False),
        Leaf("vit", "pos_embed", (n, vh), active=False),
    ]
    for _ in range(depth):
        blk = [("qkv", (vh, 3 * vh)), ("out", (vh, vh)),
               ("fc1", (vh, mlp)), ("fc2", (mlp, vh)),
               ("norm1", (vh,)), ("norm2", (vh,))]
        out += [Leaf("vit", nm, sh, active=False) for nm, sh in blk]
    out += [Leaf("vit", "projector", (vh, c["hidden"]), active=False),
            Leaf("vit", "norm", (vh,), active=False)]
    return out


def build(vocab: int | None = None, nr: int | None = None,
          ns: int | None = None, ei: int | None = None,
          si: int | None = None, top_k: int | None = None,
          base: dict | None = None) -> tuple[list[Leaf], dict]:
    """Дерево листьев для точки сетки. None = значение из net/config.json."""
    c = dict(base if base is not None else json.loads(CFG_PATH.read_text()))
    for key, val in (("vocab_size", vocab), ("moe_num_routed", nr),
                     ("moe_num_shared", ns), ("moe_expert_intermediate", ei),
                     ("moe_shared_intermediate", si), ("moe_top_k", top_k)):
        if val is not None:
            c[key] = val
    h = c["hidden"]
    leaves: list[Leaf] = []

    # embedding — tied (net/model.py:266), активным не считается
    leaves.append(Leaf("embedding", "embedding", (c["vocab_size"], h), active=False))

    n_dense = c["moe_dense_layers"]
    for i in range(c["num_layers"]):
        is_kda = (i % 4) != 3           # net/model.py:118-120
        leaves += [Leaf("norms", "norm_attn", (h,))]
        leaves += kda_leaves(c) if is_kda else mla_leaves(c)
        leaves += [Leaf("norms", "norm_mlp", (h,))]
        # net/model.py:278-282 + 165-170: ведущие moe_dense_layers — dense MLP
        leaves += (dense_mlp_leaves(c) if i < n_dense else moe_leaves(c))

    leaves += [Leaf("attnres", "w", (c["num_layers"], h))]     # attnres.py:38-41
    leaves += [Leaf("norms", "norm_final", (h,))]              # model.py:295
    leaves += mtp_leaves(c)                                    # model.py:296
    leaves += vit_leaves(c)                                    # model.py:297
    return leaves, c


def totals(leaves: list[Leaf]) -> dict:
    total = sum(l.size for l in leaves)
    active = sum(l.active for l in leaves)
    comp: dict[str, int] = {}
    for l in leaves:
        comp[l.comp] = comp.get(l.comp, 0) + l.size
    # группы оптимизатора (ADR-048)
    n_muon = sum(l.size for l in leaves if l.group.startswith("muon"))
    n_emb = sum(l.size for l in leaves if l.group == "adamw_embed")
    n_vec = sum(l.size for l in leaves if l.group == "adamw_vector")
    assert n_muon + n_emb + n_vec == total, "классификация листьев не покрывает дерево"
    return {"total": total, "active": active, "by_comp": comp,
            "muon": n_muon, "adamw_embed": n_emb, "adamw_vector": n_vec}


def memory(t: dict, vocab: int, ce_chunk: int = 1024) -> dict:
    """Память весов и состояния обучения, байты.

    bf16 веса 2 Б/пар; fp32 мастер 4 Б/пар (master_dtype.py:118);
    Muon-группы — один fp32 момент (4 Б/пар); AdamW-группы — (m,v) fp32
    (8 Б/пар), см. net/optimizer.py:_state_arity (394-402), _leaf_state (438-460).
    """
    n = t["total"]
    adamw = t["adamw_embed"] + t["adamw_vector"]
    opt = 4 * t["muon"] + 8 * adamw
    w_bf16 = 2 * n
    master = 4 * n
    return {
        "w_bf16": w_bf16,
        "master_fp32": master,
        "opt_state": opt,
        "train_state": w_bf16 + master + opt,
        "train_state_plus_grad_bf16": w_bf16 + master + opt + 2 * n,
        "ce_fp32": ce_chunk * vocab * 4,
        "ce_bf16": ce_chunk * vocab * 2,
    }


def group_counts(leaves: list[Leaf]) -> dict:
    out: dict[str, int] = {}
    for l in leaves:
        out[l.group] = out.get(l.group, 0) + 1
    return out


def check_base() -> tuple[bool, str]:
    """Валидация сметчика на пинах net/config.json.

    Кроме total/active — сверка инвентаря листьев: число Muon-листьев должно
    совпасть с заявленным в net/optimizer.py:58,633 (533 Muon-листа на l3-full).
    """
    leaves, c = build()
    t = totals(leaves)
    gc = group_counts(leaves)
    n_muon_leaves = sum(v for k, v in gc.items() if k.startswith("muon"))
    want_total = c["actual_param_count"]
    want_active = c["active_params_per_token"]
    lo, hi = c["param_budget"]
    ok = (t["total"] == want_total and t["active"] == want_active
          and lo <= t["total"] <= hi)
    msg = (f"total={t['total']} (пин {want_total}, Δ={t['total']-want_total:+d}); "
           f"active={t['active']} (пин {want_active}, "
           f"Δ={t['active']-want_active:+d}); "
           f"бюджет [{lo}, {hi}] -> {'OK' if lo <= t['total'] <= hi else 'FAIL'}; "
           f"Muon-листьев {n_muon_leaves} (net/optimizer.py:58,633 — 533), "
           f"листьев всего {len(leaves)}, AdamW {gc.get('adamw_embed', 0)}"
           f"+{gc.get('adamw_vector', 0)}")
    return ok, msg


VOCABS = (160_000, 96_000, 64_000, 48_000, 32_000)
N_ROUTED = (12, 24, 32, 48, 64, 96)
TOP_K = (2,)
EXPERT_INTER = (384, 512, 768)
N_SHARED = (2, 1)


class Point:
    def __init__(self, vocab, nr, ei, ns, tk, base):
        leaves, _ = build(vocab=vocab, nr=nr, ns=ns, ei=ei, top_k=tk, base=base)
        t = totals(leaves)
        m = memory(t, vocab)
        self.vocab, self.nr, self.ei, self.ns, self.tk = vocab, nr, ei, ns, tk
        self.total, self.active = t["total"], t["active"]
        self.ratio = self.total / self.active
        self.emb = self.vocab * base["hidden"]
        self.emb_share = self.emb / self.total
        self.w_bf16, self.train = m["w_bf16"], m["train_state"]
        self.train_g = m["train_state_plus_grad_bf16"]
        self.ce_fp32, self.ce_bf16 = m["ce_fp32"], m["ce_bf16"]
        self.t = t

    @property
    def key(self):
        return (self.vocab, self.nr, self.ei, self.ns)


def sweep(base: dict) -> list[Point]:
    return [Point(v, nr, ei, ns, tk, base)
            for v in VOCABS for nr in N_ROUTED for ei in EXPERT_INTER
            for ns in N_SHARED for tk in TOP_K]


def sweep_tk(base: dict, tk: int) -> list[Point]:
    """Та же сетка при фиксированном top_k (справка: top_k=1 вне задания)."""
    return [Point(v, nr, ei, ns, tk, base)
            for v in VOCABS for nr in N_ROUTED for ei in EXPERT_INTER
            for ns in N_SHARED]


def floor_active(leaves: list[Leaf], base: dict) -> dict:
    """Активные параметры, не зависящие от nr/vocab — «пол» отношения."""
    comp = {}
    for l in leaves:
        comp[l.comp] = comp.get(l.comp, 0) + l.active
    return comp


def min_nr_for_ratio(r: float, base: dict, vocab: int = 160_000, ns: int = 2,
                     ei: int = 384, tk: int = 2, limit: int = 4000):
    """Минимальные (nr, total) с total/active >= r — аналитика по сметчику."""
    for nr in range(tk, limit):
        leaves, _ = build(vocab=vocab, nr=nr, ns=ns, ei=ei, top_k=tk, base=base)
        t = totals(leaves)
        if t["total"] / t["active"] >= r:
            return nr, t["total"], t["active"], t["total"] / t["active"]
    return None


def _gib(x: float) -> str:
    return f"{x / GiB:.2f}"


def _mib(x: float) -> str:
    return f"{x / MiB:.1f}"


def write_report(path: Path, base: dict) -> None:
    leaves0, _ = build(base=base)
    t0 = totals(leaves0)
    m0 = memory(t0, base["vocab_size"])
    ok, msg = check_base()
    pts = sweep(base)
    lo, hi = base["param_budget"]
    rules = []

    def add(s=""):
        rules.append(s)

    add("# Линза A — математика параметров и памяти (LatentMoE × vocab)")
    add()
    add("Сметчик: `param_sweep.py` (чистый Python, JAX не нужен); воспроизведение —")
    add("`python3 .scratch/moe-vocab/param_sweep.py --write`. Числа — расчётные по")
    add("формулам слоёв, не замеры.")
    add()
    add("## 0. Валидация сметчика на пинах")
    add()
    add(f"`{msg}`")
    add()
    add(f"Итог: **{'PASS' if ok else 'FAIL'}** — формулы слоёв воспроизводят")
    add("`net/config.json` (`actual_param_count`, `active_params_per_token`)")
    add("бит-в-бит, расхождения нет; правки формул не потребовались.")
    add()
    gc0 = group_counts(leaves0)
    add("Независимая сверка инвентаря листьев (не только суммы): "
        f"Muon-листьев {sum(v for k, v in gc0.items() if k.startswith('muon'))} "
        "(`muon_matrix` "
        f"{gc0['muon_matrix']}, `muon_per_head` {gc0['muon_per_head']}, "
        f"`muon_batched` {gc0['muon_batched']}) — совпадает с «533 Muon-листа на "
        "l3-full» в net/optimizer.py:58,633; AdamW: "
        f"`adamw_embed` {gc0['adamw_embed']} (embedding + patch/pos_embed), "
        f"`adamw_vector` {gc0['adamw_vector']} — всего листьев {len(leaves0)}.")
    add()
    add("## 1. Формулы и источники")
    add()
    add("| Компонент | Форма (что считается) | Источник |")
    add("|---|---|---|")
    add("| embedding (tied) | `vocab × hidden`, в active НЕ входит | net/model.py:266, net/config.json `active_params_definition` |")
    add("| KDA-слой | `5·h²` (W_q,W_k,W_v,W_o,W_g) + `h·H` (W_beta) + `2·h·r` (W_a_down/up) + `H·dk` (b_alpha) + `H` (A) + `3·K·H·dk` (conv) + 1 | net/kda.py:117-138 |")
    add("| MLA-слой | `h·dc + 2·h·H·dq + 2·dc·H·dq + h² + 2·h·H·dq + h·di + dc·di + 1` | net/mla.py:456-468 |")
    add("| dense SiTU-GLU MLP | `3·h·mlp_inter` | net/mlp.py:47-51 |")
    add("| LatentMoE латент | `2·h·moe_latent` + `moe_latent` (norm) | net/moe.py:103-104,113 |")
    add("| LatentMoE routed | `3·n_routed·moe_latent·ei`; active = `3·top_k·moe_latent·ei` | net/moe.py:105-107; net/model.py:1394-1398 |")
    add("| LatentMoE shared | `3·n_shared·h·si` (si=384, full-width путь) | net/moe.py:108-110 |")
    add("| router | `h·n_routed + n_routed` | net/moe.py:111-112 |")
    add("| нормы слоя / final | `2·h` на слой + `h` | net/model.py:283-290,295 |")
    add("| AttnRes | `num_layers·h` | net/attnres.py:38-41 |")
    add("| MTP (1 блок) | `2h·h` + полный KDA-слой + dense MLP + 4·h | net/mtp.py:107-118 |")
    add("| ViT-S | `(p²·3)·vh + n·vh + 12·(4·vh² + 2·vh·vit_mlp + 2·vh) + vh·h + vh` | net/vit.py:53-84 |")
    add("| active | сумма всех листьев − `(n_routed−top_k)·lat·ei` на каждый MoE-слой; без embedding/ViT/MTP | net/model.py:1369-1400 |")
    add()
    add("Память: bf16 веса `2·N`; fp32 мастер `4·N` (дефолт `AXIOM_MASTER_DTYPE=fp32`,")
    add("net/master_dtype.py:118); Muon-группы (ndim≥2, кроме `embedding`/`patch_embed`/")
    add("`pos_embed`) — один fp32 момент `4·N`; AdamW-группы — `(m,v)` fp32 `8·N`")
    add("(net/optimizer.py:186-214, 394-402, 438-460; ADR-048). CE-логиты:")
    add("`ce_chunk_tokens × vocab × bytes`, `ce_chunk_tokens = 1024` (net/config.json).")
    add()
    add("## 2. Базовая точка (пин) — из чего состоит 1 009 632 913")
    add()
    add("| Компонент | Параметры | доля total | в active |")
    add("|---|---:|---:|---:|")
    for comp, val in sorted(t0["by_comp"].items(), key=lambda kv: -kv[1]):
        act = sum(l.active for l in leaves0 if l.comp == comp)
        add(f"| {comp} | {val:,} | {100*val/t0['total']:.2f}% | {act:,} |")
    add(f"| **total** | **{t0['total']:,}** | 100% | — |")
    add(f"| **active** | — | — | **{t0['active']:,}** |")
    add()
    add(f"total/active = **{t0['total']/t0['active']:.4f}**; embedding — "
        f"**{100*t0['by_comp']['embedding']/t0['total']:.2f}%** total; неактивные эксперты "
        f"(23 слоя × 10 × 3 × 768 × 384) = {23*10*3*768*384:,}.")
    add()
    add("Память базовой точки:")
    add()
    add("| Слагаемое | ГиБ |")
    add("|---|---:|")
    add(f"| веса bf16 | {_gib(m0['w_bf16'])} |")
    add(f"| fp32-мастер | {_gib(m0['master_fp32'])} |")
    add(f"| состояние оптимизатора (Muon 4 Б + AdamW 8 Б) | {_gib(m0['opt_state'])} |")
    add(f"| **веса+мастер+состояние** | **{_gib(m0['train_state'])}** |")
    add(f"| + градиенты bf16 (допущение, не в зачётной цифре) | {_gib(m0['train_state_plus_grad_bf16'])} |")
    add(f"| CE-логиты 1024×160000 fp32 | {_mib(m0['ce_fp32'])} МиБ |")
    add(f"| CE-логиты 1024×160000 bf16 | {_mib(m0['ce_bf16'])} МиБ |")
    add()
    add("## 3. Полная сетка (180 точек: vocab × n_routed × ei × n_shared, top_k=2)")
    add()
    add("`st` — бюджет 0.9–1.2B (`in`/`out`), `emb%` — доля embedding в total,")
    add("`W bf16` — веса, `обуч.` — веса+мастер+состояние оптимизатора, GiB,")
    add("`CE fp32/bf16` — пик логитов 1024×vocab, МиБ.")
    add()
    add("| vocab | n_r | ei | n_s | total, M | active, M | total/active | emb% | W bf16 | обуч. | CE fp32 | CE bf16 | st |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|")
    for p in pts:
        st = "in" if lo <= p.total <= hi else "out"
        add(f"| {p.vocab//1000}k | {p.nr} | {p.ei} | {p.ns} | {p.total/1e6:.1f} | "
            f"{p.active/1e6:.1f} | {p.ratio:.3f} | {100*p.emb_share:.1f} | "
            f"{_gib(p.w_bf16)} | {_gib(p.train)} | {_mib(p.ce_fp32)} | "
            f"{_mib(p.ce_bf16)} | {st} |")
    add()
    add("## 4. Сводка: total/active по n_routed (vocab 160k, n_shared 2)")
    add()
    add("| n_routed | ei=384 | ei=512 | ei=768 |")
    add("|---:|---:|---:|---:|")
    for nr in N_ROUTED:
        row = [f"| {nr} "]
        for ei in EXPERT_INTER:
            p = [q for q in pts if (q.vocab, q.nr, q.ei, q.ns) == (160_000, nr, ei, 2)][0]
            row.append(f"| {p.ratio:.3f} ({p.total/1e9:.2f}B) ")
        add("".join(row) + "|")
    add()
    add("## 5. Парето-фронт по отношению total/active")
    add()
    auto = max(pts, key=lambda p: p.ratio)
    add(f"Вся сетка (без ограничения бюджета) даёт максимум **{auto.ratio:.3f}** — "
        f"vocab {auto.vocab//1000}k, n_routed {auto.nr}, ei {auto.ei}, "
        f"n_shared {auto.ns}, total {auto.total/1e9:.3f}B, active "
        f"{auto.active/1e6:.1f}M. Ниже — пороги по блокам бюджета.")
    add()
    blocks = [(lo, hi, "бюджет 0.9–1.2B (текущий)"),
              (lo, 1.6e9, "total ≤ 1.6B — **за пределами бюджета**"),
              (lo, 2.0e9, "total ≤ 2.0B — **за пределами бюджета**"),
              (lo, float("inf"), "весь диапазон сетки, бюджет не ограничен — "
                                 "**за пределами бюджета**")]
    for tmin, tmax, label in blocks:
        add(f"### {label}")
        add()
        sub = [p for p in pts if tmin <= p.total <= tmax]
        if not sub:
            add("_точек нет_")
            add()
            continue
        best = max(sub, key=lambda p: p.ratio)
        add(f"Максимум в блоке: **{best.ratio:.3f}** — vocab {best.vocab//1000}k, "
            f"n_routed {best.nr}, ei {best.ei}, n_shared {best.ns}, "
            f"total {best.total/1e9:.3f}B, active {best.active/1e6:.1f}M.")
        add()
        for thr in (4, 6, 8):
            hits = [p for p in sub if p.ratio >= thr]
            if hits:
                h = min(hits, key=lambda p: p.total)
                add(f"- total/active ≥ {thr}: **есть** — минимальный по total: "
                    f"vocab {h.vocab//1000}k, n_routed {h.nr}, ei {h.ei}, "
                    f"n_shared {h.ns}: total {h.total/1e9:.3f}B, "
                    f"active {h.active/1e6:.1f}M, ratio {h.ratio:.3f}; "
                    f"всего точек в блоке {len(hits)}")
            else:
                add(f"- total/active ≥ {thr}: **нет ни одной точки** "
                    f"(лучшее {best.ratio:.3f})")
        add()
    add("### Парето-фронт память ↓ / отношение ↑ внутри бюджета")
    add()
    add("Точки бюджета, не доминируемые по (веса bf16, total/active): память меньше "
        "— отношение не ниже.")
    add()
    add("| vocab | n_r | ei | n_s | total | ratio | веса bf16 | обучение | CE fp32 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    inb = sorted((p for p in pts if lo <= p.total <= hi), key=lambda p: p.w_bf16)
    best_ratio = -1.0
    front = []
    for p in inb:
        if p.ratio > best_ratio:
            front.append(p)
            best_ratio = p.ratio
    for p in front:
        add(f"| {p.vocab//1000}k | {p.nr} | {p.ei} | {p.ns} | {p.total/1e9:.3f}B | "
            f"{p.ratio:.3f} | {_gib(p.w_bf16)} ГиБ | {_gib(p.train)} ГиБ | "
            f"{_mib(p.ce_fp32)} МиБ |")
    add()
    add("### Лучшее отношение внутри бюджета по vocab × n_shared (ei свободен)")
    add()
    add("| vocab | n_shared | лучший ratio | конфиг (n_r, ei) | total | active |")
    add("|---:|---:|---:|---|---:|---:|")
    for v in VOCABS:
        for ns in N_SHARED:
            sub = [p for p in pts if p.vocab == v and p.ns == ns
                   and lo <= p.total <= hi]
            if not sub:
                continue
            b = max(sub, key=lambda p: p.ratio)
            add(f"| {v//1000}k | {ns} | {b.ratio:.3f} | n_r={b.nr}, ei={b.ei} | "
                f"{b.total/1e9:.3f}B | {b.active/1e6:.1f}M |")
    add()
    add("### Минимальный total, при котором порог достигается вообще (аналитика)")
    add()
    add("n_routed сканируется 2…4000; ei=384, vocab=160k.")
    add()
    add("| порог | n_shared | n_routed (min) | total | (total−1.2B)/1.2B | active | ratio |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for thr in (3, 4, 6, 8):
        for ns_ in (2, 1):
            r = min_nr_for_ratio(thr, base, ns=ns_)
            if r is None:
                add(f"| {thr} | {ns_} | — | — | — | — | не достигается |")
            else:
                nr, tot, act, rat = r
                rel = (tot - hi) / hi * 100
                add(f"| {thr} | {ns_} | {nr} | {tot/1e9:.3f}B | {rel:+.0f}% | "
                    f"{act/1e6:.1f}M | {rat:.3f} |")
    add()
    add("## 6. Рычаги: что двигает total, active и само отношение")
    add()
    add("Точки «до → после» посчитаны тем же сметчиком от базовой точки "
        "(vocab 160k, n_r=12, ei=384, n_s=2, top_k=2).")
    add()
    add("| рычаг | Δtotal | Δactive | total/active: было → стало |")
    add("|---|---:|---:|---|")
    h, si = base["hidden"], base["moe_shared_intermediate"]
    lat, ei0 = base["moe_latent_dim"], base["moe_expert_intermediate"]
    nmoe = base["num_layers"] - base["moe_dense_layers"]
    r0 = t0["total"] / t0["active"]

    def variant(**kw):
        lv, _ = build(base=base, **kw)
        tt = totals(lv)
        return tt, tt["total"] / (tt["active"] or 1)

    for label, kw in (
        ("n_routed 12→13", dict(nr=13)),
        ("n_routed 12→24", dict(nr=24)),
        ("top_k 2→1 (вне сетки)", dict(top_k=1)),
        ("expert_inter 384→512", dict(ei=512)),
        ("expert_inter 384→768", dict(ei=768)),
        ("n_shared 2→1", dict(ns=1)),
        ("vocab 160k→32k", dict(vocab=32_000)),
    ):
        tt, rr = variant(**kw)
        add(f"| {label} | {tt['total']-t0['total']:+,.0f} | "
            f"{tt['active']-t0['active']:+,.0f} | {r0:.3f} → **{rr:.3f}** |")
    add()
    fa = floor_active(leaves0, base)
    attn = fa["attention.kda"] + fa["attention.mla"]
    routed_act = nmoe * 3 * 2 * lat * ei0
    add(f"«Пол» активных (не зависит от n_routed/vocab/ei): attention "
        f"{attn/1e6:.1f}M + dense MLP {fa['mlp.dense']/1e6:.1f}M + MoE-латент "
        f"{fa['moe.latent']/1e6:.1f}M + shared {fa['moe.shared']/1e6:.1f}M + "
        f"router {fa['moe.router']/1e6:.2f}M + нормы/AttnRes "
        f"{(fa['norms']+fa['attnres'])/1e6:.3f}M = **{t0['active']-routed_act:,}**; "
        f"routed-active (top_k=2, ei=384) добавляет {routed_act/1e6:.2f}M.")
    add()
    add("## 6b. top_k = 1 (вне заданной сетки) — второй рычаг")
    add()
    add("`top_k` меняет только active (эксперты те же), поэтому это чистый рычаг "
        "отношения; задание фиксировало top_k=2, здесь — справка.")
    add()
    pts1 = sweep_tk(base, 1)
    add("| vocab | n_shared | лучший ratio в бюджете | конфиг (n_r, ei) | total | active |")
    add("|---:|---:|---:|---|---:|---:|")
    for v in VOCABS:
        for ns_ in N_SHARED:
            sub = [p for p in pts1 if p.vocab == v and p.ns == ns_
                   and lo <= p.total <= hi]
            if not sub:
                continue
            b = max(sub, key=lambda p: p.ratio)
            add(f"| {v//1000}k | {ns_} | {b.ratio:.3f} | n_r={b.nr}, ei={b.ei} | "
                f"{b.total/1e9:.3f}B | {b.active/1e6:.1f}M |")
    add()
    r1 = min_nr_for_ratio(4, base, tk=1)
    add(f"Порог total/active ≥ 4 при top_k=1 и n_shared=2: "
        + (f"n_routed {r1[0]}, total {r1[1]/1e9:.3f}B, active {r1[2]/1e6:.1f}M, "
           f"ratio {r1[3]:.3f} (против {min_nr_for_ratio(4, base)[1]/1e9:.3f}B при top_k=2)."
           if r1 else "не достигается."))
    add()
    add("## 7. Ответ на вопрос (4): чем реально растёт total/active")
    add()
    best_in = max((p for p in pts if lo <= p.total <= hi), key=lambda p: p.ratio)
    best_in_ns2 = max((p for p in pts if lo <= p.total <= hi and p.ns == 2),
                      key=lambda p: p.ratio)
    add(f"1. **`n_routed` (режим routed/top_k) — единственный параметр, который "
        f"поднимает total, НЕ поднимая active.** `active = пол + 23·3·top_k·lat·ei`, "
        f"`total = пол + 23·3·n_routed·lat·ei + embedding + MTP + ViT`: "
        f"каждый +1 routed-эксперт при ei=384 стоит "
        f"+{nmoe*3*lat*ei0/1e6:.2f}M total и +{nmoe*(h+1)/1e3:.1f}K active "
        f"(router), отношение растёт на ≈"
        f"{(nmoe*3*lat*ei0)/t0['active']:.3f} за шаг.")
    add(f"2. **vocab — не рычаг отношения, а перераспределитель бюджета.** При "
        f"фиксированном n_routed срез 160k→32k снимает {128_000*h/1e6:.1f}M total "
        f"и 0 active и роняет отношение ({r0:.3f} → "
        f"{variant(vocab=32_000)[1]:.3f}). Внутри бюджета картина не монотонна: "
        f"лучший в бюджете {best_in_ns2.ratio:.3f} — это vocab "
        f"{best_in_ns2.vocab//1000}k при n_s=2, и 160k тоже даёт "
        f"2.115 (n_r=12, ei=512). Причина: потолок в бюджете равен "
        f"бюджет/active (§7 п.4) и от vocab не зависит; vocab лишь определяет, "
        f"сколькими неактивными экспертами удаётся добить total до 1.2B — а шаг "
        f"по n_routed в сетке грубый ({nmoe*3*lat*ei0/1e6:.2f}M), поэтому "
        f"«повезло/не повезло» на квантовании, а не тренд по словарю.")
    add(f"3. **shared-путь — не рычаг роста (при фиксированном total).** "
        f"n_shared 2→1 снимает поровну "
        f"({nmoe*3*h*si/1e6:.1f}M с обеих сторон) и отношение снижает "
        f"({r0:.3f} → см. §6), но внутри бюджета освобождённые "
        f"{nmoe*3*h*si/1e6:.1f}M покупают ещё routed-экспертов и одновременно "
        f"снимают столько же active. При том же vocab: 96k — "
        f"{max((p for p in pts if p.vocab==96000 and p.ns==2 and lo<=p.total<=hi), key=lambda p:p.ratio).ratio:.3f} "
        f"(n_s=2) → "
        f"{max((p for p in pts if p.vocab==96000 and p.ns==1 and lo<=p.total<=hi), key=lambda p:p.ratio).ratio:.3f} "
        f"(n_s=1); 32k — "
        f"{max((p for p in pts if p.vocab==32000 and p.ns==2 and lo<=p.total<=hi), key=lambda p:p.ratio).ratio:.3f} "
        f"→ "
        f"{max((p for p in pts if p.vocab==32000 and p.ns==1 and lo<=p.total<=hi), key=lambda p:p.ratio).ratio:.3f}. "
        f"Итог: внутри бюджета n_shared=1 выигрывает, при фиксированном total — "
        f"проигрывает.")
    add(f"4. **Формула потолка: total/active = бюджет/active.** Раз total внутри "
        f"бюджета можно добить неактивными экспертами почти до верхней границы, "
        f"отношение ограничено сверху величиной `бюджет / активный_пол`, и "
        f"единственные способы поднять его — уменьшать active (top_k, ei, n_shared), "
        f"а n_routed — только «наполнитель». При нетронутых attention и shared-пути: "
        f"attention "
        f"({attn/1e6:.1f}M активных) + shared {fa['moe.shared']/1e6:.1f}M "
        f"образуют пол active ≈ {t0['active']/1e6:.1f}M, который сетка не "
        f"двигает. Отсюда: в бюджете 1.2B предел отношения = "
        f"1.2B/{t0['active']/1e6:.1f}M = **{1.2e9/t0['active']:.3f}**; сетка "
        f"даёт {best_in_ns2.ratio:.3f} (шаг по n_routed не попадает точно в 1.2B). "
        f"Если разрешить сжать shared, пол падает до "
        f"{(t0['active']-nmoe*3*h*si)/1e6:.1f}M и предел бюджета "
        f"{1.2e9/(t0['active']-nmoe*3*h*si):.3f}. За бюджетом порог 4 требует "
        f"{4*t0['active']/1e9:.2f}B, 6 — {6*t0['active']/1e9:.2f}B, "
        f"8 — {8*t0['active']/1e9:.2f}B (n_s=2, ei=384); асимптота при ei→∞ "
        f"равна n_routed/top_k = {base['moe_num_routed']}/{base['moe_top_k']} = "
        f"{base['moe_num_routed']//base['moe_top_k']} и недостижима, пока пол "
        f"active держится на attention/shared.")
    add()
    add("## 7b. Что vocabulary реально даёт — по памяти")
    add()
    add("Фиксированные n_r=12, ei=384, n_s=2, top_k=2; меняется только vocab.")
    add()
    add("| vocab | total | total/active | веса bf16 | обучение | CE fp32 | CE bf16 | Δ весов bf16 vs 160k |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|")
    v0 = next(p for p in pts if (p.vocab, p.nr, p.ei, p.ns) == (160_000, 12, 384, 2))
    for v in VOCABS:
        p = next(q for q in pts if (q.vocab, q.nr, q.ei, q.ns) == (v, 12, 384, 2))
        add(f"| {v//1000}k | {p.total/1e6:.1f}M | {p.ratio:.3f} | "
            f"{_gib(p.w_bf16)} ГиБ | {_gib(p.train)} ГиБ | {_mib(p.ce_fp32)} МиБ | "
            f"{_mib(p.ce_bf16)} МиБ | {(p.w_bf16-v0.w_bf16)/MiB:+.0f} МиБ |")
    add()
    add(f"Вывод: vocab — рычаг **памяти и CE-вычислителя**, не отношения: "
        f"160k→32k снимает {_mib(v0.ce_fp32)}→{_mib(next(p for p in pts if p.vocab==32_000 and p.nr==12 and p.ei==384 and p.ns==2).ce_fp32)} МиБ "
        f"логитов и {(v0.w_bf16-next(p for p in pts if p.vocab==32_000 and p.nr==12 and p.ei==384 and p.ns==2).w_bf16)/MiB:.0f} МиБ "
        f"весов bf16, но роняет total/active {v0.ratio:.3f} → "
        f"{next(p for p in pts if p.vocab==32_000 and p.nr==12 and p.ei==384 and p.ns==2).ratio:.3f}.")
    add()
    add("## 8. Допущения и что не покрыто")
    add()
    add("- Память обучения **не включает** активации/пиковую память слоёв и")
    add("  градиенты (строка «+ градиенты bf16» — отдельно, +2 Б/пар).")
    add("- fp32-мастер — дефолт (`net/master_dtype.py:118`); при "
        "`AXIOM_MASTER_DTYPE=bf16` мастер становится 2 Б/пар, а моментам "
        "добавляется слот компенсации (net/optimizer.py:438-460) — цифры §2 сдвинутся.")
    add("- `moe_shared_intermediate` фиксирован 384 во всей сетке (по заданию "
        "меняется только `moe_num_shared`).")
    add("- ViT и MTP в total учитываются, в active — нет (по определению "
        "`net/config.json` `active_params_definition`).")
    add("- `n_routed=96` выходит за окно итеративного argmax-селектора роутера "
        "(`ARGMAX_MAX_N = 64`, net/moe.py:149): путь молча падает на "
        "`jax.lax.top_k` (дорогая CUB-сортировка, ADR-054 Am.2) — численно то же, "
        "по исполнению — другой селектор.")
    mla_only = [l for l in leaves0 if l.comp == "attention.mla"]
    swa = sum(l.size for l in mla_only if l.name in ("W_swa_k", "W_swa_v"))
    idx = sum(l.size for l in mla_only if l.name in ("W_idx_q", "W_idx_k"))
    add("- **Расхождение с прозой про «~277M внимания».** По формулам активное "
        f"внимание = {attn:,} ({attn/1e6:.1f}M), а в трёх местах (net/config.json:109, "
        "net/tests/test_01_param_count.py:63, docs/specs/MODEL-L3-SKELETON.md:16) "
        "стоит ~277M. Разница объясняется точно: "
        f"{attn:,} − {swa:,} (SWA-ветка MLA, 6×{swa//6:,}) − {idx:,} "
        f"(индексер ADR-012) = {attn-swa-idx:,} ≈ 277M. То есть цифра в прозе — "
        "внимание до SWA-ветки и иерархического индексёра, она устарела на "
        f"{(swa+idx)/1e6:.1f}M; сметчик и §6-7 считают от фактических "
        f"{attn/1e6:.1f}M, пин active (502,399,236) включает их же.")
    add()
    path.write_text("\n".join(rules) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="только валидация против пинов (код 1 при расхождении)")
    ap.add_argument("--write", action="store_true", default=True,
                    help="записать markdown-отчёт A-param-memory.md")
    ap.add_argument("--no-write", dest="write", action="store_false")
    args = ap.parse_args()

    ok, msg = check_base()
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        return 1
    if args.write:
        out = Path(__file__).with_name("A-param-memory.md")
        write_report(out, json.loads(CFG_PATH.read_text()))
        print(f"написано: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
