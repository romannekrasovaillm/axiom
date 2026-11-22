"""Линза F: сборка итоговых чисел из замеров (без ручной арифметики в отчёте).

Вход: tok-metrics.json (обученные 32k..160k + каноны), tok-code-metrics.json,
tok-canon-prune.json.  Выход: tok-analysis.json + печать таблиц.
"""
from __future__ import annotations

import json
from pathlib import Path

ART = Path("/home/roman/axiom/.scratch/moe-vocab/tok")
HIDDEN = 1536          # net/config.json:3
TIE = True             # net/config.json:4
PRETRAIN_TOKENS = 20e9  # ADR-021 / ADR-001
MIX = {"en": 0.85, "code": 0.15}  # ADR-021:30,34 (~17B W + ~3B C)
CTX = 8192             # упаковка претрейна (ADR-021:35)


def main() -> int:
    main_m = json.loads((ART / "tok-metrics.json").read_text())
    code = json.loads((ART / "tok-code-metrics.json").read_text())["results"]
    prune = json.loads((ART / "tok-canon-prune.json").read_text())

    trained = {r["label"]: r for r in main_m["results"] if r["label"].startswith("trained-")}
    canon = {r["label"]: r for r in main_m["results"] if r["label"].startswith("canon-")}

    def bpt(row: dict, domain: str) -> float:
        return row[domain]["bytes_per_token"]

    rows = {}
    for label, row in trained.items():
        vocab = row["vocab"]
        rows[label] = {
            "vocab": vocab,
            "bpt_en": bpt(row, "en"), "bpt_ru": bpt(row, "ru"),
            "bpt_code": code[label]["bytes_per_token"],
        }
    rows["canon-v2-160k"] = {"vocab": 160000, "bpt_en": bpt(canon["canon-v2-160k"], "en"),
                            "bpt_ru": bpt(canon["canon-v2-160k"], "ru"),
                            "bpt_code": code["canon-v2-160k"]["bytes_per_token"]}
    rows["canon-v1-160k"] = {"vocab": 160000, "bpt_en": bpt(canon["canon-v1-160k"], "en"),
                            "bpt_ru": bpt(canon["canon-v1-160k"], "ru")}

    # смешанный микс претрейна: 1/Б_ток = сумма долей / Б_ток по домену
    for label, row in rows.items():
        if "bpt_code" in row:
            row["bpt_mix"] = 1.0 / (MIX["en"] / row["bpt_en"] + MIX["code"] / row["bpt_code"])
            row["tokens_per_kb_mix"] = 1024.0 / row["bpt_mix"]

    anchor = rows["canon-v2-160k"]["bpt_mix"]
    for label, row in rows.items():
        if "bpt_mix" not in row:
            continue
        row["len_x_vs_canon160k"] = anchor / row["bpt_mix"]
        row["bytes_covered_by_20B_GB"] = PRETRAIN_TOKENS * row["bpt_mix"] / 1e9
        row["tokens_to_cover_canon_text_B"] = (PRETRAIN_TOKENS * anchor / row["bpt_mix"]) / 1e9
        row["emb_params_M"] = row["vocab"] * HIDDEN / 1e6
        row["logits_buffer_GB_bf16_at_ctx"] = CTX * row["vocab"] * 2 / 1e9
        row["ctx_bytes_at_8k"] = CTX * row["bpt_mix"]

    prune_rows = {}
    for vocab, res in prune["truncated_canon_v2"].items():
        prune_rows[vocab] = {"bpt_en": res["en"]["bytes_per_token"],
                             "bpt_ru": res["ru"]["bytes_per_token"],
                             "tokens_per_kb_en": res["en"]["tokens_per_kb"]}

    prune_rows["160000"] = {"bpt_en": bpt(canon["canon-v2-160k"], "en"),
                           "bpt_ru": bpt(canon["canon-v2-160k"], "ru"),
                           "tokens_per_kb_en": canon["canon-v2-160k"]["en"]["tokens_per_kb"]}
    bands = {}
    ordered = sorted(((int(v), r["bpt_en"]) for v, r in prune_rows.items()), reverse=True)
    for (hi, bpt_hi), (lo, bpt_lo) in zip(ordered, ordered[1:]):
        bands[f"{hi}->{lo}"] = {"merges_removed": hi - lo, "en_len_loss_pct": (bpt_hi / bpt_lo - 1) * 100}

    out = {"trained_and_canon": rows, "pruned_canon_v2": prune_rows,
           "canon_v2_vocab_facts": prune["canon_v2"],
           "band_losses_en": bands,
           "assumptions": {"hidden": HIDDEN, "tie_embeddings": TIE,
                           "pretrain_tokens": PRETRAIN_TOKENS, "mix": MIX,
                           "pack_ctx": CTX,
                           "mix_source": "ADR-021:30,34 (W ~17B en + C ~3B code); RU в претрейне нет"}}
    (ART / "tok-analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")

    hdr = f"{'label':16} {'vocab':>7} {'EN Б/т':>7} {'EN т/КБ':>8} {'code Б/т':>9} {'mix Б/т':>8} {'x vs 160k':>10} {'20B→ГБ':>8} {'emb M':>7}"
    print(hdr)
    for label, row in rows.items():
        if "bpt_mix" not in row:
            continue
        print(f"{label:16} {row['vocab']:>7} {row['bpt_en']:>7.3f} {1024/row['bpt_en']:>8.0f} "
              f"{row['bpt_code']:>9.3f} {row['bpt_mix']:>8.3f} {row['len_x_vs_canon160k']:>10.4f} "
              f"{row['bytes_covered_by_20B_GB']:>8.1f} {row['emb_params_M']:>7.1f}")
    print("\nRU Б/ток:", {k: round(v["bpt_ru"], 3) for k, v in rows.items()})
    print("\nусечение канона v2 (без переобучения):")
    for vocab, row in prune_rows.items():
        print(f"  {vocab}: EN {row['bpt_en']:.3f} Б/т ({row['tokens_per_kb_en']:.0f} т/КБ), "
              f"RU {row['bpt_ru']:.3f} Б/т")
    print("\nцена полос мерджей (EN):")
    for band, row in bands.items():
        print(f"  {band}: -{row['merges_removed']} мерджей → EN длина +{row['en_len_loss_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
