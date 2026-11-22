"""ЛИНЗА B, часть 2: сравнение канонов v1/v2/v3 и хвост распределения id."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

import importlib.util

spec = importlib.util.spec_from_file_location("mv", Path(__file__).with_name("measure_vocab.py"))
mv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv)

L3 = Path("/home/roman/gb10-shared/datasets/axiom-pretrain-l3")
out = {"tokenizers": {}, "hist": {}}

# --- 1. v1 / v2 / v3 на одних и тех же срезах -------------------------------
slices = {
    "W_web_en": mv.read_jsonl_zst(L3 / "W" / "W-00000.jsonl.zst", 6 << 20),
    "C_code": mv.read_jsonl_zst(L3 / "C" / "C-00000.jsonl.zst", 4 << 20),
}
ru = Path("/home/roman/corpus-v13/cpt_corpus_v13.txt").read_text(encoding="utf-8", errors="replace")[:8 << 20]
slices["R_domain_ru"] = [p for p in ru.split("\n\n") if p.strip()][:3000]

for tag in ("tokenizer", "tokenizer-v2", "tokenizer-v3"):
    d = json.loads((L3 / tag / "tokenizer.model").read_text())
    m = d["model"]
    m["merges"] = [" ".join(x) if isinstance(x, list) else x for x in m["merges"]]
    d["model"] = m
    tok = Tokenizer.from_str(json.dumps(d))
    row = {name: {k: v for k, v in mv.measure(tok, texts).items()} for name, texts in slices.items()}
    out["tokenizers"][tag] = row
    print(tag, {n: (r["tokens"], r["chars_per_token"]) for n, r in row.items()}, flush=True)

# --- 2. хвост распределения id на большем срезе -----------------------------
big = {
    "W_web_en": mv.read_jsonl_zst(L3 / "W" / "W-00000.jsonl.zst", 24 << 20),
    "C_code": mv.read_jsonl_zst(L3 / "C" / "C-00000.jsonl.zst", 10 << 20),
}
ru2 = Path("/home/roman/corpus-v13/cpt_corpus_v13.txt").read_text(encoding="utf-8", errors="replace")[:24 << 20]
big["R_domain_ru"] = [p for p in ru2.split("\n\n") if p.strip()][:8000]

tok2 = Tokenizer.from_file(str(L3 / "tokenizer-v2" / "tokenizer.model")) if False else None
d = json.loads((L3 / "tokenizer-v2" / "tokenizer.model").read_text())
m = d["model"]
m["merges"] = [" ".join(x) if isinstance(x, list) else x for x in m["merges"]]
d["model"] = m
tok2 = Tokenizer.from_str(json.dumps(d))
hist = Counter()
for texts in big.values():
    hist.update(mv.measure(tok2, texts, keep_hist=True)["hist"])
total = sum(hist.values())
cum, marks = 0, {}
for rank, (_t, c) in enumerate(hist.most_common(), 1):
    cum += c
    for f in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999):
        if f not in marks and cum / total >= f:
            marks[f] = rank
out["hist"] = {
    "tokens_measured": total,
    "distinct_ids_used": len(hist),
    "never_used": 160000 - len(hist),
    "never_used_share": round((160000 - len(hist)) / 160000, 4),
    "coverage_rank": {str(k): v for k, v in marks.items()},
    "ids_lt_2_occ": sum(1 for c in hist.values() if c < 2),
    "ids_lt_10_occ": sum(1 for c in hist.values() if c < 10),
    "ids_lt_100_occ": sum(1 for c in hist.values() if c < 100),
    "share_tokens_beyond_rank_16384": round(1 - sum(c for _t, c in hist.most_common(16384)) / total, 4),
    "share_tokens_beyond_rank_65536": round(1 - sum(c for _t, c in hist.most_common(65536)) / total, 4),
}
Path(__file__).with_name("B-measure2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out["hist"], ensure_ascii=False, indent=1))
