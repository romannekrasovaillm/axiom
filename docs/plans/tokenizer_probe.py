"""Замер токенизатора семейства (CMP-002): код 8 языков, YAML/ADR, id АрхСпайна.

Только чтение. Считает:
  * токенов на символ и на строку по каждому образцу;
  * «дробление идентификаторов»: сколько токенов уходит на один идентификатор кода;
  * сколько токенов занимают id вида RISK-004 / CMP-002 / AD-9 / C-9;
  * эффективность на YAML/ADR/JSON против русской и английской прозы (базовая линия).
"""
import json, os, re, sys, glob, collections
from tokenizers import Tokenizer

TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
SAMPLES = "/tmp/tok8"
ART = "/tmp/tok-art"


def stats(text):
    toks = TOK.encode(text).ids
    lines = max(text.count("\n"), 1)
    return {"chars": len(text), "tokens": len(toks),
            "tok_per_char": round(len(toks) / max(len(text), 1), 4),
            "tok_per_line": round(len(toks) / lines, 1)}


def ident_stats(text):
    ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text)
    if not ids:
        return None
    step = max(1, len(ids) // 2000)
    ids = ids[::step][:2000]
    ntok = [len(TOK.encode(i).ids) for i in ids]
    return {"n": len(ids), "mean_tokens_per_identifier": round(sum(ntok) / len(ntok), 2),
            "share_split_identifiers": round(sum(1 for n in ntok if n > 1) / len(ntok), 3)}


LANG = {"python": "py", "rust": "rs", "go": "go", "java": "java", "typescript": "ts",
        "sql": "sql", "c": "c", "shell": "sh"}

out = {"code": {}, "artifacts": {}, "ids": {}, "baseline": {}}
for lang, ext in LANG.items():
    files = sorted(glob.glob(os.path.join(SAMPLES, "*." + ext)))
    files = [f for f in files if os.path.getsize(f) > 3000]
    if not files:
        out["code"][lang] = {"status": "нет образцов"}
        continue
    agg = collections.Counter()
    for f in files:
        t = open(f, encoding="utf-8", errors="replace").read()
        s = stats(t)
        agg["chars"] += s["chars"]; agg["tokens"] += s["tokens"]
        ist = ident_stats(t)
        if ist:
            agg["id_n"] += ist["n"]
            agg["id_tok"] += ist["mean_tokens_per_identifier"] * ist["n"]
            agg["id_split"] += ist["share_split_identifiers"] * ist["n"]
    out["code"][lang] = {"files": len(files),
                         "tok_per_char": round(agg["tokens"] / max(agg["chars"], 1), 4),
                         "mean_tokens_per_identifier": round(agg["id_tok"] / max(agg["id_n"], 1), 2),
                         "share_split_identifiers": round(agg["id_split"] / max(agg["id_n"], 1), 3)}

for name, path in [("CONSTRAINTS.yaml", "CONSTRAINTS.yaml"), ("ADR.md", "docs/adr/ADR-011-monorepozitoriy-jev-slm-dva-build-root-pakety-po.md"),
                   ("MANIFEST.json", ".arch-handoff/MANIFEST.json"), ("model-entity.md", "model/CMP-002-tokenizer.md")]:
    p = os.path.join(ART, path)
    if os.path.exists(p):
        out["artifacts"][name] = stats(open(p, encoding="utf-8", errors="replace").read())

for s in ["RISK-004", "CMP-002", "ADR-012", "AD-9", "C-9", "MCP-002", "2026-12-13", "<path>", "<email>", "MODEL_EVAL_RESULT"]:
    pieces = TOK.encode(s).tokens
    out["ids"][s] = {"tokens": len(pieces), "pieces": pieces}

for name, f in [("ru-prose", "/home/roman/gb10-shared/val-batches/tok-samples/ru.json"),
                ("en-prose", "/home/roman/gb10-shared/val-batches/tok-samples/en.json")]:
    if os.path.exists(f):
        try:
            data = json.load(open(f))
            txt = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        except Exception:
            txt = open(f, encoding="utf-8", errors="replace").read()
        out["baseline"][name] = stats(txt)

json.dump(out, open("/tmp/tokenizer-report.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
