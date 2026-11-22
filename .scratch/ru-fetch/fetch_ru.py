#!/usr/bin/env python3
"""Загрузка внешнего русского корпуса (ADR-068): fineweb-2 rus_Cyrl, odc-by.

Фильтры: language_score >= 0.85; длина 500..200_000 симв; дедуп по sha1(первые 300 симв);
нормализация пробелов. Цель — 0.75 ГБ текста (~120M токенов при 6.2 Б/ток).
Выход: jsonl.zst шарды по ~150 МБ текста + manifest.json (sha256, лицензия, счётчики).
"""
import hashlib, json, os, sys, time
import zstandard as zstd

OUT = "/home/roman/gb10-shared/datasets/ru-external-v1"
TARGET_BYTES = 750_000_000
SHARD_BYTES = 150_000_000
MIN_CHARS, MAX_CHARS, MIN_LANG = 500, 200_000, 0.85

def sha(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()

def main() -> int:
    from datasets import load_dataset
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset("HuggingFaceFW/fineweb-2", "rus_Cyrl", split="train", streaming=True)
    seen, docs, total, shard_bytes, shard_no = set(), 0, 0, 0, 0
    zf = None; fh = None; shards = []
    def open_shard():
        nonlocal fh, zf, shard_bytes, shard_no
        path = os.path.join(OUT, f"ru-ext-{shard_no:04d}.jsonl.zst")
        fh = open(path, "wb"); zf = zstd.ZstdCompressor(level=10).stream_writer(fh)
        shard_bytes = 0; shards.append(path)
        return path
    open_shard()
    t0 = time.time()
    for row in ds:
        txt = (row.get("text") or "").strip()
        if not txt: continue
        if row.get("language_score", 1.0) < MIN_LANG: continue
        n = len(txt)
        if n < MIN_CHARS or n > MAX_CHARS: continue
        if "\ufffd" in txt[:2000]: continue
        h = sha(txt[:300])
        if h in seen: continue
        seen.add(h)
        rec = {"text": txt, "id": row.get("id", ""), "url": row.get("url", ""),
               "lang_score": row.get("language_score"), "dump": row.get("dump", "")}
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        zf.write(line)
        docs += 1; total += n; shard_bytes += len(line)
        if shard_bytes >= SHARD_BYTES:
            zf.close(); fh.close(); shard_no += 1
            if total >= TARGET_BYTES: break
            open_shard()
        if docs % 20000 == 0:
            print(f"docs={docs} text_GB={total/1e9:.3f} seen={len(seen)} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
        if total >= TARGET_BYTES: break
    try: zf.close(); fh.close()
    except Exception: pass
    # sha256 по шардам
    sha_list = []
    for p in shards:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
        sha_list.append({"path": os.path.basename(p), "sha256": h.hexdigest(),
                         "bytes": os.path.getsize(p)})
    man = {"schema": "axiom-ru-external/1", "source": "HuggingFaceFW/fineweb-2",
           "config": "rus_Cyrl", "license": "odc-by", "filters": {"min_chars": MIN_CHARS,
           "max_chars": MAX_CHARS, "min_language_score": MIN_LANG, "dedup": "sha1(first300)",
           "replacement_char_check": True},
           "docs": docs, "text_bytes": total, "est_tokens_at_6.2": round(total / 6.2),
           "shards": sha_list, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print("ГОТОВО", json.dumps({k: man[k] for k in ("docs", "text_bytes", "est_tokens_at_6.2")}), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
