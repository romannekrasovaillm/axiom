#!/usr/bin/env python3
"""S0b — пурж загрязнённых источников по слагам и 12-граммам (ADR-069 п.1).

Вход:  eval-наборы для сверки (eval_holdout.jsonl — messages, domain_eval_v3.txt — блоки),
       пулы ~/library/concepts (504 543 md) и ~/library/cpt_corpus/mix/cpt_train_v1.jsonl.
Правило: документ исключается, если (а) bucket = sha256(slug) % 100 ∈ {0,1} (reason=slug),
       либо (б) ≥1 совпадение 12-граммы слов с eval (reason=ngram).
Выход: contamination-ledger.jsonl (doc_id, source, path, reason, matched_eval_id),
       survivors.jsonl (индекс выживших), шарды domain-purged-v1/*.jsonl.zst (≤ cap текста).
Нормализация и окна — те же, что в tools/check_eval_leak.py (гарантия совместимости проверки).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

NGRAM = 12
EVAL_BUCKETS = {0, 1}
FM_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_FM_LINE = re.compile(r"^([A-Za-z_]+):\s*(.*)$")

_G2ID: dict[tuple[str, ...], str] = {}
_PREF: set[tuple[str, str]] = set()


def normalize(text: str) -> str:
    return " ".join(str(text).lower().split())


def slug_bucket(slug: str) -> int:
    return int(hashlib.sha256(slug.encode("utf-8")).hexdigest(), 16) % 100


# --- очистка eval-текста от шаблона карточки (ADR-069 AS-4: шаблонное окно ≠ утечка) ---
NOISE = re.compile(r"^(не указано|not_applicable|not applicable|- |\* |\d+\.\s*$)", re.I)
CONTENT_SECTIONS = ("определение", "основная идея", "мотивация", "отличие от альтернативы")
META_LINE = re.compile(r"^[a-z_]{2,22}\s*:\s*\S", re.I)


def content_sections(body: str) -> str:
    """Только содержательные разделы карточки концепта (без шаблонных)."""
    parts = re.split(r"(?m)^##\s+(.+)$", body)
    out, seen = [], set()
    for i in range(1, len(parts) - 1, 2):
        if not any(sec in parts[i].strip().lower() for sec in CONTENT_SECTIONS):
            continue
        for para in re.split(r"\n{2,}", parts[i + 1]):
            para = " ".join(para.split())
            if len(para.split()) < 12 or NOISE.match(para) or para in seen:
                continue
            seen.add(para)
            out.append(para)
    return "\n".join(out)


def strip_meta_lines(text: str) -> str:
    """Убрать frontmatter-подобные строки и HTML-комментарии."""
    out = []
    for line in text.splitlines():
        st = line.strip()
        if st.startswith("<!--") and st.endswith("-->"):
            continue
        if META_LINE.match(st) and len(st) < 160:
            continue
        out.append(line)
    return "\n".join(out)


def clean_eval_text(text: str) -> str:
    """Reference для пуржа: содержательная часть без шаблонных разделов карточки."""
    if "## " in text:
        sec = content_sections(text)
        if len(sec.split()) >= 40:
            return sec
    return strip_meta_lines(text)



def cyr_share(text: str) -> float:
    cyr = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    letters = sum(1 for ch in text if ch.isalpha())
    return round(cyr / letters, 4) if letters else 0.0


def parse_front(text: str) -> tuple[dict[str, str], str]:
    m = FM_RE.match(text)
    if not m:
        return {}, text
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        mm = _FM_LINE.match(line.strip())
        if mm:
            fm[mm.group(1)] = mm.group(2).strip()
    return fm, text[m.end():]


def split_blocks(txt: str) -> list[str]:
    return [b.strip() for b in re.split(r"(?m)^---\s*$", txt) if b.strip()]


def load_extra_eval(path: str | None) -> list[tuple[str, str]]:
    """Дополнительный источник eval-текста: jsonl с полями id/text (кандидаты eval-v4)."""
    if not path:
        return []
    out: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec.get("text"), str) and rec["text"].strip():
                out.append((str(rec.get("id", "extra")), clean_eval_text(rec["text"])))
    return out


def load_eval(holdout: Path, domain: Path, extra: str | None = None) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    with holdout.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            txt = "\n".join(
                str(m.get("content") or "") for m in rec.get("messages", []) if isinstance(m, dict)
            )
            docs.append((f"holdout#{i}:{rec.get('meta', {}).get('slug', '')}", clean_eval_text(txt)))
    for i, block in enumerate(split_blocks(domain.read_text(encoding="utf-8"))):
        docs.append((f"domain_eval_v3#{i}", clean_eval_text(block)))
    docs.extend(load_extra_eval(extra))
    return docs


def build_grams(docs: list[tuple[str, str]]) -> tuple[dict[tuple[str, ...], str], set[tuple[str, str]]]:
    g2id: dict[tuple[str, ...], str] = {}
    pref: set[tuple[str, str]] = set()
    for did, txt in docs:
        words = normalize(txt).split()
        for k in range(len(words) - NGRAM + 1):
            g = tuple(words[k : k + NGRAM])
            g2id.setdefault(g, did)
            pref.add((g[0], g[1]))
    return g2id, pref


def first_ngram_match(words: list[str]) -> str | None:
    n = NGRAM
    if len(words) < n:
        return None
    for k in range(len(words) - n + 1):
        if (words[k], words[k + 1]) in _PREF:
            g = tuple(words[k : k + n])
            mid = _G2ID.get(g)
            if mid:
                return mid
    return None


def scan_concept(path: str) -> dict:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        st = os.stat(path)
    except OSError as exc:
        return {"path": path, "error": f"{type(exc).__name__}: {exc}"}
    fm, body = parse_front(text)
    slug = (fm.get("slug") or Path(path).stem).strip()
    bucket = slug_bucket(slug)
    if bucket in EVAL_BUCKETS:
        return {
            "path": path, "slug": slug, "bucket": bucket, "type": fm.get("type", ""),
            "title": (fm.get("title") or "").strip(), "reason": "slug", "matched": "",
            "text_bytes": len(body.encode("utf-8")), "mtime": int(st.st_mtime),
        }
    words = normalize(body).split()
    matched = first_ngram_match(words)
    return {
        "path": path, "slug": slug, "bucket": bucket, "type": fm.get("type", ""),
        "title": (fm.get("title") or "").strip(), "reason": "ngram" if matched else "",
        "matched": matched or "", "text_bytes": len(body.encode("utf-8")),
        "mtime": int(st.st_mtime),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", default=os.path.expanduser("~/library/concepts"))
    ap.add_argument("--cpt", default=os.path.expanduser("~/library/cpt_corpus/mix/cpt_train_v1.jsonl"))
    ap.add_argument("--holdout", default=os.path.expanduser("~/gb10-shared/datasets/eval_holdout.jsonl"))
    ap.add_argument("--domain-eval", default=os.path.expanduser("~/gb10-shared/datasets/domain_eval_v3.txt"))
    ap.add_argument("--out", default=os.path.expanduser("~/gb10-shared/datasets/domain-purged-v1"))
    ap.add_argument("--workdir", default="/home/roman/axiom/.scratch/pipeline-v6")
    ap.add_argument("--cap-bytes", type=int, default=500 * 1024 * 1024)
    ap.add_argument("--shard-bytes", type=int, default=100 * 1024 * 1024)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--extra-eval", default=None,
                    help="jsonl id/text: дополнительный eval-текст для сверки (кандидаты eval-v4)")
    ap.add_argument("--df-json", default=None,
                    help="gram-df.json: пурж только по содержательным окнам (DF <= thresh)")
    ap.add_argument("--exclude-file", default=None, help="пути, зарезервированные под eval")
    ap.add_argument("--skip-cpt", action="store_true")
    ap.add_argument("--no-shards", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    eval_docs = load_eval(Path(args.holdout), Path(args.domain_eval), args.extra_eval)
    g2id, pref = build_grams(eval_docs)
    df_map: dict[tuple[str, ...], int] = {}
    if args.df_json:
        raw = json.loads(Path(args.df_json).read_text(encoding="utf-8"))
        df_map = {tuple(g.split()): d for g, d in raw["specific"].items()}
        g2id = {g: v for g, v in g2id.items() if g in df_map}
        pref = {(g[0], g[1]) for g in g2id}
    _G2ID.update(g2id)
    _PREF.update(pref)
    print(f"[purge] eval docs={len(eval_docs)} grams={len(g2id)} prefixes={len(pref)}", flush=True)

    excluded: set[str] = set()
    if args.exclude_file:
        excluded = {l.strip() for l in Path(args.exclude_file).open(encoding="utf-8") if l.strip()}
    files = sorted(str(p) for p in Path(args.concepts).rglob("*.md") if str(p) not in excluded)
    print(f"[purge] concepts files={len(files)}", flush=True)

    ledger = (work / "contamination-ledger.jsonl").open("w", encoding="utf-8")
    survivors = (work / "survivors.jsonl").open("w", encoding="utf-8")
    stats = {
        "concepts_files": len(files), "purged_slug": 0, "purged_ngram": 0, "kept": 0,
        "errors": [], "kept_text_bytes": 0, "purged_text_bytes": 0,
        "cpt_records": 0, "cpt_purged_slug": 0, "cpt_purged_ngram": 0, "cpt_kept": 0,
        "eval_docs": len(eval_docs), "eval_grams": len(g2id), "ngram": NGRAM,
        "excluded_paths": len(excluded), "df_filtered": bool(args.df_json),
    }
    ctx = get_context("fork")
    done = 0
    with ctx.Pool(args.workers) as pool:
        for rec in pool.imap_unordered(scan_concept, files, chunksize=200):
            done += 1
            if done % 50000 == 0:
                print(f"[purge] {done}/{len(files)} {time.time()-t0:.0f}s", flush=True)
            if "error" in rec:
                stats["errors"].append(rec)
                continue
            if rec["reason"]:
                stats["purged_" + rec["reason"]] += 1
                stats["purged_text_bytes"] += rec["text_bytes"]
                ledger.write(json.dumps({
                    "doc_id": rec["slug"], "source": "concepts", "path": rec["path"],
                    "reason": rec["reason"], "matched_eval_id": rec["matched"],
                    "bucket": rec["bucket"], "text_bytes": rec["text_bytes"],
                }, ensure_ascii=False) + "\n")
            else:
                stats["kept"] += 1
                stats["kept_text_bytes"] += rec["text_bytes"]
                survivors.write(json.dumps({
                    "doc_id": rec["slug"], "path": rec["path"], "bucket": rec["bucket"],
                    "type": rec["type"], "title": rec["title"],
                    "text_bytes": rec["text_bytes"], "mtime": rec["mtime"],
                }, ensure_ascii=False) + "\n")

    if not args.skip_cpt and Path(args.cpt).exists():
        print("[purge] cpt_train_v1 …", flush=True)
        with open(args.cpt, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                stats["cpt_records"] += 1
                slug = str((rec.get("meta") or {}).get("slug") or "").strip()
                if not slug:
                    slug = "cpt_" + hashlib.sha256(line.encode()).hexdigest()[:16]
                bucket = slug_bucket(slug)
                reason, matched = "", ""
                if bucket in EVAL_BUCKETS:
                    reason = "slug"
                else:
                    matched = first_ngram_match(normalize(rec.get("text") or "").split()) or ""
                    reason = "ngram" if matched else ""
                if reason:
                    stats["cpt_purged_" + reason] += 1
                    ledger.write(json.dumps({
                        "doc_id": slug, "source": "cpt_train_v1", "path": f"{args.cpt}:{lineno+1}",
                        "reason": reason, "matched_eval_id": matched, "bucket": bucket,
                        "text_bytes": len((rec.get("text") or "").encode("utf-8")),
                    }, ensure_ascii=False) + "\n")
                else:
                    stats["cpt_kept"] += 1
                if stats["cpt_records"] % 50000 == 0:
                    print(f"[purge] cpt {stats['cpt_records']} {time.time()-t0:.0f}s", flush=True)
    ledger.close()
    survivors.close()
    print(f"[purge] stats {json.dumps({k: v for k, v in stats.items() if k != 'errors'})}", flush=True)

    shard_info = []
    if not args.no_shards:
        rows = [json.loads(l) for l in (work / "survivors.jsonl").open(encoding="utf-8")]
        rows.sort(key=lambda r: (hashlib.sha256(r["doc_id"].encode()).hexdigest(), r["path"]))
        import zstandard as zstd
        cctx = zstd.ZstdCompressor(level=10)
        idx, used, shard_no = 0, 0, 0
        writer = None
        fh = None
        while idx < len(rows) and used < args.cap_bytes:
            r = rows[idx]
            if writer is None or (used - shard_start >= args.shard_bytes and used > 0):
                if writer is not None:
                    writer.close()
                    fh.close()
                    shard_info.append(_finalize(out, shard_name, shard_stats))
                shard_name = f"purged-concepts-{shard_no:04d}.jsonl.zst"
                shard_no += 1
                fh = (out / shard_name).open("wb")
                writer = cctx.stream_writer(fh)
                shard_stats = {"records": 0, "text_bytes": 0}
                shard_start = used
            with open(r["path"], encoding="utf-8", errors="replace") as src:
                text = src.read()
            _, body = parse_front(text)
            rec = {
                "doc_id": r["doc_id"], "source": "concepts", "path": r["path"],
                "bucket": r["bucket"], "type": r["type"], "title": r["title"],
                "mtime": r["mtime"], "cyr_share": cyr_share(body), "text": body,
            }
            writer.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            nb = len(body.encode("utf-8"))
            used += nb
            shard_stats["records"] += 1
            shard_stats["text_bytes"] += nb
            idx += 1
        if writer is not None:
            writer.close()
            fh.close()
            shard_info.append(_finalize(out, shard_name, shard_stats))
        stats["shards"] = shard_info
        stats["shard_rows_written"] = idx
        stats["shard_text_bytes"] = used
        stats["survivors_total"] = len(rows)
        print(f"[purge] shards={len(shard_info)} docs={idx}/{len(rows)} text={used}", flush=True)

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    (work / "purge-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def _finalize(out: Path, name: str, shard_stats: dict) -> dict:
    p = out / name
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {"path": name, "sha256": h.hexdigest(), "bytes": p.stat().st_size, **shard_stats}


if __name__ == "__main__":
    sys.exit(main())
