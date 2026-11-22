#!/usr/bin/env python3
"""S0b — пересборка eval (ADR-069 п.2): кандидаты, проверка на загрязнение, финализация.

Фазы:
  cand     — наборы-кандидаты по 4 доменам (static: slug-бакеты {0,1}; temporal: mtime > cutoff).
  verify   — окна 12 и подстрочная проверка кандидатов против обучающих шардов
             (domain-purged-v1) и внешнего RU (ru-external-v1); помечает загрязнённых.
  finalize — отбор n на домен из чистых, запись eval-v4/{static,temporal} + карточки.

Нормализация/окна — как в tools/check_eval_leak.py: проверка официальным прибором
обязательна и выполняется отдельно, здесь — предварительная механическая отбраковка.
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

sys.path.insert(0, str(Path(__file__).parent))
from s0b_purge import (NOISE, content_sections, cyr_share, normalize,  # noqa: E402
                       parse_front, slug_bucket, strip_meta_lines)
from s0b_df import scan_df, _init_pref  # noqa: E402  (переиспользуем оконный скан)

NGRAM = 12
CUTOFF = 1787605200  # 2026-08-25T00:00:00+03:00
CONTENT_SECTIONS = ("определение", "основная идея", "мотивация", "отличие от альтернативы")
D3_KW = re.compile(
    r"togaf|arc42|\batam\b|c4 model|enterprise architect|solution architect|"
    r"quality attribute|stakeholder|architecture decision record|паттерн", re.I)
SPINE_KW = re.compile(r"archspine|спайн|spine|fitness|инвариант|\badf\b|harness|харнесс", re.I)

_GIDX: dict[tuple[str, ...], int] = {}
_PREF: set[tuple[str, str]] = set()
_CIDS: list[str] = []


concept_answer = content_sections


ABSTRACT = re.compile(r"(?m)^\s*#*\s*(abstract|аннотация|abstract:)\b.*$", re.I)


def excerpt(body: str, limit: int = 1400) -> str:
    body = re.sub(r"(?m)^\s*<!--.*?-->\s*$", "", body)
    if "## " in body:
        sec = content_sections(body)
        if len(sec.split()) >= 45:
            return sec[:2000]
    body = strip_meta_lines(body)
    m = ABSTRACT.search(body)
    if m and m.start() > 200:
        body = body[m.start():]
    body = re.sub(r"(?m)^#{1,6}\s+.*$", "", body)
    body = re.sub(r"(?m)^\s*(---|\|).*$", "", body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{2,}", "\n", body).strip()
    return body[:limit].strip()


def chunks(body: str, target_words: int = 110, min_words: int = 60,
           max_words: int = 200) -> list[str]:
    """Секции документа как единицы eval (D3/D4: пул мал, документный бакет не даёт n≥100)."""
    parts = re.split(r"(?m)^##\s+(.+)$", body)
    sections = [parts[0]] + [parts[i + 1] for i in range(1, len(parts) - 1, 2)]
    out = []
    for sec in sections:
        cur: list[str] = []
        for para in re.split(r"\n{2,}", sec):
            para = " ".join(para.split())
            if len(para.split()) < 15 or NOISE.match(para):
                continue
            cur.append(para)
            if sum(len(x.split()) for x in cur) >= target_words:
                out.append("\n".join(cur))
                cur = []
        if cur and sum(len(x.split()) for x in cur) >= min_words:
            out.append("\n".join(cur))
    return [c for c in out if min_words <= len(c.split()) <= max_words]


def read_doc(path: str) -> tuple[dict, str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    fm, body = parse_front(text)
    return fm, body


def md_files(root: str) -> list[str]:
    out = []
    for dp, _dn, fn in os.walk(root):
        if any(x in dp for x in ("/.git", "/target", "/node_modules", "/.scratch", "/evidence")):
            continue
        for f in fn:
            if f.endswith((".md", ".txt")):
                out.append(os.path.join(dp, f))
    return sorted(out)


def order_key(rec: dict) -> str:
    return hashlib.sha256((rec["doc_id"] + "|" + rec["path"]).encode()).hexdigest()


def publish(pool: str, path: str, domain: str, split: str, task: str, *, title: str,
            answer: str, bucket: int, slug: str, mtime: int,
            min_words: int = 60) -> dict | None:
    text = f"Что такое {title}?\n\n{answer}" if task == "qa" else answer
    if len(normalize(text).split()) < min_words:
        return None
    doc_id = f"{domain}:{split}:{slug}:{hashlib.sha256(path.encode()).hexdigest()[:10]}"
    return {
        "id": doc_id, "domain": domain, "split": split, "task": task, "pool": pool,
        "source": os.path.basename(os.path.dirname(path)) or pool, "path": path,
        "doc_id": slug, "bucket": bucket, "mtime": mtime, "title": title,
        "text": text, "cyr_share": cyr_share(text), "lang": "ru" if cyr_share(text) > 0.3 else "en",
    }


def phase_cand(args) -> int:
    work = Path(args.workdir)
    static: list[dict] = []
    temporal: list[dict] = []
    seen_slugs: dict[str, set[str]] = {}

    # ---------- D1: concepts ----------
    ledger = [json.loads(l) for l in (work / "contamination-ledger.jsonl").open(encoding="utf-8")]
    survivors = [json.loads(l) for l in (work / "survivors.jsonl").open(encoding="utf-8")]
    d1_pool = [r for r in ledger if r["source"] == "concepts" and r["reason"] == "slug"]
    d1_pool.sort(key=lambda r: hashlib.sha256(r["doc_id"].encode()).hexdigest())
    picked = 0
    for r in d1_pool:
        if picked >= args.cand_d1:
            break
        try:
            fm, body = read_doc(r["path"])
        except OSError:
            continue
        ans = concept_answer(body)
        title = (fm.get("title") or fm.get("slug") or "").strip()
        item = publish("concepts", r["path"], "D1", "static", "qa", title=title, answer=ans,
                       bucket=r["bucket"], slug=r["doc_id"], mtime=r.get("mtime", 0))
        if item:
            static.append(item)
            picked += 1
    tm_pool = [r for r in survivors if r["mtime"] > CUTOFF]
    tm_pool.sort(key=lambda r: hashlib.sha256(r["doc_id"].encode()).hexdigest())
    picked = 0
    for r in tm_pool:
        if picked >= args.cand_temporal:
            break
        try:
            fm, body = read_doc(r["path"])
        except OSError:
            continue
        ans = concept_answer(body)
        title = (fm.get("title") or fm.get("slug") or "").strip()
        item = publish("concepts", r["path"], "D1", "temporal", "qa", title=title, answer=ans,
                       bucket=r["bucket"], slug=r["doc_id"], mtime=r["mtime"])
        if item:
            temporal.append(item)
            picked += 1

    # ---------- D2: extractions + paper digests ----------
    d2_roots = [(os.path.expanduser("~/library/distillate/2_статьи"), "paper-digests"),
                (os.path.expanduser("~/library/extractions"), "extractions")]
    d2_pool_cap = {"paper-digests": 90, "extractions": args.cand_d2}
    for root, pool_name in d2_roots:
        for path in md_files(root):
            if "_concepts" in os.path.basename(path):
                continue   # сырые карточки-экстракции = источник пула concepts (не D2)
            try:
                fm, body = read_doc(path)
            except OSError:
                continue
            if len(body) < 800:
                continue
            slug = (fm.get("slug") or Path(path).stem).strip()
            bucket = slug_bucket(slug)
            title = (fm.get("title") or Path(path).stem).strip()
            is_temporal = os.path.getmtime(path) > CUTOFF
            target = static if bucket in (0, 1) else (temporal if is_temporal else None)
            if target is None:
                continue
            split = "static" if target is static else "temporal"
            cap = args.cand_d2 if split == "static" else args.cand_temporal
            if sum(1 for x in target if x["pool"] == pool_name) >= d2_pool_cap[pool_name]:
                continue
            if sum(1 for x in target if x["domain"] == "D2") >= cap:
                continue
            item = publish(pool_name, path, "D2", split, "ppl", title=title,
                           answer=excerpt(body), bucket=bucket, slug=slug,
                           mtime=int(os.path.getmtime(path)))
            if item:
                target.append(item)

    # ---------- D3 / D4: архитектурные корпуса ----------
    arch_roots = [(os.path.expanduser("~/spine-bank"), "spine-bank"),
                  (os.path.expanduser("~/spine-bank-private"), "spine-bank-private"),
                  (os.path.expanduser("~/.arch-harness/plugins"), "plugins"),
                  ("/home/roman/axiom/docs", "axiom-docs"),
                  ("/home/roman/axiom/model", "axiom-model"),
                  (os.path.expanduser("~/library/distillate"), "distillate"),
                  (os.path.expanduser("~/library/pedagogy"), "pedagogy")]
    d3_c, d4_c = [], []
    for root, pool_name in arch_roots:
        for path in md_files(root):
            if any(x in path for x in ("/assets/", "/benches/", "/benchmarks/", "/golden/",
                                       "/quarantine", ".bak")):
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    text = fh.read(20000)
            except OSError:
                continue
            a = len(D3_KW.findall(text))
            b = len(SPINE_KW.findall(text))
            is_adr = "/adr/" in path or "/adr-" in path or Path(path).name.startswith("ADR-")
            if is_adr or (a >= 2 and a > b):
                d3_c.append((path, pool_name))     # D3: ADR-практика, TOGAF/arc42/C4/паттерны
            elif b >= 2:
                d4_c.append((path, pool_name))     # D4: спайн, инварианты, fitness, ADF
    print(f"[cand] pools D3={len(d3_c)} D4={len(d4_c)}", flush=True)
    for domain, pool_pairs, cand in (("D3", d3_c, args.cand_d3), ("D4", d4_c, args.cand_d4)):
        recs = []
        for path, pool_name in pool_pairs:
            try:
                fm, body = read_doc(path)
            except OSError:
                continue
            slug = (fm.get("slug") or Path(path).stem).strip()
            title = (fm.get("title") or Path(path).stem).strip()
            mtime = int(os.path.getmtime(path))
            for k, ch in enumerate(chunks(body)):
                recs.append({"path": path, "pool": pool_name, "slug": f"{slug}#{k}",
                             "bucket": slug_bucket(f"{slug}#{k}"), "mtime": mtime,
                             "title": f"{title} (фрагмент {k + 1})", "body": ch})
        allow = {0, 1}
        for b in range(100):  # добор бакетами по возрастанию, пока кандидатов < n
            if sum(1 for r in recs if r["bucket"] in allow) >= cand:
                break
            allow.add(b)
        print(f"[cand] {domain}: units={len(recs)} allow_buckets={sorted(allow)[:3]}"
              f"..{max(allow)} ({len(allow)}%)", flush=True)
        for r in recs:
            if r["bucket"] in allow:
                split, target = "static", static       # бакеты {0,1} + документированный добор
            elif r["mtime"] > CUTOFF:
                split, target = "temporal", temporal
            else:
                continue
            cap = cand if split == "static" else args.cand_temporal
            if sum(1 for x in target if x["domain"] == domain) >= cap:
                continue
            item = publish(r["pool"], r["path"], domain, split, "ppl", title=r["title"],
                           answer=r["body"], bucket=r["bucket"], slug=r["slug"],
                           mtime=r["mtime"], min_words=45)
            if item:
                item["reserved_bucket"] = r["bucket"] not in (0, 1)
                item["unit"] = "section"
                target.append(item)
        seen_slugs[domain] = allow

    # дедуп по (path, doc_id) внутри каждого сплита
    for name, coll in (("static", static), ("temporal", temporal)):
        uniq, paths = [], set()
        for it in coll:
            if (it["path"], it["doc_id"]) in paths:
                continue
            paths.add((it["path"], it["doc_id"]))
            uniq.append(it)
        coll[:] = uniq
        with (work / f"candidates-{name}.jsonl").open("w", encoding="utf-8") as fh:
            for it in coll:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    # файл-резерв: эти пути не попадают в обучающие шарды
    with (work / "exclude-paths.txt").open("w", encoding="utf-8") as fh:
        for it in static + temporal:
            fh.write(it["path"] + "\n")
    summary = {}
    for split, coll in (("static", static), ("temporal", temporal)):
        by = {}
        for it in coll:
            by.setdefault(it["domain"], [0, 0])
            by[it["domain"]][0] += 1
            by[it["domain"]][1] += it["cyr_share"] > 0.3
        summary[split] = {d: {"n": v[0], "ru": v[1]} for d, v in sorted(by.items())}
    print(json.dumps({"candidates": summary, "d3_d4_buckets": {k: sorted(v) for k, v in seen_slugs.items()}},
                     ensure_ascii=False, indent=1))
    return 0


def _init_cand(pref, gidx, cids) -> None:
    _PREF.update(pref)
    _GIDX.update(gidx)
    _CIDS[:] = cids


def scan_source(path: str) -> dict[str, int]:
    """12-граммы источника против окон кандидатов: id кандидата → индекс источника."""
    import io
    hits: set[int] = set()
    n = NGRAM
    if path.endswith(".zst"):
        import zstandard as zstd
        with open(path, "rb") as raw:
            reader = zstd.ZstdDecompressor().stream_reader(raw)
            stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line in stream:
                _scan_line(line, hits, n)
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                _scan_line(line, hits, n)
    return {_CIDS[i]: 1 for i in sorted(hits)}


def _scan_line(line: str, hits: set[int], n: int) -> None:
    line = line.strip()
    if not line:
        return
    if line.startswith("{"):
        try:
            rec = json.loads(line)
            text = rec.get("text") or ""
            if not isinstance(text, str):
                return
        except json.JSONDecodeError:
            text = line
    else:
        text = line
    words = normalize(text).split()
    if len(words) < n:
        return
    for k in range(len(words) - n + 1):
        if (words[k], words[k + 1]) in _PREF:
            idx = _GIDX.get(tuple(words[k : k + n]))
            if idx is not None:
                hits.add(idx)


def phase_verify(args) -> int:
    work = Path(args.workdir)
    cands = []
    for split in ("static", "temporal"):
        cands += [json.loads(l) for l in (work / f"candidates-{split}.jsonl").open(encoding="utf-8")]
    grams: dict[tuple[str, ...], int] = {}
    pref: set[tuple[str, str]] = set()
    cids: list[str] = []
    cid_idx: dict[str, int] = {}
    for it in cands:
        if it["id"] not in cid_idx:
            cid_idx[it["id"]] = len(cids)
            cids.append(it["id"])
        ci = cid_idx[it["id"]]
        words = normalize(it["text"]).split()
        for k in range(len(words) - NGRAM + 1):
            g = tuple(words[k : k + NGRAM])
            grams.setdefault(g, ci)
            pref.add((g[0], g[1]))
    print(f"[verify] candidates={len(cands)} grams={len(grams)}", flush=True)
    sources = sorted(str(p) for p in Path(args.purged).glob("*.jsonl.zst"))
    sources += sorted(str(p) for p in Path(args.external).glob("*.jsonl.zst"))
    print(f"[verify] sources={len(sources)}", flush=True)
    contested: dict[str, list[str]] = {c: [] for c in cids}
    t0 = time.time()
    ctx = get_context("fork")
    with ctx.Pool(args.workers, initializer=_init_cand, initargs=(pref, grams, cids)) as pool:
        for path, hits in zip(sources, pool.imap(scan_source, sources)):
            for cid in hits:
                contested[cid].append(os.path.basename(path))
            print(f"[verify] {os.path.basename(path)}: {len(hits)} candidates hit "
                  f"{time.time()-t0:.0f}s", flush=True)
    out = []
    for it in cands:
        hit = contested.get(it["id"], [])
        it["contaminated_by"] = hit
        it["clean"] = not hit
        out.append(it)
    with (work / "candidates-verified.jsonl").open("w", encoding="utf-8") as fh:
        for it in out:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    clean = sum(1 for it in out if it["clean"])
    print(f"[verify] clean={clean}/{len(out)}", flush=True)
    return 0


def phase_finalize(args) -> int:
    work = Path(args.workdir)
    rows = [json.loads(l) for l in (work / "candidates-verified.jsonl").open(encoding="utf-8")]
    out_root = Path(args.out)
    manifest = {"schema": "axiom-eval-v4/1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "ngram": NGRAM, "cutoff_temporal": "2026-08-25T00:00:00+0300",
                "bucket_rule": "sha256(slug) % 100; eval_static = {0,1}", "splits": {}}
    for split in ("static", "temporal"):
        d = out_root / split
        d.mkdir(parents=True, exist_ok=True)
        split_rows = [r for r in rows if r["split"] == split]
        card = {"split": split, "domains": {}, "sources": {}, "n": 0,
                "sha256": {}, "ru_share": {}, "dropped": {}}
        for domain in ("D1", "D2", "D3", "D4"):
            pool = [r for r in split_rows if r["domain"] == domain]
            clean = sorted([r for r in pool if r["clean"]], key=order_key)
            target = args.n_static if split == "static" else args.n_temporal
            keep = clean[:target]
            card["dropped"][domain] = {
                "candidates": len(pool), "contaminated": len(pool) - len(clean),
                "kept": len(keep),
                "contaminated_by": sorted({s for r in pool if not r["clean"]
                                           for s in r["contaminated_by"]}),
            }
            card["domains"][domain] = len(keep)
            card["sources"][domain] = sorted({r["pool"] for r in keep})
            h = hashlib.sha256()
            path = d / f"{domain.lower()}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for r in keep:
                    line = {k: v for k, v in r.items() if k not in ("clean", "contaminated_by")}
                    line["text"] = r["text"]
                    fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                    h.update((json.dumps(line, ensure_ascii=False) + "\n").encode())
            card["sha256"][f"{domain.lower()}.jsonl"] = h.hexdigest()
            ru = sum(1 for r in keep if r["cyr_share"] > 0.3)
            card["ru_share"][domain] = round(ru / len(keep), 3) if keep else 0.0
            card["n"] += len(keep)
        (d / "card.json").write_text(
            json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        manifest["splits"][split] = {
            "path": str(d), "n": card["n"], "domains": card["domains"],
            "ru_share": card["ru_share"], "sha256": card["sha256"]}
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["splits"], ensure_ascii=False, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("cand", "verify", "finalize"))
    ap.add_argument("--workdir", default="/home/roman/axiom/.scratch/pipeline-v6")
    ap.add_argument("--purged", default=os.path.expanduser("~/gb10-shared/datasets/domain-purged-v1"))
    ap.add_argument("--external", default=os.path.expanduser("~/gb10-shared/datasets/ru-external-v1"))
    ap.add_argument("--out", default=os.path.expanduser("~/gb10-shared/datasets/eval-v4"))
    ap.add_argument("--cand-d1", type=int, default=260)
    ap.add_argument("--cand-d2", type=int, default=260)
    ap.add_argument("--cand-d3", type=int, default=160)
    ap.add_argument("--cand-d4", type=int, default=200)
    ap.add_argument("--cand-temporal", type=int, default=200)
    ap.add_argument("--n-static", type=int, default=150)
    ap.add_argument("--n-temporal", type=int, default=120)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    return {"cand": phase_cand, "verify": phase_verify, "finalize": phase_finalize}[args.phase](args)


if __name__ == "__main__":
    sys.exit(main())
