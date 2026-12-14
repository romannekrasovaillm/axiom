"""Сборка маскированного J из журналов сессий (рабочая машина, CPU).

Политика (решения владельца 2026-12-14):
  * маскировка — mask_rules.py (пути, email, IPv4, ключи), тест 11/11 обязателен;
  * вывод инструментов обрезается до 2 000 символов (претрейн), в SFT пойдёт полный;
  * ошибки инструментов оставляем одну треть (детерминированный отбор);
  * дубли вызовов (по хешу имени и аргументов) — вывод повторно не пишем;
  * исключаются: сессии из списка исключений, сессии с датой > cutoff, сессии с задачами бенчмарка.
Выход: documents.jsonl ({"text": ...}), counters.json, audit-100.jsonl, manifest-block.json.
"""
import json, glob, hashlib, os, sys, collections

sys.path.insert(0, "/home/roman/jev-slm/docs/plans")
from mask_rules import mask_str

SRC = [os.path.expanduser("~/.arch-harness"), os.path.expanduser("~/archspine")]
OUTDIR = "/home/roman/jev-slm/.staging/j-masked"
EXCL = "/home/roman/gb10-shared/datasets/axiom-pretrain-domain-48k/j-r5-session-exclusions.json"
CUTOFF = "2026-12-13"
CAP_TOOL = 2000
BENCH_MARKERS = ("archspine_bench", "ext_items_v3", "ext_eval_v3", "PD_CAL", "PD_HOLD")
MAX_DOC_CHARS = 24000

os.makedirs(OUTDIR, exist_ok=True)
excl = set()
if os.path.exists(EXCL):
    d = json.load(open(EXCL))
    excl = set(d if isinstance(d, list) else d.get("session_ids", []))

files = []
for root in SRC:
    files += glob.glob(os.path.join(root, "**", "session-2026*.jsonl"), recursive=True)

cnt = collections.Counter()
audit = []
seen_calls = set()
docs = 0
DOC_F = open(os.path.join(OUTDIR, "documents.jsonl"), "w", encoding="utf-8")


def render(lines, sid):
    """Эпизод: роль + текст, tool_call в JSON, tool_result обрезан."""
    parts, chars = [], 0
    for d in lines:
        k = d.get("kind")
        c = d.get("content") or ""
        if k == "system":
            continue                                   # системный промпт один раз на семейство, не в документ
        if k == "user":
            parts.append("user: " + c)
            cnt["user_chars"] += len(c)
        elif k == "assistant":
            if c:
                parts.append("assistant: " + c)
                cnt["assistant_chars"] += len(c)
            for tc in (d.get("tool_calls") or []):
                name = tc.get("name", "?")
                args = json.dumps(tc.get("arguments"), ensure_ascii=False, sort_keys=True)
                key = hashlib.sha1((name + "|" + args).encode()).hexdigest()
                if key in seen_calls:
                    cnt["dup_calls"] += 1
                    continue
                seen_calls.add(key)
                parts.append('assistant: {"tool_call": %s, "arguments": %s}' % (json.dumps(name), args))
                cnt["call_args_chars"] += len(args)
        elif k == "tool":
            out = c[:CAP_TOOL]
            is_err = bool(d.get("is_error"))
            if is_err:
                h = int(hashlib.sha256((sid + c[:64]).encode()).hexdigest()[:8], 16)
                if h % 3:                              # оставляем треть ошибок
                    cnt["dropped_error"] += 1
                    continue
                cnt["kept_error"] += 1
            parts.append("tool: " + out)
            cnt["tool_chars"] += len(out)
            cnt["tool_truncated"] += int(len(c) > CAP_TOOL)
    return "\n".join(parts)


for fi, p in enumerate(files):
    if fi % 200 == 0:
        print("файлов %d/%d, сессий %d, документов %d" % (fi, len(files), cnt["sessions"], docs), flush=True)
    sid = os.path.basename(p).replace(".jsonl", "")
    if sid in excl:
        cnt["skipped_exclusions"] += 1
        continue
    lines, last_ts, bench = [], "", False
    for line in open(p, encoding="utf-8", errors="replace"):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        lines.append(d)
        ts = d.get("ts") or ""
        if ts > last_ts:
            last_ts = ts
        c = d.get("content") or ""
        if any(m in c for m in BENCH_MARKERS):
            bench = True
    if last_ts[:10] > CUTOFF:
        cnt["skipped_after_cutoff"] += 1
        continue
    if bench:
        cnt["skipped_benchmark"] += 1
        continue
    if not lines:
        cnt["skipped_empty"] += 1
        continue
    text = render(lines, sid)
    if not text.strip():
        cnt["skipped_empty"] += 1
        continue
    masked, repl = mask_str(text)
    for k, v in repl.items():
        cnt["mask_" + k] += v
    if repl["path"] or repl["email"] or repl["ip"] or repl["key"]:
        if len(audit) < 5000 and (hashlib.sha256(sid.encode()).digest()[0] % 20 == 0):
            audit.append({"session": sid, "replacements": repl,
                          "excerpt": masked[:600]})
    # дробим длинные эпизоды по границе строки
    while masked:
        chunk, masked = masked[:MAX_DOC_CHARS], masked[MAX_DOC_CHARS:]
        if len(chunk.strip()) > 200:
            docs += 1
            DOC_F.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
            cnt["doc_chars"] += len(chunk)
    cnt["sessions"] += 1

DOC_F.close()
summary = {"sessions": cnt["sessions"], "documents": docs,
           "chars": dict(cnt), "cutoff": CUTOFF, "tool_cap_chars": CAP_TOOL,
           "errors_kept_fraction": "1/3", "exclusions": len(excl),
           "files_seen": len(files),
           "sha256_documents": None}
doc_path = os.path.join(OUTDIR, "documents.jsonl")
if os.path.exists(doc_path):
    h = hashlib.sha256()
    with open(doc_path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    summary["sha256_documents"] = h.hexdigest()
json.dump(summary, open(os.path.join(OUTDIR, "counters.json"), "w"), ensure_ascii=False, indent=1)
with open(os.path.join(OUTDIR, "audit-100.jsonl"), "w", encoding="utf-8") as f:
    for row in audit[:100]:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(json.dumps(summary, ensure_ascii=False, indent=1))
