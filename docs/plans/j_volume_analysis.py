"""Анализ потока J по фактическим журналам сессий (только чтение, CPU).

Считает:
  * символы по категориям: system / user / assistant / аргументы вызовов / вывод инструментов;
  * дубликаты: по хешу (имя инструмента + канонические аргументы) — повторные вызовы;
  * распределение длин вывода инструментов (перцентили, доли > порогов);
  * сессии после 2026-12-13 и сессии с упоминанием бенчмарка;
  * «чистый» объём после фильтров (дедуп, обрезка вывода, исключения).
Пишет samples/ для замера токенов на gb10 и j-stats.json.
"""
import json, glob, hashlib, os, statistics, collections, sys

SRC = os.path.expanduser("~/.arch-harness/sessions")
OUT = "/tmp/jstats"
CUT_DATE = "2026-12-13"
BENCH_MARKERS = ("archspine_bench", "ext_items_v3", "ext_eval_v3", "PD_CAL", "PD_HOLD")

os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(SRC, "session-2026*.jsonl")))
chars = collections.Counter()
calls = collections.Counter()
tool_out_chars = []
tool_names = collections.Counter()
err_tools = 0
seen_calls = set()
dup_call_args_chars = 0
dup_call_out_chars = 0
sessions_after_cut = 0
sessions_bench = 0
sess_tokens = []          # для распределения длин (в символах, токены пересчитаем)
system_texts = set()
n_lines = 0

for p in files:
    sc = collections.Counter()
    last_ts = ""
    is_bench = False
    outs = {}             # tool_call_id -> chars вывода
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            n_lines += 1
            k = d.get("kind")
            c = d.get("content") or ""
            ts = d.get("ts") or ""
            if ts > last_ts:
                last_ts = ts
            if any(m in c for m in BENCH_MARKERS):
                is_bench = True
            if k == "system":
                system_texts.add(hashlib.sha1(c.encode()).hexdigest())
                sc["system"] += len(c)
            elif k == "user":
                sc["user"] += len(c)
            elif k == "assistant":
                sc["assistant"] += len(c)
                for tc in (d.get("tool_calls") or []):
                    name = tc.get("name", "?")
                    args = json.dumps(tc.get("arguments"), ensure_ascii=False, sort_keys=True)
                    key = hashlib.sha1((name + "|" + args).encode()).hexdigest()
                    tool_names[name] += 1
                    sc["call_args"] += len(args)
                    if key in seen_calls:
                        dup_call_args_chars += len(args)
                        sc["dup_args"] += len(args)
                    else:
                        seen_calls.add(key)
                    sc["n_calls"] += 1
            elif k == "tool":
                n = len(c)
                sc["tool_out"] += n
                tool_out_chars.append(n)
                outs[d.get("tool_call_id")] = n
                if d.get("is_error"):
                    err_tools += 1
    if last_ts[:10] > CUT_DATE:
        sessions_after_cut += 1
    if is_bench:
        sessions_bench += 1
    for key in ("system", "user", "assistant", "call_args", "tool_out", "dup_args", "n_calls"):
        chars[key] += sc[key]
    sess_tokens.append(sum(sc[k] for k in ("system", "user", "assistant", "call_args", "tool_out")))

# образцы текста для замера токенов на gb10
def dump_sample(name, texts, limit=3_000_000):
    path = os.path.join(OUT, "sample-%s.txt" % name)
    with open(path, "w", encoding="utf-8") as f:
        total = 0
        for t in texts:
            f.write(t + "\n")
            total += len(t)
            if total >= limit:
                break
    return path

samples = {}
sys_txt, usr_txt, asst_txt, tool_txt, args_txt = [], [], [], [], []
for p in files[:600]:
    for line in open(p, encoding="utf-8", errors="replace"):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        k = d.get("kind"); c = d.get("content") or ""
        if k == "system": sys_txt.append(c)
        elif k == "user": usr_txt.append(c)
        elif k == "assistant": asst_txt.append(c)
        elif k == "tool": tool_txt.append(c)
for p in files[:300]:
    for line in open(p, encoding="utf-8", errors="replace"):
        if '"tool_calls"' in line:
            try:
                d = json.loads(line)
            except Exception:
                continue
            for tc in (d.get("tool_calls") or []):
                args_txt.append(json.dumps(tc.get("arguments"), ensure_ascii=False))
for name, texts in (("system", sys_txt), ("user", usr_txt), ("assistant", asst_txt),
                    ("tool", tool_txt), ("call_args", args_txt)):
    samples[name] = dump_sample(name, texts)

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]

stats = {
    "files": len(files), "lines": n_lines,
    "chars_by_category": {k: chars[k] for k in ("system", "user", "assistant", "call_args", "tool_out")},
    "uniq_system_prompts": len(system_texts),
    "calls": chars["n_calls"], "dup_call_args_chars": dup_call_args_chars,
    "tool_names_top": tool_names.most_common(10), "tool_errors": err_tools,
    "tool_out_calls": len(tool_out_chars),
    "tool_out_pcts_chars": {q: pct(tool_out_chars, q) for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
    "tool_out_share_over_chars": {t: round(sum(1 for x in tool_out_chars if x > t) / max(len(tool_out_chars), 1), 3)
                                  for t in (2000, 8000, 32000)},
    "sessions_after_2026_12_13": sessions_after_cut,
    "sessions_with_benchmark": sessions_bench,
    "session_chars_pcts": {q: pct(sess_tokens, q) for q in (0.5, 0.9, 0.99)},
    "session_chars_total": sum(sess_tokens),
    "samples": samples,
}
json.dump(stats, open(os.path.join(OUT, "j-stats.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "samples"}, ensure_ascii=False, indent=1)[:3000])
