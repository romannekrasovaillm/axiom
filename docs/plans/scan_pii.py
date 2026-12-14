"""Скан на PII/секреты в jsonl-корпусе (J / v12). Только чтение.
Печатает счётчики по классам и 3 примера на класс (обрезанные).
"""
import sys, re, json, io

pats = {
    "путь_abs": re.compile(r"/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\\\Users"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "ключ": re.compile(r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}"),
    "ip": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "hostname": re.compile(r"\b[A-Za-z0-9-]+\.(?:local|lan|internal)\b"),
}
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000_000
buf = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
chars = 0
cnt = {k: 0 for k in pats}
ex = {k: [] for k in pats}
lines = 0
for line in buf:
    chars += len(line)
    lines += 1
    if chars > limit:
        break
    for k, p in pats.items():
        for m in p.finditer(line):
            cnt[k] += 1
            if len(ex[k]) < 3:
                s = max(0, m.start() - 40)
                ex[k].append(line[s:m.end() + 40].replace("\n", " "))
print(json.dumps({"lines": lines, "chars": chars, "counts": cnt, "examples": ex},
                 ensure_ascii=False, indent=1))
