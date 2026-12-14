"""Диагностика: что именно осталось в маскированном файле."""
import sys, re, json, collections

PAT = [
    ("path", re.compile(r"(?:/home|/Users|/root|/mnt|/srv|/opt)/[A-Za-z0-9._/\\@+=~%#():,;{}\[\]$&!*?'\-]*")),
    ("win", re.compile(r"[A-Za-z]:\\[^\s\"'`]*")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("ip", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")),
]
cnt = collections.Counter()
ex = collections.defaultdict(list)
for line in sys.stdin.buffer:
    s = line.decode("utf-8", "replace")
    for cls, p in PAT:
        for m in p.finditer(s):
            cnt[cls] += 1
            if len(ex[cls]) < 3:
                ex[cls].append(s[max(0, m.start() - 50):m.end() + 30])
print(json.dumps({"counts": cnt, "examples": ex}, ensure_ascii=False, indent=1))
