"""Скан упакованного потока J (uint32) на PII/секреты: декодируем токены и ищем шаблоны.
Только чтение. Аргументы: путь к .bin, сколько МБ прочитать (по умолчанию 64).
"""
import sys, re, json
import numpy as np
from tokenizers import Tokenizer

path = sys.argv[1]
mb = int(sys.argv[2]) if len(sys.argv) > 2 else 64
TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")

pats = {
    "путь_abs": re.compile(r"/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\\\Users"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "ключ": re.compile(r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}"),
    "ip": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}
cnt = {k: 0 for k in pats}
ex = {k: [] for k in pats}
n_ids = mb * 1024 * 1024 // 4
ids = np.fromfile(path, dtype="<u4", count=n_ids)
step = 8192
chars = 0
docs = 0
for i in range(0, len(ids), step):
    chunk = ids[i:i + step]
    if chunk[0] == 1:      # BOS = начало документа
        docs += 1
    text = TOK.decode(chunk.tolist(), skip_special_tokens=True)
    chars += len(text)
    for k, p in pats.items():
        for m in p.finditer(text):
            cnt[k] += 1
            if len(ex[k]) < 3:
                s = max(0, m.start() - 40)
                ex[k].append(text[s:m.end() + 40].replace("\n", " "))
print(json.dumps({"файл": path, "прочитано_МБ": mb, "документов": docs, "символов": chars,
                  "counts": cnt, "examples": ex}, ensure_ascii=False, indent=1))
