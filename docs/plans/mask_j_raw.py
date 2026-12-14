"""Маскировка хранимой копии J (raw jsonl.zst) — по значениям JSON, не по сырому тексту.

Почему так: regex по сырой строке задевает JSON-экранирование (`\\"`), из-за чего
строка перестаёт быть валидным JSON. Здесь маскируются только строковые значения
распарсенного объекта, сериализация — обратно через json.dumps.

Классы: path, email, ip, key -> <path>, <email>, <ip>, <key>.
Проверки: строк столько же, каждая валидна, остаточных совпадений 0, счётчики по классам,
100 окон «до/после» для ручной проверки.
"""
import re, sys, json, subprocess, collections, random

src, dst, audit = sys.argv[1], sys.argv[2], sys.argv[3]

sys.path.insert(0, "/home/roman/gb10-shared/val-batches")
from mask_rules import mask_str as _mask_str, PH

counts = collections.Counter()
audit_rows = []
rnd = random.Random(4242)
n_lines = 0


def walk(o, hits):
    if isinstance(o, str):
        out, cnt = _mask_str(o)
        for cls, n in cnt.items():
            hits.extend([(cls, None)] * n)
        return out
    if isinstance(o, list):
        return [walk(x, hits) for x in o]
    if isinstance(o, dict):
        return {k: walk(v, hits) for k, v in o.items()}
    return o


counts = collections.Counter()
audit_rows = []
rnd = random.Random(4242)
n_lines = 0


TLDS = {"ru","com","org","net","io","dev","me","co","edu","gov","info","biz","su","рф","tech","ai","app","mail"}
TECH_LOCAL = {"git","app","user","static","class","property","pytest","fixture","override","dataclass",
              "parametrize","abstractmethod","staticmethod","memo","cache","retry","task","setter","getter"}
TECH_DOM = (".service", ".slice", ".get", ".local", ".internal", ".py", ".js", ".ts")


def email_ok(s):
    """Отсекаем технические формы: декораторы, git@host:repo, systemd-юниты, пути-артефакты."""
    local, dom = s.rsplit("@", 1)
    if local.lower() in TECH_LOCAL:
        return False
    if dom.endswith(TECH_DOM):
        return False
    if dom.split(".")[-1].lower() not in TLDS:
        return False
    if len(local) < 3:
        return False
    return True


def mask_str(s, hits):
    for cls, pat in PAT:
        def rep(m, cls=cls):
            frag = m.group(0)
            if cls == "email" and not email_ok(frag):
                return frag
            if cls == "path" and re.match(r"^[A-Za-z]:\\[sSdDwWbBnNrt\[\]()*+?.|]", frag):
                return frag          # 's:\s*…' — это регулярка, а не путь
            hits.append((cls, frag[:100]))
            return PH[cls]
        s = pat.sub(rep, s)
    return s


def walk(o, hits):
    if isinstance(o, str):
        return mask_str(o, hits)
    if isinstance(o, list):
        return [walk(x, hits) for x in o]
    if isinstance(o, dict):
        return {k: walk(v, hits) for k, v in o.items()}
    return o


dec = subprocess.Popen(["zstd", "-dc", src], stdout=subprocess.PIPE)
enc = subprocess.Popen(["zstd", "-q", "-c", "-19"], stdin=subprocess.PIPE, stdout=open(dst, "wb"))

for raw in dec.stdout:
    n_lines += 1
    line = raw.decode("utf-8", "replace")
    try:
        obj = json.loads(line)
    except Exception as e:
        print("исходная строка невалидна:", n_lines, e, file=sys.stderr)
        sys.exit(2)
    hits = []
    masked = walk(obj, hits)
    for cls, frag in hits:
        counts[cls] += 1
        if len(audit_rows) < 5000 and rnd.random() < 0.06:
            audit_rows.append({"line": n_lines, "class": cls, "found": frag,
                               "context_after": json.dumps(masked, ensure_ascii=False)[:400]})
    out = json.dumps(masked, ensure_ascii=False) + "\n"
    assert json.loads(out)
    enc.stdin.write(out.encode())
enc.stdin.close()
enc.wait()
dec.wait()

resid = collections.Counter()
chk = subprocess.Popen(["zstd", "-dc", dst], stdout=subprocess.PIPE)
n_out = 0
for raw in chk.stdout:
    n_out += 1
    s = raw.decode("utf-8", "replace")
    for cls, pat in PAT:
        for _ in pat.finditer(s):
            resid[cls] += 1
chk.wait()

rnd.shuffle(audit_rows)
report = {"source": src, "masked": dst, "lines_in": n_lines, "lines_out": n_out,
          "replacements": dict(counts), "residual": dict(resid), "placeholders": PH,
          "audit_windows_saved": min(len(audit_rows), 100)}
json.dump(report, open(audit.replace(".jsonl", ".report.json"), "w"), ensure_ascii=False, indent=1)
with open(audit, "w") as f:
    for r in audit_rows[:100]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=1))
print("ОСТАТОК:", "0 — ок" if not resid else dict(resid), "| строк вход/выход:", n_lines, n_out)
