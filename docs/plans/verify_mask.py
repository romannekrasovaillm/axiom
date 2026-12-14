"""Проверка маскировки: остаточные совпадения считаются по значениям JSON (не по сырому тексту),
иначе JSON-экранирование (\\n) и декораторы (@app.get) дают ложные срабатывания.
"""
import sys, re, json, collections

PATH = re.compile(r"(?:/home|/Users|/root|/mnt|/srv|/opt)/[A-Za-z0-9._/\\@+=~%#():,;{}\[\]$&!*?'\-]*")
IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
KEY = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}|\bghp_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}|\bhf_[A-Za-z0-9]{20,}")
TLDS = {"ru","com","org","net","io","dev","me","co","edu","gov","info","biz","su","рф","tech","ai","app","mail"}
TECH_LOCAL = {"git","app","user","static","class","property","pytest","fixture","override","dataclass",
              "parametrize","abstractmethod","staticmethod","memo","cache","retry","task","setter","getter"}
TECH_DOM = (".service", ".slice", ".get", ".local", ".internal", ".py", ".js", ".ts")

def email_ok(s):
    local, dom = s.rsplit("@", 1)
    return (local.lower() not in TECH_LOCAL and not dom.endswith(TECH_DOM)
            and dom.split(".")[-1].lower() in TLDS and len(local) >= 3)

cnt = collections.Counter()
ex = collections.defaultdict(list)
n = 0

def walk(o):
    if isinstance(o, str):
        for cls, pat in (("path", PATH), ("ip", IP), ("key", KEY), ("email", EMAIL)):
            for m in pat.finditer(o):
                frag = m.group(0)
                if cls == "email" and not email_ok(frag):
                    continue
                cnt[cls] += 1
                if len(ex[cls]) < 3:
                    ex[cls].append(frag[:120])
    elif isinstance(o, list):
        for x in o: walk(x)
    elif isinstance(o, dict):
        for v in o.values(): walk(v)

for line in sys.stdin.buffer:
    n += 1
    walk(json.loads(line.decode("utf-8", "replace")))
print(json.dumps({"lines": n, "residual": cnt, "examples": ex}, ensure_ascii=False, indent=1))
print("ИТОГ:", "чисто" if not cnt else "ЕСТЬ ОСТАТОК")
