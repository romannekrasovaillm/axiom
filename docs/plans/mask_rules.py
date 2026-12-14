"""Правила маскировки PII и секретов (единый источник для маскировщика и тестов).

Классы -> плейсхолдеры:
  path -> <path>   email -> <email>   ip -> <ip>   key -> <key>
  jwt -> <jwt>     pem -> <pem_key>   auth -> <auth_header>

Квантификаторы ограничены (защита от бэктрекинга на длинных base64/hex).
Логин-пароль в URL ищется без литерала «двоеточие» в шаблоне: разбор в callback.
"""
import re

PH = {"path": "<path>", "email": "<email>", "ip": "<ip>", "key": "<key>",
      "jwt": "<jwt>", "pem": "<pem_key>", "auth": "<auth_header>", "secret": "<secret>"}

POSIX_PATH = re.compile(r"(?:/home|/Users|/root|/mnt|/srv|/opt)/[^\s\"'`<>|,;:)\]]{0,512}")
WIN_PATH = re.compile(r"[A-Z]:\\[A-Za-z0-9_.\-]+(?:\\[A-Za-z0-9_.\-]+)+")
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,8}")
KEY = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,128}|\bghp_[A-Za-z0-9]{20,64}|\bAKIA[0-9A-Z]{16}"
                 r"|\bhf_[A-Za-z0-9]{20,64}|\bgithub_pat_[A-Za-z0-9_]{20,128}|\bxox[baprs]-[A-Za-z0-9-]{10,80}")
IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
PEM_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
                     r"(?:[\s\S]{0,8000}?-----END [A-Z ]*PRIVATE KEY-----)?")
AUTH_HDR = re.compile(r"(?i)\b(authorization\s*:\s*)(?:bearer|token|basic)\s+[A-Za-z0-9\-._~+/=]{8,}")
URL_USERINFO = re.compile(r"(?<=://)[^\s/]{1,140}(?=@)")
PARAM_SECRET = re.compile(r"(?i)(?<![\w])(token|api_key|apikey|secret|access_token|auth_token)(\s*=\s*)([^\s&'\"<>]{8,200})")
PLACEHOLDER_VALS = {"token", "secret", "changeme", "change_me", "xxx", "***", "redacted", "example", "value"}
SECRET_ASSIGN = re.compile(r"(?i)([A-Za-z0-9_\-]*(?:api_?key|apikey|token|secret|password|passwd|private_?key))(\s*[:=]\s*)([\x27\x22]?)([^\s\x27\x22<>,;]{8,200})")
PREFIX_SECRET = re.compile(r"\b(?:llamaapi|openai|anthropic|deepseek|gemini|groq|mistral|cohere|together|replicate):([A-Za-z0-9_\-]{20,200})")
XAPI_HDR = re.compile(r"(?i)\b(x-api-key|x-auth-token)\s*:\s*([^\s\x27\x22,;]{8,200})")
URL_HOST = re.compile(r"(?<=@)[A-Za-z0-9.\-]+")

REGEX_GUARD = re.compile(r"^[A-Za-z]:\\(?:[sSdDwWbBnNrtfv]|\[|\]|\(|\)|\{|\}|\||\^|\$|\*|\+|\?|\.)")

TLDS = {"ru", "com", "org", "net", "io", "dev", "me", "co", "edu", "gov", "info", "biz", "su", "рф",
        "tech", "ai", "app", "mail", "spb", "moscow"}
TECH_LOCAL = {"git", "app", "user", "static", "class", "property", "pytest", "fixture", "override",
              "dataclass", "parametrize", "abstractmethod", "staticmethod", "memo", "cache", "retry",
              "task", "setter", "getter", "router", "component", "injectable", "deprecated"}
TECH_DOM = (".service", ".slice", ".get", ".local", ".internal", ".py", ".js", ".ts", ".fixture")
PLACEHOLDER_PW = {"password", "pass", "passwd", "pwd", "secret", "user", "***", "xxx", "change_me"}


def email_ok(s):
    local, dom = s.rsplit("@", 1)
    if local.lower() in TECH_LOCAL or len(local) < 3:
        return False
    if dom.endswith(TECH_DOM):
        return False
    tld = dom.split(".")[-1].lower()
    return tld in TLDS or len(tld) == 2


def path_ok(s):
    if REGEX_GUARD.match(s):
        return False
    return not (s.startswith("<") or s.endswith(">"))


def mask_str(s):
    counts = {k: 0 for k in PH}

    def sub(pat, cls, guard=None):
        def rep(m):
            frag = m.group(0)
            if guard and not guard(frag):
                return frag
            counts[cls] += 1
            return PH[cls]
        return pat.sub(rep, s)

    def path_rep(m):
        frag = m.group(0)
        if not path_ok(frag):
            return frag
        tail = ""
        while frag.endswith("."):          # точка конца предложения не входит в путь
            frag, tail = frag[:-1], tail + "."
        counts["path"] += 1
        return PH["path"] + tail
    s = POSIX_PATH.sub(path_rep, s)
    s = sub(WIN_PATH, "path", path_ok)

    def url_rep(m):
        info = m.group(0)
        if ":" not in info:
            return info                      # хост без логина-пароля
        login, _, pw = info.partition(":")
        if pw.lower() in PLACEHOLDER_PW or not login:
            return info                      # пример из документации
        counts["auth"] += 1
        return PH["auth"]
    s = URL_USERINFO.sub(url_rep, s)

    s = sub(EMAIL, "email", email_ok)

    def auth_rep(m):
        counts["auth"] += 1
        return m.group(1) + PH["auth"]
    s = AUTH_HDR.sub(auth_rep, s)
    def param_rep(m):
        name, eq, val = m.group(1), m.group(2), m.group(3)
        if val.lower() in PLACEHOLDER_VALS or val.startswith("<") or val.startswith("${") or val.startswith("%"):
            return m.group(0)
        is_hex32 = len(val) >= 32 and re.fullmatch(r"[0-9a-fA-F]+", val)
        is_mixed = len(val) >= 20 and re.search(r"[A-Za-z]", val) and re.search(r"\d", val)
        if not (is_hex32 or is_mixed):
            return m.group(0)
        counts["secret"] += 1
        return name + eq + PH["secret"]
    s = PARAM_SECRET.sub(param_rep, s)

    def assign_rep(m):
        name, eq, q, val = m.group(1), m.group(2), m.group(3), m.group(4)
        if val.lower() in PLACEHOLDER_VALS or val.startswith("<") or val.startswith("${") or val.startswith("%"):
            return m.group(0)
        if re.fullmatch(r"[A-Za-z_]+", val) and len(val) < 20:
            return m.group(0)
        counts["secret"] += 1
        return name + eq + q + PH["secret"]

    s = SECRET_ASSIGN.sub(assign_rep, s)
    def pref_rep(m):
        if m.group(1).startswith("<") or m.group(1).startswith("${"):
            return m.group(0)
        counts["secret"] += 1
        return PH["secret"]
    s = PREFIX_SECRET.sub(pref_rep, s)

    def xapi_rep(m):
        val = m.group(2)
        if val.startswith("<") or val.startswith("${"):
            return m.group(0)
        counts["secret"] += 1
        return m.group(1) + ": " + PH["secret"]
    s = XAPI_HDR.sub(xapi_rep, s)
    s = sub(PEM_KEY, "pem")
    s = sub(JWT, "jwt")
    s = sub(IP, "ip")
    s = sub(KEY, "key")
    return s, counts
