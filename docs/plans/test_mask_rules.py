"""Тесты правил маскировки: настоящие PII маскируются, технические формы — нет.

Запуск: python3 -m pytest -q test_mask_rules.py   (или python3 test_mask_rules.py)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_rules import mask_str, PH

# (вход, ожидаемый выход)
MUST_MASK = [
    ("файл лежит в /home/roman/gb10-shared/runs/x.json", "файл лежит в <path>"),
    ("путь: /Users/roman/Documents/отчёт.docx", "путь: <path>"),
    ("скопировал в C:\\Users\\roman\\Documents\\a.docx", "скопировал в <path>"),
    ("пишите на ivan.petrov@example.com", "пишите на <email>"),
    ("служебный адрес info@cbr.ru", "служебный адрес <email>"),
    ("сервер 45.132.74.25 не отвечает", "сервер <ip> не отвечает"),
    ("внутренний 192.168.101.3 в сети", "внутренний <ip> в сети"),
    ("подсеть 10.0.0.0/8 закрыта", "подсеть <ip>/8 закрыта"),
    ("токен sk-abcdefghijklmnop12345", "токен <key>"),
    ("ключ AKIAIOSFODNN7EXAMPLE", "ключ <key>"),
    ("hf_ABCDEFGHIJKLMNOPQRSTUVWX", "<key>"),
    ("API_TOKEN = 'AbC123xYz789Qwe456'", "API_TOKEN = '<secret>'"),
    ("llamaapi:1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c", "<secret>"),
    ("client-secret: aB3dEf6hIj9kLm2nOp5q", "client-secret: <secret>"),
    ("X-Api-Key: 9f8e7d6c5b4a3210098f7e6d", "X-Api-Key: <secret>"),
    ("...?token=b7b1ff0b1d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a", "...?token=<secret>"),
    ("api_key=9f8e7d6c5b4a3210ffeeddccbbaa99887766", "api_key=<secret>"),
    ("secret=Ab3dEf6hIj9kLm2nOp5q", "secret=<secret>"),
    ("файл /home/roman/report.md. Далее текст", "файл <path>. Далее текст"),
    ("путь /home/roman/.config/app.json и всё", "путь <path> и всё"),
    ("Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJ0ZXN0In0.abcdefghij", "Bearer <jwt>"),
    ("Authorization: Bearer abcdef1234567890", "Authorization: <auth_header>"),
    ("authorization: token 9f8e7d6c5b4a3210", "authorization: <auth_header>"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "Authorization: <auth_header>"),
    ("curl https://user:secret123@example.com/mcp", "curl https://<auth_header>@example.com/mcp"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----", "<pem_key>"),
    ("заголовок -----BEGIN PRIVATE KEY----- без тела", "заголовок <pem_key> без тела"),
    # длинные, но валидные адреса (проверка после правки квантификаторов)
    ("a" * 60 + "@example.com", "<email>"),
    ("a" * 64 + "@sub.domain-with-dashes.example.org", "<email>"),
    ("user.name+tag@example.co.uk", "<email>"),
]

MUST_KEEP = [
    # регулярные выражения: это код, а не путь
    r"pattern = r's:\s*\[\s*[a-z]'",
    r"re.sub(r'd:\d+', '', s)",
    r"if x: \sqrt{2}",
    # декораторы и технические «собаки»
    "@app.get('/health')",
    "@pytest.fixture(scope='module')",
    "git@github.com:KlestovAlexej/repo.git",
    "user@1000.service/session.slice/app-gnome@autostart.service",
    # версии и числа
    "версия 3.11.4, сборка 2024.05.01",
    "версия 1.2.3 (три числа, не IP)",
    # отрицательные: хеши и sha в тексте без параметра, плейсхолдеры
    "коммит 3f2a9b1c4d5e6f708192a3b4c5d6e7f8091a2b3c",
    "sha256 файла: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "token=<token>",
    "api_key=${API_KEY}",
    "secret=***",
    "token=changeme",
    "password: password",
    "API_TOKEN = <your_token>",
    "secret: ${SECRET}",
    # примеры в документации и плейсхолдеры не маскируются
    "Authorization: Bearer <token>",
    "Authorization: Bearer ${GITHUB_TOKEN}",
    "https://api.example.com/v1",
    "пример: https://user:password@host — подставьте своё",
    # адрес с локальной частью >64 символов невалиден (RFC 5321) — не маскируется осознанно
    "a" * 100 + "@example.com",
    # длинный base64 без «@» не должен вызывать бэктрекинг и не маскируется
    "QUJD" * 3000,
    # плейсхолдеры идемпотентны
    "<path> и <email> остаются как есть",
    "обычный текст без персональных данных",
]


def run():
    fails = []
    for src, want in MUST_MASK:
        got, cnt = mask_str(src)
        if got != want:
            fails.append(("MASK", src, want, got))
        if sum(cnt.values()) == 0:
            fails.append(("COUNT", src, ">0", cnt))
    for src in MUST_KEEP:
        got, cnt = mask_str(src)
        if got != src:
            fails.append(("KEEP", src, src, got))
    # идемпотентность: второй проход ничего не меняет
    for src, _ in MUST_MASK:
        once, _ = mask_str(src)
        twice, cnt2 = mask_str(once)
        if twice != once or sum(cnt2.values()) != 0:
            fails.append(("IDEMPOTENT", src, once, twice))
    if fails:
        for f in fails:
            print("FAIL", f[0], "|", f[1][:70], "| ожидалось:", str(f[2])[:60], "| получено:", str(f[3])[:60])
        print("ИТОГ: FAIL (%d)" % len(fails))
        return 1
    print("ИТОГ: PASS — %d положительных, %d отрицательных, идемпотентность ok" % (len(MUST_MASK), len(MUST_KEEP)))
    return 0


if __name__ == "__main__":
    sys.exit(run())
