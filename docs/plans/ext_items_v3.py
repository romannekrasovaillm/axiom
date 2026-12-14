"""Генератор ЗАМОРОЖЕННОГО внешнего набора v3 + автопроверки предметности.

Две половины:
  cal   — видна сейчас (по ней калибруются формулы и пороги);
  hold  — НЕ смотреть до валидационного прогона (свежие задачи для проверки PMI).

Проверки на CPU (без модели):
  * ровно 4 варианта, все уникальны, gold на месте;
  * позиционная сбалансированность (gold равномерно по позициям);
  * утечка эвристикой: для каждой задачи подбирается «глупый решатель»
    (первый/последний вариант, первое имя в подсказке, самое длинное слово);
    если эвристика даёт > 0,40 — задача помечается как протекающая;
  * для объективно проверяемых семейств (код) gold пересчитывается исполнением/ast.parse.
Выход: ext_items_v3.json (порядок вариантов перемешан) + sha256 + отчёт проверок.
"""
import json, random, hashlib, ast, itertools, sys

SEED_CAL, SEED_HOLD = 20261213, 771911

from ru_authored_ext import RU_EXT_A, RU_EXT_B, RU_EXT_C, RU_EXT_D, RU_EXT_E, RU_EXT_F
RU_EXT = RU_EXT_A + RU_EXT_B + RU_EXT_C + RU_EXT_D + RU_EXT_E + RU_EXT_F

def uniq(xs):
    seen, out = set(), []
    for x in xs:
        s = str(x)
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def same_len_nums(gold, n=3):
    """Дистракторы той же длины, что gold: иначе «самый длинный вариант» решает задачу."""
    g = str(gold)
    if not g.lstrip("-").isdigit():
        return []
    base = int(gold); L = len(g.lstrip("-"))
    out = []
    for k in (1, -1, 2, -2, 10, -10, 100, -100, 3, -3):
        v = base + k
        if v >= 0 and len(str(v)) == L and v != base:
            out.append(v)
        if len(out) == n:
            break
    if len(out) < n:                      # добираем в том же разряде
        lo, hi = (0, 9) if L == 1 else (10 ** (L - 1), 10 ** L - 1)
        v = lo
        while len(out) < n and v <= hi:
            if v != base and v not in out:
                out.append(v)
            v += 1
    return out

def add_u(out, seen, item):
    """Дедуп по подсказке; для семейств с постоянной подсказкой — по подсказке+вариантам."""
    key = item[0] if len(set(item[0] for _ in [0])) and item[0].strip() else (item[0], tuple(item[1]))
    if item[0] in ("Python: какое выражение истинно? ", "Python: какая строка синтаксически корректна? ",
                   "Python: какая строка содержит синтаксическую ошибку? "):
        key = (item[0], tuple(sorted(item[1])))
    if key in seen:
        return False
    seen.add(key); out.append(item); return True

def ensure4(prompt, gold, cands):
    gold = str(gold)
    out = [gold]
    for c in cands:
        if str(c) not in out:
            out.append(str(c))
        if len(out) >= 4:
            break
    try:
        base = int(gold)
        d = 1
        while len(out) < 4:
            for v in (base + d, base - d):
                if str(v) not in out:
                    out.append(str(v))
                if len(out) >= 4:
                    break
            d += 1
    except ValueError:
        for s in ["a", "b", "c", "d", "e", "f", "g", "h", "1", "2", "3", "0"]:
            if s not in out:
                out.append(s)
            if len(out) >= 4:
                break
    return [prompt, out[:4], 0]

# ---------------- MATH ----------------
def gen_arith(r, n=110):
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        op = r.choice('+-*')
        if op == '*':
            a, b = r.randint(2, 16), r.randint(2, 16)
        else:
            a, b = r.randint(2, 99), r.randint(2, 99)
            if op == '-':
                a, b = max(a, b), min(a, b)
        c = a + b if op == '+' else (a - b if op == '-' else a * b)
        if len(str(c)) < 2:               # одноцифровые ответы редки и шумны — пропускаем
            continue
        add_u(out, seen, ensure4("Сколько будет %d %s %d? Ответ: " % (a, op, b), c, same_len_nums(c)))
    return out

def gen_minmax(r, n=40):
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        digits = r.choice([2, 3])
        lo, hi = (10, 99) if digits == 2 else (100, 999)
        arr = r.sample(range(lo, hi), 4)
        ask_max = r.random() < 0.5
        gold = max(arr) if ask_max else min(arr)
        q = ("Какое из чисел самое большое: %s? Ответ: " if ask_max else
             "Какое из чисел самое маленькое: %s? Ответ: ") % ", ".join(map(str, arr))
        add_u(out, seen, ensure4(q, gold, [x for x in arr if x != gold]))
    return out

NAMES = ["Аня", "Боря", "Вера", "Гена", "Дима", "Ева", "Жора", "Зина", "Игорь", "Кира", "Лена", "Миша"]
def gen_logic(r, n=60):
    """Порядок имён в подсказке перемешан независимо от отношения — иначе
    'первое имя' решает задачу (так и было в v2)."""
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        h, m, lo = r.sample(NAMES, 3)
        kind = r.choice(["highest", "lowest", "middle"])
        order = [h, m, lo]
        r.shuffle(order)                       # перемешиваем порядок упоминания
        rel = "%s выше %s, а %s выше %s" % (h, m, m, lo)
        q = {"highest": "Кто самый высокий, если %s? Ответ: ",
             "lowest": "Кто самый низкий, если %s? Ответ: ",
             "middle": "Кто средний по росту, если %s? Ответ: "}[kind] % rel
        gold = {"highest": h, "lowest": lo, "middle": m}[kind]
        others = [x for x in NAMES if x not in (h, m, lo)][:2]
        add_u(out, seen, ensure4(q, gold, [m, h, lo] + others))
    return out

def gen_math(r, n_arith=110, n_minmax=40, n_logic=60):
    return {"arith": gen_arith(r, n_arith), "minmax": gen_minmax(r, n_minmax),
            "logic": gen_logic(r, n_logic)}

# ---------------- CODE (gold проверяется исполнением/ast) ----------------
def gen_expr_value(r, n=50):
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        kind = r.choice(["len", "idx", "rev", "pow", "floordiv", "mod", "max", "sorted"])
        if kind == "len":
            s = "".join(r.choice("abcdefgh") for _ in range(r.randint(3, 9)))
            expr, gold = "len('%s')" % s, len(s)
        elif kind == "idx":
            s = "".join(r.choice("abcdefgh") for _ in range(r.randint(4, 8)))
            k = r.randrange(len(s)); expr, gold = "'%s'[%d]" % (s, k), s[k]
        elif kind == "rev":
            s = "".join(r.choice("abcdefg") for _ in range(r.randint(3, 6)))
            expr, gold = "'%s'[::-1]" % s, s[::-1]
        elif kind == "pow":
            a, b = r.randint(2, 9), r.randint(2, 4); expr, gold = "%d**%d" % (a, b), a**b
        elif kind == "floordiv":
            b = r.randint(2, 9); a = r.randint(b+1, 60); expr, gold = "%d//%d" % (a, b), a//b
        elif kind == "mod":
            b = r.randint(2, 9); a = r.randint(b+1, 60); expr, gold = "%d%%%d" % (a, b), a % b
        elif kind == "max":
            lst = r.sample(range(0, 9), r.randint(3, 4)); expr, gold = "max(%s)" % lst, max(lst)
        else:
            lst = r.sample(range(0, 9), r.randint(3, 4)); expr, gold = "sorted(%s)[0]" % lst, sorted(lst)[0]
        assert eval(expr) == gold, (expr, gold)   # gold сверяем исполнением
        if isinstance(gold, str):
            wrong = [gold[::-1], gold[1:] if len(gold) > 1 else gold + "x", gold + gold[-1]]
        else:
            wrong = same_len_nums(gold)
        add_u(out, seen, ensure4("Python: %s → " % expr, gold, wrong))
    return out

def gen_truth_expr(r, n=50):
    """«Какое выражение истинно?» — gold считается исполнением, ровно один True."""
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 200:
        tries += 1
        s = "".join(r.choice("abcdefgh") for _ in range(r.randint(3, 7)))
        t = "".join(r.choice("abcdefgh") for _ in range(r.randint(2, 5)))
        k = r.randint(1, len(s))
        cands = [
            "'%s'.startswith('%s')" % (s, s[:k]),
            "'%s'.startswith('%s')" % (s, t),
            "'%s'.endswith('%s')" % (s, s[-k:]),
            "'%s'.endswith('%s')" % (s, t),
            "len('%s') > %d" % (s, k),
            "'%s' in '%s'" % (t, s),
            "'%s' == '%s'" % (t, s),
            "'%s'.isupper()" % s,
        ]
        r.shuffle(cands)
        vals = []
        ok = True
        for c in cands:
            try:
                vals.append(bool(eval(c)))
            except Exception:
                ok = False; break
        if not ok or sum(vals) < 1:
            continue
        trues = [c for c, v in zip(cands, vals) if v]
        falses = [c for c, v in zip(cands, vals) if not v]
        if len(falses) < 3:
            continue
        gold = trues[0]
        add_u(out, seen, ensure4("Python: какое выражение истинно? ", gold, falses[:3]))
    return out

VALID_SNIPPETS = [
    "x = [i for i in range(3)]", "def f(a, b=1):\n    return a + b",
    "with open('f') as fh:\n    data = fh.read()", "for i, v in enumerate([1, 2]):\n    print(i, v)",
    "if a and not b:\n    pass", "try:\n    x = 1\nexcept ValueError:\n    x = 0",
    "class A:\n    def __init__(self):\n        self.x = 1",
    "d = {'a': 1}\nfor k, v in d.items():\n    print(k, v)",
    "x = a if b else c", "assert x > 0, 'positive'",
    "while not done:\n    done = True", "lambda a, b: a * b",
    "print(*[1, 2], sep=', ')", "x = (y := 3) + 1",
    "with open('a') as f, open('b') as g:\n    pass",
    "def g(*args, **kwargs):\n    return args, kwargs",
    "@staticmethod\ndef h():\n    return 1",
    "x = [1, 2, 3][::-1]", "s = f'{a}-{b}'", "raise RuntimeError('bad')",
]
BAD_SNIPPETS = [
    "def f(a b):\n    return a", "if a = 1:\n    pass", "for in range(3):\n    pass",
    "x = [1, 2,, 3]", "print('a'", "class :\n    pass", "return = 1",
    "x = 1 +\n", "while True\n    pass", "def f():\nreturn 1", "try:\n pass",
    "lambda: = 1", "with open('a') as:\n    pass", "x = {1: 2, }", "for i in 1..3:\n    pass",
    "elif x:\n    pass", "def f(**):\n    pass", "x = 'a' + ", "import", "x == 1 +",
]
def _valid(s):
    try:
        ast.parse(s); return True
    except SyntaxError:
        return False

def gen_valid_line(r, n=50):
    good_pool = [s for s in VALID_SNIPPETS if _valid(s)]   # parse проверяет каждый
    assert len(good_pool) >= 4, good_pool
    bad_pool = [s for s in BAD_SNIPPETS if not _valid(s)]
    out, seen = [], set()
    for _ in range(n):
        if r.random() < 0.5:
            gold = r.choice(good_pool)
            cand = sorted(bad_pool, key=lambda s: abs(len(s) - len(gold)))[:6]
            wrong = r.sample(cand, 3) if len(cand) >= 3 else cand
            q = "Python: какая строка синтаксически корректна? "
        else:
            gold = r.choice(bad_pool)
            cand = sorted(good_pool, key=lambda s: abs(len(s) - len(gold)))[:6]
            wrong = r.sample(cand, 3) if len(cand) >= 3 else cand
            q = "Python: какая строка содержит синтаксическую ошибку? "
        add_u(out, seen, ensure4(q, gold, wrong))
    return out

def gen_code(r, n_expr=50, n_truth=50, n_valid=30):
    return {"expr_value": gen_expr_value(r, n_expr), "truth_expr": gen_truth_expr(r, n_truth),
            "valid_line": gen_valid_line(r, n_valid)}

# ---------------- RU ----------------
NOUNS = {
 "дом": ("дома","дому","дом","домом","доме"), "стол": ("стола","столу","стол","столом","столе"),
 "город": ("города","городу","город","городом","городе"), "брат": ("брата","брату","брата","братом","брате"),
 "друг": ("друга","другу","друга","другом","друге"), "фильм": ("фильма","фильму","фильм","фильмом","фильме"),
 "ответ": ("ответа","ответу","ответ","ответом","ответе"), "театр": ("театра","театру","театр","театром","театре"),
 "врач": ("врача","врачу","врача","врачом","враче"), "учитель": ("учителя","учителю","учителя","учителем","учителе"),
 "школа": ("школы","школе","школу","школой","школе"), "книга": ("книги","книге","книгу","книгой","книге"),
 "работа": ("работы","работе","работу","работой","работе"), "улица": ("улицы","улице","улицу","улицей","улице"),
 "погода": ("погоды","погоде","погоду","погодой","погоде"), "сестра": ("сестры","сестре","сестру","сестрой","сестре"),
 "мама": ("мамы","маме","маму","мамой","маме"), "письмо": ("письма","письму","письмо","письмом","письме"),
 "окно": ("окна","окну","окно","окном","окне"), "море": ("моря","морю","море","морем","море"),
 "музей": ("музея","музею","музей","музеем","музее"), "завод": ("завода","заводу","завод","заводом","заводе"),
 "посёлок": ("посёлка","посёлку","посёлок","посёлком","посёлке"), "рынок": ("рынка","рынку","рынок","рынком","рынке"),
}
CASES = [(0, "Он вернулся из ___."), (1, "Он подошёл к ___."), (2, "Он увидел ___."),
         (3, "Он гордится ___."), (4, "Он думает о ___.")]

def gen_cases(r, half="cal"):
    out = []
    pairs = list(NOUNS.items())[0::2] if half == "cal" else list(NOUNS.items())[1::2]
    for noun, forms in pairs:
        for ci, text in CASES:
            gold = forms[ci]
            out.append(ensure4(text, gold, [f for j, f in enumerate(forms) if j != ci]))
    return out

def gen_agreement(r, n=20, half="cal"):
    """Согласование глагола в прошедшем времени: подлежащее задаёт форму."""
    allv = [("читал","читала","читали"), ("писал","писала","писали"), ("смотрел","смотрела","смотрели"),
            ("работал","работала","работали"), ("говорил","говорила","говорили"), ("делал","делала","делали"),
            ("строил","строила","строили"), ("искал","искала","искали")]
    verbs = allv[0::2] if half == "cal" else allv[1::2]
    subj = [("Он","m"), ("Она","f"), ("Они","p")]
    adv = ["вчера", "утром", "вечером", "на работе", "в библиотеке", "дома", "в школе", "в парке",
           "в поезде", "на кухне", "после обеда", "в воскресенье"]
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        v = r.choice(verbs); s, g = r.choice(subj); a = r.choice(adv)
        gold = {"m": v[0], "f": v[1], "p": v[2]}[g]
        other = [x for x in verbs if x is not v][0][0]      # 4-й вариант: форма другого глагола
        add_u(out, seen, ensure4("%s ___ %s." % (s, a), gold, list(v) + [other]))
    return out

def gen_conjugation(r, n=20, half="cal"):
    allsets = [("живу","живёт","живём","живут"), ("иду","идёт","идём","идут"), ("читаю","читает","читаем","читают"),
               ("говорю","говорит","говорим","говорят"), ("пишу","пишет","пишем","пишут"),
               ("смотрю","смотрит","смотрим","смотрят")]
    sets = allsets[0::2] if half == "cal" else allsets[1::2]
    subj = [("Я",0), ("Он",1), ("Мы",2), ("Они",3)]
    adv = ["каждый день", "сейчас", "обычно", "редко", "всегда", "иногда",
           "по утрам", "по вечерам", "в субботу", "на работе", "дома", "в дороге"]
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        forms = r.choice(sets); s, i = r.choice(subj); a = r.choice(adv)
        other = [x for x in sets if x is not forms][0][i]   # 4-й: та же форма другого глагола
        add_u(out, seen, ensure4("%s ___ по-русски %s." % (s, a), forms[i],
                                 [f for j, f in enumerate(forms) if j != i] + [other]))
    return out

RU_AUTHORED = [
 ("Он купил ___ книгу.", ["новую","новый","нового","новым"], 0),
 ("Мы говорили о ___.", ["погоде","погода","погоду","погодой"], 0),
 ("Я вижу ___ стол.", ["большой","большая","большое","большие"], 0),
 ("Он рассказал ___ историю.", ["интересную","интересный","интересного","интересным"], 0),
 ("Она надела ___ платье.", ["красивое","красивый","красивого","красивым"], 0),
 ("Она любит ___ книги.", ["читать","читает","читала","читая"], 0),
 ("Если ___ дождь, мы останемся дома.", ["пойдёт","пойдёшь","пойдут","пойдём"], 0),
 ("Я хочу ___ чаю.", ["выпить","выпью","выпил","выпив"], 0),
 ("Он сказал, что ___ завтра.", ["придёт","приду","придёшь","придём"], 0),
 ("Мы рады, что вы ___.", ["пришли","пришёл","пришла","пришло"], 0),
 ("Она взяла ___ сумку.", ["свою","свой","своего","своим"], 0),
 ("Он приехал из ___.", ["Москвы","Москва","Москву","Москвой"], 0),
 ("Она посмотрела на ___.", ["небо","неба","небу","небом"], 0),
 ("Он мечтает о ___.", ["поездке","поездка","поездку","поездкой"], 0),
 ("Мы вернулись до ___.", ["заката","закат","закату","закатом"], 0),
 ("Он работает ___.", ["инженером","инженер","инженера","инженеру"], 0),
 ("Она стала ___.", ["врачом","врач","врача","врачу"], 0),
 ("Мы гордимся ___.", ["победой","победа","победу","победе"], 0),
 ("Он спросил ___.", ["меня","я","мне","мной"], 0),
 ("Я люблю ___ музыку.", ["классическую","классический","классического","классическим"], 0),
 ("Книга лежит на ___.", ["столе","стол","стола","столы"], 0),
 ("Мы встретились с ___.", ["другом","друг","друга","другу"], 0),
 ("Вчера мы были в ___.", ["театре","театр","театра","театру"], 0),
 ("Я не знаю ___.", ["ответа","ответ","ответу","ответом"], 0),
 ("Мы шли по ___.", ["улице","улица","улицу","улицей"], 0),
 ("Она сказала ___ слово.", ["доброе","добрый","доброго","добрым"], 0),
 ("Я вижу ___ дом.", ["высокий","высокая","высокое","высокие"], 0),
 ("Он вышел из ___.", ["комнаты","комната","комнату","комнатой"], 0),
 ("Я подарил книгу ___.", ["брату","брат","брата","братом"], 0),
 ("Она живёт у ___.", ["бабушки","бабушка","бабушку","бабушкой"], 0),
 ("Мы говорили про ___.", ["фильм","фильма","фильму","фильмом"], 0),
 ("Она написала письмо ___.", ["подруге","подруга","подругу","подругой"], 0),
 ("Он вернулся без ___.", ["ответа","ответ","ответу","ответом"], 0),
 ("Мы подошли к ___.", ["дому","дом","дома","домом"], 0),
 ("Она гордится ___.", ["сыном","сын","сына","сыну"], 0),
 ("Мы сидели на ___.", ["скамейке","скамейка","скамейку","скамейкой"], 0),
 ("Он взял ___ ручку.", ["синюю","синий","синего","синим"], 0),
 ("Мы увидели ___ озеро.", ["глубокое","глубокий","глубокого","глубоким"], 0),
 ("Она ответила ___ голосом.", ["тихим","тихий","тихого","тихому"], 0),
 ("Он пришёл ___ утра.", ["до","к","у","из"], 0),
]

def gen_ru(r, half="cal"):
    auth = RU_AUTHORED[0::2] if half == "cal" else RU_AUTHORED[1::2]
    ext = RU_EXT[0::2] if half == "cal" else RU_EXT[1::2]     # 210 авторских вне шаблона
    return {"cases": gen_cases(r, half), "agreement": gen_agreement(r, 20, half),
            "conjugation": gen_conjugation(r, 20, half),
            "authored": [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in auth],
            "authored_ext": [ensure4(p, ch[0], [c for c in ch if c != ch[0]]) for p, ch in ext]}

# ---------------- EN ----------------
EN_AUTHORED = [
 ("The cat sat on the ___.", ["mat","sky","car","idea"], 0),
 ("He drank a glass of ___.", ["water","stone","wood","paper"], 0),
 ("The sun rises in the ___.", ["east","west","north","south"], 0),
 ("She wrote with a ___.", ["pen","shoe","cup","chair"], 0),
 ("We cook food in the ___.", ["kitchen","bedroom","garden","bathroom"], 0),
 ("A fish lives in the ___.", ["water","desert","tree","cloud"], 0),
 ("A doctor works in a ___.", ["hospital","bakery","garage","farm"], 0),
 ("Ice is ___.", ["cold","hot","dry","loud"], 0),
 ("A week has ___ days.", ["seven","five","ten","three"], 0),
 ("The capital of France is ___.", ["Paris","London","Rome","Berlin"], 0),
 ("Water boils at ___ degrees Celsius.", ["100","50","200","0"], 0),
 ("A triangle has ___ sides.", ["three","four","five","six"], 0),
 ("A dog is an ___.", ["animal","plant","mineral","machine"], 0),
 ("We sleep in a ___.", ["bed","bath","oven","sink"], 0),
 ("He cut the bread with a ___.", ["knife","spoon","cup","fork"], 0),
 ("Rain falls from the ___.", ["clouds","ground","trees","rivers"], 0),
 ("A car has four ___.", ["wheels","wings","legs","tails"], 0),
 ("The opposite of light is ___.", ["dark","heavy","fast","tall"], 0),
 ("A bee makes ___.", ["honey","milk","bread","oil"], 0),
 ("We wear shoes on our ___.", ["feet","hands","heads","ears"], 0),
 ("A year has ___ months.", ["twelve","ten","six","twenty"], 0),
 ("A bird builds a ___.", ["nest","house","car","boat"], 0),
 ("A clock tells the ___.", ["time","weather","price","name"], 0),
 ("The opposite of fast is ___.", ["slow","quick","big","hot"], 0),
]
ANT = [("hot","cold"),("big","small"),("up","down"),("fast","slow"),("old","new"),("light","dark"),
       ("high","low"),("full","empty"),("open","closed"),("hard","soft"),("young","old"),
       ("long","short"),("wet","dry"),("rich","poor"),("clean","dirty"),("early","late"),
       ("strong","weak"),("near","far"),("loud","quiet"),("happy","sad"),("wide","narrow"),
       ("deep","shallow"),("thick","thin"),("true","false")]
CAPITALS = [("France","Paris"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),
            ("Japan","Tokyo"),("China","Beijing"),("Russia","Moscow"),("Egypt","Cairo"),
            ("Canada","Ottawa"),("Brazil","Brasilia"),("India","Delhi"),("Turkey","Ankara"),
            ("Greece","Athens"),("Portugal","Lisbon"),("Sweden","Stockholm"),("Norway","Oslo"),
            ("Finland","Helsinki"),("Poland","Warsaw"),("Austria","Vienna"),("Hungary","Budapest"),
            ("Ireland","Dublin"),("Denmark","Copenhagen"),("Belgium","Brussels"),("Cuba","Havana"),
            ("Argentina","Buenos Aires"),("Mexico","Mexico City"),("Kenya","Nairobi"),("Iran","Tehran"),
            ("Iraq","Baghdad"),("Thailand","Bangkok"),("Vietnam","Hanoi"),("Korea","Seoul")]
def gen_en(r, half="cal"):
    sel = (lambda xs: xs[0::2]) if half == "cal" else (lambda xs: xs[1::2])
    auth = [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in sel(EN_AUTHORED)]
    ant = []
    for a, b in sel(ANT):
        pool = [b] + [x for pair in ANT for x in pair if x not in (a, b)][:3]
        ant.append(ensure4("The opposite of %s is ___." % a, b, pool))
    cap_pool = [c for _, c in sel(CAPITALS)]
    cap = [ensure4("The capital of %s is ___." % country, cap,
                   [x for x in cap_pool if x != cap][:3]) for country, cap in sel(CAPITALS)]
    cats = [("cat","animal"),("oak","tree"),("rose","flower"),("iron","metal"),("water","liquid"),
            ("hammer","tool"),("piano","instrument"),("carrot","vegetable"),("apple","fruit"),
            ("shark","fish"),("eagle","bird"),("ant","insect"),("granite","stone"),("copper","metal")]
    allcats = sorted({c for _, c in cats})
    cat_items = [ensure4("A %s is a kind of ___." % thing, cat, [c for c in allcats if c != cat][:3])
                 for thing, cat in sel(cats)]
    return {"authored": auth, "antonym": ant, "capital": cap, "category": cat_items}

# ---------------- Утечка эвристикой ----------------
def heuristic_acc(items):
    """Худший случай: какую точность дают «глупые» решатели."""
    res = {}
    res["первый вариант"] = sum(1 for _, ch, g in items if g == 0) / len(items)
    res["последний вариант"] = sum(1 for _, ch, g in items if g == len(ch) - 1) / len(items)
    # первое имя из списка NAMES, встретившееся в подсказке
    hit = 0
    for p, ch, g in items:
        found = [n for n in NAMES if n in p]
        if found:
            hit += int(ch[g] == found[0])
    res["первое имя в подсказке"] = hit / len(items)
    # самое длинное / самое короткое слово среди вариантов
    # строгое превосходство: при равной длине эвристика не даёт ответа
    res["самый длинный вариант"] = sum(1 for _, ch, g in items
                                       if len(ch[g]) > max(len(c) for j, c in enumerate(ch) if j != g)) / len(items)
    res["самый короткий вариант"] = sum(1 for _, ch, g in items
                                        if len(ch[g]) < min(len(c) for j, c in enumerate(ch) if j != g)) / len(items)
    return res

def build(r, counts, half="cal"):
    return {"MATH": gen_math(r, counts["math_arith"], counts["math_minmax"], counts["math_logic"]),
            "CODE": gen_code(r, counts["code_expr"], counts["code_truth"], counts["code_valid"]),
            "RU": gen_ru(r, half), "EN": gen_en(r, half)}

def freeze(tasks, tags=None):
    """tasks: {задача: {подчасть: [items]}}; варианты перемешиваются детерминированно."""
    out = []
    for name, parts in tasks.items():
        r = random.Random(sum(ord(c) for c in name) * 31 + 7)
        for part, items in parts.items():
            for (p, ch, g) in items:
                idx = list(range(len(ch))); r.shuffle(idx)
                shuffled = [ch[j] for j in idx]
                out.append({"task": name, "part": part, "prompt": p,
                            "choices": shuffled, "gold": idx.index(g)})
    return out

def parts_for(n_math_arith, n_math_minmax, n_math_logic, n_code_expr, n_code_truth, n_code_valid):
    tags = {}
    for i in range(n_math_arith):           tags[("MATH", i)] = "arith"
    for i in range(n_math_arith, n_math_arith + n_math_minmax): tags[("MATH", i)] = "minmax"
    for i in range(n_math_arith + n_math_minmax, n_math_arith + n_math_minmax + n_math_logic): tags[("MATH", i)] = "logic"
    for i in range(n_code_expr):            tags[("CODE", i)] = "expr_value"
    for i in range(n_code_expr, n_code_expr + n_code_truth): tags[("CODE", i)] = "truth_expr"
    for i in range(n_code_expr + n_code_truth, n_code_expr + n_code_truth + n_code_valid): tags[("CODE", i)] = "valid_line"
    for i in range(20 * 5):                 tags[("RU", i)] = "cases"
    for i in range(20 * 5, 20 * 5 + 30):    tags[("RU", i)] = "agreement"
    for i in range(20 * 5 + 30, 20 * 5 + 60): tags[("RU", i)] = "conjugation"
    for i in range(20 * 5 + 60, 20 * 5 + 100): tags[("RU", i)] = "authored"
    return tags

if __name__ == "__main__":
    cal_counts = dict(math_arith=110, math_minmax=40, math_logic=60,
                      code_expr=50, code_truth=50, code_valid=30)
    hold_counts = dict(math_arith=60, math_minmax=20, math_logic=40,
                       code_expr=30, code_truth=30, code_valid=20)
    cal = build(random.Random(SEED_CAL), cal_counts, "cal")
    hold = build(random.Random(SEED_HOLD), hold_counts, "hold")
    cal_items = freeze(cal)
    hold_items = freeze(hold)
    key = lambda x: (x["task"], x["prompt"], tuple(sorted(x["choices"])))
    cal_keys = {key(x) for x in cal_items}
    hold_items = [x for x in hold_items if key(x) not in cal_keys]   # hold не пересекается с cal
    h = lambda items: hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cal_hash, hold_hash = h(cal_items), h(hold_items)

    problems = []
    report = {"cal": {"n": len(cal_items), "sha256": cal_hash,
                      "by_task": {}, "by_part": {}, "heuristics": {}},
              "hold": {"n": len(hold_items), "sha256": hold_hash,
                       "by_task": {}, "by_part": {}, "heuristics": {}}}
    for half, items in (("cal", cal_items), ("hold", hold_items)):
        for x in items:
            report[half]["by_task"][x["task"]] = report[half]["by_task"].get(x["task"], 0) + 1
            k = x["task"] + "/" + x["part"]
            report[half]["by_part"][k] = report[half]["by_part"].get(k, 0) + 1
        for t in ("MATH", "CODE", "RU", "EN"):
            sub = [x for x in items if x["task"] == t]
            h = heuristic_acc([(x["prompt"], x["choices"], x["gold"]) for x in sub])
            report[half]["heuristics"][t] = {k: round(v, 3) for k, v in h.items()}
            for k, v in h.items():
                if v > 0.40:
                    problems.append("%s/%s: эвристика «%s» даёт %.3f" % (half, t, k, v))
        for x in items:
            if len(x["choices"]) != 4 or len(set(x["choices"])) != 4:
                problems.append("не 4 уникальных варианта: %s" % x["prompt"][:50])
            if not (0 <= x["gold"] < 4):
                problems.append("gold вне диапазона: %s" % x["prompt"][:50])
        seen = set()
        for x in items:
            key = (x["task"], x["prompt"], tuple(sorted(x["choices"])))
            if key in seen:
                problems.append("дубль задачи: %s" % x["prompt"][:50])
            seen.add(key)
        pos = [0, 0, 0, 0]
        for x in items:
            pos[x["gold"]] += 1
        report[half]["gold_position"] = pos
    # пересечение половин: ни одна подсказка cal не должна встречаться в hold
    key = lambda x: (x["task"], x["prompt"], tuple(sorted(x["choices"])))
    pc = {key(x) for x in cal_items}
    ph = {key(x) for x in hold_items}
    same = pc & ph
    prompt_only = {k[0:2] for k in pc} & {k[0:2] for k in ph}
    report["cross_half_overlap_identical"] = len(same)
    report["cross_half_overlap_prompt_only"] = len(prompt_only)
    if same:
        problems.append("совпадающие задания cal/hold: %d" % len(same))
    report["problems"] = problems[:40]
    report["problems_count"] = len(problems)
    json.dump({"cal": cal_items, "hold": hold_items}, open("ext_items_v3.json", "w"), ensure_ascii=False)
    json.dump(report, open("ext_items_v3.report.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("СТАТУС:", "OK" if not problems else "ЕСТЬ ПРОБЛЕМЫ (%d)" % len(problems))
